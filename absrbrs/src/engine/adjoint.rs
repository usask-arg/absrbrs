//! The adjoint (the phase 1c-ii design, §4): the vector–Jacobian product gᵀ ∂σ/∂θ for every
//! field of every line and for the state at every condition, given g = ∂L/∂σ.
//!
//! For each (condition, line) the profile layer sums over the line's window, in grid order
//! (on the Fast tier, region range by region range: `profile::adjoint_sums`),
//! G₀ = Σ g K, G₁ = Σ g K_x, G₂ = Σ g x K_x and G₃ = Σ g K_y; then ∂L/∂θ = a G₀ + b G₁ + c G₂ +
//! d G₃ for every θ, with the coefficients of the forward derivatives. Each window is summed in
//! one piece (not tile by tile), so the result does not depend on the tiles, the thread count or
//! the batch and chunk sizes below: the field gradients are summed over the conditions in
//! condition order, and each state gradient over the lines in sorted-ν₀ order, one term at a
//! time. This departs from the parent spec §7.3 (per-tile partial sums combined in tile order),
//! which would make the adjoint depend on where the tiles fall; see the phase 1c-ii follow-ups.
//!
//! With the Van Vleck–Huber shape σ = R(ν) σ′ and the lines make up σ′ (`line`): their weights are g R,
//! and ∂L/∂T also has Σ g σ ∂ln R/∂T, from one evaluation of σ.

use rayon::ThreadPool;

use super::tile::Call;
use super::{Condition, LineByLine, check_len, run, validate_conditions};
use crate::lines::LineField;
use crate::profile::{self, Coefficients, LineProfile};
use crate::state::{LineJacobians, Mixing};
use crate::{Error, Result};

/// The most memory, in bytes, for the contributions of one batch of conditions: the
/// per-(condition, line) contributions of a batch are held until they are summed, so a batch
/// has at most `MAX_BATCH` conditions and at most this many bytes of contributions (and at
/// least one condition). The batch size does not change the results.
const BATCH_BYTES: usize = 1 << 25;

/// The most conditions of one batch.
const MAX_BATCH: usize = 64;

/// The lines of one task, a (condition, chunk of lines) pair: small, so that a call with few
/// lines and few conditions still has tasks for every thread. Any value gives the same result.
const CHUNK: usize = 16;

/// The contribution of one line at one condition: ∂L/∂(each field), then ∂L/∂(T, p, VMR).
type Contribution = [f64; LineField::COUNT + 3];

/// The gradient of a scalar L with respect to the line fields and the state, from
/// [`LineByLine::cross_section_vjp`].
#[derive(Clone, Debug, PartialEq)]
pub struct LineGradient {
    /// Indexed by `LineField as usize`, then by line.
    fields: [Vec<f64>; LineField::COUNT],
    /// `[condition][T, p, VMR]`.
    state: Vec<f64>,
}

impl LineGradient {
    /// ∂L/∂`field` of every line of the list given to [`LineByLine::new`], in its (sorted)
    /// order, summed over the conditions: zero for the lines removed by culling. Units: those
    /// of L per unit of the field (cm⁻¹ for ν₀, say). The tie rule of [`LineParam`] applies: with
    /// n_self absent, ∂L/∂n_air includes the self term and ∂L/∂n_self is the partial at the
    /// default (likewise δ_self and δ_air).
    ///
    /// [`LineParam`]: super::LineParam
    pub fn field(&self, field: LineField) -> &[f64] {
        &self.fields[field as usize]
    }

    /// ∂L/∂T (per K), ∂L/∂p (per Pa) and ∂L/∂VMR at each condition, row-major
    /// `[condition][T, p, VMR]`.
    pub fn state(&self) -> &[f64] {
        &self.state
    }

    /// The number of conditions.
    pub fn n_conditions(&self) -> usize {
        self.state.len() / 3
    }

    /// The number of lines: that of the list given to [`LineByLine::new`], culled lines
    /// included (the length of each [`field`](Self::field)).
    pub fn n_lines(&self) -> usize {
        self.fields[0].len()
    }

    /// The arrays: the field gradients, indexed by `LineField as usize` (each of
    /// [`n_lines`](Self::n_lines) values), and the state gradient, `[condition][T, p, VMR]`.
    ///
    /// The array has one entry per [`LineField`], so its length, `LineField::COUNT`, grows if
    /// a field is added to [`LineField`] (a breaking change of this signature); index it with
    /// `LineField as usize` rather than by position, or use [`field`](Self::field).
    pub fn into_parts(self) -> ([Vec<f64>; LineField::COUNT], Vec<f64>) {
        (self.fields, self.state)
    }
}

impl LineByLine {
    /// The vector–Jacobian product of the cross sections: for a scalar L with
    /// `grad` = ∂L/∂σ, row-major `[condition][grid point]` (per m²/molecule), the gradient of L
    /// with respect to every field of every line and to the state of every condition.
    ///
    /// The derivatives are those of
    /// [`cross_section_jacobian`](Self::cross_section_jacobian) (the same windows, tie rule
    /// and conventions): for a line parameter θ with weights w₍ₗ,f₎,
    /// Σ w₍ₗ,f₎ · `field(f)[l]` = Σ_c Σ_i gᶜᵢ ∂σᶜᵢ/∂θ, with g = `grad`, and `state()[3c + k]`
    /// = Σ_i gᶜᵢ ∂σᶜᵢ/∂(T, p, VMR)ₖ. The result is bitwise identical for any thread count, and
    /// does not depend on where the tiles fall.
    ///
    /// # Errors
    ///
    /// Those of [`cross_section`](Self::cross_section), with `grad` in place of `out`, and
    /// [`Error::InvalidInput`] if a value of `grad` is not finite.
    pub fn cross_section_vjp(
        &self,
        grid: &[f64],
        conditions: &[Condition],
        grad: &[f64],
        pool: Option<&ThreadPool>,
    ) -> Result<LineGradient> {
        self.check_grid(grid)?;
        validate_conditions(conditions)?;
        check_len("grad", grad.len(), &[conditions.len(), grid.len()])?;
        if let Some((i, g)) = grad.iter().enumerate().find(|(_, g)| !g.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "grad is not finite: {g} at index {i}"
            )));
        }
        self.check_widths(grid, conditions)?;
        let ratios = self.partition_ratios(conditions)?;
        let mut fields: [Vec<f64>; LineField::COUNT] =
            std::array::from_fn(|_| vec![0.0; self.list_len]);
        let mut state = vec![0.0; 3 * conditions.len()];
        if grid.is_empty() || conditions.is_empty() {
            return Ok(LineGradient { fields, state });
        }
        let call = Call {
            grid,
            conditions,
            ratios: &ratios,
        };
        // With the radiation term, σ = R(ν) σ′: the lines' weights for σ′ are g R.
        let radiation = self.radiation(&call, grad, pool)?;
        let grad = radiation.as_ref().map_or(grad, |r| &r.0[..]);
        let lines = self.candidate_lines(grid);
        let (start, n) = (lines.start, lines.len());
        // ∂L/∂(fields) of the lines that reach the grid, summed in condition order.
        let mut sums = vec![[0.0; LineField::COUNT]; n];
        let size = n.max(1) * std::mem::size_of::<Contribution>();
        let batch_len = (BATCH_BYTES / size).clamp(1, MAX_BATCH);
        for first in (0..conditions.len()).step_by(batch_len) {
            let batch = first..conditions.len().min(first + batch_len);
            let mut contributions: Vec<Contribution> =
                vec![[0.0; LineField::COUNT + 3]; batch.len() * n];
            let tasks: Vec<_> = contributions
                .chunks_mut(n.max(1))
                .zip(batch.clone())
                .flat_map(|(row, c)| {
                    row.chunks_mut(CHUNK)
                        .enumerate()
                        .map(move |(k, chunk)| (c, start + k * CHUNK, chunk))
                })
                .collect();
            run(pool, tasks, |(c, line, chunk)| {
                let g = &grad[c * grid.len()..(c + 1) * grid.len()];
                self.adjoint_task(&call, c, g, line, chunk);
            });
            for (row, c) in contributions.chunks(n.max(1)).zip(batch) {
                let mut s = [0.0; 3];
                for (sum, contribution) in sums.iter_mut().zip(row) {
                    for (a, b) in sum.iter_mut().zip(contribution) {
                        *a += b;
                    }
                    for (a, b) in s.iter_mut().zip(&contribution[LineField::COUNT..]) {
                        *a += b;
                    }
                }
                state[3 * c..3 * c + 3].copy_from_slice(&s);
            }
        }
        if let Some((_, temperature)) = radiation {
            for (state, d) in state.chunks_mut(3).zip(temperature) {
                state[0] += d;
            }
        }
        for (sum, l) in sums.iter().zip(lines) {
            let i = self.list_index[l];
            for (field, v) in fields.iter_mut().zip(sum) {
                field[i] = *v;
            }
        }
        Ok(LineGradient { fields, state })
    }

    /// With the Van Vleck–Huber shape, `grad` times R(ν), and the part of each condition's ∂L/∂T that
    /// comes from R: Σ g σ ∂ln R/∂T, in grid order.
    fn radiation(
        &self,
        call: &Call<'_>,
        grad: &[f64],
        pool: Option<&ThreadPool>,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
        if !self.options.van_vleck_huber {
            return Ok(None);
        }
        let mut weights = grad.to_vec();
        let mut sigma = vec![0.0; grad.len()];
        self.cross_section(call.grid, call.conditions, &mut sigma, pool)?;
        let n = call.grid.len();
        let rows = weights.chunks_mut(n).zip(sigma.chunks(n)).enumerate();
        let temperature = rows.map(|(c, (weights, sigma))| {
            let Some(radiation) = self.condition(call, c).radiation else {
                return 0.0;
            };
            let points = weights.iter_mut().zip(sigma).zip(call.grid);
            points
                .map(|((g, s), &nu)| {
                    let term = *g * s * radiation.log_slope(nu);
                    *g *= radiation.at(nu);
                    term
                })
                .sum()
        });
        let temperature = temperature.collect();
        Ok(Some((weights, temperature)))
    }

    /// One adjoint task: the contributions of the lines `first..first + out.len()` at condition
    /// `condition`, with `g` = ∂L/∂σ on the grid at that condition (times R(ν) with the Van Vleck–Huber
    /// shape). Each is computed over the line's whole window; a line whose window misses the grid
    /// contributes zero.
    fn adjoint_task(
        &self,
        call: &Call<'_>,
        condition: usize,
        g: &[f64],
        first: usize,
        out: &mut [Contribution],
    ) {
        let at = self.condition(call, condition);
        let sides: &[bool] = match at.radiation {
            None => &[false],
            Some(_) => &[false, true],
        };
        for (l, out) in (first..).zip(out) {
            let line = &self.lines[l];
            for &mirrored in sides {
                let window = self.window(call.grid, self.centre(line, mirrored));
                if window.is_empty() {
                    continue;
                }
                let (p, j) = self.line_jacobians(&at, line, mirrored);
                let mixing = self.mixing(&at, line, mirrored);
                self.add_adjoint(&call.grid[window.clone()], &g[window], p, &j, mixing, out);
            }
        }
    }

    /// Adds the contribution of the line `p`, with its mixing if it has any, over the points `grid` of
    /// its window to `out`; `j` holds the derivatives of its shape.
    fn add_adjoint(
        &self,
        grid: &[f64],
        g: &[f64],
        p: LineProfile,
        j: &LineJacobians,
        mixing: Option<Mixing>,
        out: &mut Contribution,
    ) {
        let tier = self.options.tier;
        let states = [j.state.temperature, j.state.pressure, j.state.vmr];
        let directions = j.line.iter().chain(&states);
        let coefficients = directions.map(|d| Coefficients::for_profile(&p, d));
        let unmixed = |p: &LineProfile| {
            let sums = profile::adjoint_sums(grid, g, p, tier);
            match self.pedestal(p) {
                Some(pedestal) => pedestal.adjoint_sums(sums, g),
                None => sums,
            }
        };
        let Some(m) = mixing else {
            let sums = unmixed(&p);
            for (o, c) in out.iter_mut().zip(coefficients) {
                *o += c.dot(&sums);
            }
            return;
        };
        // r and m depend on T and p only.
        let d_mixing = |m: &Mixing| {
            let mut d = [[0.0; 2]; LineField::COUNT + 3];
            d[LineField::COUNT] = m.temperature;
            d[LineField::COUNT + 1] = m.pressure;
            d
        };
        let (mixed, m) = if self.options.subtract_pedestal {
            let sums = unmixed(&p.scaled(m.r));
            let own = out.iter_mut().zip(coefficients.clone()).zip(d_mixing(&m));
            for ((o, c), [dr, _]) in own {
                *o += c.scaled(&p, [m.r, dr]).dot(&sums);
            }
            self.dispersion(p, &m)
        } else {
            (self.mixed(p, &m), m)
        };
        let sums = profile::mixed_adjoint_sums(grid, g, &mixed, tier);
        for ((o, c), d) in out.iter_mut().zip(coefficients).zip(d_mixing(&m)) {
            *o += mixed.coefficients(&c, d).dot(&sums);
        }
    }
}
