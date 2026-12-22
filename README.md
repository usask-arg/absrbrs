# absrbrs

Molecular absorption cross sections, written in Rust with a Python interface. The name reads as
both "absorbers" and "absrb-rs".

Every cross section comes with its Jacobian with respect to temperature, pressure and volume
mixing ratio and, on request, with its Jacobian with respect to the spectroscopic line
parameters, or with the gradient of a scalar of the cross sections by the adjoint. The
line-shape kernels have bounded, validated accuracy. absrbrs will consolidate the absorption
code of [sasktran2](https://github.com/usask-arg/sasktran2), which will depend on it.

**Status:** pre-alpha. Phase 1c-ii (line-parameter derivatives and the adjoint, in Rust and
Python) is complete, after phase 1c-i (cross sections and their temperature, pressure and VMR
derivatives). Phase 1d is under way: its first two parts, a faster Fast tier and a cheaper line
core, are complete; still to come are the full comparison with sasktran2 and HAPI (spec §8.5), the
benchmarks against the performance targets, the Accurate kernel's derivative fix, and release
0.1.0. See the
[design specification](https://github.com/usask-arg/absrbrs/blob/main/docs/specs/2026-10-14-absrbrs-design.md)
and [CONTRIBUTING.md](https://github.com/usask-arg/absrbrs/blob/main/CONTRIBUTING.md).

License: MIT.
