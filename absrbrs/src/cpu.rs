//! The instructions that the hot loops are compiled for.
//!
//! They are plain loops that the compiler vectorises for the target of the build. For x86-64 that
//! is by default the first one, of 2003: two numbers per instruction, and no fused multiply-add.
//! The CPUs since about 2013 have AVX2, with four numbers, and FMA, with which a cross section takes
//! two thirds of the time. A build for a target without them therefore has the loops twice, for
//! [`Target`] and for `Avx2`, and chooses between them at run time. Any other build has them once.
//!
//! [`cpu_fn!`] defines a function that chooses. The code below it is generic over the choice,
//! `C`: [`Cpu`], for its multiply-adds, [`Cpu::fma`]. **All that code must be inlined into the
//! function**, since a loop has the instructions of the function that it ends up in: in another
//! one, `Avx2`'s multiply-add is a call into the C library, whose result is the same and which is
//! slow. So every function between is `#[inline(always)]`, and `fma` is not in a closure, which
//! cannot be (nor in `array::map` and `array::from_fn`, which take one), unless it is small and
//! called in one place. `tools/check_vectorised.py` checks that a build for plain x86-64 has no such
//! call.
//!
//! The two give different last bits, as builds for different targets always have. On one machine
//! every path makes the same choice, and the results are the same from run to run.
//!
//! `--cfg absrbrs_target_only` in `RUSTFLAGS` leaves `Avx2` out, to test what an older CPU runs.

/// Instructions to compile for.
pub(crate) trait Cpu {
    /// a·b + c: fused (one rounding) if there is an instruction for it, a multiplication and an
    /// addition otherwise.
    fn fma(a: f64, b: f64, c: f64) -> f64;

    /// Σ cₖ tᵏ by Horner's rule, from the highest coefficient.
    #[inline(always)]
    fn horner<const M: usize>(c: &[f64; M], t: f64) -> f64 {
        let mut p = c[M - 1];
        for j in (0..M - 1).rev() {
            p = Self::fma(p, t, c[j]);
        }
        p
    }
}

/// What the target of the build has. That includes a fused multiply-add on every aarch64 target, and
/// on x86-64 with the target feature `fma`; elsewhere `f64::mul_add` is a slow library call.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Target {}

impl Cpu for Target {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 {
        if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    }
}

/// A build that chooses at run time.
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "fma")),
    not(absrbrs_target_only)
))]
mod choice {
    use super::Cpu;

    /// AVX2 and FMA, in a build for a target without them.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Avx2 {}

    impl Avx2 {
        /// Whether this CPU has them: two loads and two tests, after the first call.
        #[inline(always)]
        pub(crate) fn is_here() -> bool {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }
    }

    impl Cpu for Avx2 {
        #[inline(always)]
        fn fma(a: f64, b: f64, c: f64) -> f64 {
            a.mul_add(b, c)
        }
    }

    /// Defines the function `$name`, whose body is compiled for [`Target`](super::Target) and for
    /// [`Avx2`], each time as a function by itself, with the type `$C` bound to it. Its generic
    /// parameters follow in brackets, as they are declared and as they are used.
    macro_rules! cpu_fn {
        ($(#[$attribute:meta])* $vis:vis fn $name:ident<$C:ident>$([$($declared:tt)*][$($used:tt)*])?(
            $($arg:ident: $ty:ty),* $(,)?
        ) $(-> $output:ty)? $body:block) => {
            $(#[$attribute])*
            #[allow(clippy::too_many_arguments)]
            $vis fn $name$(<$($declared)*>)?($($arg: $ty),*) $(-> $output)? {
                #[inline(never)]
                fn target$(<$($declared)*>)?($($arg: $ty),*) $(-> $output)? {
                    #[allow(dead_code)]
                    type $C = $crate::cpu::Target;
                    $body
                }

                // The crate's only unsafe code: a function with target features can be called only
                // where the CPU has them.
                #[allow(unsafe_code)]
                #[inline(never)]
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx2$(<$($declared)*>)?($($arg: $ty),*) $(-> $output)? {
                    #[allow(dead_code)]
                    type $C = $crate::cpu::Avx2;
                    $body
                }

                if $crate::cpu::Avx2::is_here() {
                    // SAFETY: the CPU has AVX2 and FMA.
                    #[allow(unsafe_code)]
                    unsafe {
                        avx2$(::<$($used)*>)?($($arg),*)
                    }
                } else {
                    target$(::<$($used)*>)?($($arg),*)
                }
            }
        };
    }
    pub(crate) use cpu_fn;
}

/// A build with one version of the loops.
#[cfg(not(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "fma")),
    not(absrbrs_target_only)
)))]
mod choice {
    /// Defines the function `$name`, whose body is compiled for [`Target`](super::Target), as a
    /// function by itself, with the type `$C` bound to it. For the brackets see the other version.
    macro_rules! cpu_fn {
        ($(#[$attribute:meta])* $vis:vis fn $name:ident<$C:ident>$([$($declared:tt)*][$($used:tt)*])?(
            $($arg:ident: $ty:ty),* $(,)?
        ) $(-> $output:ty)? $body:block) => {
            $(#[$attribute])*
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $vis fn $name$(<$($declared)*>)?($($arg: $ty),*) $(-> $output)? {
                #[allow(dead_code)]
                type $C = $crate::cpu::Target;
                $body
            }
        };
    }
    pub(crate) use cpu_fn;
}

pub(crate) use choice::*;
