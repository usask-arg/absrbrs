# Phase 2, part 11: the CPU's instructions, found at run time

Agreed with the maintainer on 2026-12-26, before sasktran2 uses the crate. Two changes of the crate:

1. **AVX2 and FMA at run time.** absrbrs's own wheels are built for x86-64-v3, but sasktran2's are for the baseline of x86-64, and the crate inside them would be too. It then takes 1.5 to
   1.7 times as long.
2. **`Condition` is `#[non_exhaustive]`**, so that a field that is added later, such as the mixing ratio of water vapour for its broadening, does not break the crates that use it.

## Which instructions

Measured on a whole atmosphere (values, one thread, Intel i9-7920X), relative to a build for the baseline:

| | Times as fast |
|---|---|
| AVX or AVX2 without FMA (four numbers per instruction) | 1.4 |
| AVX2 and FMA, found at run time | 1.5 to 1.6 |
| a build for x86-64-v3 | 1.6 to 1.7 |

AVX2 without FMA would keep every bit of the baseline's results. With FMA a plain build gives the bits of an x86-64-v3 build instead, on a CPU that has it. It is worth it: builds for different
targets already differ in this way, and nothing promises the same bits on two machines.

## How

- **The hot loops are functions that exist twice**, for the target of the build and with `#[target_feature(enable = "avx2,fma")]`. A macro, `cpu_fn!` in `absrbrs/src/cpu.rs`, defines both
  and the choice between them.
- **Their code is generic over a type `C: Cpu`**, whose `fma` is a fused multiply-add or a multiplication and an addition. The composites of the two tiers carry the type.
- **A loop is compiled for the function that it ends up in**, so all code below a `cpu_fn!` has to be inlined into it. Closures cannot be forced to, so the loops over closures become plain ones. A
  fused multiply-add that is left outside is a call of the C library, and `tools/check_vectorised.py` fails if a binary has one.
- **A build that has AVX2 and FMA anyway** (x86-64-v3, or `target-cpu=native`), and every other architecture, has each loop once, as before.
- **The choice is made in every call of such a function**: two loads and two tests. There is nothing to set up and no state.

Calling a function with target features needs `unsafe`, so `#![forbid(unsafe_code)]` becomes `#![deny(unsafe_code)]`, with one exception, in the macro.

## Tests

- The results for the baseline and for x86-64-v3 are bitwise those of main, and those of a plain build with AVX2 and FMA are bitwise those of x86-64-v3.
- CI runs the tests as before, on CPUs with AVX2; with the loops for the baseline only (`--cfg absrbrs_target_only`); and one file of them on an emulated CPU without AVX2.
- The check of the vectorised loops looks at both copies.
