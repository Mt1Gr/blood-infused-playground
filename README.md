# BloodFFT

BloodFFT computes one-dimensional complex transforms in `f32` and `f64`. It uses [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) with no caller-provided host services or external dependencies. Native builds need Clang 16 or newer. RustFFT is an optional reference for testing and timing.

## Transform a signal

Pass separate real and imaginary vectors, each exactly `plan.len()` elements long. For a real signal, initialize the imaginary vector to zero.

```blood
test "a shifted impulse" {
    let plan = bloodfft.Plan.new(4)?
    let work = plan.workspace()
    let re: Vec<f32> = [0.0, 1.0, 0.0, 0.0]
    let im: Vec<f32> = Vec.filled(plan.len(), 0.0)
    plan.forward(mut re, mut im, mut work)?
    assert (im[1] + 1.0).abs() < 1.0e-6
    plan.inverse(mut re, mut im, mut work)?
    assert (re[1] - 4.0).abs() < 1.0e-6
}
```

Forward uses a negative exponent, with DC first and negative frequencies at the end. Neither direction scales the output. To recover the original samples after a round trip, divide both vectors by the length once.

Use `Plan64`, `Workspace64` and `Complex64` for double precision. The API is the same as `Plan`, `Workspace` and `Complex`. All coefficients and intermediate arithmetic stay in double precision.

## Layouts, batches and scratch

`forward` and `inverse` still require a single block. These methods take `Direction.Forward` or `Direction.Inverse`, one or more complete blocks, then a mutable workspace:

| Layout | In place | Preserve input | May overwrite input |
|---|---|---|---|
| Split `re`, `im` | `batch` | `process_into` | `process_destructive` |
| Interleaved `Vec<Complex>` | `interleaved` | `interleaved_into` | `interleaved_destructive` |

Pass mutable output vectors after the inputs for separate-output calls. Destructive calls exchange the input and output allocations. A `TransformError` leaves inputs and outputs unchanged. Every call validates the entire batch before the first write.

```blood
test "two independent blocks" {
    let cache = bloodfft.Planner64.new()
    let plan = cache.plan(2)?
    let work = plan.buffered_workspace()
    let zero = bloodfft.Complex64 { re: 0.0, im: 0.0 }
    let input = Vec.filled(4, zero)
    input[0].re = 1.0
    input[3].im = 2.0
    let output = Vec.filled(4, zero)
    plan.interleaved_into(.Forward, input, mut output, mut work)?
    assert output[1].re == 1.0 && output[3].im == -2.0
}
```

`workspace()` allocates split scratch. `buffered_workspace()` adds one block to unpack and repack complex pairs. All modes reuse storage across blocks and allocate nothing during execution. Query `plan.scratch(.Split, .InPlace)` or `plan.scratch(.Interleaved, .Into)` (also `.Destructive`). Modes currently need equal space for a given layout. `Scratch.len()` counts complex slots: multiply by 8 or 16 for payload bytes. Use `Workspace.new(a.merge(b))` to share one workspace between two plans: kernel, inner-transform and adapter capacities must each suffice. Use separate workspaces for concurrent calls.

## Planning and backends

`Plan.new(n)` chooses radix-2 for powers of two and Stockham for lengths factored by 2, 3, 5, 7, 11 and 13. For other composites it tries a paired butterfly of size 41, 31 or 17, in that order, if the remaining factors are all at most 17. Stockham finishes the transform. `algorithm()` reports `Mixed` for these composites. Remaining primes with a 7-smooth predecessor use Rader. Other lengths use Bluestein. Length one is the identity.

Direct scalar constructors reject unsuitable dimensions with `PlanError`:

- `radix2(n)`, `radix3(n)`, `radix4(n)` require a power of that radix. `butterfly(n)` supports 2, 3, 4, 5 and 7.
- `mixed_radix(a, b)` factors both dimensions. `good_thomas(a, b)` requires coprime dimensions greater than one.
- `rader(n)` requires a prime. `bluestein(n, m)` requires `m ≥ 2n − 1`; smooth nonbinary lengths work too. Large prime factors in explicitly chosen inner transforms use a direct, potentially expensive stage.

The size guard rejects zero, overflowing products and lengths above 2⁵⁸ including padding. Practical limits depend on available memory. `Planner.new()` caches by length and lends a read-only plan for either direction. Finish using it before another mutable cache operation. `clear()` releases retained plans.

Choose an implementation once, at planning time. Both use the same workspace and execution API. The same choices apply to `Plan64` and `Planner64`.

| Implementation | One plan | Cached plans |
|---|---|---|
| Scalar kernels | `Plan.scalar(n)?` | `Planner.scalar()` |
| Require native SIMD | `Plan.simd(n)?` | `Planner.simd()?` |
| Prefer SIMD, allow scalar fallback | `Plan.new(n)?` | `Planner.new()` |

Strict SIMD returns `UnsupportedBackend` on an unsupported target or when the length has no vector stage. A vectorized transform can still have scalar stages. `Planner.x86()`, `Planner.arm64()` and `Planner.wasm()` additionally require a specific native architecture or default Wasm SIMD128 build. `backend()` reports the selection. Native detection uses the OS architecture, not optional AVX features or a cross-compilation triple.

Power-of-two plans combine the first two stages when possible. Split calls permute four related indices per bit-reversal step. The SIMD path stores each stage's real and imaginary rotations separately and combines two levels at a time after the eight-point stage. Interleaved calls can transpose four butterflies at once into bit-reversed order during unpacking. For powers of four starting at 4,096, interleaved SIMD calls process eight independent blocks, then fuse the last three stages into an eight-point butterfly that writes directly to the complex output.

Mixed plans with an initial radix 4 and only small factors can pack rotations in stage order and fuse consecutive 2→3 or 4→3 passes. Interleaved calls read the final result directly from whichever buffer holds it.

Both paths use Blood's fused multiply-add for complex rotations. Wide power-of-two stages, packed radix-5 stages and paired prime bases use eight `f32` or four `f64` lanes. Other vector passes use four lanes in either precision. For uneven widths the final vector can repeat some outputs because the pass reads a separate input buffer. Blood lowers vectors for the selected CPU. Blood 0.0.25 defaults to x86-64-v3 on x86-64; use `BLOOD_CPU=generic` when building for older CPUs. Selecting `Planner.scalar()` does not change the compiler's CPU target.

Blood 0.0.25 has built-in arithmetic rather than generic operator traits. Edit the single-precision sources and run `tools/specialize.sh` with GNU sed to regenerate `double.blood`. Both precisions share planning rules in `recipe.blood`.

## Verify and benchmark

```sh
blood check
blood test
blood test --release
blood lint
blood bench --json
```

The Blood suite compares every bin against an independent `f64` direct DFT for lengths 1–64 and selected forced decompositions in both directions. It also checks low-bit precision, dirty scratch, failure atomicity, cache reuse and allocation budgets. `blood bench` separates cold planning, cache hits and repeated zero-input transforms. Its JSON includes allocations and buffer copies per iteration.

Run `tools/compare/run.sh check` for both precisions, both directions, all six modes and 1,014 lengths against pinned RustFFT. Use `tools/compare/run.sh bench` for forward timings or `tools/compare/run.sh inverse` for inverse timings on zero and nonzero signals. See [comparison methodology](tools/compare/README.md) for inputs, tolerances, cross-target runs and phase comparisons.
