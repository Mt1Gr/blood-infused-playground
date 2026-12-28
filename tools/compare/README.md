# Optional RustFFT comparison

Run from the repository root with Blood, Rust/Cargo, Bash, `sed` and network
access for the first Cargo build:

```sh
tools/compare/run.sh          # check every bin, then benchmark
tools/compare/run.sh check    # numerical comparison only
tools/compare/run.sh check-arm64  # Linux AArch64 Blood via QEMU
tools/compare/run.sh check-wasm   # WASI Blood via Node.js
tools/compare/run.sh bench    # forward timings only
tools/compare/run.sh inverse  # inverse timings only
cargo test --locked --manifest-path tools/compare/Cargo.toml  # checker controls
```

RustFFT is pinned to git revision `02ef21d4cd6333e77b4e17957ac1695ffa80d119`;
`Cargo.lock` pins its dependencies. The script builds a separate Blood consumer
in a temporary workspace, instantiating `precision.blood.in` for both `Plan`
and `Plan64`. It does not edit the root package or add Rust to `blood test`.
Blood uses `blood build` (release by default); Cargo uses release with thin LTO.
Results go to `.amp/in/orb-backup/compare/`.

Every timing and footprint row compares the same implementation class:

| `backend` | BloodFFT | RustFFT |
|---|---|---|
| `scalar` | `Plan.scalar` | `FftPlannerScalar` |
| `simd` | `Plan.simd` | `FftPlannerAvx` on x86-64, `FftPlannerNeon` on AArch64 |

The paired suite needs a host with AVX and FMA or AArch64 NEON. It fails
rather than timing a scalar fallback as SIMD. Scalar means no explicit SIMD
kernels; both compilers can still auto-vectorize scalar code.
This matches planners, not compiler CPU targets. On x86-64 Blood 0.0.25
defaults to x86-64-v3, while Cargo normally targets baseline x86-64 outside
feature-specific kernels. For a matched x86-64-v3 experiment on a compatible
CPU, set `BLOOD_CPU=x86-64-v3` and `RUSTFLAGS=-Ctarget-cpu=x86-64-v3`
before building both clients. Keep those measurements separate from defaults.

The cross-target checks run RustFFT natively and cross-compile only Blood.
On Debian the ARM64 check uses `gcc-aarch64-linux-gnu`, `libc6-dev-arm64-cross`
and `qemu-user`. The Wasm check needs `wasm-ld` (lld) and Node with WASI
preview1. These check numerical results, not native ARM hardware speed or
browser performance. Reports are `check-arm64.txt` and `check-wasm.txt`.

## What a passing check covers

There are **4,056 cases**: lengths 1 through 1,000 inclusive, then 1023, 1024,
1025, 1200, 1201, 4096, 65536, 2048, 16384, 1440, 1054, 1066, 1153 and 1297,
each with `f32` and `f64`, forward and inverse.
Neither direction scales its output. Each starts from the same two distinct
blocks of asymmetric complex input, not from a previous transform's output.
The generator uses separate polynomial residues for real and imaginary parts,
adds low bits based on the continuous index across blocks, and divides by
powers of two. The double-precision path converts the integers directly to
`f64`; it never widens `f32` samples.

Blood first runs the automatic plan on each split block separately. It then
forces scalar and, wherever supported, SIMD. Both are mandatory for every
timed size, including holdouts. Each implementation reuses its own
`buffered_workspace()` to check **one block and two contiguous blocks**:

| Layout | In place | Preserving input | Destructive input |
|---|---|---|---|
| Split | `batch` | `process_into` | `process_destructive` |
| Interleaved | `interleaved` | `interleaved_into` | `interleaved_destructive` |

Every component must match the single-block baseline bit for bit. The driver
also checks that preserving calls leave the input unchanged. Only then does it
stream `CASE precision n direction coverage` (`scalar` or `both`) and `2*n` rows of
`index input_re input_im output_re output_im` to Rust. Components are decimal
IEEE bit patterns (`u32` or `u64`); no per-bin dumps are saved.

Rust independently regenerates and verifies every input bit, then gives the
received values to the corresponding RustFFT planners at the specified
precision. Rust compares each block separately. For every complex bin,
`|Blood - RustFFT| <= floor * sqrt(n) + rtol * |RustFFT|`. The floor accounts
for cancellation near zero. The block must also satisfy the relative L2 limit
`||Blood - RustFFT||₂ / ||RustFFT||₂` in the table.

| Precision | floor | rtol | Relative L2 limit |
|---|---:|---:|---:|
| `f32` | 2e-5 | 3e-4 | 5e-5 |
| `f64` | 2e-12 | 3e-11 | 5e-12 |

`check.txt` reports maximum absolute error, RMS complex error, relative L2,
maximum error/tolerance ratio and its zero-based bin index per block/backend.
The script prints the final PASS line on success. Malformed, missing, extra,
non-finite or out-of-tolerance data fail the check. Rust tests cover a flipped
input bit, rounding a double output through `f32`, NaN, infinity, truncated and
extra records, and a relative L2 failure within the per-bin tolerance.

## Timing method

For 256, 480, 1023, 1024, 1025, 1200, 1201, 4096 and 65536, each precision
uses zero input and the first nonzero block from the checker. After 10 warmups,
the script records 101 timings per direction and reports the median.
Each layout runs in its own loop. Both libraries copy a precomputed signal
into the working buffer immediately before each call. Plans, buffers and
scratch are reused. Generation, reset, observation through
black boxes and formatting are outside the timers. Timer and call overhead
remain included.

Blood times split `forward` or `inverse` and `interleaved` separately. The
latter **includes the library's layout conversion** in both directions; preparing
the caller's initial buffer is not timed. RustFFT uses its native interleaved
buffer for both planners. `blood-bench.tsv` and `blood-inverse.tsv` hold the individual split and
interleaved durations in nanoseconds. `bench.csv` and `inverse.csv` list median nanoseconds and
Blood/RustFFT ratios by backend, precision, size, signal and layout. A ratio above one
means Blood took longer.

Blood runs first, then RustFFT on the same machine. CPU features, compiler
versions, frequency and scheduler load affect wall-clock times. Repeat on an
idle machine for comparisons. `bench` alone does not verify correctness.

## Compare snapshots on Linux

Run the first two commands on the baseline source and the next two after
changing the kernels. Keep the comparison tools unchanged between snapshots.
Use a fresh name for each candidate. The first paired snapshot must be `paired0`.

```sh
tools/compare/run.sh snapshot paired0
tools/compare/footprint/run.sh paired0
tools/compare/run.sh snapshot candidate
tools/compare/footprint/run.sh candidate
tools/compare/rounds.sh paired0 candidate
python3 tools/compare/score.py paired0 candidate > .amp/in/orb-backup/scores.csv
```

The snapshot command checks results and saves the source, executable and
report in `.amp/in/orb-backup/phases/NAME`. `rounds.sh` pins one available
CPU (override with `CPU=2`), reverses phase and library order each round,
and replaces the five rounds of timing CSVs. It clears `rounds.complete`
before starting and restores it only after all rounds succeed. The marker
records a shared run ID and each Blood client's SHA-256. The runner uses
`flock` to prevent overlapping runs and `sha256sum` before and after timing.
Both launch orders run `./blood-compare` from the snapshot directory with
`PWD` and `OLDPWD` unset so the snapshot name affects neither the client's
first argument nor its inherited environment.
`score.py` rejects interrupted runs and changed clients. Legacy paired CSVs
with empty markers remain readable for standalone reporting only. Rerun
`rounds.sh` together on the snapshots before using any timing gate.
Only nonzero interleaved calls at the original nine lengths count toward
the first-place score. The other eleven lengths are holdouts.
`score.py` takes each library's median across five rounds before dividing,
then prints geometric mean and worst ratio per backend, precision and direction.

### Timing gates

`--control` and `--retain` each check one layout per invocation. Both default
to `interleaved` and print the layout with the verdict. To evaluate both,
run each gate again with `--layout split` on the same snapshots. A pass for
one layout says nothing about the other.

Before judging a candidate, run two copies of the same `blood-compare`
binary under distinct snapshot names in the same `rounds.sh` invocation.
`python3 tools/compare/score.py --control build copy` checks binary identity
and tests both orders on both backends. Exit 1 (`NOISY`) means an unchanged
case would fail the four-round regression rule. Investigate timing conditions
before attributing a slowdown to code. This does not waive the retention gate.

If process-to-process variation trips the control, use `LAUNCHES=5` for
both the comparison and its independent repeat. Choose the setting before
timing, use fresh names, and include an identical copy in each run:

```sh
LAUNCHES=5 tools/compare/rounds.sh build candidate copy
python3 tools/compare/score.py --control build copy
python3 tools/compare/score.py --control build copy --layout split
```

This takes about five times as long. Each of the five rounds now alternates
phase and library order across five complete launches. For each row, the
runner takes the median of the five Blood medians and separately the median
of the five Rust medians, then recomputes their ratio. It keeps the individual
CSVs (e.g. `bench1.3.csv` for round 1, launch 3). The default is one launch
per round. Neither mode changes the five-round scoring rules. If the control
still fails, treat the comparison as inconclusive.

```sh
python3 tools/compare/score.py --first-place candidate > .amp/in/orb-backup/scores.csv
python3 tools/compare/score.py --retain paired0 candidate --backend simd --lengths 256 1024
python3 tools/compare/score.py --retain paired0 candidate --backend simd --lengths 256 1024 --repeat parent2 candidate2
python3 -B -m unittest discover -s tools/compare -p test_score.py
```

Positional reporting alone does not enforce a speed threshold. `--first-place`
keeps the same CSV and requires **each** of the eight backend × precision ×
direction suites to have Blood/RustFFT geometric mean ≤ 0.95 and maximum ≤ 1.05
over the nine scored lengths. Thresholds use exact ratios of nanosecond medians,
not the rounded CSV or summary. All modes require five complete rounds per
direction with the exact 320 unique rows per file, positive durations and
consistent ratios. The completion marker must be at least as new as the CSVs.
Holdouts are 512, 2048, 16384, 960, 1440, 992, 1054, 984, 1066, 1153 and 1297.

`--retain PARENT CANDIDATE` tests Blood time only. Select `scalar` or `simd`
and one or more distinct scored lengths **before** measuring. Run both phases
together with `rounds.sh`. For nonzero calls in the selected layout, pool both precisions
and directions across those targets. The geometric mean of candidate/parent
median times must be ≤ 0.95. The corresponding single-round geometric mean
must be < 1 in at least four rounds, or an independent pair (`--repeat`) must
also meet the 0.95 threshold. Use fresh phase names for the second invocation.
The scorer requires the same parent and candidate binaries in the same roles,
with matching run IDs within each pair and a different ID for the second run.

For the selected backend and layout, a median slowdown > 5% at **any** individual length,
precision and direction (including holdouts) fails if > 5% in at least four
rounds or reproduced in the independent pair. Otherwise it requires a rerun;
a clean repeat clears a tentative slowdown. Retention writes only to stderr.
Exit status is 0 for success, 1 for a failed gate or required rerun, and 2 for
invalid arguments or data.

### Footprint

The footprint script requires Python 3, Clang, GNU strip and `/usr/bin/time`.
`memory.csv` includes cold planning and 15-run median peak RSS. Size and RSS
use separate stripped, thin-LTO f32 programs that transform a shifted impulse
and verify its energy. `paired0/rust.csv` records equivalent RustFFT programs.
The retained-size probe instruments only a separate Blood 0.0.25 LLVM IR
build to count capacities at destruction, including pooled vectors. It adds
the inline object size, excluding allocator metadata. The probe reports
cache growth as lengths are inserted in the displayed order. The script fails
on scratch growth, over 10% retained plan growth, or any Blood client
above 384 KiB. RSS includes the runtime and is not a budget gate.
