# Apple M4 SME SGEMM experiment

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](../performance/blas-comparison.md) is the current benchmark.

This prototype executes Arm SME's FP32 `FMOPA` instruction directly. It
accumulates one output tile in ZA, uses predicates for partial tiles, and
transposes A into a reusable scratch buffer. It supports contiguous row-major
`C = A × B` in single precision only. The benchmark is a standalone executable calling the public opt-in
`blas_rust::sme::Sme` API. The default build and portable GEMM dispatch
remain unchanged.

Run from the repository root on arm64 macOS with SME enabled, a Clang that
supports SME ACLE, and the vendored LP64 OpenBLAS built as a dylib.

```sh
bash experiments/sme/run.sh --check-only
bash experiments/sme/run.sh
```

Set `OPENBLAS_LIB` to an absolute path to use another LP64 OpenBLAS dylib.
The script checks the OS feature flag before running and the executable
checks again before calling the kernel. The Clang target enables SME
without enabling non-streaming SVE. Using `armv9-a+sme` on the test machine
emitted a non-streaming `cntd` and trapped before entering streaming mode.

Rust's `unsafe` block is the native-call boundary. Rust checks buffer sizes
and borrowing, while C and its compiler manage SME streaming mode, ZA
state, and predicated loads and stores. The kernel is linked only when the `sme` feature is enabled. Arm specifies FP32 outer products as part of base SME.
See the [Arm SME architecture supplement](https://documentation-service.arm.com/static/6526e1bd9e189a266cef8412#page=813).

## Results on Apple M4

Both runs passed elementwise comparisons against a scalar f64 reference
for 10 shapes, including empty dimensions, zero inner dimension, and
rectangular tile tails. The checks use deterministic finite inputs and
an error bound scaled by each dot product's magnitude and length.

Times below are median microseconds per call from the second run.
Each backend had seven samples of at least 35 ms with rotated measurement
order. All three ran single-threaded. SME timings include packing A on
every call, but scratch and output allocation are outside the timed loop.
The first run showed the same ordering on all seven shapes.

| M × N × K | Safe Rust µs | Direct SME µs | OpenBLAS µs | Rust ÷ SME |
| --- | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.50 | 0.15 | 0.10 | 3.26× |
| 63 × 65 × 67 | 21.69 | 3.92 | 0.79 | 5.54× |
| 128 × 128 × 128 | 119.41 | 16.70 | 2.64 | 7.15× |
| 256 × 256 × 256 | 946.71 | 92.75 | 18.98 | 10.21× |
| 384 × 640 × 256 | 3,680.54 | 281.08 | 66.34 | 13.09× |
| 512 × 512 × 512 | 7,501.05 | 639.45 | 149.90 | 11.73× |
| 1024 × 1024 × 1024 | 60,033.92 | 4,923.18 | 1,189.42 | 12.19× |

Machine and tools were Apple M4, macOS 27.2.1, Apple Clang 21, Rust 1.100,
and vendored OpenBLAS 0.3.34.dev. The prototype is faster than the existing
safe GEMM on these shapes but slower than OpenBLAS on every shape tested.
Keep it experimental. The next optimization to measure is using multiple
ZA tiles per inner loop and packing panels for better input reuse before
considering broader GEMM semantics or runtime dispatch.

The integrated API was rerun on the same M4. It passed the same 10 reference
cases, and the feature integration test also checked scratch length, shape
overflow, and zero inner dimension. The integrated path was 2.78–14.45×
faster than safe Rust in that run, with packing included. At 1024³ it took
4.89 ms, versus 70.70 ms for safe Rust and 1.20 ms for OpenBLAS.

## Four-tile follow-up

The new kernel accumulates four ZA tiles per full block, reusing each loaded
vector in two outer products. The original predicated single-tile loop
handles the right and bottom edges. Both final runs passed 16 scalar
reference shapes with output canaries, and the hardware integration test
passed. The default library and the opt-in API are unchanged.

Second final run, median microseconds per call, with packing included.

| M × N × K | Safe Rust | Four-tile SME | OpenBLAS |
| --- | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.52 | 0.15 | 0.10 |
| 63 × 65 × 67 | 21.71 | 3.65 | 0.71 |
| 128 × 128 × 128 | 119.80 | 10.63 | 2.62 |
| 256 × 256 × 256 | 949.14 | 45.30 | 18.79 |
| 384 × 640 × 256 | 3,614.66 | 105.81 | 66.05 |
| 512 × 512 × 512 | 7,525.43 | 248.46 | 148.34 |
| 1024 × 1024 × 1024 | 60,507.58 | 1,716.16 | 1,177.47 |

At 1024³ the new kernel took 1.716 ms in both final runs, down from 4.892 ms
for the integrated single-tile baseline. OpenBLAS was still about 1.46×
faster at that size. A-panel packing alone had little effect. Column-first
traversal did not reliably help. Adding B-panel packing and unrolling reached
1.59 ms in one run, but did not improve all tested shapes and required
extra temporary storage. That version was not retained. Next, measure
packing separately from the kernel and try depth blocking with reusable,
cache-sized panels.

## Packing and depth-blocking follow-up

The timing harness now measures packing A alone, the SME call with A
already packed, and the end-to-end call independently. These medians
need not sum. The already-packed result applies when A can be reused
and is not the same workload as a one-shot OpenBLAS call.

At 1024³, the four-tile baseline took 1,721 µs end to end, with 424 µs
spent packing A and 1,310 µs for the prepacked call. A NEON 4 × 4 transpose
reduced packing to 145 µs and improved end-to-end timings across all
seven shapes. We kept it and exposed checked `pack_a` and
`mul_packed_into` methods for reusing the same left operand.

Trials of depth blocks of 128 and 256 packed B in a cache-sized temporary
and reloaded the partial output between blocks. Neither improved the
kernel. At 1024³ the prepacked call rose to 1,963 µs and 1,615 µs,
respectively, versus 1,310 µs for the unblocked baseline. Neither depth
blocking trial was retained.

Second final run, single-threaded median microseconds per call on Apple M4.

| M × N × K | Safe Rust | SME end to end | A packing only | SME with A prepacked | OpenBLAS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.52 | 0.13 | 0.03 | 0.04 | 0.10 |
| 63 × 65 × 67 | 22.30 | 2.23 | 0.36 | 0.87 | 0.79 |
| 128 × 128 × 128 | 119.41 | 5.19 | 1.06 | 2.26 | 2.62 |
| 256 × 256 × 256 | 944.91 | 28.49 | 7.25 | 17.40 | 18.88 |
| 384 × 640 × 256 | 3,671.22 | 79.38 | 10.68 | 65.80 | 66.01 |
| 512 × 512 × 512 | 7,480.46 | 177.36 | 29.82 | 145.84 | 148.40 |
| 1024 × 1024 × 1024 | 60,646.83 | 1,429.97 | 145.47 | 1,268.23 | 1,180.41 |

Both final runs passed 19 scalar reference cases. The hardware integration
test additionally reuses a packed A across two different B shapes and
checks that rejected lengths leave the output unchanged.

## One-shot end-to-end comparison

Two more runs timed each backend with fresh output allocation and
deallocation per call. SME also allocates, initializes, and frees its
scratch buffer, and packs A on every call. Input generation is outside
the timed region for all three backends. The reused-buffer columns
still include packing on every SME call. The table shows median
microseconds per call from the second run.

| M × N × K | Safe Rust, fresh | SME, fresh | OpenBLAS, fresh | Safe Rust, reused | SME, reused | OpenBLAS, reused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.55 | 1.05 | 0.12 | 0.53 | 0.13 | 0.10 |
| 63 × 65 × 67 | 22.00 | 2.70 | 1.98 | 22.03 | 2.22 | 0.79 |
| 128 × 128 × 128 | 120.33 | 10.57 | 4.39 | 119.94 | 5.28 | 2.63 |
| 256 × 256 × 256 | 948.88 | 32.34 | 24.74 | 944.84 | 28.53 | 18.80 |
| 384 × 640 × 256 | 3,653.90 | 88.80 | 74.51 | 3,659.34 | 79.44 | 65.91 |
| 512 × 512 × 512 | 7,621.73 | 190.51 | 157.05 | 7,572.08 | 179.13 | 148.29 |
| 1024 × 1024 × 1024 | 60,012.96 | 1,524.19 | 1,225.28 | 59,976.42 | 1,464.41 | 1,206.16 |

OpenBLAS won all seven shapes under both comparisons in both runs.
For 1024³, SME was 39.4× faster than safe Rust with fresh buffers and
took 24.4% longer than OpenBLAS. Both runs passed all 19 reference cases.

## Panel-order packing and rectangular edge kernels

A is now packed in depth-major panels of up to 32 rows, in the order the
four-tile kernel reads it. The scratch size is unchanged. At 1024³, packing
fell from 145.93 to 117.49 µs. The prepacked kernel did not show a clear gain
at that size (1.27 ms before, 1.28 ms after). The total reused-buffer call
fell from 1.46 ms to 1.42 ms.

The edge kernels now share loads across whichever 1×1, 1×2, 2×1, or 2×2
tile group fits, using predicates at the boundary and retaining the same
depth accumulation order. In a panel-only control run, prepacked time
was 0.40 µs for 8×128×64 and 0.88 µs for 63×65×67. With the edge kernels,
those were 0.26 and 0.55 µs respectively.

Final run on Apple M4, single-threaded median microseconds per call.
Both SME timing columns include packing A.

| M × N × K | Safe Rust, reused | SME, reused | OpenBLAS, reused | SME, fresh | OpenBLAS, fresh |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.51 | 0.12 | 0.10 | 1.02 | 0.13 |
| 8 × 128 × 64 | 3.59 | 0.36 | 0.46 | 0.78 | 0.78 |
| 128 × 8 × 64 | 17.01 | 1.80 | 0.75 | 4.21 | 1.78 |
| 24 × 40 × 64 | 4.25 | 0.38 | 0.31 | 1.28 | 0.42 |
| 40 × 24 × 64 | 5.88 | 0.48 | 0.38 | 1.35 | 1.31 |
| 63 × 65 × 67 | 22.05 | 1.70 | 0.79 | 2.19 | 1.90 |
| 128 × 128 × 128 | 119.98 | 5.11 | 2.65 | 9.76 | 4.37 |
| 256 × 256 × 256 | 951.61 | 27.76 | 19.00 | 32.54 | 24.88 |
| 384 × 640 × 256 | 3,687.56 | 78.31 | 66.58 | 86.84 | 74.88 |
| 512 × 512 × 512 | 7,574.32 | 168.84 | 149.78 | 182.81 | 157.88 |
| 1024 × 1024 × 1024 | 60,338.62 | 1,420.52 | 1,199.75 | 1,476.20 | 1,205.73 |

The 8×128×64 reused-buffer win repeated with the specialized packer.
The fresh-buffer result should be treated as a tie in the final run,
not a repeatable win. Both benchmark runs with the
specialized packer passed all 23 reference shapes. The final hardware
integration suite also passed both tests.

### Larger square matrices

Run `bash experiments/sme/run.sh --large-only` for these two additional
sizes. The harness uses the same seven-sample median, with three backends
run single-threaded. Reused SME buffers still include packing A.

| M × N × K | Safe Rust, reused | SME, reused | OpenBLAS, reused | Safe Rust, fresh | SME, fresh | OpenBLAS, fresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048³ | 516.360 ms | 26.297 ms | 10.571 ms | 517.129 ms | 26.837 ms | 10.724 ms |
| 4096³ | 8,180.782 ms | 341.366 ms | 88.107 ms | 8,158.287 ms | 341.487 ms | 88.551 ms |

At 2048³ and 4096³ the reused-buffer SME path took 2.49× and 3.87× as long
as OpenBLAS. Prepacked SME still took 26.08 ms and 336.41 ms respectively,
so packing A is not the main source of the gap at these sizes.

### Experimental grouped B

The [separate grouped-B prototype](grouped-b/README.md) reduced 2048³
from 26.30 ms to 12.84 ms and 4096³ from 341.37 ms to 100.17 ms with
reused buffers, including both packing steps and B scratch allocation.
The corresponding OpenBLAS times in the prototype run were 10.74 ms and
89.14 ms. These results are from a temporary benchmark build and the
grouped path is not dispatched by the library.

## Integrated grouped B with reusable scratch

Run `bash experiments/sme/run.sh --grouped` for the large-shape comparison.
The opt-in library now groups packed B for large products and uses the
original predicated kernel for any output edges. It keeps the full
accumulation depth in ZA. The default grouping uses at most 8 MiB for B
scratch. Call `recommended_b_scratch_len` and use
`mul_into_with_b_scratch` to reuse it across calls, or pass empty B scratch
to select the original path.

Second run on Apple M4, one thread, median milliseconds per call. All
paths reuse A scratch and output where applicable. Both grouped columns
include packing A and B and use the same group width. The allocation
column also allocates, initializes and frees B scratch on each call.

| M × N × K | Group columns | Original SME | Allocate B scratch | Reuse B scratch | OpenBLAS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024³ | — | 1.426 | 1.417 | 1.420 | 1.206 |
| 2048³ | 1024 | 27.367 | 12.147 | 12.256 | 10.599 |
| 1984 × 2112 × 2053 | 992 | 24.135 | 11.985 | 11.300 | 10.267 |
| 2048 × 2051 × 2053 | 992 | 17.927 | 12.295 | 12.013 | 11.299 |
| 4032 × 4160 × 4097 | 480 | 337.945 | 98.030 | 92.984 | 82.341 |
| 4096³ | 512 | 346.182 | 101.188 | 91.765 | 87.086 |

At 4096³ the reused path took 91.77–96.72 ms across two runs and OpenBLAS
took 87.09–87.41 ms. Reuse avoids repeated allocations but did not
consistently lower wall time relative to allocating. The stable gain
came from grouping B. At 4096³ the 1024-column group took 197.81–200.19 ms
while the 512-column group took 91.59–95.86 ms, including both packing
steps. The wider group was suitable near 2048³, so the default stays
size-dependent.

Both benchmark sweeps passed the 23 reference shapes and large-shape
scalar spot checks. Hardware integration tests also compare a grouped
odd-sized product to the original path bit for bit, including a short
final group and canaries around the output and scratch.

## View-based workspace comparison

The `--grouped` benchmark also measures `GemmWorkspace::prefer_sme()`
against the caller-owned scratch API at the same default group width.
Both paths are warmed before sampling, reuse their buffers, and include
packing on every call. The workspace timing also includes constructing and
validating its matrix views. Scratch initialization is outside the timed
region. The workspace returns the
selected backend and the harness checks that SME actually ran.

Second run on Apple M4, one thread, median milliseconds per call.

| M × N × K | Explicit SME scratch | GEMM workspace | OpenBLAS |
| --- | ---: | ---: | ---: |
| 1024³ | 1.430 | 1.444 | 1.197 |
| 2048³ | 11.812 | 12.152 | 10.638 |
| 1984 × 2112 × 2053 | 11.386 | 11.440 | 10.310 |
| 2048 × 2051 × 2053 | 11.845 | 11.967 | 11.429 |
| 4032 × 4160 × 4097 | 90.704 | 90.466 | 81.344 |
| 4096³ | 90.928 | 91.340 | 83.356 |

Across two runs, the workspace at 4096³ took 91.34–97.06 ms versus
90.93–91.68 ms using explicit scratch and 83.36–88.13 ms for OpenBLAS.
The measured workspace difference varied between runs, so it should
not be treated as a fixed wrapper overhead.

## Reusing A across different right operands

Run `bash experiments/sme/run.sh --reuse-a`. The benchmark multiplies one A
by four distinct B matrices using reused output and scratch buffers. It
reports time per product for repacking A on every call, packing it once
inside the four-product batch, and reusing A packed before the timer.
The last mode measures the steady state of `Sme::pack_a` followed by
`Sme::mul_packed_into`, not the first product's cost.

On Apple M4, the second single-threaded run gave these medians in µs/product.

| Square size | Repack each call | Pack once per batch | A already packed | OpenBLAS |
| --- | ---: | ---: | ---: | ---: |
| 128 | 5.078 | 3.294 | 2.261 | 2.632 |
| 256 | 27.729 | 20.056 | 17.570 | 18.936 |
| 512 | 169.460 | 147.905 | 141.158 | 149.162 |
| 1024 | 1559.645 | 1451.977 | 1404.757 | 1252.807 |

At 256³, packing once per batch closes most of the gap, and reusing an
already packed A beats OpenBLAS in this workload. At 1024³, even the
prepacked path trails OpenBLAS when cycling through four B matrices.
An alternative packing loop improved isolated packing for some shapes
but produced little end-to-end benefit, so the production packer was
left unchanged.

## Experimental SGEMM shape dispatch

The normal library does not select kernels by exact benchmark size. The
patch [shape-dispatch.patch](shape-dispatch.patch) preserves three trials
without changing the library build: fused A packing at selected cube sizes,
grouped B at 1024³ with reusable scratch, and the 4³/8³ direct NEON path.

Run `bash experiments/sme/run-shape-dispatch.sh` to apply the patch to a
temporary copy of the current sources and run the standard sweep. Pass
`--reuse-a` or `--grouped` to select those workloads. Compare against
`bash experiments/sme/run.sh` with the same arguments for the normal
library. The trial runner does not modify the working tree.

## Experimental complex and triangular kernels

On macOS arm64 with SME2 and FP64 ZA support, run the standalone
`bash experiments/sme/run-native-complex.sh` and
`bash experiments/sme/run-native-triangular.sh` comparisons. Both check
their outputs against single-threaded OpenBLAS before timing.

The complex prototype is row-major NN with alpha one and beta zero only.
It uses four real ZA outer products, then combines the real and imaginary
parts at store time. Both precisions handle rectangular fringes, but the
separate reductions can change floating-point behavior. These finite-input
checks are not a validation of the full complex BLAS contract.

The triangular prototype compares FP64 left/upper/non-transposed,
non-unit products and solves with alpha one. The sweep uses 32-aligned
square fixtures. It combines a diagonal leaf with native ZA updates,
and includes the RHS reset and A packing in the timed call. It does not
replace the safe triangular dispatcher.

## FP64 GEMV

Run `bash experiments/sme/run.sh --gemv` on supported hardware. This
transposed benchmark uses the `sme2-gemv` Cargo feature and explicitly requests
the opted-in backend through a checked matrix view. It reuses buffers,
times each backend with one thread, and compares all output elements
against portable Rust. The native kernel fuses FP64 updates in ZA and
requires both SME2 and the optional FP64 ZA instruction support.
See the [Arm architecture supplement](https://documentation-service.arm.com/static/6526e1bd9e189a266cef8412#page=177).

The dispatch keeps the portable path for shapes below 4096 elements,
above 32 MiB of logical data, or with output narrower than 16 elements.
It also uses portable Rust on unsupported hosts. The tuned size limits come
from the Apple M4 measurements.

Second of two runs on Apple M4, median microseconds per call.

| Rows × columns | Safe Rust | Opt-in | OpenBLAS | Opt-in path |
| --- | ---: | ---: | ---: | --- |
| 16 × 16 | 0.075 | 0.078 | 0.049 | Portable |
| 32 × 32 | 0.087 | 0.089 | 0.165 | Portable |
| 64 × 64 | 0.285 | 0.143 | 0.231 | SME2 |
| 128 × 128 | 1.105 | 0.278 | 0.388 | SME2 |
| 256 × 256 | 5.884 | 0.790 | 1.931 | SME2 |
| 512 × 512 | 24.121 | 2.645 | 4.164 | SME2 |
| 256 × 1024 | 23.108 | 2.686 | 4.226 | SME2 |
| 1024 × 256 | 23.269 | 2.847 | 4.452 | SME2 |
| 1024 × 1024 | 93.414 | 10.450 | 13.397 | SME2 |
| 1025 × 1027 | 102.054 | 13.557 | 16.582 | SME2 |
| 1536 × 1536 | 293.913 | 185.186 | 187.375 | SME2 |
| 2048 × 2048 | 520.176 | 511.649 | 509.981 | SME2 |
| 4096 × 4096 | 2097.627 | 2088.343 | 2333.091 | Portable |

At 1024 × 1024 the opt-in path took 10.45–11.04 µs, versus
13.40–13.96 µs for OpenBLAS. At 2048 × 2048 the two native paths
were effectively tied. At 4096 × 4096 the requested opt-in path used
portable Rust, so that row is not evidence of an SME2 speedup.

The non-transposed path computes a block of row dot products in ZA, reusing
the input vector without packing the matrix. It requires at least 16 output
rows, 128 input elements, and 8192 matrix elements, with the same 32 MiB
logical limit. To compare both orientations and check the reported backend,
use [the parity probe](../performance/README.md).
