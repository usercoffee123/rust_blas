# BLAS Rust improvements

## Completed work

- `1213feb` optimized rank updates, GEMM packing, GEMV, and complex dot products.
- `1142370` simplified mutable strided iteration. The iterator now steps through the exact validated slice span with no separate length cap. Tests cover both stride directions, empty and single-element views, skipping, exhaustion, and simultaneous mutable references to distinct elements. Default tests, release tests against Reference BLAS, and formatting checks passed. This change was not benchmarked.
- The SME experiment below tests a direct hardware matrix kernel. The same kernel is now available behind the `sme` Cargo feature and an explicit `blas_rust::sme::Sme` API, without changing the default library or its dispatch.

## Safe Rust and native code

The library uses `#![forbid(unsafe_code)]`. Its strided and matrix views validate their backing storage, and its SIMD kernels use the safe API exposed by `wide`, which uses architecture intrinsics internally. Optional native BLAS comparisons use `unsafe` because Rust cannot check the foreign ABI or verify that native code respects the sizes, strides, and aliasing rules for the buffers passed to it.

The SME prototype also uses a small Rust FFI boundary. It checks the OS feature flag and validates buffer sizes before calling the native kernel. The C implementation and compiler handle streaming mode, ZA tile state, predicated loads and stores, and the direct FP32 `FMOPA` instruction. The prototype stays outside the library build.

## Apple M4 SME SGEMM experiment

This prototype executes Arm SME's FP32 `FMOPA` instruction directly. It
accumulates one output tile in ZA, uses predicates for partial tiles, and
transposes A into a reusable scratch buffer. It supports contiguous row-major
`C = A × B` in single precision only. The benchmark is a standalone executable. Existing GEMM dispatch stays unchanged.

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
state, and predicated loads and stores. The kernel is not linked into the
normal library. Arm specifies FP32 outer products as part of base SME.
See the [Arm SME architecture supplement](https://documentation-service.arm.com/static/6526e1bd9e189a266cef8412#page=813).

### Results on Apple M4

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

## Where to continue

The direct SME prototype beat safe Rust GEMM on every tested shape, by roughly 3.2–13.1× across two runs, but OpenBLAS still won every comparison. Keep the prototype separate. Compare a multi-tile, panel-packed kernel against this baseline using the same correctness cases and timed shapes. Only then consider broader GEMM semantics, runtime dispatch, or a production backend.

See the [experiment source and runner](experiments/sme/) and the [library README](README.md).

The integrated API was rebenchmarked on the same M4. It passed all ten scalar
reference cases and ran in 4.89 ms for 1024³, versus 70.70 ms for safe Rust and
1.20 ms for OpenBLAS. See the [opt-in instructions](README.md#opt-in-to-arm-sme-matrix-multiplication).

## Four-tile SME follow-up

The four-tile kernel reuses each input load across two FMOPA operations.
Two runs put 1024³ at 1.716 ms including packing, versus 4.892 ms before
and about 1.18 ms for OpenBLAS. The expanded 16-shape reference check and
the hardware integration test passed. See the [updated benchmark table
and trial notes](experiments/sme/README.md#four-tile-follow-up).

The packing follow-up reduced 1024³ A packing from 424 µs to 145 µs with
a NEON transpose. The retained SME path took 1.43–1.46 ms end to end versus
1.18–1.19 ms for OpenBLAS. With A already packed it took 1.27 ms. Depth
blocking at 128 and 256 reduced performance and was not retained. See the
[split timings and comparison](experiments/sme/README.md#packing-and-depth-blocking-follow-up).

## Panel-order packing and rectangular edge kernels

Fixed-width A panels cut packing at 1024³ from 146 µs to 117 µs without
increasing scratch space. The specialized edge loops cut the prepacked
63 × 65 × 67 time from 0.88 µs in the panel-only control to 0.55 µs.
The final run beat OpenBLAS with reused buffers at 8 × 128 × 64, but large
end-to-end GEMM still trailed OpenBLAS. See the [shape-by-shape results](experiments/sme/README.md#panel-order-packing-and-rectangular-edge-kernels).

The large-matrix diagnosis led to a grouped-B prototype. With packing
and B scratch allocation included, it ran 4096³ in 100.17 ms versus
341.37 ms for the previous SME backend and 89.14 ms for OpenBLAS.
The [reproducible prototype and full results](experiments/sme/grouped-b/README.md)
are kept separate from library dispatch.

## Integrated grouped B

Large SME GEMM now uses bounded B scratch, with a caller-owned option
for repeated products. At 4096³ the reused path took 91.77–96.72 ms
versus 87.09–87.41 ms for OpenBLAS. The grouped traversal, not allocation
reuse by itself, provided the consistent speedup. See the [integrated
comparison and group-width sweep](experiments/sme/README.md#integrated-grouped-b-with-reusable-scratch).

## View-based matrix API

Use one `GemmWorkspace` for repeated FP32 products. It owns scratch,
checks view shapes, reports the selected backend, and falls back to
portable Rust when SME cannot run. Named GEMM and GEMV options expose
shape diagnostics without changing the existing BLAS calls. The
[compiled recipes](src/lib.rs) cover common matrix and vector tasks.

On the M4, the warmed workspace took 91.34–97.06 ms at 4096³ versus
90.93–91.68 ms with explicit SME scratch. See the
[workspace benchmark](experiments/sme/README.md#view-based-workspace-comparison).

## Packed double-precision SYMM

Large real `f64` symmetric products now resolve the selected triangle while
packing GEMM panels, without allocating a dense copy of the symmetric
matrix. The original small-product and other scalar paths are unchanged.
The standard 256³ benchmark on Apple M4 rose from 1.20 to 22.08 GFLOP/s
in Rust, versus 298.41 GFLOP/s for single-threaded OpenBLAS in the new
run. A separate matched test of left/upper SYMM fell from 26.93 to 1.41 ms
at 256³ and from 221.83 to 13.33 ms at 512³. At those sizes, ordinary Rust
GEMM takes about as long as the new SYMM path, so the shared double
microkernel is the next place to look for a large speedup.

## Transposed double-precision GEMV

The safe row-major transposed GEMV path now batches four input rows per
SIMD output tile, preserving accumulation order and reducing repeated
loads and stores of y. The measured dispatch keeps the original row loop
when the matrix's logical data exceeds 16 MiB. On Apple M4, the final
matched probe reduced 1024 × 1024 from 130.55 to 92.86 µs. OpenBLAS took
16.39 µs, with its SME2 kernel confirmed in the sample profile. At
32 × 32, Rust took 0.089 µs against OpenBLAS at 0.152 µs. The 32 and
128 MiB cases kept the original path because forced four-row tiling
regressed in the size sweep. Sampling and CPU counters showed where the
kernels ran and a higher processing bottleneck for forced tiling at
32 MiB, but did not establish cache- or TLB-miss counts.

## Opt-in SME2 transposed FP64 GEMV

The new feature bypasses portable SIMD only when explicitly requested,
with matching CPU features and an eligible shape. In two single-threaded
M4 runs, 1024 × 1024 took 10.45–11.04 µs with SME2, versus 13.40–13.96 µs
for OpenBLAS and about 94 µs for safe Rust. At 4096 × 4096 the dispatch
keeps the faster portable path. See the [per-shape results](experiments/sme/README.md#transposed-fp64-gemv).
