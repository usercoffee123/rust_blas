# Apple M4 SME SGEMM experiment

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
