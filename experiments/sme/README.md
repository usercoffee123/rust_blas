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
