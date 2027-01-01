# Roadmap toward OpenBLAS performance in pure Rust

The primary goal is to match OpenBLAS CPU performance as closely as possible
with Rust implementations of BLAS and LAPACK. Keep the public crate safe,
the default build portable and foreign CPU code limited to optional access
to special instructions. This is a target. [README.md](README.md) describes
what ships today.

## First milestone — measure the speed gap and make the library easy to try

Run two workstreams together. Measure portable Rust against OpenBLAS and
let developers try the same kernels on their existing `ndarray` data.
Use the [application pilots](USER-RESEARCH.md) to check whether gains survive
real layouts and allocation costs.

### CPU performance

The [first x86-64 comparison](benchmark-results/epyc-9554-rust-cpu/README.md)
covers the 30 cases below plus two strided products. The default build reached
a median 55.3% of OpenBLAS throughput and the host-specific build reached
91.0%. The [second pass](benchmark-results/epyc-9554-rust-cpu-pass2/README.md)
reached 60.1% and 94.8% respectively. Only 9 of 30 default and 20 of 30
host cases reached 90%. The [third pass](benchmark-results/epyc-9554-rust-cpu-pass3/README.md)
improved 512² Cholesky by 15% on both builds. The 30-case median Rust
speedup remained near 1.00×. Prioritize the default-target GEMM gap, strided
dot and large LU and Cholesky. The Arm64 comparison and matched
multithreaded runs are still open.

- [x] Freeze [30 cases](experiments/performance/cpu-baseline.txt) from the
  [benchmark catalog](experiments/performance/benchmark-suite.md) before tuning.
  Include contiguous and strided dot and AXPY, both GEMV
  orientations, square and rectangular SGEMM and DGEMM, complex products,
  triangular solves, LU, Cholesky and QR. Include small, cache-sized and
  streaming cases, odd dimensions, padded rows and transposes.
- [ ] Run OpenBLAS and portable Rust alone first on x86-64 and Arm64.
  Build the Rust worker without x86, SME or GPU features. Benchmark harness
  bindings to OpenBLAS stay outside the library. Then measure optional CPU
  kernels separately on the same inputs. Record CPU, revision, compiler flags,
  OpenBLAS build and detected core, precision, layout, worker limits and
  actual execution routes. Start at one worker, then compare matching thread
  limits on supported cases.
- [ ] For each valid pair compute OpenBLAS time divided by Rust time.
  A ratio of 1.0 is parity. Report median paired ratios, uncertainty, fraction
  reaching 0.90 or better, and the worst gaps by routine family and hardware.
  The 0.90 mark is a proposed tracking threshold. Show invalid, missing and
  fallback results separately. Never use GPU results to raise a CPU score.
- [ ] Validate against reference routines or independent residuals. Match
  precision and include packing and copying required by the call. Measure
  one-shot operations and reused buffers separately. Retest the full frozen
  set after tuning so a selected subset cannot stand in for overall results.

Start with a catalog and a short validation run. Collect repeated timings
after confirming the comparison library and workload selection.

```sh
scripts/benchmark --suite core --tier exhaustive --case-file experiments/performance/cpu-baseline.txt --catalog
scripts/benchmark --suite core --tier smoke --provider openblas --provider portable --validate-only
scripts/benchmark --suite core --tier exhaustive --provider openblas --provider portable --threads 1 --rounds 3 --repeats 6 --sample-ms 100 --case-file experiments/performance/cpu-baseline.txt
```

Use the per-case timings to rank remaining gaps by time lost in the target
application. Profile packing, memory traffic, computation and scheduling
separately before selecting the next kernel to change.

### Adoption through ndarray

- [x] Make single-vector solves and factor reuse straightforward on existing
  arrays. Support matrix right-hand sides through the same checked code.
- [ ] Run a downstream consumer on Windows MSVC, Linux and macOS without
  installing BLAS, a Fortran compiler or GPU tools. Check the dependency tree.
- [ ] Compare the adapter with the equivalent slice call, including layout
  conversions. Document when a view borrows, copies, or returns an error.

## 1. Make the safety boundary verifiable

Keep [the public crate](src/lib.rs) under `#![forbid(unsafe_code)]`
in every feature combination. Distinguish safe Rust, Rust with unsafe intrinsics,
and foreign code in the documentation. The current `wide` dependency exposes
safe SIMD operations and encapsulates intrinsics internally. The guarantee
covers our core crate, not every dependency in the build.

| Build choice | Intended boundary |
| --- | --- |
| Default | Safe Rust algorithms, slices, compiler vectorization and safe SIMD APIs. No external BLAS, backend crate or GPU probe. |
| `threading` | Optional Rayon workers. Keep the default worker count at one. |
| `x86` | Runtime-checked Rust intrinsics in [backends/x86](backends/x86) for eligible AVX2/FMA and AVX-512 kernels. |
| `sme`, `sme2-gemm`, `sme2-gemv` | Isolate Apple Arm instruction access in [backends/sme](backends/sme). Retain C only where needed for the selected instructions. |
| `metal`, `cuda` | Compile the selected adapter. Only an explicit GPU request may initialize a device or submit work. |

- [x] Add a CI check on the root package's default runtime dependency tree.
  Build a small external consumer without reference libraries or benchmark
  features. Keep the reference, benchmark and hardware builds in separate jobs.
- [ ] Document every path that selects instructions outside a workspace.
  Today [real vectors](src/real.rs), [complex vectors](src/complex.rs) and
  [strided GEMV](src/level2.rs) can use x86 detection when compiled with
  `x86`. A portable workspace controls its own dispatch. Test the build without
  native features separately. Include a downstream test with features enabled
  through another dependency so the scope of each guarantee is clear.
  For applications that need a runtime guarantee even in a mixed build,
  provide explicit portable vector and strided operations and test that
  portable workspace calls also keep nested operations on that path.
- [ ] Review each safe entry point in the backend crates independently.
  Check lengths, stride arithmetic, integer conversions, CPU capability,
  aliasing, initialization and ownership before entering unsafe code. Require
  a local safety explanation and a regression test for each new unsafe path.
  Keep pointer operations private. Separate Linux worker affinity from the
  SIMD choice so users can opt into thread placement independently.
- [ ] Exercise checked views and fallback code with randomized shapes, signed
  strides, empty inputs, overflow, padding sentinels and partial tiles. Run
  Miri on compatible portable tests and sanitizers on supported native builds.
  Run real device tests separately from tests that simulate device failure.

**Feature combination tests**

In [tests/cuda.rs](tests/cuda.rs), use an explicitly portable
fallback for tests that assert that exact route. Add a separate no-device
test with `cuda,x86,threading` that verifies the configured CPU fallback and
the numerical result. Cover Metal with the same contract. No public API change.

## 2. Improve the Rust CPU path first

Use safe Rust to improve algorithms, layout, cache locality and buffer reuse.
Try compiler vectorization and safe SIMD before proposing an intrinsic.
When a needed instruction cannot be expressed efficiently through safe APIs,
prefer a small runtime-checked Rust intrinsic behind a feature. Rust intrinsics still count as Rust, but report their unsafe boundary
separately. Permit foreign CPU code only for otherwise inaccessible instructions
and the minimum code needed to enter and leave their execution mode.
Keep scheduling, packing policy, validation and fallback in safe Rust wherever
possible. The current SME backend exceeds this goal. Its seven C files and
one header include packing, loop control and factorization work.

- [x] Move FP32 panel packing and grouped dispatch plus the FP64 LU pivot
  panel to Rust. The [packing](backends/sme/src/packing.rs) and
  [LU](backends/sme/src/lu.rs) modules forbid unsafe code. A fixed-size
  [NEON transpose](backends/sme/src/transpose.rs) isolates instruction access.
  The [triangular solve helpers](backends/sme/src/triangular.rs) now check
  diagonals, compute reciprocals and pack triangular data in safe Rust.
  SME C and header sources decreased from 2,941 to 2,533 lines.
- [x] Inventory [each SME source](backends/sme/README.md) by instruction
  requirement and identify which operations can move to Rust.
- [ ] Verify the migrated code on Apple hardware. Continue with the
  remaining FP64 and complex kernels.
  Move general packing, edge handling and traversal to safe Rust. Compare
  identical packed layouts and end-to-end times on Apple hardware.
- [ ] Keep foreign calls at tile or panel granularity to avoid a call per
  instruction. Document each remaining foreign entry point, why Rust cannot
  express it and its portable equivalent. Track foreign source size, exported
  functions and unsafe Rust sites separately. Recheck on toolchain updates.

- [ ] Benchmark [portable GEMM](src/backend/portable/gemm.rs), GEMV and
  [reused solves](src/linalg/dense.rs) on x86-64 and Arm64 with native
  features disabled. Profile allocations, packing and arithmetic separately.
- [ ] Include repeated LU and Cholesky solves. Measure narrow right-hand
  sides, padded rows and column-major `ndarray` inputs. Remove redundant
  copies or allocations where the profile shows they matter. Preserve
  `CopyPolicy::Reject` and document which owned results require a copy.
- [ ] Use the [existing performance findings](progress.md) to select additional
  cases for rotating GEMV inputs and threaded factorizations. Reproduce each
  gap on the relevant build before changing a kernel. Keep a portable path
  for every accelerated CPU operation.

**Ship when** the change improves a named workflow across repeated runs,
preserves accuracy and has no unexplained regression on neighboring sizes.
An optional kernel must also justify its extra unsafe code and maintenance
against the best safe implementation measured on the same host.

Before expanding the public API, try the [repeated solve and regression
pilots](USER-RESEARCH.md#pilot-1--migrate-a-repeated-solve). Record where
people need help and which existing dependency or setup step they can remove.

## 3. Give Metal and CUDA the same explicit contract

Keep [MetalWorkspace](src/backend/metal.rs) and
[CudaWorkspace](src/backend/cuda.rs) source-compatible. Both already provide
synchronous FP32 matrix multiplication and prepared right operands. Start
with this common operation. Keep ordinary CPU calls free of GPU initialization,
including when a downstream dependency enables both GPU features.

| Proposed behavior | Device unavailable, unsupported operation or failed submission |
| --- | --- |
| CPU only, the default | No GPU probing, staging or execution |
| Prefer a named GPU | Allow the configured CPU fallback and report the reason. Small jobs may stay on CPU. |
| Require a named GPU | Bypass performance cutoffs for eligible work. Return a typed error if the requested GPU cannot complete it. Never silently retry on CPU. |

- [ ] Add an opt-in policy and a detailed result to the existing GPU workspaces.
  Keep current methods as convenience calls with their existing return types.
  Preserve backend error details internally instead of collapsing every failure
  into `false` or `None`. Distinguish unsupported precision, unavailable device,
  cost cutoff, allocation failure, incompatible prepared weights and execution failure.
- [ ] Validate shapes before device access. Define empty and zero-alpha cases
  explicitly as host-side BLAS semantics with a reported quick return.
  For GPU products, stage results privately and commit only after successful
  completion. Failure must preserve the original destination for a CPU retry
  with nonzero beta. Never read old output when beta is zero. Preserve padding.
- [ ] Keep full FP32 as the default. Require a separate choice for reduced
  precision such as TF32. Never silently downcast FP64 or complex inputs.
  Keep prepared weights tied to their device and workspace. Do not retain
  pointers into caller-owned host buffers after a synchronous call.
- [ ] Add one fixed-weight example using identical input views and options
  across CPU, Metal and CUDA. Share validation and reporting where practical.
  Keep device resources in the backend crates. Let the existing CPU solvers
  run without sending individual internal updates across the device boundary.

**Ship when** tests prove that CPU-only calls never probe a GPU, preferred
execution reports fallback, and required execution either reports the named
GPU or returns an error. Test a failure after submission with nonzero beta.
Require hardware runs for each advertised GPU path. Record the actual route on hardware.

## 4. Expand only where measurements justify it

Use [scripts/benchmark](scripts/benchmark) and the existing
[workflow suite](experiments/performance/benchmark-suite.md). Compare against
portable Rust and the best enabled CPU path on the same machine. Include
OpenBLAS or faer where the workload and precision match.

1. Measure cold start, warm one-shot multiplication, and fixed weights reused
   1, 8 and 32 times. Include packing, transfers, synchronization and host output.
   Report preparation separately and include it in total application time.
2. Record dimensions, dtype, precision mode, worker cap, actual route and
   fallback reason. Check errors against independent references or residuals.
   Use multiple paired process runs and publish uncertainty alongside timings.
3. If intermediate transfers dominate a real chain such as `(A × B) × D`,
   prototype owned device buffers with explicit upload and download. Compare
   total time and peak memory with the existing synchronous calls. Start on
   the device where the benefit is demonstrated. Keep device-only failures
   explicit and resource lifetimes checked.
4. Consider batched GEMM, CUDA FP64 or whole GPU factorizations only for a
   measured workload. Reuse vendor libraries. Defer custom GPU kernels, a
   general asynchronous runtime and automatic hardware calibration until a
   reproducible limitation warrants their complexity.

## Release evidence

For each milestone, publish a small table of supported operations, build
features, required toolchains, tested hardware and known fallback cases.
Link the downstream examples and raw benchmark results. Label hardware that
was unavailable for verification. Keep historical tuning notes as evidence
for their original revisions.
