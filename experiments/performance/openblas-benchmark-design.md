# Benchmark design for Rust BLAS and LAPACK versus OpenBLAS

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](blas-comparison.md) is the current benchmark.

Use the same benchmark suite to answer three questions. How fast is each
routine for callers with operands already prepared? What speed does a caller
see when allocation, layout changes, and accelerator staging matter? How does
performance change with precision, shape, numerical difficulty, and worker
count? OpenBLAS's own CI uses a compact set of BLAS and LAPACK driver calls.
BLIS publishes size sweeps for small and rectangular GEMM and separate
single-thread and multithread comparisons. Netlib's timing suite exercises
all three ways to make one GEMM dimension short, which occurs in blocked
factorizations. These give us a common workload vocabulary for the comparison.
[OpenBLAS CI fixtures](https://github.com/OpenMathLib/OpenBLAS/blob/develop/benchmark/pybench/benchmarks/bench_blas.py) · [BLIS small GEMM](https://github.com/flame/blis/blob/master/docs/PerformanceSmall.md) · [BLIS performance comparisons](https://github.com/flame/blis/blob/master/docs/Performance.md) · [Netlib BLAS timing](https://netlib.org/lapack/lawn81/node29.html)

## Published methods and how the suite uses them

| Project | Published practice | Application here |
| --- | --- | --- |
| Intel oneMKL | Its GEMM timing exercise initializes aligned data, warms up with an untimed call, and times a loop long enough to amortize clock overhead. Its Xeon performance charts sweep dimensions and worker counts and disclose the host and library build. | Batch warmed calls and publish shape and worker curves with actual timing scope, layout, and build. Keep Intel Xeon numbers as methodology and platform context. [GEMM timing example](https://www.intel.com/content/www/us/en/developer/articles/technical/a-simple-example-to-measure-the-performance-of-an-intel-mkl-function.html) · [Xeon benchmark configuration](https://www.intel.com/content/www/us/en/developer/articles/technical/performance-benchmarks-onemkl-on-xeon-processors.html) |
| OpenBLAS | Parameterized CI checks use small sets of typed operations, and scheduled ASV tests track version-to-version changes. | Use the frozen smoke manifest for quick coverage and the broad inventory for exploration. Pair the release or development library identified in the saved plan on the same Mac. [CI fixtures](https://github.com/OpenMathLib/OpenBLAS/blob/develop/benchmark/pybench/benchmarks/bench_blas.py) · [Scheduled benchmark suite](https://github.com/OpenMathLib/BLAS-Benchmarks) |
| BLIS | Uses square, small, and rectangular GEMM series by precision, layout, and worker count. The GEMM driver restores output before timing and records its best sample. | Keep the distinct shapes and the reset scope explicit. Use paired process medians and report their variation for comparisons. [Performance documentation](https://github.com/flame/blis/blob/master/docs/PerformanceSmall.md) · [GEMM timing driver](https://github.com/flame/blis/blob/master/test/3/test_gemm.c#L230-L375) |
| Eigen on Apple M4 | Labels cache regimes, runs repeated fixed-duration samples, checks foreground and background host load, and measures NEON and SME configurations separately. | Constrain the Mac workload, pair matching configurations, and report which Rust route actually ran. Record how host conditions were measured alongside timing data. [SME campaign](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/) · [NEON campaign](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-neon/) |
| Netlib LAPACK | Times routine and complete-driver workloads. Its BLAS coverage includes each short GEMM dimension used by blocked factorizations. The eigensystem timings distinguish values and vector jobs. | Keep decomposition, prepared solves, and factor-and-solve workflows visible. Preserve numerical jobs and condition controls in case IDs. [BLAS timing](https://netlib.org/lapack/lawn81/node29.html) · [LAPACK driver timing](https://netlib.org/lapack/lug/node71.html) |

The paired runner has three measurement presets by manifest or inventory. Use
the [smoke cases](blas-smoke-cases.txt) to test the runner, tiers to explore
crossover and shape effects, and the [claim panel](blas-claim-cases.txt) for
fixed-plan confirmation. Keep the Reference BLAS and LAPACK tests as
correctness checks. Keep the focused parity, Metal, thread tuning, and
`ndarray_workflow` diagnostics for work that exercises different API or timing
contracts. [Entry points](README.md)

The earlier three-tier runner used one CPU worker and timed reset copies
on destructive calls. It paired one RHS count with each LAPACK order.
The presentation suite adds matched CPU worker counts, independent RHS
sweeps, and explicit timing scopes. The tables below give the workload
design. The benchmark's case inventory and each run's `cases.txt` specify
the exact combinations measured. The time budget controls sample pacing.
[Runner](../../benches/blas_compare/main.rs) · [LAPACK inventory](../../benches/blas_compare/lapack_cases.rs) · [Run instructions](blas-comparison.md)

## BLAS workload matrix

Use `s`, `d`, `c`, and `z` where the routine has those variants. A primary
slice at sizes 100 and 1000 for AXPY, GEMV, GBMV, GEMM, SYRK, and GESV gives
exact size anchors from OpenBLAS's own suite. Keep the input layout and timed
interval explicit since the OpenBLAS CI Python harness has a different call
interface. Sweep one experimental dimension at a time around the anchor
cases and record the parameter values for every cell.
[OpenBLAS CI fixtures](https://github.com/OpenMathLib/OpenBLAS/blob/develop/benchmark/pybench/benchmarks/bench_blas.py)

| Workload | Proposed fixtures | Primary result |
| --- | --- | --- |
| BLAS 1 | AXPY, DOT/DOTC, NRM2, SCAL, COPY, IAMAX, and ROT where supported. Lengths 8, 32, 256, 4096, 65536, and 1048576. Add strides `1, 2, 4` on a subset and `-1` where the matching BLAS routines support reverse traversal. Sweep total bytes near cache boundaries and at 64 and 128 MiB for both a hot buffer and a rotating pool. | ns/call for small operands and logical GB/s for larger ones. |
| BLAS 2 | GEMV N/T/H and GER/GERC with squares at 64, 256, 1024, 2048, and 4096 and rectangles `2048×128` and `128×2048`. Include real symmetric, complex Hermitian, triangular multiply and solve, and banded kernels. Test GBMV at half-bandwidth 1, 8, and 32 and include one packed or banded triangular case when the API supports it. | Latency and logical GB/s. Sweep hot and rotating GEMV for the same shape. |
| BLAS 3 square | GEMM at `n = 16, 64, 128, 256, 512, 1024, 2048, 4096`. Add the triples `127, 128, 129` and `511, 512, 513` in the dispatch study. Exercise `NN`, `NT`, `TN`, and `TT` on selected sizes plus conjugate transpose for complex. Use `beta = 0` and `beta = 1`, and test an odd leading dimension on the edge cases. | ns or µs/call at the small end, then nominal GFLOP/s. Report GEMM with `2mnk` real or `8mnk` complex operations. |
| BLAS 3 rectangular | At `N = 512, 2048`, use `(N,N,k)`, `(N,k,N)`, and `(k,N,N)` for `k = 1, 16, 64`. Include the wide fixed-B case `128×4096×2048`. Add SYRK/HERK, SYR2K/HER2K, SYMM/HEMM, TRMM, and TRSM on representative cases. Fix triangular order at 256 or 1024 and vary RHS count through 1, 8, 32, and 128. | GFLOP/s or call latency, with separate rectangular and square curves. |
| Small independent problems | GEMM orders 16, 32, and 64 in batches of 1, 32, and 256 independent inputs. Use a matched loop over public calls on the common API. A separate batched API comparison can exercise native batching when each backend supports it. | Problems/s and full batch latency. |

Measure a same-machine STREAM control to give the large vector and GEMV
results a memory-bandwidth reference. Use the documented logical bytes for
the operations and record stride and total backing span. Label hardware
counter estimates separately from logical traffic. Use the measured footprint
and hardware cache information when choosing the rotating pool and cache
boundary points. For context, Eigen's M4 study annotates the vector and
matrix curves with the measured machine's cache sizes. Small independent
problems are a standard batched-library workload.
[STREAM](https://www.cs.virginia.edu/stream/ref.html) · [Eigen M4 measurements](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/) · [MAGMA Batched](https://icl.utk.edu/files/publications/2016/icl-utk-909-2016.pdf)

## LAPACK workload matrix

Netlib's driver benchmark times complete linear solves, values-only and
vector-producing decompositions, and algorithm choices such as `GESVD` and
`GESDD`. Its timing input sets cover square, rectangular, and banded problems.
Use FP64 as the common series for real routines and Complex64 for complex
routines. Repeat selected anchors in both single precisions. Pair each Rust
driver with the same OpenBLAS routine and job flags for the routine-level
comparison. A separate time-to-solution series can use an alternative such as
OpenBLAS `GESDD` or `SYEVD` when it provides the requested output to the same
accuracy. Record the algorithm used in that series.
[Netlib LAPACK benchmark](https://netlib.org/lapack/lug/node71.html) · [Linear system timing](https://www.netlib.org/lapack/lawn81/node28.html) · [Eigensystem timing](https://www.netlib.org/lapack/lawn81/node30.html)

| Workload | Proposed fixtures | Measurement and validation |
| --- | --- | --- |
| LU and Cholesky | Orders 32, 128, 512, 1024, and 2048. Hold orders 128 and 1024 fixed for RHS counts 1, 8, 32, and 128. Include general matrices that require pivoting and SPD/HPD matrices. | `GETRF`/`POTRF` alone, `GETRS`/`POTRS` with factors reused, and `GESV`/`POSV` combined. Verify factor reconstruction or solve backward error as appropriate. |
| QR and least squares | Square `256×256` and `1024×1024`, tall `1024×256` and `4096×256`, and their wide counterparts for the solve drivers. Use 1, 8, and 32 RHS at the main tall and wide anchors. Include full-rank noisy least squares, a known deficient rank, and singular values straddling a stated rank cutoff. | `GEQRF`, pivoted `GEQP3`, and apply-Q with reused factors. Time `GELS`, `GELSY`, and `GELSS` with the same rank policy. Check reconstruction, orthogonality, least-squares optimality, effective rank, and minimum norm as applicable. |
| SVD | Square orders 32, 128, 256, and 512 and rectangular `256×64`, `1024×128` and transposes. Time values-only and thin vectors on the same shapes, and full vectors on one modest rectangle. Include decaying and clustered singular values. | ms/call, singular value error, relative reconstruction residual, and orthogonality. |
| Symmetric, Hermitian, general and generalized spectra | Orders 32, 128, 256, and 512 on dense fixtures. Use both values and vectors on selected shapes, clustered and repeated eigenvalues, and regular generalized pencils with finite eigenvalues or a singular B giving infinite eigenvalues. | `SYEV`/`HEEV`, `GEEV`/`GGEV`, `GEES`/`GGES`. Check residuals, vectors or subspaces, and homogeneous eigenvalue pairs. Record convergence failures and the regular-pencil scope of Rust's generalized drivers. |
| Structured and expert solves | Tridiagonal and banded orders 256, 1024, and 4096. Use two bandwidth classes, 1 and 8 RHS, and pivoting and diagonal-dominant cases. Include real symmetric and complex Hermitian indefinite systems that need 2×2 pivots. | Measure tridiagonal and banded factorization, factor reuse, and the driver. Add indefinite drivers, `GECON`, and `GERFS` with the same initial approximation and checked backward error. |

Build controlled-spectrum fixtures outside the timer using the approach of
LAPACK's `xLATMS` family. Use condition numbers 2 and `10^3` for the paired
FP32 and FP64 controls, with `10^6` as a separate FP64 stress case. Validate
ill-conditioned solves with a scaled residual and distinguish it from
forward error. Use residuals and invariant subspaces for repeated eigenvalues
and singular values, where individual vectors can legitimately differ.
  Publish counts for invalid, nonconvergent, and unsupported cells and preserve
those rows in the raw data. [LAPACK matrix generators](https://www.netlib.org/lapack/testing/matgen/) · [LAPACK solve residual test](https://netlib.org/lapack/explore-html/d0/da5/_l_i_n_2dget02_8f_a72d2c5b04d49dc82aff39f75bd2a91c3.html)

## End-to-end workloads

Measure the full operation chain, including intermediate storage, and compare
results at the same numerical accuracy. The timings start from identical
application inputs and end when the requested result is available to the
caller.

| Workload | Proposed measurement |
| --- | --- |
| Repeated linear solves | Factor a general or SPD matrix once and solve independent RHS groups, with 1, 8, and 32 reuses at orders 512 and 2048. Show first-result latency and total time across reuses. This extends the dense-solve workload used by HPL. Use the name HPL only for a run of the actual distributed HPL program. [Netlib HPL](https://netlib.org/benchmark/hpl/) |
| Least-squares regression | Fit matrices `4096×128` and `8192×256`, with one RHS and a multi-output fit. Measure full-rank QR and rank-deficient minimum-norm cases. Use Longley and Wampler from NIST as small correctness anchors with certified regression results. [NIST linear regression datasets](https://www.nist.gov/itl/sed/statistical-reference-datasets/strd-background-information/linear-regression) |
| Principal component analysis | Center `4096×128` and `8192×256` inputs, form the covariance with SYRK and compute eigenvectors, or compute thin SVD of the centered data. Compare each method across libraries with matching component counts and reconstruction accuracy. These are two solver paths used in scikit-learn. [scikit-learn PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) |
| Inference-shaped matrix multiplication | Time FP32 `(M,N,K) = (1,4096,4096)`, `(16,4096,4096)`, and `(256,4096,4096)` with a fresh activation matrix and fixed weights. Show first invocation and steady state for a specified number of weight reuses, charging setup in both cases. Include an ordinary host-to-host square GEMM as the GPU crossover control. [BLIS small GEMM](https://github.com/flame/blis/blob/master/docs/PerformanceSmall.md) · [Apple Metal execution and completion](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu) |

## Baselines, timing, and presentation

- Use a tuned OpenBLAS with LAPACKE as the headline baseline. Record source
  revision, the dylib hash, compiler and flags, integer ABI, detected CPU
  target, and worker settings. Verify accelerator code in that binary and
  sample representative calls to check dispatch. The current pinned M4
  build at `93a2969` uses Apple Clang and contains FP32 and FP64 `fmopa`
  instructions in the SGEMM and DGEMM kernel objects. Its smoke-test run
  reported `VORTEXM4` and one worker. That establishes compiled capability
  and leaves per-shape dispatch to measure. [OpenBLAS architecture support](https://github.com/OpenMathLib/OpenBLAS#supported-cpus) · [Pinned M4 kernel selection](../../vendor/openblas/kernel/arm64/KERNEL.VORTEXM4) · [Smoke-test metadata](../../target/blas-lapack-final.TOqPWf/large/run.txt)
- Compare OpenBLAS, portable Rust, and SME-enabled Rust at one CPU worker.
  Add a thread-enabled OpenBLAS build and use matched counts of 1, 2, and 4
  where both libraries expose the necessary parallel path. Use the existing
  threaded GEMM harness for the first scaling controls. A best-configuration
  CPU sweep can follow with the chosen worker count disclosed. Treat SME as
  a CPU accelerator. Show Metal as a GPU result where it dispatches to the
  GPU. Mark the CPU fallback route in the per-case tables. [OpenBLAS runtime controls](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/) · [Threaded GEMM harness](../../benches/threaded_gemm.rs) · [M4 SME microbenchmarks](https://arxiv.org/abs/2409.18779)
- For a routine-level sample, prepare layouts and restore destructive inputs
  before timing. Batch independent prepared inputs when calls are very short.
  Use caller-provided LAPACK workspace where an API offers it and retain
  allocations made inside the public call in its latency. Record which API
  was used. Report matched host-to-host latency separately for user workloads
  with allocation, copy, packing, queue submission, and GPU completion
  included when incurred. Show prepared-B setup and latency for a stated
  number of reuses, and label GPU active time as a diagnostic. [Google Benchmark timing controls](https://github.com/google/benchmark/blob/main/docs/user_guide.md#timing-and-repetition-control) · [Apple Metal execution and completion](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu)
- Freeze the case list, numerical thresholds and timing modes before a
  performance run. Hold fixture seeds constant for timing repeats and vary
  arm order independently. Pilot the warmed operation and wall time use.
  Repeat headline cells in at least five fresh processes with matched arms,
  then add repeats where the effect remains uncertain. Show median latency
  and run-to-run spread, with a paired confidence interval when enough
  independent runs support it. Record unusual machine load or thermal state.
  Use uninstrumented runs for headline numbers and profile hotspot, cache,
  and TLB behavior separately. [Kalibera and Jones on benchmarking](https://kar.kent.ac.uk/33611/) · [Effect-size confidence intervals](https://arxiv.org/abs/2007.10899)
- Present a bandwidth-versus-footprint chart for BLAS 1 and 2, GEMM
  throughput curves by precision and shape, a worker-scaling panel, and a
  LAPACK latency table split by routine and job. Show complete workflow
  latency and correctness beside the kernel results. Use per-family
  performance profiles for an aggregate view with failed cases visible.
  Include raw per-case results and prevent nested tiers from counting the
  same case twice. [Roofline model](https://escholarship.org/uc/item/5tz795vq) · [Dolan and Moré performance profiles](https://arxiv.org/abs/cs/0102001)

## Fit to the existing tiers

| Tier | Planned scope | Target per invocation |
| --- | --- | ---: |
| Small | Anchor sizes, every workload family, matched one-worker results, and a compact correctness matrix. | About 12 min |
| Medium | Add rectangular and odd shapes, cache rotation, independent RHS and rank sweeps, and the end-to-end CPU workflows. | About 36 min |
| Large | Add the highest orders, worker scaling, Metal crossover and reuse, clustered spectra, and alternate LAPACK drivers for the time-to-solution series. | About 72 min |

Calibrate the case list and sample counts with a short pilot on the target
machine and record actual elapsed time. Size limits and sample counts are
adjustable during calibration. The published case list stays fixed between
libraries. The table specifies the run budgets. The integrated M4 pilot
covered all three inventories, a matched worker sweep, and independent
process repeats. [Pilot results](../../benchmarks.md#presentation-suite-pilot-on-apple-m4)
