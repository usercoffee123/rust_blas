# Rust BLAS versus OpenBLAS handoff

December 21, 2026. **Timing runs are paused.** The benchmark set, runner, and reporting changes are ready for review. The new suite has been built, listed, and validated without collecting timing samples. Start a timing process only after the user resumes benchmarking.

The goal is to say where this Rust implementation wins, loses, or performs similarly on specified BLAS Level 1, Level 2, Level 3, and LAPACK cases. The broad suite maps out that behavior. The fixed confirmation panel supplies evidence for selected headline claims. Each result applies to the recorded machine, versions, inputs, and timing scope.

## Repository state

- `optimize/m4-fp32-gemm` was last pushed at `54c1f47`, which added reusable LU for the core and `ndarray` workspaces, owned matrix operations, the medium FP64 lower Cholesky improvement, and private Cargo package metadata. The all-feature workspace release run passed 291 tests, with zero failures and zero ignored. The final private archives passed default, `ndarray`, and native downstream checks. The [all-rights-reserved notice](LICENSE) applies to the original project, and Cargo publishing is disabled for its three crates. [Release test log](target/todo-followup/verification/final-workspace-all-features.log)
- The comparison runner, expanded case inventory, reporting changes, confirmation panel, and this handoff are local changes as of this snapshot. The earlier interface and performance follow-ups remain in [todo_12_21.md](todo_12_21.md) and [todo.md](todo.md).
- The earlier benchmark series stopped after four complete basic, Reference CBLAS, and Reference-LAPACK runs and three complete OpenBLAS runs with sustained cases. A fourth OpenBLAS run is partial and excluded from its summary. Hardware-counter and SVD profiling remain deferred. Physical Linux x86-64 runtime results remain pending. A Linux x86-64 compile check passed. [Earlier benchmark notes](target/todo-followup/README.md)

## Benchmark inventory

| Tier | BLAS 1 | BLAS 2 | BLAS 3 | LAPACK | Workflows | Total | Adaptive target per process |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Small | 98 | 69 | 65 | 65 | 14 | 311 | 12 min |
| Medium | 212 | 130 | 142 | 173 | 32 | 689 | 36 min |
| Large | 272 | 172 | 203 | 276 | 49 | 972 | 72 min |

- **BLAS 1.** AXPY, copy, swap, scaling, norms, absolute sum, max index, real-coefficient rotations, real DOT, and complex DOTC/DOTU. Includes short calls, cache-sized and streaming vectors, and supported nonunit and reversed increments. The standalone `openblas_level1` target covers mixed-precision dot, rotation generation, and modified rotations.
- **BLAS 2.** GEMV and GBMV in four precisions, plus representative symmetric, Hermitian, triangular, and rank-one cases. Includes rectangular and padded layouts, signed-stride GEMV, packed and banded storage, real transpose and complex conjugate transpose, and lower-triangle and unit-diagonal controls.
- **BLAS 3.** GEMM and SYRK in four precisions and representative SYR2K, HERK, HER2K, SYMM, HEMM, TRMM, and TRSM. Includes square and rectangular shapes, odd sizes, transpose, beta accumulation, batches of independent small products, Metal crossover sizes, and matching raw/prepared-B workloads.
- **LAPACK.** LU and Cholesky factorization, factored and one-shot solves, QR, rank-aware least squares, SVD, eigen and Schur jobs, and banded, tridiagonal, and expert solves. Includes precision anchors, RHS-count sweeps, pivot and conditioning controls, and values-only versus vector-producing workloads. The separate `ndarray_workflow` diagnostic covers row- and column-major application layouts and can time factorization and solves individually.
- **Workflows.** Repeated solves, regression, PCA, and inference-shaped GEMM. Workflow latency includes the relevant allocation, layout handling, and transfers.

Coverage is representative. Packed symmetric and Hermitian rank updates and the full Cartesian product of precision, layout, and structured options are outside the paired inventory. The runner records exact case IDs in `cases.txt`. The 35-case [confirmation manifest](experiments/performance/blas-claim-cases.txt) has 7 BLAS 1, 7 BLAS 2, 10 BLAS 3, 7 LAPACK, and 4 workflow cases.

## Backend and timing controls

| Runner mode | Compared arms |
| --- | --- |
| `portable` | OpenBLAS and portable Rust. Only `openblas-bench` is enabled for a one-worker build. Rust can still use its portable SIMD paths. |
| `native` | OpenBLAS, portable Rust, and the Rust SME/SME2 CPU policy. |
| `metal` | OpenBLAS, portable Rust, and the Metal policy in a build without SME. |
| `all` | OpenBLAS, portable Rust, SME/SME2 Rust, and Metal policy with its eligible CPU fallback. |

The benchmark records actual dispatch. Use `metal-gpu` for GPU claims and `sme-cpu` for SME claims. Preserve separate labels for CPU fallback and mixed routes. The default comparison uses one CPU worker per arm and rotates the order of backend measurements. The worker limit and the observed OpenBLAS runtime configuration are recorded. A worker scaling run selects real GEMM and uses the same worker limit across CPU arms.

- `routine` timing prepares layouts and restores destructive inputs outside the measured batch. `include-reset` charges resets to the call. Keep the two timings distinct. Allocations made inside a public API count toward that API's latency.
- Direct LAPACK uses row-major Rust and column-major LAPACKE where those APIs expect them. Some LAPACKE entry points receive preallocated `_work` buffers, while others allocate inside the call. Keep that convention with the results. Report `-vs-` cases as alternate-driver comparisons. Use absolute latency for LAPACK, especially for eigenvalue and SVD jobs whose arithmetic depends on the algorithm and input.
- Host-to-host Metal latency includes staging, submission, GPU completion, and copying results back. For `-reuse-b` diagnostics, the per-call row measures steady state and `prepare_us` records the one-time cost. For R reuses, compare `prepare_us + R × per_call_us` against the corresponding control. Use inference workflow rows to quote complete application latency.
- Draw short-call conclusions in latency units. The public Rust call and the OpenBLAS shared-library call exercise different fixed call costs. Use larger inputs to discuss throughput. Logical GB/s describes requested data traffic. GEMM GFLOP/s uses nominal arithmetic counts.

## Research behind the design

| Reference | Practice applied here |
| --- | --- |
| Eigen's Apple M4 studies | One-worker comparisons, matching inputs, pre-timing validation, separate NEON and SME studies, sustained sampling windows, host-load and thermal conditions, and variation by problem size. Use the design as precedent and keep its rates separate from our same-session paired measurements. [Eigen SME](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-sme/) · [Eigen NEON](https://libeigen.gitlab.io/benchmarks/2026-09-apple-m4-blas-lapack-neon/) |
| BLIS performance studies | Report data type, shape, worker count, and affinity explicitly. Include small latency and skinny-matrix cases alongside large square throughput. [Large matrices](https://github.com/flame/blis/blob/master/docs/Performance.md) · [Small matrices](https://github.com/flame/blis/blob/master/docs/PerformanceSmall.md) |
| OpenBLAS continuous and release comparisons | Freeze a case inventory, capture builds and flags, and use repeatable small subsets for regression checks. Record the tuned core, the actual loaded shared-library hash, and runtime worker settings. [Continuous suite](https://github.com/OpenMathLib/OpenBLAS/tree/develop/benchmark/pybench) · [Release comparison](https://github.com/OpenMathLib/BLAS-Benchmarks) · [Runtime settings](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/) |
| Netlib LAPACK and HPL | Use absolute latency, match numerical jobs, and distinguish complete workflows from individual routines. Keep the local solve workflow's own label. [LAPACK timing](https://netlib.org/lapack/lug/node71.html) · [LAPACKE](https://www.netlib.org/lapack/lapacke.html) · [HPL scope](https://netlib.org/benchmark/hpl/) |
| Performance evaluation and statistics | Repeat in fresh processes, preserve paired per-process ratios, use exact median inference for the screen, and adjust panel claims for multiple comparisons. Keep raw observations and report unresolved cases. [Kalibera and Jones](https://kar.kent.ac.uk/33611/45/p63-kaliber.pdf) · [Exact sign inference](https://www.stat.umn.edu/geyer/3011/examp/tests.html) · [Holm adjustment](https://stat.ethz.ch/R-manual/R-devel/RHOME/library/stats/html/p.adjust.html) |

The benchmark reads the tuned OpenBLAS build as the primary baseline. An ISA-matched diagnostic can use portable Rust and a separate NEON-only OpenBLAS build on the same Mac. Record that library's hash and scope the claim to the control. The [benchmark guide](experiments/performance/blas-comparison.md) has build commands, the NEON control, worker scaling, STREAM, and profiling details.

## Current validation evidence

- The large 972-case Apple M4 validation and the 35-case confirmation-panel validation each found one invalid arm. With the local `OpenBLAS 0.3.34.dev` LP64 `VORTEXM4` build, `L1-scnrm2-4194304-inc1` returned `1665.5819` versus an independent FP64 accumulated reference of `1672.3086` rounded for display. Rust matched the reference. The OpenBLAS value was about 0.4% low. Treat this as a correctness result for that fixture and binary. The comparison is excluded from speed claims. The validator returns nonzero and preserves the exact mismatch. [Full validation log](target/benchmark-suite-verification/final-all-validation.log) · [Panel mismatch](target/benchmark-suite-verification/research-panel-plan/validation/validation.tsv)
- The portable-only validation passed its focused cases. The `run.txt` metadata records SME, SME2 GEMV/GEMM, Metal, and threading as disabled for that one-worker run. The harness also passed compile checks for the Metal-only, SME-only, and combined configurations, plus the portable harness on `x86_64-unknown-linux-gnu`. The confirmed panel's `samples.csv` contains only its header. [Portable validation](target/benchmark-suite-verification/final-portable-validation/validation/run.txt) · [Panel metadata](target/benchmark-suite-verification/research-panel-plan/validation/run.txt)
- Six Python reporter tests passed. They exercise the exact median interval, Holm correction, CPU fallback and mixed-route classification, invalid and unpaired cases, raw sample coverage and agreement, and duplicate case-order seeds or mismatched plans. The new reporter audited an existing timing dataset without running it again. [Reporter tests](experiments/performance/test-blas-comparison-report.py) · [Raw evidence example](target/benchmark-suite-verification/research-historical-report/sample-evidence.csv)

## Commands to resume

Run from the repository root. The local OpenBLAS directory below is under `target` and is machine-specific. For another checkout, build a tuned LP64 shared library with LAPACKE as described in the guide. The wrapper verifies the loaded library against the selected file's SHA-256.

**1. Freeze the survey and confirmation plans without timing.**

```sh
python3 experiments/performance/run-blas-comparison.py \
  --openblas-dir target/blas-compare-lapack-threaded \
  --mode all --tier large --repeats 8 \
  --out target/openblas-survey --plan

python3 experiments/performance/run-blas-comparison.py \
  --openblas-dir target/blas-compare-lapack-threaded \
  --mode all --tier large --case-file experiments/performance/blas-claim-cases.txt \
  --sample-ms 200 --rounds 5 --repeats 16 --order-start 20261222 \
  --out target/openblas-confirmation --plan
```

**2. Once timing is authorized, run a short pilot.** Keep the pilot in its own output directory. Use its results to check loader identity, route selection, working-set expectations, validation, and elapsed time.

```sh
python3 experiments/performance/run-blas-comparison.py \
  --openblas-dir target/blas-compare-lapack-threaded \
  --mode all --tier large --seconds 20 --repeats 1 \
  --case-id L1-sdot-4096-inc1 --case-id L2-dgemv-512x512-n \
  --case-id L3-sgemm-2048x2048x2048-nn --case-id LAPACK-dpotrf-128x128-cond2 \
  --case-id workflow-inference-sgemm-1x512x512-reuse1 \
  --out target/openblas-pilot
```

**3. Run the frozen survey and confirmation plans in separate invocations.** Repeat the commands from step 1 with `--resume` in place of `--plan`. The wrapper reuses complete matching runs and preserves interrupted directories. The large survey targets about 9 hours 36 minutes across eight processes. The confirmation panel targets about 37 minutes of measured work across 16 processes before setup, validation, and other wall-time costs. For a faster first survey use the small or medium tier in a new output directory.

**4. Run useful controls as separate experiments.** Use `--mode portable` for the clean no-SME/no-Metal build. Use `--scaling --threads 1`, `2`, or `4` with `--mode native` for matched real GEMM worker limits. Use `--timing include-reset` for end-to-end caller reset costs. A focused `ndarray_workflow -- --compare --stages` run answers layout and factor reuse questions. Keep profiling separate from headline timing.

## How to read and publish results

- `report/routine-screen.csv` groups exploratory wins and losses by typed routine. `report/wins-losses.csv` has the outcome and actual route for each case. `report/routine-summary.csv` and `report/report.md` show familywise-confirmed results. `report/sample-evidence.csv` records the minimum run duration and call count per arm and case in each process.
- Speedup is OpenBLAS latency divided by Rust latency. Report both absolute latencies and the median paired speedup. The exploratory `verdict` compares an exact median interval of at least 95% coverage with the default 0.95–1.05 practical band. Fewer than six paired processes produce a pilot result.
- Use `familywise_verdict` for headline claims. It requires fixed-duration audited samples, at least three matched rounds per process, and distinct recorded case-order seeds. Holm adjustment covers faster, slower, and within-margin hypotheses across the report. Leave invalid, mixed-route, and inconclusive outcomes visible. Set a different margin before timing if the workload needs one.
- Keep the 35-case panel fixed before looking at timings. If the broad survey suggests another claim, freeze its exact case list and repeat on fresh processes in a separate directory. Publish the plan, `run.txt`, `cases.txt`, raw `samples.csv`, latency summaries, and `validation.tsv`, together with the report.
- Present CPU and GPU routes separately. Useful charts include BLAS 1/2 latency and logical bandwidth versus working set, GEMM throughput versus shape and precision, LAPACK latency by routine and job, and end-to-end workflow latency. For prepared RHS, give the setup cost and number of reuses. Keep workload weights explicit for any overall summary.
- Record the actual machine and OpenBLAS build. Keep the machine on AC power, record the power mode, close unrelated work, and use one worker for the primary comparison. Record load and thermal snapshots and any Linux affinity or governor settings. macOS runs are unpinned. Choose any run-discard rule before inspecting speedups and preserve discarded runs with their reasons.

## Open work

- [ ] Wait for authorization to start timing. Then pilot, survey, and confirm as described above.
- [ ] Recheck the complex FP32 norm on a second pinned OpenBLAS build if it matters to a published conclusion. Continue to report the known failure for the current build.
- [ ] Run the separate CPU scaling, NEON, layout/reset, or Metal prepared-RHS controls needed by the claims that emerge.
- [ ] Collect matched cache/TLB counters and profile thin SVD when profiling resumes.
- [ ] Run on a physical Linux x86-64 machine when one is available and authorized. Keep that report scoped to its own host and build.
- [ ] Publish or share results only after the raw evidence and failure inventory have been reviewed. The local benchmark changes and this handoff still need a commit if the user asks to publish them to Git.

## File map

- [Benchmark guide and run commands](experiments/performance/blas-comparison.md)
- [Literature-backed workload design](experiments/performance/openblas-benchmark-design.md)
- [Execution and resume wrapper](experiments/performance/run-blas-comparison.py)
- [Raw sample audit and verdict generation](experiments/performance/report-blas-comparison.py)
- [Fixed confirmation manifest](experiments/performance/blas-claim-cases.txt)
- [Rust timing harness and its case inventory](benches/blas_compare/main.rs), [BLAS case definitions](benches/blas_compare/cases.rs), [LAPACK case definitions](benches/blas_compare/lapack_cases.rs)
- [Saved 35-case plan](target/benchmark-suite-verification/research-panel-plan/plan.json) and [complete 972-case list](target/benchmark-suite-verification/final-all-validation/cases.txt). These local `target` artifacts are ignored by Git.
