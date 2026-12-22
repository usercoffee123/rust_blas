# Remaining work for the Rust BLAS comparison

December 21, 2026. **Benchmark timing is paused at the user's request.** The new 972-case survey and 35-case confirmation panel have been validated without timing. The comparison changes and handoff notes are local. The latest pushed commit on `optimize/m4-fp32-gemm` is `54c1f47`. [Full handoff](todo_811pm.md)

## Main benchmark work

1. [ ] **Resume when timing is authorized.** Start with the short paired pilot to verify the loaded OpenBLAS build, actual portable/SME/Metal routes, and elapsed time. Keep the pilot in its own output directory. Fix the case list, binaries, seed, practical margin, and rules for discarding noisy runs before reviewing speedups. Use the same host and record power, load, thermal conditions, and CPU worker limits. [Run commands](experiments/performance/blas-comparison.md)
2. [ ] **Run the broad survey.** Use the 972-case large tier to map wins and losses by precision, size, operation, and layout. Eight processes target about 9 hours 36 minutes. The small and medium tiers are available for a shorter first pass. Use `--resume` to continue a saved plan. [Survey case list](target/benchmark-suite-verification/final-all-validation/cases.txt)
3. [ ] **Run the independent confirmation panel.** Use the frozen 35-case list with 16 fresh processes, five rounds per case, and at least 200 ms of measured work per backend per round. The nominal measured workload is about 37 minutes, plus setup and validation. Any headline case chosen after browsing the survey needs its own frozen list and fresh confirmation runs. [Confirmation manifest](experiments/performance/blas-claim-cases.txt) · [Saved local plan](target/benchmark-suite-verification/research-panel-plan/plan.json)
4. [ ] **Review the evidence before sharing results.** Inspect `sample-evidence.csv` and the validation failures. Use `routine-screen.csv` for exploratory findings and `familywise_verdict` in `wins-losses.csv` for headline claims. Quote absolute latency, paired speedup, and scope. Credit Metal as GPU execution only when the actual route is `gpu`. Keep raw samples, plans, library hashes, and discarded-run reasons. [Reporting rules](experiments/performance/blas-comparison.md#read-wins-and-losses)

## Follow-up experiments

- [ ] Recheck the complex FP32 norm on a second pinned OpenBLAS build if that comparison matters. The current Apple M4 VORTEXM4 build returned `1665.5819` for the 4,194,304-element fixture versus `1672.3086` from the FP64 reference. Rust matched the reference and the reporter excludes that comparison from speed claims. [Validation row](target/benchmark-suite-verification/research-panel-plan/validation/validation.tsv)
- [ ] Run the controls needed to explain the measured differences. Available controls include a clean portable-only build, a NEON-only OpenBLAS comparison, 1/2/4-worker GEMM, caller-reset and array-layout timings, and Metal prepared-RHS setup and reuse. Keep their timing scopes and builds explicit. [Control commands](experiments/performance/blas-comparison.md)
- [ ] Collect the deferred thin-SVD profile and cache/TLB hardware-counter traces after profiling resumes. Use the new measurements to decide whether FP32 complex `dotu` and `dotc` still warrant kernel changes. Earlier candidates showed inconsistent gains. [Profiling guide](experiments/performance/blas-profiling.md)
- [ ] Finish the interrupted legacy timing series if those results are still needed. Four basic, Reference CBLAS, and Reference-LAPACK runs finished, along with three full OpenBLAS runs and their sustained cases. The fourth OpenBLAS run is partial. [Earlier timing notes](target/todo-followup/README.md)
- [ ] Run the portable comparison on a physical Linux x86-64 host when one is available and authorized. The target passed a compile check. Keep Linux results scoped to the Linux machine and build. [Earlier TODO](todo.md)

## Repository and sharing

- [ ] Review and commit the benchmark changes and notes when the user asks. Local `target` validation logs, plans, and reports are ignored by Git. Preserve the selected result files with any shared report.
- [ ] Share conclusions after the timing and evidence review. Include the exact case list, `run.txt`, raw samples, validation failures, and the report with any published claims.
