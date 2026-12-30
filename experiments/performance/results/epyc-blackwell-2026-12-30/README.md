# EPYC 9554 and Blackwell comparisons

See the [progress report](../../../../progress.md) for conclusions and
the [benchmark guide](../../benchmark-suite.md) for the worker protocol.

## CPU

The revision and worker count in each filename identify a full run.
The 1t runs used CPU 80 for 1,404 core, dispatch and workflow cases. The
6t runs used CPUs 88–93 for 21 Intel cases. All used Linux x86-64, a
6.8 CPU quota, OpenBLAS 0.3.26 with system LAPACKE, exhaustive tier, one
block and a 5 ms sample floor. Providers ran sequentially. Results with
empty comparison fields have an invalid provider. Each row gives the
native route, times in microseconds per call and the ratio of OpenBLAS
time to native time. A value above one favors Rust. Small differences
in a single block can be noise.

The first sweep used the original OpenBLAS idle-thread policy. Starting
with `fa69637`, threaded Rust workers set `OPENBLAS_THREAD_TIMEOUT=4`
for validation unless explicitly overridden. OpenBLAS timing used its
usual policy throughout. Changes in threaded results across sweeps
include both scheduling and implementation effects.

[Targeted measurements](targeted.csv) compare isolated candidates against
`56f270c`. The first column identifies the commit that integrated each
change. The tail-kernel measurements include the packing change. The
other candidates were measured independently. Each used three blocks
of two rounds. GEMM used a 20 ms floor per round, rank updates and the
SVD candidate used 10 and 15 ms respectively. The two speedup columns
compare the candidate against the earlier Rust build and OpenBLAS.

[Original scaling](scaling.csv) and [corrected scaling](corrected.csv)
use the same Rust binaries and the same one-worker baseline. The latter
uses the shorter validation timeout. Timings use three blocks at 15 ms
per round. Multi-worker runs start at CPU 88 and use consecutive cores.
The eight-worker measurement exceeds the host quota.

## CUDA

[CUDA measurements](cuda.csv) use the NVIDIA RTX PRO 6000 Blackwell
Server Edition MIG 1g.24gb. Each block contains the median of nine calls
after three warm-ups. Rust and cuBLAS alternate order across six blocks.
All products use FP32, alpha one, beta zero and square row-major inputs.
NN leaves both operands as supplied. TT transposes both. Each measurement
includes staging, transfers and synchronization. Reuse excludes the
one-time B upload. CPU fallback fails the check. The comparison used
both features to run `CudaWorkspace::rust()` and `CudaWorkspace::new()`
as independent engines, with TF32 disabled. Integer inputs allowed exact
elementwise comparisons. The [standalone example](../../../../examples/cuda_rust.rs)
runs with only the `cuda-rust` feature and needs no cuBLAS.

[Final scaling](scale2.csv) uses the code at `5bf42fe`, the corrected
validation policy and two rounds per block. The eight-worker results are
quota-limited. Each series has its own single-worker denominator.

## Repeated six-worker controls

[Eight repeated cases](confirm.csv) use the same validation timeout on
both revisions. Each median covers three blocks with one timed round.
The previous binary was built from `56f270c`, the new one from `5bf42fe`.
The last column is the previous Rust time divided by the new Rust time.
The OpenBLAS comparison uses the new run's paired times. This isolates
the runner policy from the code changes, though process order, frequency
changes and shared host conditions can still affect timings.

## Repeated single-worker checks

[Changed workloads](verifiedpanel.csv) cover 91 cases in three blocks of
two rounds each, with a 15 ms sample floor. [Solve checks](solvecheck.csv)
use three blocks of one round at the same floor. Both runs compare the
final CPU code on `5bf42fe` with OpenBLAS on CPU 80. The selected cases
emphasize changed routines, so their win rates describe only those sets.

[Order 2000 reruns](near2k.csv) increase the six-worker comparison to
five blocks of five rounds per revision. Here, before and after refer to
`56f270c` and `5bf42fe`. Each revision's OpenBLAS column uses the paired
reference measurements from its own run. The same validation timeout
was applied to Rust processes for both revisions.
