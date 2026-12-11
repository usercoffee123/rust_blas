# M4 measurements for d0645d5

December 11, 2026, MacBook Air Mac16,12. Apple M4, 4P+6E, 10-core GPU, 16 GiB,
16 KiB pages, on AC. macOS 27.2.1 (26B131), rustc 1.100.0
(`0ef1bc386059596dada8fb65b50425aab2ea637a`). Bench profile optimized
with debug level 1 and no extra target CPU flags.

Vendored OpenBLAS `93a2969ea669278b463ce8c73e501ca804ed9f56`.
Its configuration reported `OpenBLAS 0.3.34.dev NO_LAPACK NO_LAPACKE
NO_AFFINITY VORTEXM4 MAX_THREADS=10`. Dylib SHA-256
`207ce390944310320ba9821437531a58c25823242a1855134df1117cc01fb3d6`.
BLIS revision `a8037cfc4330030c726efaec1ffeb1f93d468aa3`.
Reference-LAPACK revision `fe868c01fa89c2191884dbb42e18ee90ebcdd58a`.

- [Forward focus](focus-forward.csv) and [reverse focus](focus-reverse.csv)
  report one median and range from five samples per backend in each run.
  The actual backend appears in the row. Forward and reverse refer to backend order.
  These are one-worker, untraced experiments with direct output checks.
- [Metal forward](metal-forward.csv) and [Metal reverse](metal-reverse.csv)
  have seven individually timed warmed calls per backend and matched
  one-worker CPU references. Separate columns report requested and actual
  routes, bytes and preparation. `first_us` does not include device probing.
  `metal-prepared` is the native prepared kernel, not public policy dispatch.
- [Threaded forward](threaded-forward.csv) and [threaded reverse](threaded-reverse.csv)
  compare dense FP32 and FP64 at matched limits of one and four. The reverse
  order reverses thread-limit order and backend order. The forced SME rows
  are a row-sharding control, not the normal policy.
- [Stock Level 1](openblas_level1.txt), [Level 2](level2.txt), and
  [Level 3](level3.txt) use the repo harnesses as checked in, not the focused
  probe. A speed ratio expressed as Rust/OpenBLAS time above one means
  OpenBLAS was faster. Reused data and fixed order limit these as release
  gates. The scalar Level 1 rotations are not used in the win/loss count.
- [CPU profiles](pmu.csv) show sampled P-core events in a steady 4.5-second
  window, recorded separately from the latencies. `p_running_fraction` is
  the share of running sample weight from performance cores with event data.
  Instructions and walks per call are estimates from the recorded body and
  traced loop duration. Hardware event counts are not traffic bytes. Raw
  Instruments traces are not included here.
- [GPU profile](gpu-intervals.csv) summarizes process-scoped Metal System
  Trace intervals. Intervals can share a command buffer. They do not provide
  GPU cache or translation counters.

See [the performance plan](../../performance-plan.md) and the
[replay steps](../../experiments/performance/README.md).

Release verification passed 67 tests with default features and 97 with
`threading,sme2-gemm,sme2-gemv,metal` and hardware-required SME, SME2, and
Metal checks. Both counts include doctests.
