# Profiling Metal GEMM

This document records an earlier measurement suite and its original commands.
The [Intel oneMKL workload comparison](../performance/blas-comparison.md) is the current benchmark.

The benchmark compares complete synchronous calls. Use an untraced run for the
CPU/Metal crossover, then trace a single backend and shape to see where time is
spent. The trace itself can change the timing.

To compare warm calls with host cache pressure, run the same command twice,
adding `--evict-mib 64` the second time. Repeat in reverse order to check drift.
The scratch-buffer walk is outside the timed call and does not flush GPU caches.

```sh
cargo bench --bench metal_gemm --features metal,sme -- \
  --require-metal --shape 128x4096x2048 --backend metal-raw \
  --backend metal-prepared --samples 15 --sample-ms 0
```

Run these commands from the repository root on an Apple Silicon Mac with full
Xcode selected. Instruments needs permission to create its user cache and
access performance counters. Metal device detection can also fail in a sandbox.

```sh
cargo bench --bench metal_gemm --features metal,sme --no-run
# Use the exact executable path Cargo prints.
bench=PATH_TO_METAL_GEMM_EXECUTABLE
out=target/metal-profile
mkdir -p "$out"

"$bench" --shape 2048x2048x2048 --backend metal-raw --samples 1000 --require-metal \
  >"$out/workload.csv" 2>"$out/workload.log" &
pid=$!
xcrun xctrace record --template 'Metal System Trace' --time-limit 4s \
  --attach "$pid" --output "$out/gpu.trace"
wait "$pid"
xcrun xctrace export --input "$out/gpu.trace" --output "$out/gpu.xml" \
  --xpath '/trace-toc/run/data/table[@schema="metal-gpu-intervals"]'
python3 experiments/metal/summarize-trace.py gpu "$out/gpu.xml" --pid "$pid"
```

For host cache counters, start the workload again and record with the
`CPU Counters` template. Use manual counter selection in Instruments or
supply an Xcode recording-options file. On the M4, events used for the
bridge investigation included `INST_ALL`, `ARM_L1D_CACHE_REFILL`, and
`L1D_TLB_MISS`. The XML TOC specifies the event order. With `pid` set to
the new workload's process ID:

```sh
xcrun xctrace record --template 'CPU Counters' --recording-options cpu-options.json \
  --time-limit 4s --attach "$pid" --output "$out/cpu.trace"
wait "$pid"
xcrun xctrace export --input "$out/cpu.trace" --toc --output "$out/cpu-toc.xml"
xcrun xctrace export --input "$out/cpu.trace" --output "$out/cpu.xml" \
  --xpath '/trace-toc/run/data/table[@schema="counters-profile"]'
python3 experiments/metal/summarize-trace.py cpu "$out/cpu.xml" \
  --toc "$out/cpu-toc.xml" --pid "$pid" --stack try_gemm
```

The CPU summary reports sampled counter deltas and the observed leaf stack,
not exact counts per function or bytes transferred. Normalize cache events
by sampled instructions for like-for-like comparisons and separate performance
and efficiency cores. The GPU summary counts intervals, not full commands.
Several intervals can belong to one command buffer. Neither summary provides
GPU cache hit rates.

Command-buffer duration and GPU counter samples are separate measurements.
[Apple command-buffer timing](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) · [Apple GPU counter sampling](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers)

On the 10-core M4 MacBook Air, `sysctl hw.cachelinesize` reported 128-byte CPU
cache lines. `hw.perflevel0.l1dcachesize` and `hw.perflevel0.l2cachesize`
reported 128 KiB P-core L1D and 16 MiB P-cluster L2. The corresponding
`perflevel1` values were 64 KiB and 4 MiB. These capacities contextualize the
host working set. A dense 2048³ FP32 product has 48 MiB of logical matrix
data and another 48 MiB of staging space, before any row padding. Footprint
does not measure device-cache capacity or memory traffic.

In a four-second attached baseline profile at 2048³, 489 of 525 running
CPU samples under the bridge landed in buffer copy or clear routines.
That is 93% of sampled running host work, not 93% of elapsed time. The
separate GPU recording captured 323 active compute intervals from 271 command
buffers. Adding `--instrument 'Metal GPU Counters'` left the GPU counter
tables empty in that recording, so it did not yield a GPU cache-hit measurement.

In a matched 128×4096×2048 CPU profile, copy/clear leaf samples per GEMM
fell from 0.88 to 0.11 with prepared B. Sampled L1D refills per 1,000 retired
instructions fell from 25.6 to 21.1. These are sampled host events, and the
copy payload fell from 35 MiB to 3 MiB per call independently of those counts.

To check prepared RHS reuse, trace the same shape in separate processes with
`--backend metal-raw` and `--backend metal-prepared`. Use `--sample-ms 0`
so each completed sample is one call. There are also one initial and two
warmup calls per run. A 128×4096×2048 comparison completed 500 raw samples
and 2,000 prepared samples. Copy and clear leaves accounted for 441 and 229
active CPU samples, respectively, or 0.877 and 0.114 per completed call
including warmup. These sampled CPU stacks support reduced host staging.
The prepared path skips 32 MiB of B copies on this shape, taking the copied
payload from 35 MiB to 3 MiB per call, excluding C clearing and staging
padding. Payload is not measured cache or memory traffic.
