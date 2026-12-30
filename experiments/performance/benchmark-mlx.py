#!/usr/bin/env python3
"""Compare MLX Metal with the fixed-weight host-to-host FP32 workflow."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
import time

MASK = (1 << 64) - 1


def values(seed, key):
    for byte in key.encode():
        seed = ((seed ^ byte) * 1099511628211) & MASK
    while True:
        seed = (seed * 6364136223846793005 + 1) & MASK
        yield ((seed >> 48) - 32768) / 32768


def run_case(args, name, mx, np, samples):
    match = re.fullmatch(r"workflow-inference-sgemm-(\d+)x(\d+)x\2-reuse(\d+)", name)
    if not match:
        raise ValueError(f"unsupported MLX workload {name}")
    rows, width, reuse = map(int, match.groups())
    data = values(args.seed, name)
    scale = 1 / math.sqrt(width)
    weights = np.fromiter((next(data) * scale for _ in range(width * width)),
                          dtype=np.float32, count=width * width).reshape(width, width)
    inputs = np.fromiter((next(data) for _ in range(reuse * rows * width)),
                         dtype=np.float32, count=reuse * rows * width).reshape(reuse, rows, width)
    stream = mx.new_stream(mx.gpu)

    def call():
        output = np.empty((reuse, rows, width), dtype=np.float32)
        with mx.stream(stream):
            b = mx.array(weights)
            for i, a in enumerate(inputs):
                result = mx.matmul(mx.array(a), b)
                mx.eval(result)
                mx.synchronize(stream)
                np.copyto(output[i], np.asarray(result))
        return output

    output = call()
    if not np.isfinite(output).all():
        raise ValueError("MLX returned a nonfinite result")
    for i in range(reuse):
        for sample in range(12):
            row = (sample * 7 + i) % rows
            col = width - 1 if sample == 0 else (sample * 337 + i * 293) % width
            want = float(np.dot(inputs[i, row].astype(np.float64), weights[:, col].astype(np.float64)))
            got = float(output[i, row, col])
            if abs(got - want) > 5e-5 * (1 + abs(want)):
                raise ValueError(f"inference entry {i},{row},{col}: got {got:e}, expected {want:e}")
    times = []
    if not args.validate_only:
        for round_index in range(1, args.rounds + 1):
            elapsed = calls = 0
            while elapsed < args.sample_ms * 1_000_000:
                start = time.perf_counter_ns()
                call()
                elapsed += time.perf_counter_ns() - start
                calls += 1
            times.append(elapsed / calls)
            samples.writerow([name, round_index, "mlx", "mlx-metal-fp32", calls,
                              elapsed / 1e9, times[-1]])
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--case-file", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--sample-ms", type=int, default=100)
    args = parser.parse_args()
    os.environ["MLX_ENABLE_TF32"] = "0"
    import mlx.core as mx
    import numpy as np
    if not mx.metal.is_available():
        raise SystemExit("MLX requires a Metal device")
    if args.probe:
        from importlib.metadata import version
        print(json.dumps({"mlx": version("mlx"), "numpy": np.__version__, "full_fp32": True,
                          "device": str(mx.gpu)}))
        return
    if args.out is None or args.case_file is None or min(args.rounds, args.sample_ms, args.threads) < 1:
        parser.error("supply a case file, output directory, and positive timing settings")
    args.out.mkdir(parents=True)
    failed = 0
    with ((args.out / "samples.csv").open("w", newline="") as raw,
          (args.out / "summary.csv").open("w", newline="") as summary,
          (args.out / "validation.tsv").open("w", newline="") as validation):
        samples, rows, violations = csv.writer(raw), csv.writer(summary), csv.writer(validation, delimiter="\t")
        samples.writerow("case round backend actual calls timed_seconds ns_per_call".split())
        rows.writerow("case backend status actual median_ns prepare_us".split())
        violations.writerow(["case", "message"])
        for name in args.case_file.read_text().splitlines():
            try:
                times = run_case(args, name, mx, np, samples)
            except (ValueError, RuntimeError) as error:
                failed += 1
                violations.writerow([name, str(error)])
                rows.writerow([name, "mlx", "invalid", "mlx-metal-fp32", "", ""])
            else:
                if times:
                    import statistics
                    rows.writerow([name, "mlx", "ok", "mlx-metal-fp32", statistics.median(times), ""])
    status = "validated" if args.validate_only else "complete"
    (args.out / "run.txt").write_text(f"status={status}\ninvalid_case_backend_pairs={failed}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
