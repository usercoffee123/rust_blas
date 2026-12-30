#!/usr/bin/env python3
"""Rank native Rust losses against OpenBLAS for one or more v2 benchmark runs.

Run from the repository root, for example
    python3 experiments/performance/rank-benchmark-losses.py target/benchmarks/run --top 10

Each input directory must contain plan.json and observations.csv. Results stay
separate across runs. Only cases paired in every planned block count. Rankings
are descriptive, with no claim of statistical significance.
"""

import argparse
import csv
from pathlib import Path
import runpy
from statistics import median


REPORT = runpy.run_path(str(Path(__file__).with_name("report-benchmark-suite.py")))


def analyze(plan, observations):
    if plan.baseline != "openblas" or "native" not in plan.providers:
        raise ValueError("expected native provider and OpenBLAS baseline")

    cases, _, _ = REPORT["summarize"](plan, observations)
    invalid = {row["case"] for row in cases
               if row["provider"] in ("native", "openblas") and row["invalid_blocks"]}
    results = []
    for row in cases:
        if row["provider"] != "native" or row["paired_blocks"] != plan.repeats:
            continue
        name = row["case"]
        # Subtract within a block before aggregating, just as the report
        # forms speedup ratios within a block before taking their median.
        gaps = [observations[i, name, "native"].median_ns
                - observations[i, name, "openblas"].median_ns
                for i in range(1, plan.repeats + 1)]
        results.append((name, row["median_speedup"], median(gaps) / 1000))

    speedups = [speedup for _, speedup, _ in results]
    losses = [item for item in results if item[1] < 1]
    return {
        "cases": len(plan.cases),
        "valid": len(results),
        "invalid": sorted(invalid),
        "other_exclusions": len(plan.cases) - len(invalid) - len(results),
        "wins": sum(value > 1 for value in speedups),
        "wins_5pct": sum(value > 1.05 for value in speedups),
        "ties": sum(value == 1 for value in speedups),
        "speedup": median(speedups) if results else None,
        "absolute": sorted(losses, key=lambda item: (-item[2], item[0])),
        "relative": sorted(losses, key=lambda item: (item[1], item[0])),
    }


def render(stats, top):
    speedup = stats["speedup"]
    ratio = f"{speedup:.3f}x" if speedup is not None else "n/a"
    lines = [
        f"{stats['valid']} of {stats['cases']} complete pairs, "
        f"{len(stats['invalid'])} invalid cases, {stats['other_exclusions']} other exclusions",
        f"Native wins {stats['wins']}, wins above 1.05x {stats['wins_5pct']}, "
        f"ties {stats['ties']}, losses {len(stats['absolute'])}, median speedup {ratio}",
    ]
    if stats["invalid"]:
        lines.append("Invalid cases  " + ", ".join(stats["invalid"]))
    for key, title in (("absolute", "Largest extra time"), ("relative", "Largest slowdown")):
        lines.append(f"{title}  [native minus OpenBLAS in us, inverse paired speedup]")
        for name, speedup, gap in stats[key][:top]:
            lines.append(f"  {gap:12.4f}  {1 / speedup:8.3f}x  {name}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--top", type=int, default=10, help="number of losses per ranking")
    args = parser.parse_args()
    if args.top < 0:
        parser.error("--top must be nonnegative")
    for run in args.runs:
        try:
            plan = REPORT["read_plan"](run / "plan.json")
            observations = REPORT["read_observations"](run / "observations.csv", plan)
            print(run)
            print(render(analyze(plan, observations), args.top))
        except (OSError, ValueError, csv.Error) as error:
            parser.error(f"{run} — {error}")


if __name__ == "__main__":
    main()
