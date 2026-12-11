#!/usr/bin/env python3
"""Summarize serial M4 parity recordings without copying private trace metadata."""

import csv
import importlib.util
import shlex
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def main(output):
    script = Path(__file__).resolve().parents[1] / "metal" / "summarize-trace.py"
    spec = importlib.util.spec_from_file_location("trace_utils", script)
    trace_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace_utils)
    ratio_events = (
        "ARM_L1D_CACHE_REFILL", "L1D_CACHE_MISS_LD", "L1D_TLB_MISS",
        "L2_TLB_MISS_DATA", "MMU_TABLE_WALK_DATA",
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "recording", "backend", "p_samples", "p_running_fraction", "ipc",
        "estimated_instructions_per_call", "estimated_walks_per_call",
        *(event + "_per_1000_inst" for event in ratio_events),
        "top_running_leaf", "top_leaf_p_fraction",
    ))
    seen = 0
    for counts in sorted(output.glob("pmu-*-counters.xml")):
        prefix = counts.name.removesuffix("-counters.xml")
        with (output / f"{prefix}-workload.csv").open() as csv_file:
            workload = next(csv.DictReader(csv_file))
        # TOC contains host environment metadata. Only read the event list.
        event_sets = {
            tuple(shlex.split(table.get("pmc-events", "")))
            for table in ET.parse(output / f"{prefix}-toc.xml").findall(
                ".//table[@schema='counters-profile']"
            )
        }
        if len(event_sets) != 1 or not set(ratio_events) <= set(next(iter(event_sets))):
            raise ValueError(f"{prefix}: missing CPU counter events")
        events = next(iter(event_sets))
        pid = int((output / f"{prefix}-pid.txt").read_text())
        totals, leaves = Counter(), Counter()
        first_ns = None
        p_time = running_time = samples = 0
        for row, resolve in trace_utils.process_rows(counts, "counters-profile", pid):
            ns = int(row["time"].text)
            if first_ns is None:
                first_ns = ns
            if not 0.7e9 <= ns - first_ns <= 5.2e9:
                continue
            if row["thread-state"].get("fmt") != "Running":
                continue
            weight = int(row["weight"].text)
            running_time += weight
            if "(P Core)" not in row["core"].get("fmt", ""):
                continue
            if row["counters-array"].tag != "pmc-events":
                continue
            values = list(map(int, row["counters-array"].text.split()))
            if len(values) != len(events):
                raise ValueError(f"{prefix}: event count does not match TOC")
            totals.update(dict(zip(events, values)))
            p_time += weight
            samples += 1
            leaf = row["stack"].find("frame")
            leaves[resolve(leaf).get("name", "?") if leaf is not None else "?"] += weight
        inst = totals["INST_ALL"]
        if not inst or not p_time:
            raise ValueError(f"{prefix}: no timed-loop P-core events")
        name, weight = leaves.most_common(1)[0]
        # Estimate calls from P-core running time and an independently timed
        # repeated loop in the same traced process. This is not an exact count.
        approx_calls = p_time / (float(workload["median_us"]) * 1000)
        writer.writerow((
            prefix, workload["backend"], samples, f"{p_time / running_time:.5f}",
            f"{inst / totals['CORE_ACTIVE_CYCLE']:.3f}", round(inst / approx_calls),
            f"{totals['MMU_TABLE_WALK_DATA'] / approx_calls:.3f}",
            *(f"{totals[event] * 1000 / inst:.5f}" for event in ratio_events),
            name if not name.startswith("0x") else "unresolved native PC",
            f"{weight / p_time:.5f}",
        ))
        seen += 1
    if not seen:
        raise ValueError(f"{output}: no PMU XML exports")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
