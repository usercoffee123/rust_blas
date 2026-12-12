#!/usr/bin/env python3
"""Join Instruments signposts, CPU counters, and GPU intervals to BLAS cases."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from pathlib import Path
import shlex
import xml.etree.ElementTree as ET

BACKENDS = ("openblas", "portable", "native", "metal")
EVENTS = (
    "INST_ALL", "CORE_ACTIVE_CYCLE", "ARM_L1D_CACHE_REFILL", "L1D_CACHE_MISS_LD",
    "L1D_TLB_MISS", "L2_TLB_MISS_DATA", "MMU_TABLE_WALK_DATA",
)


def read_csv(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def records(path, schema):
    root = ET.parse(path)
    refs = {element.get("id"): element for element in root.iter() if element.get("id")}

    def resolve(element):
        if element is None:
            return None
        return refs.get(element.get("ref"), element)

    table = root.find(f"node/schema[@name='{schema}']")
    if table is None:
        raise ValueError(f"{path} has no {schema} schema")
    keys = [col.findtext("mnemonic") for col in table.findall("col")]
    # xctrace exports a shared schema once even if several tables match.
    for node in root.findall("node"):
        for row in node.findall("row"):
            yield dict(zip(keys, map(resolve, row))), resolve


def value(element):
    return (element.text or element.get("fmt") or "") if element is not None else ""


def number(element):
    return int(element.text) if element is not None and element.text else 0


def belongs(row, resolve, pid):
    process = row.get("process")
    return process is not None and value(resolve(process.find("pid"))) == pid


def intervals(out, label, pid):
    begin = {}
    result = []
    seen = set()
    for row, resolve in records(out / f"{label}-os-signpost.xml", "os-signpost"):
        if value(row["subsystem"]) != "org.blas-rust.profile" or not belongs(row, resolve, pid):
            continue
        event = value(row["event-type"])
        key = value(row["identifier"])
        ns = number(row["time"])
        identity = (key, event, ns)
        if identity in seen:
            continue
        seen.add(identity)
        if event == "Begin":
            case = value(row["message"])
            if not case.startswith(("L1-", "L2-", "L3-")):
                raise ValueError(f"{label} invalid fixture marker {case!r}")
            tid = value(resolve(row["thread"].find("tid")))
            begin[key] = (ns, case, tid)
        elif event == "End":
            start, case, tid = begin.pop(key)
            result.append((start, ns, case, tid))
    if begin:
        raise ValueError(f"{label} missing {len(begin)} end markers")
    phases = {p["case"]: p for p in read_csv(out / label / "phases.csv")}
    if set(phases) != {p[2] for p in result} or len(result) != len(phases):
        raise ValueError(f"{label}: {len(phases)} workload phases and {len(result)} traced intervals differ")
    result.sort()
    if any(left[1] > right[0] for left, right in zip(result, result[1:])):
        raise ValueError(f"{label} has overlapping benchmark intervals")
    return result, phases


def lookup(windows, starts, ns):
    index = bisect_right(starts, ns) - 1
    return windows[index] if index >= 0 and ns < windows[index][1] else None


def stack_frames(row, resolve):
    for entry in row["stack"].findall("frame"):
        frame = resolve(entry)
        binary = resolve(frame.find("binary"))
        source = frame.find("source")
        path = value(resolve(source.find("path"))) if source is not None else ""
        if "/blas_rust/" in path:
            path = path.split("/blas_rust/", 1)[1]
        line = source.get("line", "") if source is not None else ""
        name = frame.get("name", "?")
        lib = binary.get("name", "") if binary is not None else ""
        yield name, lib, path, line


def cpu(out, label, tiers, timings, counters_writer, hotspot_writer):
    pid = (out / f"{label}-pid.txt").read_text().strip()
    windows, phases = intervals(out, label, pid)
    starts = [w[0] for w in windows]
    order = {tuple(shlex.split(table.get("pmc-events", "")))
             for table in ET.parse(out / f"{label}-toc.xml").findall(".//table[@schema='counters-profile']")}
    if len(order) != 1 or not set(EVENTS) <= set(next(iter(order))):
        raise ValueError(f"{label} CPU counter events differ from the recording configuration")
    event_order = next(iter(order))
    stacks = defaultdict(Counter)
    counts = defaultdict(Counter)
    weights = defaultdict(int)
    running = Counter()
    valid_samples = Counter()

    for row, resolve in records(out / f"{label}-counters-profile.xml", "counters-profile"):
        if not belongs(row, resolve, pid):
            continue
        ns = number(row["time"])
        window = lookup(windows, starts, ns)
        if window is None:
            continue
        start, end, case, tid = window
        margin = min(2_000_000, (end - start) // 10)
        if ns < start + margin or ns >= end - margin:
            continue
        core = row["core"].get("fmt", "").partition("(")[2].rstrip(")") or "unknown"
        role = "main" if value(resolve(row["thread"].find("tid"))) == tid else "worker"
        state = value(row["thread-state"])
        weight = number(row["weight"])
        frames = list(stack_frames(row, resolve))
        if frames:
            stacks[case, role, state, "leaf"][frames[0]] += weight
            for frame in set(frames):
                stacks[case, role, state, "inclusive"][frame] += weight
            weights[case, role, state] += weight
        if role != "main" or state != "Running":
            continue
        data = row["counters-array"]
        for key in ((case, "all"), (case, core)):
            running[key] += 1
            if data.tag != "pmc-events":
                continue
            values = tuple(map(int, (data.text or "").split()))
            if len(values) != len(event_order):
                raise ValueError(f"{label} sample does not match its counter definition")
            counts[key].update(dict(zip(event_order, values)))
            valid_samples[key] += 1

    for (case, role, state, kind), entries in sorted(stacks.items()):
        total = weights[case, role, state]
        if not total:
            continue
        for rank, (frame, weight) in enumerate(entries.most_common(12), 1):
            hotspot_writer.writerow((case, label, phases[case]["actual"], role, state, kind, rank,
                                     f"{weight / 1e6:.4f}", f"{weight / total:.6f}", *frame))

    for start, end, case, _ in windows:
        phase = phases[case]
        calls = int(phase["calls"])
        elapsed = int(phase["elapsed_ns"])
        untraced = timings.get((case, label))
        margin = min(2_000_000, (end - start) // 10)
        estimated_timed_calls = calls * (end - start - 2 * margin) / elapsed
        leaf_stack = stacks[case, "main", "Running", "leaf"].most_common(1)
        leaf, leaf_weight = leaf_stack[0] if leaf_stack else (("", "", "", ""), 0)
        total = weights[case, "main", "Running"]
        blocked = weights[case, "main", "Blocked"]
        cores = ["all"] + sorted(core for (op, core) in running if op == case and core != "all")
        for core in cores:
            key = case, core
            c = counts[key]
            enough = valid_samples[key] >= 30 and c["INST_ALL"] > 0
            def ratio(num, denom):
                return f"{num / denom:.6f}" if denom else ""
            per_call = [ratio(c[event], estimated_timed_calls) if enough else "" for event in EVENTS]
            per_ki = [ratio(1000 * c[event], c["INST_ALL"]) if enough else "" for event in EVENTS[2:]]
            counters_writer.writerow((
                case, tiers.get(case, ""), label, phase["actual"], phase["validation"], core, calls,
                f"{elapsed / 1e6:.4f}", running[key], valid_samples[key],
                "sampled" if enough else "low_sample_count",
                untraced["actual"] if untraced else "",
                untraced["median_ns"] if untraced else "",
                untraced["paired_speedup_vs_openblas"] if untraced else "",
                ratio(c["INST_ALL"], c["CORE_ACTIVE_CYCLE"]) if enough else "",
                *per_call, *per_ki,
                f"{total / 1e6:.4f}", f"{blocked / 1e6:.4f}",
                f"{leaf_weight / total:.6f}" if total else "", *leaf,
            ))
    print(f"{label}: {len(windows)} signposted fixtures", flush=True)


def gpu(out, writer):
    label = "metal-gpu"
    pid = (out / f"{label}-pid.txt").read_text().strip()
    windows, phases = intervals(out, label, pid)
    starts = [w[0] for w in windows]
    groups = defaultdict(list)
    for row, resolve in records(out / f"{label}-metal-gpu-intervals.xml", "metal-gpu-intervals"):
        if not belongs(row, resolve, pid):
            continue
        ns = number(row["start"])
        window = lookup(windows, starts, ns)
        if window is None:
            continue
        _, end, case, _ = window
        group = case, value(row["channel-name"]), value(row["state"])
        groups[group].append((min(end - ns, number(row["duration"])), value(row["cmdbuffer-id"])))
    for (case, channel, state), entries in sorted(groups.items()):
        durations, buffers = zip(*entries)
        rows = len(set(buffers) - {""})
        writer.writerow((case, phases[case]["actual"], channel, state, len(entries), rows,
                         f"{sum(durations)/1e6:.6f}", phases[case]["calls"]))
    if not groups:
        raise ValueError("no GPU execution samples aligned to benchmark signposts")
    print(f"{label}: {len({g[0] for g in groups})}/{len(phases)} fixtures with GPU intervals")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="directory containing the trace exports")
    p.add_argument("--baseline", required=True, type=Path, help="full run directory containing all three tiers")
    p.add_argument("--capture", choices=(*BACKENDS, "metal-gpu"), action="append")
    p.add_argument("--prefix", default="", help="prefix for the output CSV filenames")
    args = p.parse_args()
    selected = args.capture or [*BACKENDS, "metal-gpu"]
    tiers, timings = {}, {}
    for tier in ("small", "medium", "large"):
        for row in read_csv(args.baseline / tier / "summary.csv"):
            tiers.setdefault(row["case"], tier)
            timings[row["case"], row["backend"]] = row
    def output(name):
        return (args.out / f"{args.prefix}{name}.csv").open("w")
    with output("cpu-counters") as counters, output("hotspots") as hotspots, output("metal-intervals") as metal:
        cw, hw, mw = (csv.writer(file, lineterminator="\n") for file in (counters, hotspots, metal))
        cw.writerow(("case", "first_tier", "backend", "actual", "validation", "core", "calls", "profile_ms",
                     "running_samples", "pmu_samples", "coverage", "timing_actual", "timing_ns",
                     "timing_paired_speedup", "ipc", *(event + "_sampled_per_call" for event in EVENTS),
                     *(event + "_per_1000_inst" for event in EVENTS[2:]),
                     "main_running_sample_ms", "main_blocked_sample_ms", "top_leaf_running_share",
                     "top_leaf", "top_leaf_binary", "top_leaf_source", "top_leaf_line"))
        hw.writerow(("case", "backend", "actual", "thread_role", "state", "kind", "rank", "sample_ms",
                     "share_of_state", "symbol", "binary", "source", "line"))
        mw.writerow(("case", "actual", "channel", "state", "intervals", "command_buffers",
                     "total_gpu_interval_ms", "fixture_calls"))
        for label in selected:
            if label == "metal-gpu":
                gpu(args.out, mw)
            else:
                cpu(args.out, label, tiers, timings, cw, hw)


if __name__ == "__main__":
    main()
