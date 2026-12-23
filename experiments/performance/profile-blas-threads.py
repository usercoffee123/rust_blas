#!/usr/bin/env python3
"""Capture and summarize Instruments CPU samples from timed oneMKL fixtures."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from itertools import product
import os
from pathlib import Path
import shlex
import subprocess
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
CASES = ("L3-dgemm-2000x2000x2000-nn", "LAPACK-dgetrf-2000x2000-pivot")
EVENTS = (
    "ARM_L1D_CACHE_REFILL",
    "L1D_CACHE_MISS_LD",
    "L1D_TLB_MISS",
    "L2_TLB_MISS_DATA",
    "MMU_TABLE_WALK_DATA",
)


def capture(out, benchmark, openblas_dir, label, backend, workers, cases, ms, gpu):
    env = os.environ | {
        "DYLD_LIBRARY_PATH": str(openblas_dir),
        "BLAS_PROFILE_MARKERS": str(out / "markers.dylib"),
        "BLAS_PROFILE_START_DELAY_MS": "5000" if gpu else "3200",
        "OPENBLAS_NUM_THREADS": str(workers),
        "OPENBLAS_DEFAULT_NUM_THREADS": str(workers),
        "OMP_NUM_THREADS": str(workers),
    }
    command = [
        str(benchmark), "--threaded", "--threads", str(workers),
        "--backend", backend, "--sample-ms", str(ms), "--rounds", "1",
        "--out", str(out / f"{label}-timing"),
    ]
    for case in cases:
        command += ["--case-id", case]
    with (out / f"{label}-bench.log").open("w") as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        try:
            (out / f"{label}-pid.txt").write_text(f"{child.pid}\n")
            seconds = 13 + (len(cases) * ms + 999) // 1000
            selection = (
                ["--template", "Metal System Trace", "--instrument", "Points of Interest"] if gpu else
                ["--template", "CPU Counters", "--recording-options", str(HERE / "m4-counters.json")]
            )
            with (out / f"{label}-xctrace.log").open("w") as trace_log:
                subprocess.run(
                    ["xcrun", "xctrace", "record", *selection,
                     "--output", str(out / f"{label}.trace"), "--time-limit", f"{seconds}s",
                     "--no-prompt", "--attach", str(child.pid)],
                    check=True, timeout=seconds + 15, stdout=trace_log,
                    stderr=subprocess.STDOUT,
                )
            if child.wait(timeout=10):
                raise RuntimeError(f"Benchmark failed. See {out / f'{label}-bench.log'}")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def export_trace(out, label, gpu):
    trace = out / f"{label}.trace"
    for schema in ("toc", "os-signpost", "metal-gpu-intervals" if gpu else "counters-profile"):
        destination = out / f"{label}-{schema}.xml"
        if destination.is_file():
            continue
        selection = (["--toc"] if schema == "toc" else
                     ["--xpath", f'/trace-toc/run/data/table[@schema="{schema}"]'])
        subprocess.run(
            ["xcrun", "xctrace", "export", "--input", str(trace), *selection,
             "--output", str(destination)],
            check=True,
        )


def records(path, schema):
    root = ET.parse(path).getroot()
    refs = {element.get("id"): element for element in root.iter() if element.get("id")}

    def resolve(element):
        if element is None:
            return None
        return refs.get(element.get("ref"), element)

    table = root.find(f"node/schema[@name='{schema}']")
    if table is None:
        raise ValueError(f"{path} does not contain the {schema} schema")
    columns = [column.findtext("mnemonic") for column in table.findall("col")]
    # xctrace lists the schema once even when several rows share it.
    for node in root.findall("node"):
        for row in node.findall("row"):
            yield dict(zip(columns, map(resolve, row))), resolve


def value(element):
    return (element.text or element.get("fmt", "")) if element is not None else ""


def field(row, resolve, column, key):
    element = row.get(column)
    return value(resolve(element.find(key))) if element is not None else ""


def intervals(out, label, pid, trim=True):
    begin, windows, seen = {}, [], set()
    path = out / f"{label}-os-signpost.xml"
    for row, resolve in records(path, "os-signpost"):
        if (value(row["subsystem"]) != "org.blas-rust.profile" or
                field(row, resolve, "process", "pid") != pid):
            continue
        event = value(row["event-type"])
        key = value(row["identifier"])
        ns = int(value(row["time"]))
        sample = (key, event, ns)
        if sample in seen:
            continue
        seen.add(sample)
        if event == "Begin":
            begin[key] = (ns, value(row["message"]), field(row, resolve, "thread", "tid"))
        elif event == "End":
            start, case, thread = begin.pop(key)
            margin = min(2_000_000, (ns - start) // 10) if trim else 0
            windows.append((start + margin, ns - margin, case, thread))
    expected, calls = Counter(), Counter()
    with (out / f"{label}-timing" / "samples.csv").open() as source:
        for sample in csv.DictReader(source):
            case = sample["case"]
            count = int(sample["calls"])
            calls[case] += count
            expected[case] += 1 if sample["timing"] == "intel-100" else count
    observed = Counter(case for _, _, case, _ in windows)
    windows.sort()
    if not expected or begin or expected != observed:
        raise ValueError(f"{label} marker mismatch: observed {observed}, expected {expected}")
    if any(left[1] > right[0] for left, right in zip(windows, windows[1:])):
        raise ValueError(f"{label} has overlapping timed calls")
    return windows, calls


def leaf(row, resolve):
    stack = row["stack"]
    frame = resolve(stack.find("frame")) if stack is not None else None
    if frame is None:
        return "", "", ""
    source = resolve(frame.find("source"))
    path = value(resolve(source.find("path"))) if source is not None else ""
    line = source.get("line", "") if source is not None else ""
    marker = "/blas_rust/"
    if marker in path:
        path = path.split(marker, 1)[1]
    binary = resolve(frame.find("binary"))
    image = binary.get("name", "") if binary is not None else ""
    return frame.get("name", ""), image, f"{path}:{line}" if path else ""


def collect(out, label, report, hotspots):
    pid = (out / f"{label}-pid.txt").read_text().strip()
    windows, calls = intervals(out, label, pid)
    starts = [first for first, _, _, _ in windows]
    tables = ET.parse(out / f"{label}-toc.xml").findall(".//table[@schema='counters-profile']")
    orders = {tuple(shlex.split(table.get("pmc-events", ""))) for table in tables}
    if len(orders) != 1 or not set((*EVENTS, "INST_ALL", "CORE_ACTIVE_CYCLE")) <= set(next(iter(orders))):
        raise ValueError(f"{label} unexpected CPU counter configuration")
    order = next(iter(orders))
    running, valid = Counter(), Counter()
    threads, leaves, counts = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    seen = set()
    for row, resolve in records(out / f"{label}-counters-profile.xml", "counters-profile"):
        if field(row, resolve, "process", "pid") != pid or value(row["thread-state"]) != "Running":
            continue
        ns = int(value(row["time"]))
        index = bisect_right(starts, ns) - 1
        if index < 0 or ns >= windows[index][1]:
            continue
        _, _, case, caller = windows[index]
        thread = field(row, resolve, "thread", "tid")
        core = row["core"].get("fmt", "").partition("(")[2].rstrip(")") or "unknown"
        sample = (ns, thread, value(row["core"]))
        if sample in seen:
            continue
        seen.add(sample)
        threads[case][thread] += 1
        role = "caller" if thread == caller else "worker"
        leaves[case, role][leaf(row, resolve)] += 1
        data = row["counters-array"]
        for key in ((case, "all"), (case, core)):
            running[key] += 1
            if data is None or data.tag != "pmc-events":
                continue
            values = tuple(map(int, (data.text or "").split()))
            if len(values) != len(order):
                raise ValueError(f"{label} malformed CPU counter sample")
            counts[key].update(dict(zip(order, values)))
            valid[key] += 1

    names = sorted({name for frames in leaves.values() for name, _, _ in frames if name.startswith("_R")})
    demangled = {}
    if names:
        result = subprocess.run(["xcrun", "llvm-cxxfilt"], input="\n".join(names) + "\n",
                                check=True, text=True, capture_output=True)
        demangled = dict(zip(names, result.stdout.splitlines()))
    for case, count in sorted(calls.items()):
        if (case, "all") not in running:
            raise ValueError(f"{label} has no running samples for {case}")
        for key in sorted(k for k in running if k[0] == case):
            core = key[1]
            totals = counts[key]
            sufficient = valid[key] >= 30 and totals["INST_ALL"] > 0
            rates = [f"{1000 * totals[event] / totals['INST_ALL']:.3f}" if sufficient else ""
                     for event in EVENTS]
            ips = (f"{totals['INST_ALL'] / totals['CORE_ACTIVE_CYCLE']:.3f}"
                   if sufficient and totals["CORE_ACTIVE_CYCLE"] > 0 else "")
            tids = (sum(samples >= 5 for samples in threads[case].values())
                    if core == "all" else "")
            report.writerow([label, case, core, count, running[key], valid[key], tids, ips, *rates])
        for role in ("caller", "worker"):
            frames = leaves[case, role]
            total = sum(frames.values())
            for (name, image, source), samples in frames.most_common(6):
                if total:
                    hotspots.writerow([label, case, role, samples, f"{100 * samples / total:.1f}",
                                       demangled.get(name, name), image, source])


def metal(out, label, writer):
    pid = (out / f"{label}-pid.txt").read_text().strip()
    windows, calls = intervals(out, label, pid, trim=False)
    starts = [start for start, _, _, _ in windows]
    groups = defaultdict(set)
    path = out / f"{label}-metal-gpu-intervals.xml"
    for row, resolve in records(path, "metal-gpu-intervals"):
        if field(row, resolve, "process", "pid") != pid:
            continue
        start = int(value(row["start"]))
        index = bisect_right(starts, start) - 1
        if index < 0 or start >= windows[index][1]:
            continue
        _, finish, case, _ = windows[index]
        end = min(start + int(value(row["duration"])), finish)
        key = case, value(row["channel-name"]), value(row["state"])
        groups[key].add((start, end, value(row["cmdbuffer-id"])))
    if not groups:
        raise ValueError(f"{label} has no GPU intervals within timed calls")
    for (case, channel, state), entries in sorted(groups.items()):
        covered, previous_end = 0, 0
        buffers = set()
        for start, end, buffer in sorted(entries):
            covered += max(0, end - max(start, previous_end))
            previous_end = max(previous_end, end)
            if buffer:
                buffers.add(buffer)
        writer.writerow([label, case, channel, state, calls[case], len(entries),
                         len(buffers), f"{covered / 1e6:.3f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--benchmark", type=Path, help="blas_compare executable for new captures")
    parser.add_argument("--openblas-dir", type=Path, help="LP64 threaded dylib directory for new captures")
    parser.add_argument("--backend", action="append", choices=("openblas", "portable", "native", "metal"))
    parser.add_argument("--workers", action="append", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--ms", type=int, default=430)
    parser.add_argument("--gpu", action="store_true", help="capture Metal System Trace for Metal SGEMM")
    parser.add_argument("--summarize", action="store_true", help="summarize existing traces")
    args = parser.parse_args()
    if args.ms <= 0:
        parser.error("--ms must be positive")
    out = args.out.resolve()
    if args.gpu and args.backend and args.backend != ["metal"]:
        parser.error("--gpu supports the metal backend")
    backends = ("metal",) if args.gpu else args.backend or ("openblas", "portable", "native")
    cases = args.case_id or (("L3-sgemm-2000x2000x2000-nn",) if args.gpu else CASES)
    labels = [(f"{backend}-{workers}t", backend, workers) for workers, backend in
              product(args.workers or (1, 2, 4, 8), backends)]
    if not args.summarize:
        if not args.benchmark or not args.openblas_dir:
            parser.error("new captures require --benchmark and --openblas-dir")
        out.mkdir(parents=True, exist_ok=False)
        subprocess.run(
            ["xcrun", "clang", "-O2", "-dynamiclib", str(HERE / "blas-profile-markers.c"),
             "-o", str(out / "markers.dylib")],
            check=True,
        )
        for label, backend, workers in labels:
            print(f"Recording {label}", flush=True)
            capture(out, args.benchmark.resolve(), args.openblas_dir.resolve(),
                    label, backend, workers, cases, args.ms, args.gpu)
    for label, _, _ in labels:
        export_trace(out, label, args.gpu)

    if args.gpu:
        with (out / "metal-intervals.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["run", "case", "channel", "state", "calls", "intervals",
                             "command_buffers", "covered_ms"])
            for label, _, _ in labels:
                metal(out, label, writer)
        return

    with ((out / "cpu-counters.csv").open("w", newline="") as counter_file,
          (out / "cpu-hotspots.csv").open("w", newline="") as hotspot_file):
        report = csv.writer(counter_file)
        hotspots = csv.writer(hotspot_file)
        report.writerow(["run", "case", "core", "calls", "running_samples", "pmc_samples",
                         "tids_with_5_running_samples", "sampled_ipc",
                         *(f"{event}_per_1000_insts" for event in EVENTS)])
        hotspots.writerow(["run", "case", "role", "running_samples", "role_sample_percent",
                           "leaf_symbol", "binary", "source"])
        for label, _, _ in labels:
            collect(out, label, report, hotspots)


if __name__ == "__main__":
    main()
