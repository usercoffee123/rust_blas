#!/usr/bin/env python3
"""Summarize process-scoped Metal intervals or CPU samples from xctrace XML."""

import argparse
import csv
import shlex
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict


def process_rows(path, kind, pid):
    pid = str(pid)
    for node in ET.parse(path).findall("node"):
        schema = node.find(f"schema[@name='{kind}']")
        if schema is None:
            continue
        columns = [col.findtext("mnemonic") for col in schema.findall("col")]
        refs = {e.get("id"): e for e in node.iter() if e.get("id")}

        def resolve(element):
            return refs.get(element.get("ref"), element)

        for row in node.findall("row"):
            fields = dict(zip(columns, map(resolve, row)))
            process = fields["process"].find("pid")
            if process is not None and resolve(process).text == pid:
                yield fields, resolve


def gpu_summary(args, writer):
    groups = defaultdict(list)
    for row, _ in process_rows(args.xml, "metal-gpu-intervals", args.pid):
        key = (row["channel-name"].text, row["state"].text)
        groups[key].append((int(row["duration"].text), row["cmdbuffer-id"].text))
    if not groups:
        raise SystemExit("No Metal GPU intervals for that PID")
    writer.writerow(
        ("channel", "state", "intervals", "command_buffers", "median_interval_ms")
    )
    for key, records in sorted(groups.items()):
        durations, commands = zip(*records)
        count = len(set(commands) - {None})
        writer.writerow((*key, len(records), count, f"{statistics.median(durations) / 1e6:.3f}"))


def cpu_summary(args, writer):
    # CPU event sets are defined per recording. Never guess the order.
    event_sets = {
        tuple(shlex.split(t.get("pmc-events", "")))
        for t in ET.parse(args.toc).findall(".//table[@schema='counters-profile']")
    }
    events = next(iter(event_sets)) if len(event_sets) == 1 else ()
    if not events:
        raise SystemExit("Need a trace with one nonempty CPU counter event set")
    groups = {}
    for row, resolve in process_rows(args.xml, "counters-profile", args.pid):
        if row["thread-state"].get("fmt") != "Running":
            continue
        stack = [resolve(f).get("name", "?") for f in row["stack"].findall("frame")]
        if args.stack and not any(args.stack in name for name in stack):
            continue
        core = row["core"].get("fmt", "?").split("(", 1)[-1].rstrip(")")
        key = (core, stack[0] if stack else "?")
        record = groups.setdefault(key, [0] * (2 + len(events)))
        record[0] += 1
        data = row["counters-array"]
        if data.tag != "pmc-events":
            continue
        values = list(map(int, (data.text or "").split()))
        if len(values) != len(events):
            raise SystemExit("CPU counter sample does not match the TOC event set")
        record[1] += 1
        for index, value in enumerate(values, start=2):
            record[index] += value
    if not groups:
        raise SystemExit("No running CPU samples for that PID and stack filter")
    writer.writerow(("core_type", "leaf", "running_samples", "pmu_samples", *events))
    for key, counts in sorted(groups.items(), key=lambda record: (-record[1][0], record[0])):
        writer.writerow((*key, *counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="kind", required=True)
    for kind, summarize in (("gpu", gpu_summary), ("cpu", cpu_summary)):
        subparser = subparsers.add_parser(kind)
        subparser.add_argument("xml", help="XML table export")
        subparser.add_argument("--pid", type=int, required=True, help="traced process ID")
        subparser.set_defaults(summarize=summarize)
        if kind == "cpu":
            subparser.add_argument("--toc", required=True, help="XML table of contents from the same trace")
            subparser.add_argument("--stack", help="only include stacks containing this function substring")
    args = parser.parse_args()
    args.summarize(args, csv.writer(sys.stdout))


if __name__ == "__main__":
    main()
