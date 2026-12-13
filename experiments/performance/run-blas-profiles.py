#!/usr/bin/env python3
"""Record serial Instruments profiles of the existing BLAS benchmark fixtures."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BACKENDS = ("openblas", "portable", "native", "metal")


def read_csv(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def record(out, exe, marker, backend, ms, cases, cpu, seeds):
    label = backend if cpu else "metal-gpu"
    phases = out / label
    trace = out / f"{label}.trace"
    env = dict(os.environ, BLAS_PROFILE_MARKERS=str(marker), BLAS_PROFILE_START_DELAY_MS="4000",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_DEFAULT_NUM_THREADS="1")
    workload = [str(exe), "--tier", "large", "--backend", backend, "--profile-ms", str(ms),
                "--out", str(phases)]
    for flag, value in seeds.items():
        workload += [flag, value]
    for case in cases:
        workload += ["--case-id", case]
    record_args = [
        "xcrun", "xctrace", "record", "--template", "CPU Counters" if cpu else "Metal System Trace",
        "--output", str(trace), "--time-limit", "5m", "--no-prompt",
    ]
    if cpu:
        record_args += ["--recording-options", str(HERE / "m4-counters.json")]
    else:
        record_args += ["--instrument", "Points of Interest"]
    if trace.exists() or phases.exists():
        raise FileExistsError(f"choose a new capture directory for {label}")
    print(f"Recording {label}", flush=True)
    with (out / f"{label}-workload.log").open("w") as workload_log:
        work = subprocess.Popen(workload, env=env, stdout=workload_log, stderr=subprocess.STDOUT)
        (out / f"{label}-pid.txt").write_text(f"{work.pid}\n")
        try:
            with (out / f"{label}-record.log").open("w") as record_log:
                capture = subprocess.run(record_args + ["--attach", str(work.pid)],
                                         stdout=record_log, stderr=subprocess.STDOUT, timeout=330)
            if capture.returncode or work.wait(timeout=10):
                raise RuntimeError(f"{label} failed. Read the workload and Instruments logs in {out}")
        finally:
            if work.poll() is None:
                work.terminate()
                work.wait()
    phase_rows = read_csv(phases / "phases.csv")
    print(f"Exporting {label} ({len(phase_rows)} completed fixture phases)", flush=True)
    with (out / f"{label}-toc.xml").open("w") as output:
        subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), "--toc"],
                       stdout=output, check=True)
    schemas = ("os-signpost", "counters-profile" if cpu else "metal-gpu-intervals")
    for schema in schemas:
        with (out / f"{label}-{schema}.xml").open("w") as output:
            subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace),
                            "--xpath", f"/trace-toc/run/data/table[@schema='{schema}']"],
                           stdout=output, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="directory containing build.jsonl and markers.dylib")
    p.add_argument("--baseline", type=Path, required=True, help="Large comparison.csv from the uninstrumented suite")
    p.add_argument("--ms", type=int, default=350, help="minimum marked duration for each fixture")
    p.add_argument("--capture", choices=(*BACKENDS, "metal-gpu"), action="append",
                   help="record only the named captures")
    args = p.parse_args()
    out = args.out.resolve()
    with (out / "build.jsonl").open() as source:
        exe = next(Path(row["executable"]) for row in map(json.loads, source)
                   if row.get("executable") and row.get("target", {}).get("name") == "blas_compare")
    baseline = [row for row in read_csv(args.baseline) if row["level"] in ("1", "2", "3")]
    if not baseline:
        raise ValueError("baseline contains no BLAS fixture results")
    metadata = args.baseline.with_name("run.txt")
    seeds = {}
    if metadata.is_file():
        settings = dict(line.split("=", 1) for line in metadata.read_text().splitlines() if "=" in line)
        if "seed" in settings:
            seeds["--seed"] = settings["seed"]
            seeds["--order-seed"] = settings.get("order_seed", settings["seed"])
    captures = args.capture or [*BACKENDS, "metal-gpu"]
    for label in captures:
        cpu = label != "metal-gpu"
        expected = {r["case"] for r in baseline if cpu or r["metal_actual"] == "gpu"}
        if not expected:
            raise ValueError(f"baseline contains no fixtures for {label}; select CPU captures with --capture")
        record(out, exe, out / "markers.dylib", label if cpu else "metal", args.ms, sorted(expected), cpu, seeds)
        actual = {r["case"] for r in read_csv(out / label / "phases.csv")}
        if actual != expected:
            raise RuntimeError(f"{label} fixture coverage differs, missing {expected-actual}, extra {actual-expected}")


if __name__ == "__main__":
    main()
