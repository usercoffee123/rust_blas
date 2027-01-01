#!/usr/bin/env python3
"""Matched, time-budgeted single-host Rust and OpenBLAS comparisons."""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SUITE = runpy.run_path(str(HERE / "run-benchmark-suite.py"))
ROOT = SUITE["REPO"]
LEVELS = ("1", "2", "3", "LAPACK")
SECONDS = {"small": 600, "medium": 1800, "large": 3600}
SEEDS = (8241, 8241 ^ (1 << 32))
FEATURES = ["openblas-bench", "ndarray", "threading"]

MIXED_DOT = ["L1-dsdot-256-inc2", "L1-dsdot-4096-inc-2"]
MEDIUM = """
L1-ddot-4096-inc16 L1-daxpy-65539-inc-2-reset L1-zdotc-4096-inc-1
L2-dgemv-257x253-n-inc2-pad3-scaled L2-dgemv-1025x513-t-inc-2-pad3-scaled
L2-zgemv-1025x513-h-inc-2-pad3-scaled L2-dtrsv-513-t-reset
L3-sgemm-1024x1024x1024-nn L3-dgemm-1024x1024x1024-nn
L3-sgemm-2048x64x2048-nn L3-dsyrk-512x512
L3-dgemm-511x511x511-tt L3-dgemm-513x513x513-tt
LAPACK-dgetrf-1024x1024-pivot LAPACK-dpotrf-1024x1024-cond2
LAPACK-dgeqrf-1024x1024
""".split()
LARGE = """
L1-daxpy-131072-inc1-rotate4-reset L1-dnrm2-131072-inc1-rotate4
L1-ddot-8388608-inc1 L1-saxpy-8388608-inc1-reset
L2-dgemv-1024x1024-n-rotate8 L2-dgemv-1024x1024-t-rotate8
L2-dgbmv-1024-bw128 L2-dtpsv-1024-t-lower-unit-reset
L3-sgemm-2048x2048x2048-nn L3-dgemm-2048x2048x2048-nn
L3-cgemm-512x512x512-nn L3-zgemm-512x512x512-nn
LAPACK-dgetrf-2048x2048-pivot LAPACK-dpotrf-2048x2048-cond2
LAPACK-dgeqrf-4096x256
""".split()


def select(catalog, profile):
    """Cover every routine/precision, then add fixed, increasingly large anchors."""
    groups = defaultdict(list)
    by_id = {}
    for c in catalog:
        if c["level"] in LEVELS and c["protocol"] == "routine":
            groups[c["level"], c["routine"], c["precision"]].append(c)
            by_id[c["case"]] = c
    ids = set((HERE / "cpu-baseline.txt").read_text().split())
    ids.update(MIXED_DOT)
    for group in groups.values():
        first = min(group, key=lambda c: ("-vs-" in c["case"], c["peak_bytes"], c["case"]))
        ids.add(first["case"])
    if profile != "small":
        ids.update(MEDIUM)
    if profile == "large":
        ids.update(LARGE)
    missing = ids - by_id.keys()
    if missing:
        raise ValueError(f"Missing benchmark cases: {sorted(missing)}")
    return [by_id[name] for name in sorted(ids)]


def schedule(profile):
    caps = [1] if profile == "small" else [1, 2, 4, 8, 16]
    budget = SECONDS[profile] // (len(caps) * len(SEEDS))
    jobs = []
    for block, seed in enumerate(SEEDS, 1):
        for cap in caps if block == 1 else reversed(caps):
            for level, weight in zip(LEVELS, (15, 20, 30, 35)):
                jobs.append(dict(block=block, order_seed=seed, cap=cap, level=level,
                                 seconds=budget * weight // 100))
    return jobs


def cpu_limit():
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.is_file():
        value, period = quota.read_text().split()
        if value != "max":
            return min(count, int(value) / int(period))
    return count


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path, delimiter=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def collect(path, job, ids, hashes, validate, returncode):
    meta = dict(line.split("=", 1) for line in (path / "run.txt").read_text().splitlines()
                if "=" in line)
    cap = str(job["cap"])
    invalid = read_rows(path / "validation.tsv", "\t")
    expected = dict(status="validated" if validate else "complete", case_count=str(len(ids)),
                    cpu_sweep="true", compiled_threading="true", cpu_workers_requested=cap,
                    openblas_threads=cap, timing="routine", rounds="3",
                    invalid_case_backend_pairs=str(len(invalid)), **hashes)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{path}: expected {key}={value}, got {meta.get(key)}")
    if returncode != int(bool(invalid)):
        raise ValueError(f"{path}: unexpected exit status {returncode}")
    failures = {(row["case"], row["backend"]) for row in invalid}
    routes = {"portable": "portable",
              "openblas": "openblas-lapacke" if job["level"] == "LAPACK" else "openblas"}
    pairs = {(case, backend) for case in ids for backend in routes}
    if not failures <= pairs or set((path / "cases.txt").read_text().splitlines()) != set(ids):
        raise ValueError(f"{path}: case list mismatch")
    if validate:
        return {}, failures
    samples = defaultdict(dict)
    for row in read_rows(path / "samples.csv"):
        key = row["case"], row["backend"]
        r = int(row["round"])
        ns = float(row["ns_per_call"])
        elapsed = float(row["timed_seconds"])
        if (key not in pairs or row["actual"] != routes[key[1]] or row["cpu_workers"] != cap
                or row["timing"] != "routine" or r in samples[key] or int(row["calls"]) < 1
                or not math.isfinite(ns) or ns <= 0 or not math.isfinite(elapsed) or elapsed <= 0):
            raise ValueError(f"{path}: invalid sample {row}")
        samples[key][r] = (ns, elapsed)
    if set(samples) != pairs - failures or any(set(v) != {1, 2, 3} for v in samples.values()):
        raise ValueError(f"{path}: incomplete or unexpected rounds")
    return {k: (median(t for t, _ in v.values()), min(s for _, s in v.values()))
            for k, v in samples.items()}, failures


def report(out, cases, caps, times):
    comparisons, grouped = [], defaultdict(list)
    for cap in caps:
        for c in cases:
            name = c["case"]
            blocks = []
            for block in (1, 2):
                keys = [(block, n, name, p) for n in (cap, 1) for p in ("portable", "openblas")]
                if all(k in times for k in keys):
                    (rust, rt), (ob, ot), (r1, _), (o1, _) = [times[k] for k in keys]
                    blocks.append((rust, ob, ob / rust, r1 / rust, o1 / ob, min(rt, ot)))
            row = dict(cap=cap, level=c["level"], routine=c["routine"], case=name,
                       status="ok" if len(blocks) == 2 else "excluded")
            if len(blocks) == 2:
                rust, ob, ratios, rs, ospeed, samples = zip(*blocks)
                row.update(rust_us=median(rust)/1000, openblas_us=median(ob)/1000,
                           rust_vs_openblas=median(ratios), min_ratio=min(ratios), max_ratio=max(ratios),
                           rust_speedup=median(rs), openblas_speedup=median(ospeed),
                           shortest_sample_ms=1000*min(samples))
                grouped[cap, c["level"], c["routine"]].append(median(ratios))
            comparisons.append(row)
    # Excluded cases remain visible even if the first case failed.
    fields = list(dict.fromkeys(field for row in comparisons for field in row))
    write_csv(out / "comparison.csv", [{key: row.get(key, "") for key in fields} for row in comparisons])
    summary = []
    for cap in caps:
        for level in LEVELS:
            ratios = [median(v) for (n, l, _), v in grouped.items() if n == cap and l == level]
            rows = [r for r in comparisons if r["cap"] == cap and r["level"] == level]
            summary.append(dict(cap=cap, level=level, families=len(ratios), cases=len(rows),
                                excluded=sum(r["status"] != "ok" for r in rows),
                                under_10ms=sum(r.get("shortest_sample_ms", 10) < 10 for r in rows),
                                median_family_ratio=round(median(ratios), 5) if ratios else ""))
    write_csv(out / "summary.csv", summary)
    print((out / "summary.csv").read_text(), end="")


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    worker = SUITE["build"]("blas_suite", FEATURES, out)
    catalog = SUITE["load_catalog"](worker, ["--tier", "large"], "core")
    cases = select(catalog, args.profile)
    jobs = schedule(args.profile)
    if args.validate_only:
        jobs = [job for job in jobs if job["block"] == 1]
    if args.check:
        for job in jobs:
            job["seconds"] = 1
    caps = sorted({job["cap"] for job in jobs})
    limit = cpu_limit()
    warnings = []
    if limit and max(caps) > limit:
        warnings.append(f"CPU ceiling {limit:g}. Higher caps are oversubscribed or quota constrained.")
    for warning in warnings:
        print("WARNING:", warning, flush=True)
    ids = {level: [c["case"] for c in cases if c["level"] == level] for level in LEVELS}
    for level, names in ids.items():
        (out / f"{level}.txt").write_text("".join(name + "\n" for name in names))
    write_csv(out / "cases.csv", cases)
    hashes = {"benchmark_sha256": SUITE["digest"](worker)}
    plan = dict(profile=args.profile, features=FEATURES, caps=caps, jobs=jobs, warnings=warnings,
                mode="validation" if args.validate_only else "check" if args.check else "measurement",
                cases_sha256=SUITE["digest"](out / "cases.csv"), cpu_ceiling=limit,
                rounds=3, seed=20261212, hashes=hashes, rustflags=os.environ.get("RUSTFLAGS"))
    plan_file = out / "plan.json"
    plan_file.write_text(json.dumps(plan, indent=2) + "\n")
    budget = 0 if args.validate_only else sum(j["seconds"] for j in jobs)
    print(f"{args.profile}: {len(cases)} cases, caps {caps}, {budget}s timed budget", flush=True)
    if args.plan:
        return 0
    legacy = SUITE["LEGACY"]
    image = os.environ.get("BLAS_COMPARE_CBLAS_LIBRARY")
    if image and not args.openblas_dir:
        library = Path(image).resolve(strict=True)
    else:
        directory = legacy["resolve_openblas"](argparse.Namespace(
            threads=max(caps), openblas_dir=args.openblas_dir))
        library = legacy["shared_library"](directory).resolve(strict=True)
    hashes["openblas_sha256"] = SUITE["digest"](library)
    plan["library"] = str(library)
    plan_file.write_text(json.dumps(plan, indent=2) + "\n")
    # Test the largest pool before spending time at lower caps.
    def environment(cap):
        env = SUITE["provider_environment"]("openblas", cap, {"openblas": library})
        env.update(BLAS_COMPARE_OPENBLAS_SHA256=hashes["openblas_sha256"],
                   OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
        return env

    common = [str(worker), "--tier", "large", "--cpu-sweep", "--backend", "openblas",
              "--backend", "portable", "--rounds", "3", "--seed", str(plan["seed"])]
    subprocess.run([*common, "--threads", str(max(caps)), "--validate-only",
                    "--case-id", "L3-dgemm-32x32x32-nn", "--out", str(out / "preflight")],
                   cwd=ROOT, env=environment(max(caps)), check=True)
    times = {}
    failed = []
    started = time.monotonic()
    for i, job in enumerate(jobs, 1):
        cap, level, block = job["cap"], job["level"], job["block"]
        tag = f"block{block}-t{cap}-{level}"
        path = out / tag
        env = environment(cap)
        cmd = [*common, "--threads", str(cap), "--case-file", str(out / f"{level}.txt"),
               "--seconds", str(job["seconds"]), "--order-seed", str(job["order_seed"]),
               "--out", str(path)]
        if args.validate_only:
            cmd.append("--validate-only")
        print(f"[{i}/{len(jobs)}] {tag} ({len(ids[level])} cases)", flush=True)
        log = out / f"{tag}.log"
        with log.open("w") as stream:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if not (path / "run.txt").exists() or result.returncode not in (0, 1):
            raise ValueError(f"{tag} failed. See {log}\n{log.read_text()[-800:]}")
        samples, failures = collect(path, job, ids[level], hashes, args.validate_only, result.returncode)
        times.update({(block, cap, *key): value for key, value in samples.items()})
        for case, provider in sorted(failures):
            failed.append(dict(job=tag, case=case, backend=provider))
    elapsed = time.monotonic() - started
    if failed:
        write_csv(out / "failures.csv", failed)
        print(f"{len(failed)} failed validations excluded. See {out / 'failures.csv'}", file=sys.stderr)
    if not args.validate_only:
        if args.check:
            print("Timing check only. These short samples are unsuitable for performance claims.")
        report(out, cases, caps, times)
    (out / "result.json").write_text(json.dumps(dict(
        mode=plan["mode"], elapsed_seconds=elapsed, failed_validations=len(failed),
        warnings=warnings), indent=2) + "\n")
    print(f"{elapsed:.1f}s elapsed after setup. Results: {out}")
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=SECONDS)
    parser.add_argument("--out", type=Path, help="new directory for plans, samples and summaries")
    parser.add_argument("--openblas-dir", type=Path, help="LP64 OpenBLAS library directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="build and write plan without loading OpenBLAS")
    mode.add_argument("--validate-only", action="store_true", help="validate each case at every cap")
    mode.add_argument("--check", action="store_true", help="short end-to-end test, no performance claims")
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "target" / f"cpu-{args.profile}-{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        return run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
