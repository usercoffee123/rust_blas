#!/usr/bin/env python3
"""Report independent runs of the BLAS and LAPACK comparison benchmark."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import random
from statistics import median


BACKENDS = ("openblas", "portable", "native", "metal")
FAILED = {"invalid", "failed", "unsupported", "nonconvergent", "error"}
TIMINGS = {"routine", "include-reset", "end-to-end"}
IDENTITY_FIELDS = (
    "cpu", "architecture", "os", "revision", "rustc", "rustflags", "benchmark_sha256", "seed",
    "openblas_config", "openblas_core", "openblas_sha256", "vendored_openblas_revision",
)


@dataclass(frozen=True, order=True)
class Scope:
    tier: str
    timing: str
    protocol: str
    cpu_workers: int

    def fields(self):
        return (self.tier, self.timing, self.protocol, self.cpu_workers)


SCOPE_HEADER = ("tier", "timing", "protocol", "cpu_workers")


@dataclass(frozen=True, order=True)
class Case:
    scope: Scope
    level: str
    name: str

    def fields(self):
        return (*self.scope.fields(), self.family, self.level, self.name)

    @property
    def family(self):
        if self.level in ("1", "2", "3"):
            return f"blas{self.level}"
        if self.level == "workflow":
            return "-".join(self.name.lower().split("-")[:2])
        if self.level.upper() == "LAPACK":
            # Case names start with LAPACK- followed by the typed routine.
            routine = self.name.lower().split("-")[1][1:]
            families = {
                "lapack-lu-cholesky": {"getrf", "getrs", "gesv", "potrf", "potrs", "posv"},
                "lapack-qr-least-squares": {"geqrf", "geqp3", "orgqr", "ungqr", "ormqr", "unmqr", "gels", "gelsy", "gelss"},
                "lapack-svd": {"gesvd", "gesdd"},
                "lapack-eigen-schur": {"syev", "syevd", "heev", "heevd", "geev", "gees", "ggev", "gges"},
            }
            for family, routines in families.items():
                if routine in routines:
                    return family
            return "lapack-structured-expert"
        return self.level.lower()


CASE_HEADER = (*SCOPE_HEADER, "family", "level", "case")


@dataclass(frozen=True)
class Attempt:
    status: str
    route: str
    median_ns: float | None
    rate_unit: str
    rate: str
    prepare_us: str


@dataclass
class Recording:
    path: Path
    metadata: dict
    attempts: dict
    digest: str


def read_rows(path):
    with path.open(newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if None in row or None in row.values():
                raise ValueError(f"{path}:{line} has a malformed CSV row")
            yield row


def read_recording(path):
    path = path.resolve(strict=True)
    info = (path / "run.txt").read_text()
    metadata = dict(line.split("=", 1) for line in info.splitlines() if "=" in line)
    if metadata.get("status") != "complete":
        raise ValueError(f"{path} does not record a completed timing run")
    tier = metadata.get("tier")
    if tier not in ("small", "medium", "large"):
        raise ValueError(f"{path} has an unknown tier {tier!r}")
    protocol = "scaling" if metadata.get("scaling") == "true" else "comparison"
    workers = int(metadata.get("cpu_workers_requested", metadata.get("openblas_threads", "1")))
    if workers <= 0 or int(metadata.get("openblas_threads", workers)) != workers:
        raise ValueError(f"{path} has inconsistent CPU worker limits")

    def case_for(row):
        fallback = "end-to-end" if row["level"] == "workflow" else metadata.get("timing", "include-reset")
        timing = row.get("timing", fallback)
        if timing not in TIMINGS or int(row.get("cpu_workers", workers)) != workers:
            raise ValueError(f"{path}: incompatible timing or worker metadata for {row['case']}")
        return Case(Scope(tier, timing, protocol, workers), row["level"], row["case"])

    attempts = defaultdict(dict)
    for row in read_rows(path / "summary.csv"):
        case = case_for(row)
        backend = row["backend"]
        status = row["status"]
        if backend not in BACKENDS or backend in attempts[case]:
            raise ValueError(f"{path}: unrecognized or duplicate {backend} result for {case.name}")
        latency = None
        if status == "ok":
            latency = float(row["median_ns"])
            if not math.isfinite(latency) or latency <= 0.0:
                raise ValueError(f"{path}: invalid latency for {case.name} {backend}")
        elif status not in FAILED or row["median_ns"]:
            raise ValueError(f"{path}: unrecognized status or time on failed case {case.name} {backend}")
        attempts[case][backend] = Attempt(status, row["actual"], latency, row["rate_unit"], row["rate"], row["prepare_us"])

    seen = set()
    names = set()
    for row in read_rows(path / "comparison.csv"):
        case = case_for(row)
        if case.name in names or case not in attempts:
            raise ValueError(f"{path}: duplicate case or absent summary for {case.name}")
        seen.add(case)
        names.add(case.name)
        for backend in BACKENDS:
            result = attempts[case].get(backend)
            latency = row[f"{backend}_us"]
            route = row[f"{backend}_actual"]
            if result and result.median_ns is not None:
                if not latency or not math.isclose(float(latency), result.median_ns / 1000., abs_tol=2e-6) or route != result.route:
                    raise ValueError(f"{path}: comparison and summary disagree for {case.name} {backend}")
            elif latency or (not result and route):
                raise ValueError(f"{path}: unexpected comparison result for {case.name} {backend}")
    if not seen or seen != attempts.keys() or len(seen) != int(metadata.get("case_count", len(seen))):
        raise ValueError(f"{path}: case inventory in the summary, comparison, and metadata differs")

    digest = sha256(info.encode() + b"\0" + (path / "summary.csv").read_bytes()).hexdigest()
    return Recording(path, metadata, attempts, digest)


def recordings(paths):
    output = sorted((read_recording(path) for path in paths), key=lambda run: run.path)
    if len({run.path for run in output}) != len(output) or len({run.digest for run in output}) != len(output):
        raise ValueError("duplicate input run or identical copy of an input run")
    if len(output) > 1 and any(not run.metadata.get("openblas_sha256") for run in output):
        raise ValueError("multiple input runs must identify the OpenBLAS dylib by SHA-256")
    expected = output[0].metadata
    for run in output[1:]:
        different = [key for key in IDENTITY_FIELDS if run.metadata.get(key) != expected.get(key)]
        if different:
            raise ValueError(f"{run.path} has a different measurement configuration for {', '.join(different)}")
    return output


def csv_file(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def spread(samples):
    if not samples:
        return (None,) * 5
    middle, low, high = median(samples), min(samples), max(samples)
    if len(samples) < 5:
        return middle, low, high, None, None
    rng = random.Random(20261212)
    sorted_samples = sorted(samples)
    draws = sorted(median(rng.choices(sorted_samples, k=len(samples))) for _ in range(2000))
    return middle, low, high, draws[int(0.025 * len(draws)) - 1], draws[int(0.975 * len(draws)) - 1]


def median_or_empty(values):
    return median(values) if values else None


def speedup(sample, baseline):
    if sample and baseline and sample.median_ns is not None and baseline.median_ns is not None:
        return baseline.median_ns / sample.median_ns
    return None


def observations(runs):
    for run in runs:
        for case, attempts in sorted(run.attempts.items()):
            for backend, attempt in attempts.items():
                yield (str(run.path), run.metadata.get("order_seed", ""), *case.fields(), backend,
                       attempt.status, attempt.route, attempt.median_ns,
                       speedup(attempt, attempts.get("openblas")), attempt.rate_unit, attempt.rate, attempt.prepare_us)


@dataclass(frozen=True)
class CaseSummary:
    case: Case
    backend: str
    times: list[float]
    ratios: list[float]
    missing: int
    routes: str
    failures: Counter[str]


def summarize(all_cases):
    for case, copies in sorted(all_cases.items()):
        for backend in BACKENDS:
            selected = [run[backend] for run in copies if backend in run]
            if not selected:
                continue
            times = [sample.median_ns for sample in selected if sample.median_ns is not None]
            ratios = [speedup(run.get(backend), run.get("openblas")) for run in copies]
            ratios = [ratio for ratio in ratios if ratio is not None]
            routes = "+".join(sorted({sample.route for sample in selected if sample.route}))
            failures = Counter(sample.status for sample in selected if sample.status != "ok")
            yield CaseSummary(case, backend, times, ratios, len(copies) - len(selected), routes, failures)


def case_rows(summary):
    for row in summary:
        yield (*row.case.fields(), row.backend, len(row.times), sum(row.failures.values()), row.missing, row.routes,
               ";".join(f"{status}={count}" for status, count in sorted(row.failures.items())),
               *spread(row.times), len(row.ratios), *spread(row.ratios))


def scaling_rows(summary):
    one_worker = {}
    for row in summary:
        scope = row.case.scope
        if scope.protocol == "scaling" and scope.cpu_workers == 1:
            one_worker[scope.tier, scope.timing, row.case.level, row.case.name, row.backend] = row.times
    for row in summary:
        scope = row.case.scope
        if scope.protocol != "scaling" or scope.cpu_workers == 1:
            continue
        base = one_worker.get((scope.tier, scope.timing, row.case.level, row.case.name, row.backend), [])
        ratio = median(base) / median(row.times) if base and row.times else None
        efficiency = ratio / scope.cpu_workers if ratio is not None else None
        yield (*row.case.fields(), row.backend, len(base), len(row.times), median_or_empty(base),
               median_or_empty(row.times), ratio, efficiency)


def performance_profiles(all_cases):
    families = defaultdict(list)
    for case, copies in all_cases.items():
        families[case.scope, case.family].append(copies)
    for (scope, family), cases in sorted(families.items()):
        participating = [backend for backend in BACKENDS if any(backend in run for copies in cases for run in copies)]
        by_backend = {backend: [] for backend in participating}
        eligible = 0
        for copies in cases:
            blocks = [run for run in copies if all(backend in run for backend in participating)]
            if not blocks:
                continue
            eligible += 1
            best = [min((entry.median_ns for entry in run.values() if entry.median_ns is not None), default=math.inf)
                    for run in blocks]
            for backend in participating:
                ratios = [run[backend].median_ns / fastest if run[backend].median_ns is not None else math.inf
                          for run, fastest in zip(blocks, best)]
                by_backend[backend].append(median(ratios))
        thresholds = sorted({1., *(ratio for ratios in by_backend.values() for ratio in ratios if math.isfinite(ratio))})
        for backend, ratios in by_backend.items():
            successes = sorted(ratio for ratio in ratios if math.isfinite(ratio))
            for threshold in thresholds:
                cases_within = bisect_right(successes, threshold)
                yield (*scope.fields(), family, backend, threshold, cases_within,
                       cases_within / eligible if eligible else None, eligible,
                       len(cases) - eligible, eligible - len(successes))


def markdown(runs, summary):
    text = ["# BLAS and LAPACK comparison", "", f"{len(runs)} independent timing invocations.", "",
            "| Tier | Timing | Protocol | Workers | Family | Backend | Cases | Valid runs | Failed runs | Unpaired runs | Median paired speedup |",
            "| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    groups = defaultdict(list)
    for row in summary:
        groups[row.case.scope, row.case.family, row.backend].append(row)
    for (scope, family, backend), rows in sorted(groups.items()):
        valid = sum(len(row.times) for row in rows)
        failed = sum(sum(row.failures.values()) for row in rows)
        unpaired = sum(len(row.times) - len(row.ratios) for row in rows)
        ratios = [median(row.ratios) for row in rows if row.ratios]
        ratio = f"{median(ratios):.3f}×" if ratios else "—"
        values = (*scope.fields(), family, backend, len(rows), valid, failed, unpaired, ratio)
        text.append("| " + " | ".join(map(str, values)) + " |")

    text += ["", "A process contributes one median latency per case and backend. A paired",
             "speedup divides the OpenBLAS median by the backend median from the same process.",
             "Positive ratios above 1 favor the backend. Family medians give each case one vote.",
             "Overlapping fixtures from different tiers stay in different groups.", "",
             "The CSVs report the minimum and maximum across process medians. With five or more",
             "independent samples, they also report a 95% percentile bootstrap interval for the",
             "median with 2,000 resamples. A short pilot provides descriptive results.", "",
             "Performance profiles normalize each case to the fastest valid arm in the same",
             "process. A failed attempt gets an infinite ratio. A case needs a process with all",
             "arms present to enter the profile. The CSV reports cases lacking that coverage.", "",
             "CPU scaling divides the one-worker median by the same backend's median at the",
             "higher worker limit, with the same case and timing scope. Worker limits are caps.", "",
             "## Input runs", ""]
    for run in runs:
        text.append(f"- `{run.path}` · OpenBLAS SHA-256 `{run.metadata.get('openblas_sha256') or 'unrecorded'}`")
    return "\n".join(text) + "\n"


def report(out, runs):
    all_cases = defaultdict(list)
    for run in runs:
        for case, attempts in run.attempts.items():
            all_cases[case].append(attempts)
    summary = list(summarize(all_cases))
    out.mkdir(parents=True, exist_ok=False)
    csv_file(out / "observations.csv", ("run", "order_seed", *CASE_HEADER, "backend", "status", "actual", "median_ns",
                                         "paired_speedup_vs_openblas", "rate_unit", "rate", "prepare_us"), observations(runs))
    csv_file(out / "case-results.csv", (*CASE_HEADER, "backend", "valid_runs", "failed_runs", "unselected_runs", "actual", "failure_statuses",
                                         "median_ns", "min_ns", "max_ns", "median_ns_ci95_low", "median_ns_ci95_high",
                                         "paired_runs", "median_speedup", "min_speedup", "max_speedup", "median_speedup_ci95_low", "median_speedup_ci95_high"), case_rows(summary))
    csv_file(out / "cpu-scaling.csv", (*CASE_HEADER, "backend", "one_worker_valid_runs", "valid_runs", "one_worker_ns",
                                        "median_ns", "speedup_vs_one_worker", "efficiency"), scaling_rows(summary))
    csv_file(out / "performance-profiles.csv", (*SCOPE_HEADER, "family", "backend", "ratio_to_fastest", "cases_within_ratio",
                                                 "fraction_within_ratio", "profile_cases", "cases_without_matched_arms", "failed_cases"),
             performance_profiles(all_cases))
    (out / "report.md").write_text(markdown(runs, summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="completed blas_compare result directories")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        report(args.out, recordings(args.runs))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
