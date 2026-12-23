#!/usr/bin/env python3
"""Report independent runs of the BLAS and LAPACK comparison benchmark."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


BACKENDS = ("openblas", "portable", "native", "metal")
ROUTES = {
    "openblas": {"openblas", "openblas-lapacke"},
    "portable": {"portable"},
    "native": {"portable", "sme", "portable+sme", "mixed"},
    "metal": {"portable", "sme", "portable+sme", "gpu", "mixed"},
}
FAILED = {"invalid", "failed", "unsupported", "nonconvergent", "error"}
INTEL_WORKLOAD = "onemkl-2026.2"
INTEL_EXAMPLE = "L3-sgemm-2048x2048x4096-nn-beta1-reset"
INTEL_TIMING = "intel-100"
TIMINGS = {"routine", "include-reset", "end-to-end", INTEL_TIMING}
TIER_ROUNDS = {"small": 5, "medium": 7, "large": 9}
CASE_LEVELS = {"L1": "1", "L2": "2", "L3": "3", "LAPACK": "LAPACK", "workflow": "workflow"}
VALIDATION_HEADER = ("case", "backend", "actual", "input_variant", "output_index", "actual_value", "reference_value")
IDENTITY_FIELDS = (
    "cpu", "hardware_model", "architecture", "os", "revision", "rustc", "rustflags", "encoded_rustflags", "benchmark_sha256", "seed",
    "openblas_config", "openblas_core", "openblas_sha256", "vendored_openblas_revision",
    "compiled_sme", "compiled_sme2_gemv", "compiled_sme2_gemm", "compiled_metal", "compiled_threading",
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
    rounds: int
    min_ns: float | None
    max_ns: float | None


@dataclass
class Recording:
    path: Path
    metadata: dict
    attempts: dict
    digest: str
    evidence: list[tuple]


@dataclass(frozen=True)
class Plan:
    path: Path
    digest: str
    arguments: list[str]
    cases: frozenset[str]
    backends: frozenset[str]
    repeats: int
    first_order_seed: int
    margin: float
    metadata: dict[str, str]
    explicit_rounds: bool

    def confirmation_blockers(self):
        blockers = set()
        if self.metadata["sample_ms"] == "0":
            blockers.add("adaptive-sampling")
        if not self.explicit_rounds:
            blockers.add("no-planned-round-count")
        if int(self.metadata["rounds"]) < 3:
            blockers.add("fewer-than-three-rounds")
        if self.repeats < 6:
            blockers.add("fewer-than-six-planned-runs")
        if self.metadata["scaling"] == "true":
            blockers.add("scaling-study")
        return blockers


def read_plan(path):
    contents = path.read_bytes()
    plan = json.loads(contents)
    if not isinstance(plan, dict):
        raise ValueError(f"{path}: expected a plan object")
    arguments = plan["arguments"]
    cases = plan["cases"]
    if not isinstance(arguments, list) or any(not isinstance(value, str) for value in arguments):
        raise ValueError(f"{path}: expected a list of benchmark arguments")
    if (not isinstance(cases, list) or not cases
            or any(not isinstance(case, str) or "-" not in case or case.partition("-")[0] not in CASE_LEVELS for case in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError(f"{path}: expected unique recognized case IDs")

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--tier", required=False, choices=TIER_ROUNDS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--timing", choices=("routine", "include-reset"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--backend", choices=BACKENDS, action="append", default=[])
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--seconds", type=int)
    sampling.add_argument("--sample-ms", type=int, default=0)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--scaling", action="store_true")
    parser.add_argument("--threaded", action="store_true")
    parser.add_argument("--all-sizes", action="store_true")
    try:
        options, extra = parser.parse_known_args(arguments)
    except argparse.ArgumentError as error:
        raise ValueError(f"{path}: {error}") from error
    flags = [argument for argument in arguments if argument.startswith("--") and argument != "--backend"]
    intel = plan.get("workload") == INTEL_WORKLOAD
    if "workload" in plan and not intel:
        raise ValueError(f"{path}: unknown workload")
    if intel:
        if options.tier or options.timing or options.seconds is not None or not options.sample_ms or not options.rounds:
            raise ValueError(f"{path}: invalid Intel workload sampling options")
    elif not options.tier or not options.timing or options.all_sizes or options.threaded:
        raise ValueError(f"{path}: invalid archived sampling options")
    if (extra or len(set(flags)) != len(flags)
            or options.seed is None or not 0 <= options.seed < 2**64 or not options.threads or options.threads < 0
            or options.sample_ms < 0 or ("--sample-ms" in flags and options.sample_ms == 0)
            or (options.seconds is not None and options.seconds < 1)
            or (options.rounds is not None and options.rounds < 1)
            or (options.scaling and options.threaded)
            or (options.threads > 1 and not (options.scaling or options.threaded))):
        raise ValueError(f"{path}: invalid or incomplete planned benchmark arguments")
    backends = frozenset(options.backend)
    if len(backends) < 2 or len(backends) != len(options.backend) or "openblas" not in backends:
        raise ValueError(f"{path}: expected OpenBLAS and at least one distinct Rust backend")

    repeats = plan["repeats"]
    order_seed = plan["first_order_seed"]
    margin = plan["margin_percent"]
    if (type(repeats) is not int or not 1 <= repeats <= 2**64 or type(order_seed) is not int or not 0 <= order_seed < 2**64
            or type(margin) not in (int, float) or not 0 <= margin < 100):
        raise ValueError(f"{path}: invalid repeat count, order seed, or margin")
    rounds = TIER_ROUNDS[options.tier] if options.rounds is None else options.rounds
    expected = {
        "tier": "large" if intel else options.tier, "seed": str(options.seed),
        "timing": "routine" if intel else options.timing, "case_count": str(len(cases)),
        "cpu_workers_requested": str(options.threads), "openblas_threads": str(options.threads),
        "scaling": str(options.scaling or options.threaded).lower(), "sample_ms": str(options.sample_ms), "rounds": str(rounds),
        "workflow_rounds": str(min(5, rounds) if options.rounds is None else rounds),
    }
    if intel:
        expected.update(workload=INTEL_WORKLOAD, all_sizes=str(options.all_sizes).lower(),
                        intel_warmup_calls="1", intel_timed_calls="100")
    if options.threaded:
        expected["threaded_workspaces"] = "true"
    for field in ("benchmark_sha256", "openblas_sha256"):
        digest = plan[field]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{path}: invalid planned {field}")
        expected[field] = digest
    for field in ("revision", "rustc"):
        if plan.get(field):
            if not isinstance(plan[field], str):
                raise ValueError(f"{path}: invalid planned {field}")
            expected[field] = plan[field]
    return Plan(path, sha256(contents).hexdigest(), arguments, frozenset(cases), backends, repeats,
                order_seed, margin / 100, expected, options.rounds is not None)


def read_rows(path, delimiter=",", header=None):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if header is not None and reader.fieldnames != list(header):
            raise ValueError(f"{path}: unexpected CSV header")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"{path}:{line} has a malformed CSV row")
            yield row


def verify_samples(path, attempts, floor, strict=False):
    cases = {case.name: case for case in attempts}
    samples = defaultdict(dict)
    for row in read_rows(path / "samples.csv"):
        case = cases[row["case"]]
        backend = row["backend"]
        attempt = attempts[case].get(backend)
        group = samples[case, backend]
        index = int(row["round"])
        calls, seconds, ns = int(row["calls"]), float(row["timed_seconds"]), float(row["ns_per_call"])
        intel_example = case.scope.timing == INTEL_TIMING
        if (not attempt or attempt.status != "ok" or index in group or calls < 1 or seconds <= 0 or ns < 0
                or not math.isclose(ns, seconds * 1e9 / calls, rel_tol=0., abs_tol=0.00051)
                or row.get("timing", case.scope.timing) != case.scope.timing
                or int(row.get("cpu_workers", case.scope.cpu_workers)) != case.scope.cpu_workers
                or (calls != 100 if intel_example else seconds + 1e-9 < floor)):
            raise ValueError(f"{path}: invalid raw sample for {case.name} {backend}, round {index}")
        if strict:
            wall_seconds = float(row["wall_seconds"])
            if (row["actual"] not in ROUTES[backend] or row["timing"] != case.scope.timing
                    or int(row["cpu_workers"]) != case.scope.cpu_workers
                    or not math.isfinite(wall_seconds) or wall_seconds < 0 or wall_seconds + 0.5e-6 < seconds):
                raise ValueError(f"{path}: invalid raw evidence for {case.name} {backend}, round {index}")
        group[index] = (ns, seconds, calls, row["actual"])
    for case, group in attempts.items():
        counts = {entry.rounds for entry in group.values() if entry.status == "ok"}
        if len(counts) > 1:
            raise ValueError(f"{path}: backends did not complete matching rounds for {case.name}")
        for backend, attempt in group.items():
            rounds = samples.get((case, backend), {})
            if sorted(rounds) != list(range(1, attempt.rounds + 1)):
                raise ValueError(f"{path}: missing or unexpected raw rounds for {case.name} {backend}")
            if not rounds:
                continue
            times, seconds, calls, routes = zip(*rounds.values())
            expected = (attempt.median_ns, attempt.min_ns, attempt.max_ns)
            observed = (median(times), min(times), max(times))
            route_set = set(routes)
            route = routes[0] if len(route_set) == 1 else "mixed"
            if (not all(math.isclose(a, b, rel_tol=0., abs_tol=0.0011) for a, b in zip(expected, observed))
                    or route != attempt.route):
                raise ValueError(f"{path}: summary and raw samples disagree for {case.name} {backend}")
            sample_floor = 0. if case.scope.timing == INTEL_TIMING else floor
            yield (*case.fields(), backend, attempt.rounds, min(calls), min(seconds), max(seconds), sample_floor)


def read_recording(path, strict=False):
    path = path.resolve(strict=True)
    info = (path / "run.txt").read_text()
    metadata = dict(line.split("=", 1) for line in info.splitlines() if "=" in line)
    if metadata.get("status") != "complete":
        raise ValueError(f"{path} does not record a completed timing run")
    tier = metadata.get("tier")
    if tier not in ("small", "medium", "large"):
        raise ValueError(f"{path} has an unknown tier {tier!r}")
    if metadata.get("workload") == INTEL_WORKLOAD:
        tier = INTEL_WORKLOAD
    protocol = "scaling" if metadata.get("scaling") == "true" else "comparison"
    workers = int(metadata.get("cpu_workers_requested", metadata.get("openblas_threads", "1")))
    if workers <= 0 or int(metadata.get("openblas_threads", workers)) != workers:
        raise ValueError(f"{path} has inconsistent CPU worker limits")

    def case_for(row):
        fallback = "end-to-end" if row["level"] == "workflow" else metadata.get("timing", "include-reset")
        timing = row["timing"] if strict else row.get("timing", fallback)
        row_workers = int(row["cpu_workers"] if strict else row.get("cpu_workers", workers))
        if (timing not in TIMINGS or row_workers != workers
                or (timing == INTEL_TIMING and (tier != INTEL_WORKLOAD or row["case"] != INTEL_EXAMPLE))):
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
        minimum = maximum = None
        rounds = int(row["rounds"])
        if status == "ok":
            latency = float(row["median_ns"])
            minimum, maximum = float(row["min_ns"]), float(row["max_ns"])
            if not (math.isfinite(maximum) and 0 <= minimum <= latency <= maximum and latency > 0 and rounds > 0):
                raise ValueError(f"{path}: invalid latency for {case.name} {backend}")
        elif status not in FAILED or row["median_ns"] or rounds:
            raise ValueError(f"{path}: unrecognized status or time on failed case {case.name} {backend}")
        attempts[case][backend] = Attempt(status, row["actual"], latency, row["rate_unit"], row["rate"],
                                           row["prepare_us"], rounds, minimum, maximum)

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
            elif strict and result and route != "invalid":
                raise ValueError(f"{path}: missing invalid result for {case.name} {backend}")
    if not seen or seen != attempts.keys() or len(seen) != int(metadata.get("case_count", len(seen))):
        raise ValueError(f"{path}: case inventory in the summary, comparison, and metadata differs")
    manifest = path / "cases.txt"
    if manifest.is_file() or "sample_ms" in metadata:
        if sorted(manifest.read_text().splitlines()) != sorted(names):
            raise ValueError(f"{path}: recorded case list differs from the measured inventory")

    floor = int(metadata.get("sample_ms", "0")) / 1000
    if floor < 0:
        raise ValueError(f"{path}: negative timed sample floor")
    evidence = list(verify_samples(path, attempts, floor, strict))
    digest = sha256(info.encode() + b"\0" + (path / "samples.csv").read_bytes()).hexdigest()
    return Recording(path, metadata, attempts, digest, evidence)


def recordings(paths, strict=False):
    output = sorted((read_recording(path, strict) for path in paths), key=lambda run: run.path)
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


def verify_validation(run):
    path = run.path / "validation.tsv"
    expected = {(case.name, backend) for case, attempts in run.attempts.items()
                for backend, attempt in attempts.items() if attempt.status != "ok"}
    observed = set()
    for row in read_rows(path, delimiter="\t", header=VALIDATION_HEADER):
        pair = row["case"], row["backend"]
        if pair not in expected or pair in observed:
            raise ValueError(f"{path}: unexpected or duplicate validation failure {pair}")
        if row["actual"] and row["actual"] not in ROUTES[pair[1]]:
            raise ValueError(f"{path}: unknown validation route for {pair}")
        observed.add(pair)
    if observed != expected or run.metadata.get("invalid_case_backend_pairs") != str(len(observed)):
        raise ValueError(f"{path}: validation failures disagree with the measured arms or run metadata")


def verify_plan(plan, runs):
    if len(runs) != plan.repeats:
        raise ValueError(f"{plan.path}: expected {plan.repeats} planned runs, got {len(runs)}")
    remaining_seeds = {str((plan.first_order_seed + index) % 2**64) for index in range(plan.repeats)}
    exact_rounds = plan.explicit_rounds or plan.metadata["sample_ms"] != "0"
    for run in runs:
        metadata = run.metadata
        for name, expected in plan.metadata.items():
            if metadata.get(name) != expected:
                raise ValueError(f"{run.path}: {name} differs from the saved plan")
        order = metadata.get("order_seed")
        if order not in remaining_seeds:
            raise ValueError(f"{run.path}: repeated or unplanned case-order seed {order!r}")
        remaining_seeds.remove(order)
        arguments = json.loads(metadata["arguments"])
        if not isinstance(arguments, list) or arguments[:len(plan.arguments)] != plan.arguments:
            raise ValueError(f"{run.path}: executed arguments differ from the saved plan")
        tail = arguments[len(plan.arguments):]
        if (len(tail) != 6 or tail[::2] != ["--case-file", "--order-seed", "--out"] or tail[3] != order
                or any(not isinstance(value, str) or not value for value in (tail[1], tail[5]))):
            raise ValueError(f"{run.path}: missing case manifest, order seed, or output directory in executed arguments")
        if {case.name for case in run.attempts} != plan.cases:
            raise ValueError(f"{run.path}: measured case list differs from the saved plan")
        for case, attempts in run.attempts.items():
            level = CASE_LEVELS[case.name.partition("-")[0]]
            if plan.metadata.get("workload") == INTEL_WORKLOAD and case.name == INTEL_EXAMPLE:
                timing = INTEL_TIMING
            else:
                timing = "end-to-end" if level == "workflow" else plan.metadata["timing"]
            if case.level != level or case.scope.timing != timing:
                raise ValueError(f"{run.path}: measurement scope differs from the plan for {case.name}")
            if attempts.keys() != plan.backends:
                raise ValueError(f"{run.path}: arms differ from the plan for {case.name}")
            rounds = int(plan.metadata["workflow_rounds" if level == "workflow" else "rounds"])
            for backend, attempt in attempts.items():
                if attempt.status != "ok":
                    continue
                if (attempt.route not in ROUTES[backend] or attempt.rounds > rounds
                        or (exact_rounds and attempt.rounds != rounds)):
                    raise ValueError(f"{run.path}: route or round count differs from the plan for {case.name} {backend}")
        verify_validation(run)


def confirmation_notes(runs):
    """Check pairing and keep different measurement protocols out of the same estimate."""
    configurations = {}
    seeds = defaultdict(set)
    notes = defaultdict(set)
    for run in runs:
        inventory = sha256("\n".join(sorted(case.name for case in run.attempts)).encode()).digest()
        floor = int(run.metadata.get("sample_ms", "0"))
        order = run.metadata.get("order_seed")
        protocol = (floor, run.metadata.get("target_seconds"), run.metadata.get("rounds"),
                    run.metadata.get("workflow_rounds"), run.metadata.get("worker_environment"), inventory)
        for case, attempts in run.attempts.items():
            if configurations.setdefault(case, protocol) != protocol:
                raise ValueError(f"{run.path}: different sampling plan for {case.name}")
            if order is not None:
                if order in seeds[case]:
                    raise ValueError(f"{run.path}: repeated case-order seed for {case.name}")
                seeds[case].add(order)
            else:
                notes[case].add("order-seed-unrecorded")
            if not floor:
                notes[case].add("adaptive-sampling")
            if any(attempt.status == "ok" and attempt.rounds < 3 for attempt in attempts.values()):
                notes[case].add("fewer-than-three-rounds")
    return notes


def csv_file(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def spread(samples):
    if not samples:
        return (None,) * 5
    ordered = sorted(samples)
    n = len(ordered)
    lower = upper = None
    # Invert the exact two-sided sign test for the population median.
    tail_count = 0
    for trim in range(n // 2):
        tail_count += math.comb(n, trim)
        if 40 * tail_count > (1 << n):
            break
        lower, upper = ordered[trim], ordered[-1 - trim]
    return median(ordered), ordered[0], ordered[-1], lower, upper


def sign_pvalue(n, successes):
    return sum(math.comb(n, count) for count in range(successes, n + 1)) / (1 << n)


def holm(pvalues):
    adjusted = [1.] * len(pvalues)
    greatest = 0.
    for index, (original, pvalue) in enumerate(sorted(enumerate(pvalues), key=lambda pair: pair[1])):
        greatest = min(1., max(greatest, (len(pvalues) - index) * pvalue))
        adjusted[original] = greatest
    return adjusted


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
    routes: tuple[str, ...]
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
            routes = tuple(sorted({sample.route for sample in selected if sample.route}))
            failures = Counter(sample.status for sample in selected if sample.status != "ok")
            yield CaseSummary(case, backend, times, ratios, len(copies) - len(selected), routes, failures)


def case_rows(summary):
    for row in summary:
        yield (*row.case.fields(), row.backend, len(row.times), sum(row.failures.values()), row.missing, "+".join(row.routes),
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


def execution(row):
    if row.backend == "openblas" and len(row.routes) == 1:
        return row.routes[0]
    if row.backend == "metal" and row.routes == ("gpu",):
        return "metal-gpu"
    if row.routes == ("portable",):
        return "portable-cpu" if row.backend == "portable" else "portable-cpu-fallback"
    if row.routes in (("sme",), ("portable+sme",)):
        route = row.routes[0] + "-cpu"
        return route if row.backend == "native" else route + "-fallback"
    return "mixed" if row.routes else "unavailable"


def comparison_kind(case):
    if "-vs-" in case.name:
        return "alternate-algorithm"
    if case.name.endswith("-reuse-b"):
        return "prepared-rhs-steady-state"
    return "matched-operation"


VERDICT_FIELDS = (*CASE_HEADER, "routine", "backend", "execution", "comparison", "verdict", "paired_runs",
                  "median_speedup", "speedup_ci95_low", "speedup_ci95_high", "actual",
                  "familywise_verdict", "holm_p_faster", "holm_p_slower", "holm_p_within_margin", "confirmation_notes")
VERDICTS = ("rust-faster", "rust-slower", "within-margin", "inconclusive", "pilot", "mixed-route", "invalid", "unpaired")


def verdict_rows(summary, margin, notes=None, confirm=False):
    notes = notes or {}
    baseline = {row.case: row for row in summary if row.backend == "openblas"}
    details, tests = [], []
    for row in summary:
        if row.backend == "openblas":
            continue
        center, _, _, low, high = spread(row.ratios)
        reference = baseline.get(row.case)
        route = execution(row)
        if row.failures or (reference and reference.failures):
            verdict = "invalid"
        elif center is None:
            verdict = "unpaired"
        elif route == "mixed":
            verdict = "mixed-route"
        elif low is None:
            verdict = "pilot"
        elif low > 1 + margin:
            verdict = "rust-faster"
        elif high < 1 - margin:
            verdict = "rust-slower"
        elif low >= 1 - margin and high <= 1 + margin:
            verdict = "within-margin"
        else:
            verdict = "inconclusive"
        fields = row.case.name.split("-")
        routine = "-".join(fields[1:3]) if row.case.level == "workflow" else fields[1]
        blockers = set(notes.get(row.case, ()))
        if row.missing or (reference and reference.missing):
            blockers.add("incomplete-pair-coverage")
        details.append(((*row.case.fields(), routine, row.backend, route, comparison_kind(row.case), verdict,
                         len(row.ratios), center, low, high, ";".join(row.routes)), ";".join(sorted(blockers))))
        # Count both directions and equivalence before looking at their p-values.
        # Keep invalid, mixed and missing comparisons in the family with p = 1.
        if confirm and not blockers and verdict in ("rust-faster", "rust-slower", "within-margin", "inconclusive"):
            n = len(row.ratios)
            above = lambda bound: sign_pvalue(n, sum(ratio > bound for ratio in row.ratios))
            below = lambda bound: sign_pvalue(n, sum(ratio < bound for ratio in row.ratios))
            tests.extend((above(1 + margin), below(1 - margin), max(above(1 - margin), below(1 + margin))))
        else:
            tests.extend((1., 1., 1.))

    adjusted = holm(tests)
    verdict_column = VERDICT_FIELDS.index("verdict")
    for index, (row, blockers) in enumerate(details):
        faster, slower, equivalent = adjusted[3 * index:3 * index + 3]
        local = row[verdict_column]
        confirmed = local
        if local in ("rust-faster", "rust-slower", "within-margin", "inconclusive"):
            # Require the local interval verdict as well as the adjusted test.
            evidence = {"rust-faster": faster, "rust-slower": slower, "within-margin": equivalent}
            if evidence.get(local, 1.) > 0.05:
                confirmed = "inconclusive"
        yield (*row, confirmed, faster, slower, equivalent, blockers)


def verdict_counts(verdicts, fields, verdict_field="verdict"):
    groups = defaultdict(Counter)
    for entry in verdicts:
        row = dict(zip(VERDICT_FIELDS, entry))
        groups[tuple(row[field] for field in fields)][row[verdict_field]] += 1
    for key, counts in sorted(groups.items()):
        yield (*key, *(counts[verdict] for verdict in VERDICTS))


def markdown(runs, summary, verdicts, margin, plan, blockers):
    confirmed = not blockers
    text = ["# BLAS and LAPACK comparison", "", f"{len(runs)} completed timing invocations.", ""]
    if plan is not None:
        comparisons = len(plan.cases) * (len(plan.backends) - 1)
        text += [f"Frozen plan SHA-256 `{plan.digest}`.",
                 f"Verified {plan.repeats} planned runs and {comparisons} registered Rust/OpenBLAS comparisons."]
        if confirmed:
            text.append(f"The registered Holm family contains {comparisons * 3} tests.")
    if blockers:
        text.append(f"Exploratory report ({', '.join(sorted(blockers))}).")
    text += ["", "## Matched timing coverage", "",
             "| Tier | Timing | Protocol | Workers | Family | Backend | Execution | Comparison | Cases | Valid attempts | Failed attempts | Missing attempts | Unpaired valid attempts | Paired cases | Descriptive median speedup |",
             "| --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    groups = defaultdict(list)
    baseline = {row.case: row for row in summary if row.backend == "openblas"}
    for row in summary:
        groups[row.case.scope, row.case.family, row.backend, execution(row), comparison_kind(row.case)].append(row)
    for (scope, family, backend, route, comparison), rows in sorted(groups.items()):
        valid = sum(len(row.times) for row in rows)
        failed = sum(sum(row.failures.values()) for row in rows)
        missing = sum(row.missing for row in rows)
        unpaired = sum(len(row.times) - len(row.ratios) for row in rows)
        ratios = [median(row.ratios) for row in rows
                  if route != "mixed" and row.ratios and len(row.ratios) == len(row.times) and not row.failures
                  and not row.missing and not baseline[row.case].failures and not baseline[row.case].missing]
        ratio = f"{median(ratios):.3f}×" if ratios else "—"
        values = (*scope.fields(), family, backend, route, comparison, len(rows), valid, failed, missing,
                  unpaired, len(ratios), ratio)
        text.append("| " + " | ".join(map(str, values)) + " |")

    title = "Familywise-confirmed wins and losses" if confirmed else "Exploratory wins and losses"
    text += ["", f"## {title} by execution route", "",
             "| Tier | Timing | Protocol | Workers | Family | Backend | Execution | Comparison | Faster | Slower | Within margin | Inconclusive | Pilot | Mixed route | Invalid | Unpaired |",
             "| --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    fields = (*SCOPE_HEADER, "family", "backend", "execution", "comparison")
    for row in verdict_counts(verdicts, fields, "familywise_verdict" if confirmed else "verdict"):
        text.append("| " + " | ".join(map(str, row)) + " |")
    text += ["", "Use `routine-screen.csv` for exploratory counts, `routine-summary.csv` for confirmed counts,",
             "and `wins-losses.csv` for the per-case screen and adjusted verdicts.",
             f"The practical speedup band is [{1 - margin:.6g}, {1 + margin:.6g}]. The per-case screen uses an unadjusted exact median interval",
             "with at least 95% coverage. A confirmed verdict also requires a Holm-adjusted p-value of 0.05 or less",
             "across the faster, slower, and within-margin hypotheses for every registered Rust/OpenBLAS comparison.",
             "Confirmation requires an audited frozen plan with fixed sample sizes or time floors and at least three",
             "matched rounds per process. `sample-evidence.csv` shows the shortest timed sample",
             "and smallest call count for each process, case, and backend.",
             "Fewer than six paired processes produce a pilot result. Mixed routes and invalid outputs",
             "are visible in their own columns. Metal GPU rows and CPU fallbacks have distinct execution labels.",
             "", "A process contributes one median latency per case and backend. A paired",
             "speedup divides the OpenBLAS median by the backend median from the same process.",
             "Ratios above 1 favor the backend. Descriptive family medians give each eligible case one vote",
             "and group by execution route and comparison type.",
             "Overlapping fixtures from different tiers stay in different groups.", "",
             "The CSVs report the minimum and maximum across process medians and the exact order-statistic",
             "interval when enough independent processes are available. The adjusted verdict controls claims",
             "across the report. The confidence intervals are per case. A short pilot provides descriptive results.", "",
             "Performance profiles normalize each case to the fastest valid arm in the same",
             "process. A failed attempt gets an infinite ratio. A case needs a process with all",
             "arms present to enter the profile. The CSV reports cases lacking that coverage.", "",
             "CPU scaling divides the one-worker median by the same backend's median at the",
             "higher worker limit, with the same case and timing scope. Worker limits are caps.", "",
             "## Input runs", ""]
    for run in runs:
        text.append(f"- `{run.path}` · OpenBLAS SHA-256 `{run.metadata.get('openblas_sha256') or 'unrecorded'}`")
    return "\n".join(text) + "\n"


def report(out, runs, margin=0.05, plan=None):
    if plan is not None:
        verify_plan(plan, runs)
        margin = plan.margin
    blockers = {"no-confirmation-plan"} if plan is None else plan.confirmation_blockers()
    notes = confirmation_notes(runs)
    all_cases = defaultdict(list)
    for run in runs:
        for case, attempts in run.attempts.items():
            all_cases[case].append(attempts)
            notes[case].update(blockers)
    summary = list(summarize(all_cases))
    verdicts = list(verdict_rows(summary, margin, notes, confirm=not blockers))
    out.mkdir(parents=True, exist_ok=False)
    csv_file(out / "observations.csv", ("run", "order_seed", *CASE_HEADER, "backend", "status", "actual", "median_ns",
                                         "paired_speedup_vs_openblas", "rate_unit", "rate", "prepare_us"), observations(runs))
    csv_file(out / "case-results.csv", (*CASE_HEADER, "backend", "valid_runs", "failed_runs", "unselected_runs", "actual", "failure_statuses",
                                         "median_ns", "min_ns", "max_ns", "median_ns_ci95_low", "median_ns_ci95_high",
                                         "paired_runs", "median_speedup", "min_speedup", "max_speedup", "median_speedup_ci95_low", "median_speedup_ci95_high"), case_rows(summary))
    csv_file(out / "wins-losses.csv", VERDICT_FIELDS, verdicts)
    csv_file(out / "sample-evidence.csv", ("run", *CASE_HEADER, "backend", "rounds", "minimum_calls",
                                           "minimum_timed_seconds", "maximum_timed_seconds", "declared_floor_seconds"),
             ((str(run.path), *row) for run in runs for row in run.evidence))
    by_routine = (*SCOPE_HEADER, "family", "routine", "backend", "execution", "comparison")
    csv_file(out / "routine-screen.csv", (*by_routine, *VERDICTS), verdict_counts(verdicts, by_routine))
    csv_file(out / "routine-summary.csv", (*by_routine, *VERDICTS), verdict_counts(verdicts, by_routine, "familywise_verdict"))
    csv_file(out / "cpu-scaling.csv", (*CASE_HEADER, "backend", "one_worker_valid_runs", "valid_runs", "one_worker_ns",
                                        "median_ns", "speedup_vs_one_worker", "efficiency"), scaling_rows(summary))
    csv_file(out / "performance-profiles.csv", (*SCOPE_HEADER, "family", "backend", "ratio_to_fastest", "cases_within_ratio",
                                                 "fraction_within_ratio", "profile_cases", "cases_without_matched_arms", "failed_cases"),
             performance_profiles(all_cases))
    (out / "report.md").write_text(markdown(runs, summary, verdicts, margin, plan, blockers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="completed blas_compare result directories")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--plan", type=Path, help="require every run and arm from a frozen runner plan")
    parser.add_argument("--margin-percent", type=float, help="practical speedup margin around 1 (default: 5 without a plan)")
    args = parser.parse_args()
    if args.margin_percent is not None and not 0 <= args.margin_percent < 100:
        parser.error("--margin-percent must be at least 0 and less than 100")
    try:
        plan = read_plan(args.plan) if args.plan is not None else None
        margin = 0.05 if args.margin_percent is None else args.margin_percent / 100
        if plan is not None and args.margin_percent is not None and margin != plan.margin:
            raise ValueError("--margin-percent differs from the saved plan")
        report(args.out, recordings(args.runs, strict=plan is not None), margin, plan)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
