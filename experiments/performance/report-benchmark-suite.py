#!/usr/bin/env python3
"""Summarize paired benchmark observations from a frozen v2 plan."""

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
import runpy
from statistics import median


legacy_report = runpy.run_path(str(Path(__file__).with_name("report-blas-comparison.py")))
spread = legacy_report["spread"]
csv_file = legacy_report["csv_file"]

CASE_FIELDS = ("case", "level", "routine", "precision", "protocol")
FAMILY_FIELDS = ("level", "family", "precision", "protocol")
OBSERVATION_FIELDS = ("block", "case", "provider", "status", "route", "median_ns", "reason")
SCOPE_FIELDS = ("protocol", "scope", "timing", "timing_scope", "cpu_workers", "workers")
EXCLUSIONS = {"unsupported", "memory-budget"}
STATUSES = ("ok", "invalid", "error", "interrupted", "unsupported", "memory-budget", "scope-mismatch")
COUNT_FIELDS = tuple(status.replace("-", "_") + "_blocks" for status in STATUSES)
LATENCY_FIELDS = ("median_ns", "min_ns", "max_ns", "latency_ci95_low_ns", "latency_ci95_high_ns")
PREPARATION_FIELDS = ("prepare_blocks", "median_prepare_us", "min_prepare_us", "max_prepare_us")
RATE_FIELDS = ("rate_unit", "rate_blocks", "median_rate", "min_rate", "max_rate")
RATIO_FIELDS = (
    "median_speedup", "min_speedup", "max_speedup", "speedup_ci95_low", "speedup_ci95_high",
)
LAPACK_FAMILIES = {
    "lapack-lu-cholesky": {"getrf", "getrs", "gesv", "potrf", "potrs", "posv"},
    "lapack-qr-least-squares": {
        "geqrf", "geqp3", "orgqr", "ungqr", "ormqr", "unmqr", "gels", "gelsy", "gelss",
    },
    "lapack-svd": {"gesvd", "gesdd"},
    "lapack-eigen-schur": {"syev", "syevd", "heev", "heevd", "geev", "gees", "ggev", "gges"},
}


@dataclass(frozen=True)
class Plan:
    cases: dict
    providers: list[str]
    baseline: str
    repeats: int
    schedule: dict
    digest: str


@dataclass(frozen=True)
class Attempt:
    status: str
    route: str
    median_ns: float | None
    reason: str
    scope: tuple[str, ...] = ()
    prepare_us: float | None = None
    rate_unit: str = ""
    rate: float | None = None


def label(text):
    return isinstance(text, str) and bool(text) and text == text.strip()


def read_plan(path):
    contents = path.read_bytes()
    data = json.loads(contents)
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 2:
        raise ValueError("expected a schema_version 2 plan")
    providers = data.get("providers")
    baseline = data.get("baseline")
    if (not isinstance(providers, list) or not providers or not all(map(label, providers))
            or len(set(providers)) != len(providers) or baseline not in providers):
        raise ValueError("expected unique providers including the baseline")
    repeats = data.get("repeats")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    catalog = data.get("cases")
    if not isinstance(catalog, list) or not catalog:
        raise ValueError("expected a nonempty case catalog")
    cases = {}
    for case in catalog:
        if not isinstance(case, dict):
            raise ValueError("each catalog entry must be an object")
        for field in CASE_FIELDS:
            if field == "level" and type(case.get(field)) is int:
                continue
            if not label(case.get(field)):
                raise ValueError(f"catalog case {case.get('case')} has an invalid {field}")
        if case["case"] in cases:
            raise ValueError(f"duplicate catalog case {case['case']}")
        if "family" in case and not label(case["family"]):
            raise ValueError(f"catalog case {case['case']} has an invalid family")
        if "workers" not in case and "workers" in data:
            case = {**case, "workers": data["workers"]}
        cases[case["case"]] = case

    planned = data.get("schedule")
    if not isinstance(planned, list):
        raise ValueError("expected a case/provider schedule")
    schedule = {}
    for cell in planned:
        if not isinstance(cell, dict) or not label(cell.get("case")) or not label(cell.get("provider")):
            raise ValueError("each schedule entry must identify a case and provider")
        key = cell["case"], cell["provider"]
        status = cell.get("status")
        reason = cell.get("reason", "")
        if key in schedule or key[0] not in cases or key[1] not in providers:
            raise ValueError(f"unknown or duplicate case/provider schedule entry {key}")
        if status not in ("scheduled", "unsupported", "memory-budget") or not isinstance(reason, str):
            raise ValueError(f"invalid schedule status or reason for {key}")
        if status in EXCLUSIONS and not reason.strip():
            raise ValueError(f"planned exclusion requires a reason for {key}")
        schedule[key] = status, reason
    if len(schedule) != len(cases) * len(providers):
        raise ValueError("schedule must account for every case/provider pair")
    return Plan(cases, providers, baseline, repeats, schedule, sha256(contents).hexdigest())


def planned_scope(case, field):
    return str(case[field]) if case.get(field) is not None else ""


def read_attempt(row, case, plan_cell):
    status, route, reason = row["status"], row["route"], row["reason"]
    planned_status, planned_reason = plan_cell
    if status not in STATUSES[:-1]:
        raise ValueError(f"unknown observation status {status!r}")
    if planned_status in EXCLUSIONS and status != planned_status:
        raise ValueError(f"observation disagrees with planned {planned_status} exclusion")
    scope = []
    mismatches = []
    for field in SCOPE_FIELDS:
        expected = planned_scope(case, field)
        observed = row.get(field, "")
        if expected and observed and expected != observed:
            mismatches.append(f"{field} {observed!r} differs from planned {expected!r}")
        scope.append(observed or expected)
    if status != "ok":
        if row["median_ns"].strip() or row.get("rate", "").strip():
            raise ValueError("only a successful observation can have timing")
        if status in EXCLUSIONS | {"interrupted"} and not (reason.strip() or planned_reason.strip()):
            raise ValueError(f"{status} requires a reason")
        return Attempt(status, route, None, reason or planned_reason, tuple(scope))

    if not label(route):
        raise ValueError("successful observation requires an execution route")
    try:
        latency = float(row["median_ns"])
    except ValueError as error:
        raise ValueError("successful observation requires a numeric median_ns") from error
    if latency <= 0 or not math.isfinite(latency):
        raise ValueError("successful observation requires a positive finite median_ns")
    try:
        preparation = float(row.get("prepare_us") or "0")
    except ValueError as error:
        raise ValueError("prepare_us must be numeric") from error
    if preparation < 0 or not math.isfinite(preparation):
        raise ValueError("prepare_us must be finite and nonnegative")
    rate_unit = row.get("rate_unit", "")
    rate_text = row.get("rate", "")
    rate = float(rate_text) if rate_text else None
    if rate is not None and (rate < 0 or not math.isfinite(rate) or not label(rate_unit)):
        raise ValueError("rate requires a finite nonnegative value and a unit")
    if mismatches:
        return Attempt("scope-mismatch", route, None, ", ".join(mismatches))
    # Worker summaries write zero for routines without separately measured setup.
    return Attempt(status, route, latency, reason, tuple(scope), preparation or None, rate_unit, rate)


def read_observations(path, plan):
    blocks = range(1, plan.repeats + 1)
    observations = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(OBSERVATION_FIELDS) <= set(fields):
            raise ValueError("missing or duplicate observation columns")
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("observation field count differs from header")
                block = int(row["block"])
                cell = row["case"], row["provider"]
                key = (block, *cell)
                if block not in blocks or cell not in plan.schedule:
                    raise ValueError(f"unplanned observation {key}")
                if key in observations:
                    raise ValueError(f"duplicate observation {key}")
                observations[key] = read_attempt(row, plan.cases[cell[0]], plan.schedule[cell])
            except ValueError as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error

    for (case, provider), (status, reason) in plan.schedule.items():
        for block in blocks:
            key = block, case, provider
            if key in observations:
                continue
            if status == "scheduled":
                raise ValueError(f"missing scheduled observation {key}; record interrupted attempts explicitly")
            observations[key] = Attempt(status, "", None, reason)
    return observations


def case_metadata(case):
    return {**{field: case[field] for field in CASE_FIELDS}, "family": case_family(case)}


def case_family(case):
    if "family" in case:
        return case["family"]
    level = str(case["level"]).lower()
    routine = case["routine"].lower()
    if level in ("1", "2", "3"):
        return f"blas{level}"
    if level == "workflow":
        return f"workflow-{routine}"
    if level == "lapack":
        for family, routines in LAPACK_FAMILIES.items():
            if routine in routines or (routine[0] in "sdcz" and routine[1:] in routines):
                return family
        return "lapack-structured-expert"
    return level


def family_key(case):
    return str(case["level"]), case_family(case), case["precision"], case["protocol"]


def describe(samples, ratios, preparations, rates):
    units = {unit for unit, _ in rates}
    unit = next(iter(units)) if len(units) == 1 else ""
    values = [rate for _, rate in rates] if unit else []
    return {
        **dict(zip(LATENCY_FIELDS, spread(samples))),
        **dict(zip(PREPARATION_FIELDS, (len(preparations), *spread(preparations)[:3]))),
        **dict(zip(RATE_FIELDS, (unit, len(values), *spread(values)[:3]))),
        "paired_blocks": len(ratios),
        **dict(zip(RATIO_FIELDS, spread(ratios))),
    }


def actual_route(attempts):
    routes = {attempt.route for attempt in attempts if attempt.status == "ok"}
    if len(routes) > 1:
        return "mixed"
    return next(iter(routes), "")


def scope_label(scope):
    return ";".join(f"{field}={value}" for field, value in zip(SCOPE_FIELDS, scope) if value)


def actual_scope(attempts):
    scopes = {attempt.scope for attempt in attempts if attempt.status == "ok"}
    if len(scopes) > 1:
        return "mixed"
    return scope_label(next(iter(scopes), ()))


def paired_ratio(attempt, baseline):
    if (attempt.median_ns is None or baseline.median_ns is None
            or "mixed" in (attempt.route, baseline.route) or attempt.scope != baseline.scope):
        return None
    ratio = baseline.median_ns / attempt.median_ns
    return ratio if ratio > 0 and math.isfinite(ratio) else None


def summarize(plan, observations):
    case_results = []
    route_results = []
    coverage = defaultdict(Counter)
    for case_id, case in plan.cases.items():
        blocks = range(1, plan.repeats + 1)
        reference = [observations[block, case_id, plan.baseline] for block in blocks]
        baseline_route = actual_route(reference)
        baseline_scope = actual_scope(reference)
        for provider in plan.providers:
            attempts = [observations[block, case_id, provider] for block in blocks]
            status, reason = plan.schedule[case_id, provider]
            route = actual_route(attempts)
            scope = actual_scope(attempts)
            counts = Counter(attempt.status for attempt in attempts)
            block_counts = dict(zip(COUNT_FIELDS, (counts[status] for status in STATUSES)))
            metadata = {**case_metadata(case), "provider": provider, "baseline": plan.baseline}
            reasons = sorted({attempt.reason for attempt in attempts if attempt.reason})

            route_groups = defaultdict(list)
            ratios = []
            scope_mismatches = 0
            for attempt, base in zip(attempts, reference):
                if attempt.median_ns is None:
                    continue
                if base.median_ns is not None and attempt.scope != base.scope:
                    scope_mismatches += 1
                ratio = paired_ratio(attempt, base) if provider != plan.baseline else None
                if ratio is not None:
                    ratios.append(ratio)
                # Unpaired latencies still describe this execution route.
                matching_route = base.route if ratio is not None else ""
                route_groups[attempt.route, attempt.scope, matching_route].append((attempt, ratio))

            times = [attempt.median_ns for attempt in attempts if attempt.median_ns is not None]
            preparations = [attempt.prepare_us for attempt in attempts if attempt.prepare_us is not None]
            rates = [(attempt.rate_unit, attempt.rate) for attempt in attempts if attempt.rate is not None]
            stable = "mixed" not in (route, scope)
            baseline_stable = "mixed" not in (baseline_route, baseline_scope)
            outcome = describe(times if stable else [], ratios if stable and baseline_stable else [],
                               preparations if stable else [], rates if stable else [])
            case_results.append({
                **metadata, "route": route, "baseline_route": baseline_route,
                "scope": scope, "baseline_scope": baseline_scope, "unmatched_scope_blocks": scope_mismatches,
                "planned_status": status, "planned_reason": reason, "observed_reasons": " / ".join(reasons),
                "expected_blocks": plan.repeats, **block_counts, **outcome,
            })
            for (actual, matched_scope, matched_route), samples in sorted(route_groups.items()):
                route_results.append({
                    **metadata, "route": actual, "baseline_route": matched_route, "ok_blocks": len(samples),
                    "scope": scope_label(matched_scope),
                    **describe([attempt.median_ns for attempt, _ in samples],
                               [ratio for _, ratio in samples if ratio is not None],
                               [attempt.prepare_us for attempt, _ in samples if attempt.prepare_us is not None],
                               [(attempt.rate_unit, attempt.rate) for attempt, _ in samples if attempt.rate is not None]),
                })

            key = (*family_key(case), provider)
            cohort = coverage[key]
            cohort["cases"] += 1
            cohort[status.replace("-", "_") + "_cases"] += 1
            cohort["paired_blocks"] += outcome["paired_blocks"]
            cohort["unmatched_scope_blocks"] += scope_mismatches
            cohort.update(block_counts)
    return case_results, route_results, coverage


def normalize_profile_block(attempts):
    for status in ("unsupported", "memory-budget", "interrupted", "scope-mismatch"):
        if any(attempt.status == status for attempt in attempts):
            return None, status
    if any(attempt.route == "mixed" for attempt in attempts):
        return None, "mixed-route"
    if len({attempt.scope for attempt in attempts}) != 1:
        return None, "scope-mismatch"
    latencies = [attempt.median_ns for attempt in attempts if attempt.median_ns is not None]
    if not latencies:
        return None, "no-successful-provider"
    fastest = min(latencies)
    ratios = tuple(
        attempt.median_ns / fastest if attempt.median_ns is not None else math.inf
        for attempt in attempts
    )
    if any(attempt.median_ns is not None and (ratio < 1 or not math.isfinite(ratio))
           for attempt, ratio in zip(attempts, ratios)):
        return None, "unrepresentable-ratio"
    routes = tuple(attempt.route or "unreported" for attempt in attempts)
    return (attempts[0].scope, routes, ratios), ""


def profile_curve(family, providers, scope, routes, cases):
    signatures = json.dumps(dict(zip(providers, routes)), separators=(",", ":"))
    block_count = sum(map(len, cases.values()))
    case_ratios = [tuple(median(column) for column in zip(*blocks)) for blocks in cases.values()]
    thresholds = sorted({1., *(ratio for row in case_ratios for ratio in row if math.isfinite(ratio))})
    for provider, route, ratios in zip(providers, routes, zip(*case_ratios)):
        valid = sorted(ratio for ratio in ratios if math.isfinite(ratio))
        for threshold in thresholds:
            within = bisect_right(valid, threshold)
            yield (*family, scope_label(scope), signatures, provider, route,
                   threshold, within, within / len(cases), len(cases),
                   block_count, len(cases) - len(valid))


def performance_profiles(plan, observations):
    families = defaultdict(list)
    for case in plan.cases.values():
        families[family_key(case)].append(case["case"])

    rows = []
    coverage = []
    for family, cases in families.items():
        providers = tuple(provider for provider in plan.providers if
                          any(plan.schedule[case, provider][0] == "scheduled" for case in cases))
        cohorts = defaultdict(lambda: defaultdict(list))
        excluded = Counter()
        eligible = matched_blocks = 0
        matched_cases = set()
        for case in cases:
            if len(providers) < 2:
                excluded["case:fewer-than-two-providers"] += 1
                continue
            if any(plan.schedule[case, provider][0] != "scheduled" for provider in providers):
                excluded["case:incomplete-provider-schedule"] += 1
                continue
            eligible += 1
            for block in range(1, plan.repeats + 1):
                attempts = [observations[block, case, provider] for provider in providers]
                normalized, reason = normalize_profile_block(attempts)
                if normalized is None:
                    excluded[f"block:{reason}"] += 1
                    continue
                scope, routes, ratios = normalized
                cohorts[scope, routes][case].append(ratios)
                matched_blocks += 1
                matched_cases.add(case)

        for (scope, routes), matches in sorted(cohorts.items()):
            rows.extend(profile_curve(family, providers, scope, routes, matches))
        coverage.append((
            *family, json.dumps(providers), len(cases), eligible, len(cases) - eligible,
            len(matched_cases), matched_blocks, eligible * plan.repeats - matched_blocks,
            json.dumps(dict(sorted(excluded.items())), separators=(",", ":")),
        ))
    return rows, coverage


def timing_cell(row):
    if row["planned_status"] in EXCLUSIONS:
        return row["planned_status"]
    if row["route"] == "mixed":
        return "mixed routes"
    if row["scope"] == "mixed":
        return "mixed timing scopes"
    if not row["ok_blocks"]:
        statuses = [status for status, count in zip(STATUSES, COUNT_FIELDS) if row[count]]
        return ", ".join(statuses)
    time = f"{row['median_ns'] / 1000:.4g} µs ({row['route']})"
    if row["median_speedup"] is not None:
        time += f", {row['median_speedup']:.3g}× ({row['paired_blocks']}/{row['expected_blocks']} paired)"
    elif row["provider"] != row["baseline"]:
        time += ", unpaired"
    if row["ok_blocks"] != row["expected_blocks"]:
        time += f", {row['ok_blocks']}/{row['expected_blocks']} valid"
    if row["prepare_blocks"]:
        time += f", prepare {row['median_prepare_us']:.4g} µs ({row['prepare_blocks']} blocks)"
    if row["rate_blocks"]:
        time += f", {row['median_rate']:.4g} {row['rate_unit']}"
    return time


def markdown_table_row(cells):
    escaped = [str(cell).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")
               for cell in cells]
    return "| " + " | ".join(escaped) + " |"


def markdown(plan, case_results):
    rows = [
        "# Benchmark suite results", "",
        f"Baseline **{plan.baseline}** across **{plan.repeats}** independent blocks.",
        f"Frozen plan SHA-256 `{plan.digest}`.", "",
        "Speedup divides the baseline latency by provider latency within each matched block. "
        "The case results CSV gives descriptive median latencies and paired speedups with exact "
        "95% median intervals where the number of blocks permits them. The route results CSV breaks "
        "out actual routes, and the coverage CSV lists planned exclusions and observed failures.", "",
        "The performance profiles CSV shows the fraction of matched cases within a factor of the "
        "fastest provider in their block. Each curve uses one timing scope and set of execution routes. "
        "The profile coverage CSV records exclusions by family, precision, and protocol.", "",
        markdown_table_row(("Case", "Protocol", *plan.providers)),
        markdown_table_row(("---", "---", *("---:" for _ in plan.providers))),
    ]
    results = {(row["case"], row["provider"]): row for row in case_results}
    for case, metadata in plan.cases.items():
        rows.append(markdown_table_row((
            case, metadata["protocol"], *(timing_cell(results[case, provider]) for provider in plan.providers),
        )))
    return "\n".join(rows) + "\n"


def report(out, plan, observations):
    case_results, route_results, coverage = summarize(plan, observations)
    out.mkdir(parents=True, exist_ok=False)
    common = (*CASE_FIELDS, "family", "provider", "baseline", "route", "baseline_route", "scope")
    summary = (*LATENCY_FIELDS, *PREPARATION_FIELDS, *RATE_FIELDS, "paired_blocks", *RATIO_FIELDS)
    case_fields = (*common, "baseline_scope", "unmatched_scope_blocks", "planned_status", "planned_reason", "observed_reasons",
                   "expected_blocks", *COUNT_FIELDS, *summary)
    csv_file(out / "case-results.csv", case_fields,
             ([row[field] for field in case_fields] for row in case_results))
    route_fields = (*common, "ok_blocks", *summary)
    csv_file(out / "route-results.csv", route_fields,
             ([row[field] for field in route_fields] for row in route_results))
    counts = ("cases", "scheduled_cases", "unsupported_cases", "memory_budget_cases",
              *COUNT_FIELDS, "unmatched_scope_blocks", "paired_blocks")
    csv_file(out / "coverage.csv", (*FAMILY_FIELDS, "provider", *counts),
             ((*key, *(values[field] for field in counts)) for key, values in coverage.items()))
    profiles, profile_coverage = performance_profiles(plan, observations)
    csv_file(out / "performance-profiles.csv",
             (*FAMILY_FIELDS, "scope", "routes", "provider", "route", "ratio_to_fastest",
              "cases_within_ratio", "fraction_within_ratio", "profile_cases",
              "matched_blocks", "failed_cases"), profiles)
    csv_file(out / "performance-profile-coverage.csv",
             (*FAMILY_FIELDS, "providers", "planned_cases", "eligible_cases", "excluded_cases",
              "profile_cases", "matched_blocks", "excluded_blocks", "exclusion_counts"), profile_coverage)
    (out / "report.md").write_text(markdown(plan, case_results), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new report directory")
    parser.add_argument("--plan", type=Path, required=True, help="frozen v2 plan.json")
    parser.add_argument("--observations", type=Path, required=True, help="long-form observations CSV")
    args = parser.parse_args()
    try:
        plan = read_plan(args.plan)
        report(args.out, plan, read_observations(args.observations, plan))
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
