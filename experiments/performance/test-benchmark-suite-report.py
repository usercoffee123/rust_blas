"""Checks for v2 plan reconciliation and provider comparisons."""

from contextlib import redirect_stderr
import csv
from io import StringIO
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


REPORT = runpy.run_path(str(Path(__file__).with_name("report-benchmark-suite.py")))
CASE = "L3-cgemm-test"
PROVIDERS = ("blis", "rust-native")


def observation(block, provider, median_ns="", *, status="ok", route=None, reason="", **extra):
    return {
        "block": block, "case": CASE, "provider": provider, "status": status,
        "route": route if route is not None else provider, "median_ns": median_ns, "reason": reason,
        **extra,
    }


class BenchmarkSuiteReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.plan_path = self.root / "plan.json"
        self.observations_path = self.root / "observations.csv"
        self.output = self.root / "report"
        self.plan = {
            "schema_version": 2,
            "baseline": "blis",
            "cases": [{
                "case": CASE, "level": "3", "routine": "gemm", "precision": "c32", "protocol": "routine",
            }],
            "providers": list(PROVIDERS),
            "repeats": 1,
            "schedule": [
                {"case": CASE, "provider": provider, "status": "scheduled", "reason": ""}
                for provider in PROVIDERS
            ],
        }

    def run_report(self, rows):
        self.plan_path.write_text(json.dumps(self.plan), encoding="utf-8")
        fields = REPORT["OBSERVATION_FIELDS"]
        extras = sorted({field for row in rows for field in row} - set(fields))
        with self.observations_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, (*fields, *extras))
            writer.writeheader()
            writer.writerows(rows)
        cli = ["report", "--out", str(self.output), "--plan", str(self.plan_path),
               "--observations", str(self.observations_path)]
        with patch("sys.argv", cli):
            REPORT["main"]()

    def rows(self, name):
        with (self.output / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def case_rows(self):
        return {row["provider"]: row for row in self.rows("case-results.csv")}

    def assert_rejected(self, rows, message):
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as caught:
            self.run_report(rows)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_speedup_uses_configured_baseline_and_paired_block_ratios(self):
        self.plan["repeats"] = 6
        self.plan["providers"].reverse()
        # The median within-block ratio is 4, whereas the ratio of medians is 3.
        rows = []
        for block, (left, right) in enumerate(
            zip((10, 20, 100, 200, 1000, 2000), (1, 5, 50, 50, 500, 500)), 1,
        ):
            rows.extend((observation(block, "blis", left, extra_field="future"),
                         observation(block, "rust-native", right, route="sme")))
        self.run_report(rows[::-1])
        cases = self.case_rows()
        candidate = cases["rust-native"]
        self.assertEqual(candidate["baseline"], "blis")
        self.assertEqual(candidate["baseline_route"], "blis")
        self.assertEqual(candidate["route"], "sme")
        self.assertEqual(float(candidate["median_ns"]), 50.)
        self.assertEqual(float(candidate["median_speedup"]), 4.)
        self.assertEqual(int(candidate["paired_blocks"]), 6)
        self.assertEqual(
            (float(candidate["speedup_ci95_low"]), float(candidate["speedup_ci95_high"])), (2., 10.),
        )
        self.assertEqual(cases["blis"]["median_speedup"], "")
        report = (self.output / "report.md").read_text()
        self.assertIn("| Case | Protocol | rust-native | blis |", report)
        self.assertIn("4× (6/6 paired)", report)

    def test_failures_in_either_arm_and_scope_mismatch_are_unpaired(self):
        self.plan["repeats"] = 4
        self.run_report([
            observation(1, "blis", 20), observation(1, "rust-native", 10),
            observation(2, "blis", status="invalid", reason="residual"), observation(2, "rust-native", 1),
            observation(3, "blis", 30),
            observation(3, "rust-native", status="interrupted", reason="worker killed"),
            observation(4, "blis", 40), observation(4, "rust-native", 1, protocol="end-to-end"),
        ])
        results = self.case_rows()
        row = results["rust-native"]
        self.assertEqual(float(row["median_speedup"]), 2.)
        self.assertEqual(row["paired_blocks"], "1")
        self.assertEqual(row["ok_blocks"], "2")
        self.assertEqual(row["interrupted_blocks"], "1")
        self.assertEqual(row["scope_mismatch_blocks"], "1")
        self.assertEqual(row["speedup_ci95_low"], "")
        self.assertEqual(results["blis"]["invalid_blocks"], "1")

    def test_optional_worker_scope_must_match_to_pair(self):
        self.run_report([
            observation(1, "blis", 20, cpu_workers="2"),
            observation(1, "rust-native", 10, cpu_workers="1"),
        ])
        row = self.case_rows()["rust-native"]
        self.assertEqual(row["ok_blocks"], "1")
        self.assertEqual(row["unmatched_scope_blocks"], "1")
        self.assertEqual(row["paired_blocks"], "0")
        self.assertEqual(row["median_speedup"], "")

    def test_matched_blocks_with_different_worker_scopes_stay_separate(self):
        self.plan["repeats"] = 2
        self.run_report([
            observation(1, "blis", 20, cpu_workers="1"),
            observation(1, "rust-native", 10, cpu_workers="1"),
            observation(2, "blis", 20, cpu_workers="2"),
            observation(2, "rust-native", 40, cpu_workers="2"),
        ])
        row = self.case_rows()["rust-native"]
        self.assertEqual(row["scope"], "mixed")
        self.assertEqual(row["median_ns"], "")
        self.assertEqual(row["median_speedup"], "")
        ratios = {
            row["scope"]: float(row["median_speedup"]) for row in self.rows("route-results.csv")
            if row["provider"] == "rust-native"
        }
        self.assertEqual(ratios, {"protocol=routine;cpu_workers=1": 2., "protocol=routine;cpu_workers=2": .5})

    def test_reports_unavailable_baseline_and_both_planned_exclusions(self):
        self.plan["providers"].append("other")
        self.plan["schedule"][0].update(status="unsupported", reason="no CGEMM")
        self.plan["schedule"].append({
            "case": CASE, "provider": "other", "status": "memory-budget", "reason": "exceeds cap",
        })
        self.run_report([
            observation(1, "rust-native", 10),
            observation(1, "other", status="memory-budget", route=""),
        ])
        results = self.case_rows()
        self.assertEqual(results["blis"]["unsupported_blocks"], "1")
        self.assertEqual(results["blis"]["planned_reason"], "no CGEMM")
        self.assertEqual(results["other"]["memory_budget_blocks"], "1")
        self.assertEqual(results["rust-native"]["paired_blocks"], "0")
        self.assertEqual(results["rust-native"]["median_speedup"], "")
        coverage = {row["provider"]: row for row in self.rows("coverage.csv")}
        self.assertEqual(coverage["blis"]["unsupported_cases"], "1")
        self.assertEqual(coverage["other"]["memory_budget_cases"], "1")

    def test_routes_have_distinct_ratios_and_mixed_blocks_are_unpaired(self):
        self.plan["repeats"] = 3
        self.run_report([
            observation(1, "blis", 20), observation(1, "rust-native", 10, route="sme"),
            observation(2, "blis", 20), observation(2, "rust-native", 40, route="portable"),
            observation(3, "blis", 20), observation(3, "rust-native", 1, route="mixed"),
        ])
        row = self.case_rows()["rust-native"]
        self.assertEqual(row["route"], "mixed")
        self.assertEqual(row["median_ns"], "")
        self.assertEqual(row["median_speedup"], "")
        routes = {
            row["route"]: row for row in self.rows("route-results.csv") if row["provider"] == "rust-native"
        }
        self.assertEqual(float(routes["sme"]["median_speedup"]), 2.)
        self.assertEqual(float(routes["portable"]["median_speedup"]), 0.5)
        self.assertEqual(routes["mixed"]["paired_blocks"], "0")

    def test_rejects_bad_schedule_and_observations(self):
        complete = [observation(1, "blis", 20), observation(1, "rust-native", 10)]
        self.assert_rejected(complete[:1], "missing scheduled observation")
        self.assert_rejected(complete + [complete[0]], "duplicate observation")
        self.assert_rejected(complete + [observation(2, "blis", 20)], "unplanned observation")
        for invalid in ("0", "nan", "inf"):
            with self.subTest(latency=invalid):
                self.assert_rejected(complete[:1] + [observation(1, "rust-native", invalid)], "positive finite median")
        self.assert_rejected(complete[:1] + [observation(1, "rust-native", 10, route="")],
                             "requires an execution route")
        self.assert_rejected(complete[:1] + [observation(1, "rust-native", 10, status="error")],
                             "only a successful observation can have timing")
        self.assert_rejected(complete[:1] + [observation(1, "rust-native", 10, prepare_us="-1")],
                             "prepare_us must be finite and nonnegative")
        self.plan["schedule"][1].update(status="unsupported", reason="no native route")
        self.assert_rejected(complete, "disagrees with planned unsupported")
        self.plan["schedule"].pop()
        self.assert_rejected(complete, "schedule must account for every case/provider pair")

    def test_preparation_is_measured_separately_from_steady_state(self):
        self.plan["repeats"] = 2
        self.run_report([
            observation(1, "blis", 20, prepare_us="0"),
            observation(1, "rust-native", 10, prepare_us="15"),
            observation(2, "blis", 20),
            observation(2, "rust-native", 10, prepare_us="25"),
        ])
        rows = self.case_rows()
        self.assertEqual(rows["blis"]["prepare_blocks"], "0")
        self.assertEqual(rows["blis"]["median_prepare_us"], "")
        candidate = rows["rust-native"]
        self.assertEqual(candidate["prepare_blocks"], "2")
        self.assertEqual(float(candidate["median_prepare_us"]), 20.)
        self.assertEqual(float(candidate["min_prepare_us"]), 15.)
        self.assertEqual(float(candidate["max_prepare_us"]), 25.)
        self.assertEqual(float(candidate["median_speedup"]), 2.)
        route = next(row for row in self.rows("route-results.csv") if row["provider"] == "rust-native")
        self.assertEqual(float(route["median_prepare_us"]), 20.)
        self.assertIn("prepare 20 µs (2 blocks)", (self.output / "report.md").read_text())

    def test_rates_have_units_and_follow_execution_routes(self):
        self.plan["repeats"] = 2
        self.run_report([
            observation(1, "blis", 20, rate_unit="GFLOP/s", rate="50"),
            observation(2, "blis", 25, rate_unit="GFLOP/s", rate="40"),
            observation(1, "rust-native", 10, route="sme", rate_unit="GFLOP/s", rate="100"),
            observation(2, "rust-native", 40, route="portable", rate_unit="GFLOP/s", rate="25"),
        ])
        rows = self.case_rows()
        self.assertEqual((rows["blis"]["rate_unit"], rows["blis"]["median_rate"]), ("GFLOP/s", "45.0"))
        self.assertEqual(rows["rust-native"]["median_rate"], "")
        rates = {row["route"]: float(row["median_rate"]) for row in self.rows("route-results.csv")}
        self.assertEqual(rates, {"blis": 45., "sme": 100., "portable": 25.})

    def test_profiles_cover_matched_cases_and_keep_scopes_and_routes_distinct(self):
        self.plan["repeats"] = 2
        self.plan["providers"].append("openblas")
        incomplete = "L3-cgemm-incomplete"
        second_scope = "L3-cgemm-second-scope"
        first = self.plan["cases"][0]
        first["family"] = "dense-products"
        self.plan["cases"].extend(({**first, "case": incomplete}, {**first, "case": second_scope}))
        self.plan["schedule"] = [
            {"case": case["case"], "provider": provider, "status": "scheduled", "reason": ""}
            for case in self.plan["cases"] for provider in self.plan["providers"]
        ]
        skip = next(cell for cell in self.plan["schedule"]
                    if cell["case"] == incomplete and cell["provider"] == "openblas")
        skip.update(status="unsupported", reason="operation unavailable")
        self.run_report([
            observation(1, "blis", 20), observation(1, "rust-native", 10, route="sme"),
            observation(1, "openblas", 30),
            observation(2, "blis", 5), observation(2, "rust-native", 10, route="sme"),
            observation(2, "openblas", status="invalid", reason="residual"),
            *(observation(block, provider, 10, case=incomplete)
              for block in (1, 2) for provider in PROVIDERS),
            *(observation(block, provider, latency, case=second_scope, cpu_workers="2",
                          route="mixed" if provider == "rust-native" and block == 2 else None)
              for block in (1, 2) for provider, latency in (("blis", 5), ("rust-native", 20), ("openblas", 10))),
        ])
        profile_rows = self.rows("performance-profiles.csv")
        self.assertTrue(all(row["family"] == "dense-products" for row in profile_rows))
        self.assertEqual({row["scope"] for row in profile_rows}, {"protocol=routine", "protocol=routine;cpu_workers=2"})
        first_scope = [row for row in profile_rows if row["scope"] == "protocol=routine"]
        self.assertEqual({float(row["ratio_to_fastest"]) for row in first_scope}, {1., 1.5})
        lookup = {(row["provider"], float(row["ratio_to_fastest"])): row for row in first_scope}
        self.assertEqual(lookup["blis", 1.]["fraction_within_ratio"], "0.0")
        self.assertEqual(lookup["blis", 1.5]["fraction_within_ratio"], "1.0")
        self.assertEqual(lookup["rust-native", 1.5]["route"], "sme")
        self.assertEqual(lookup["openblas", 1.5]["failed_cases"], "1")
        self.assertEqual(lookup["openblas", 1.5]["fraction_within_ratio"], "0.0")
        self.assertEqual(
            {row["matched_blocks"] for row in profile_rows if "workers" in row["scope"]}, {"1"},
        )
        counts, = self.rows("performance-profile-coverage.csv")
        self.assertEqual((counts["planned_cases"], counts["eligible_cases"], counts["profile_cases"]),
                         ("3", "2", "2"))
        self.assertEqual((counts["excluded_cases"], counts["matched_blocks"], counts["excluded_blocks"]),
                         ("1", "3", "1"))
        self.assertEqual(json.loads(counts["exclusion_counts"]),
                         {"block:mixed-route": 1, "case:incomplete-provider-schedule": 1})
        self.assertTrue(all(row["family"] == "dense-products" for row in self.rows("coverage.csv")))

    def test_profiles_derive_lapack_family_and_omit_always_unsupported_provider(self):
        self.plan["cases"][0].update(level="LAPACK", routine="dgetrf")
        self.plan["providers"].append("none")
        self.plan["schedule"].append({
            "case": CASE, "provider": "none", "status": "unsupported", "reason": "no LAPACK",
        })
        self.run_report([observation(1, "blis", 20), observation(1, "rust-native", 10)])
        rows = self.rows("performance-profiles.csv")
        self.assertEqual({row["family"] for row in rows}, {"lapack-lu-cholesky"})
        self.assertEqual({row["provider"] for row in rows}, set(PROVIDERS))
        counts, = self.rows("performance-profile-coverage.csv")
        self.assertEqual(json.loads(counts["providers"]), list(PROVIDERS))
        self.assertEqual(counts["matched_blocks"], "1")


if __name__ == "__main__":
    unittest.main()
