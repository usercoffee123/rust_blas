"""Regression checks for headline claims without running timing cases."""

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


REPORT = runpy.run_path(str(Path(__file__).with_name("report-blas-comparison.py")))
RUNNER = runpy.run_path(str(Path(__file__).with_name("run-blas-comparison.py")))


class SweepTests(unittest.TestCase):
    def test_cpu_speedup_excludes_gpu_and_route_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            reports = {}
            for workers in (1, 2, 4, 8):
                report = out / str(workers)
                report.mkdir()
                reports[workers] = report
                rows = [
                    ("L3-sgemm-test-nn", "openblas", "openblas", 100 / workers, "1", 0, 1),
                    ("L3-sgemm-test-nn", "metal", "gpu", 80, "1.25", 0, 1),
                    ("L3-dgemm-test-nn", "openblas", "openblas", 200 / workers, "1", 0, 1),
                    ("L3-dgemm-test-nn", "metal", "sme" if workers == 1 else "portable", 180, "1.11", 0, 1),
                ]
                REPORT["csv_file"](report / "case-results.csv",
                                   "case backend actual median_ns median_speedup failed_runs valid_runs".split(), rows)
            with redirect_stdout(StringIO()):
                RUNNER["write_sweep"](out, reports, "metal")
            with (out / "thread-sweep.csv").open(newline="") as stream:
                rows = {(row["case"], row["backend"], row["cpu_worker_cap"]): row for row in csv.DictReader(stream)}
            self.assertEqual(len(rows), 16)
            gpu = rows["L3-sgemm-test-nn", "metal", "8"]
            self.assertEqual(gpu["configured_cpu_workers"], "")
            self.assertEqual(gpu["speedup_vs_one_worker"], "")
            self.assertEqual(rows["L3-sgemm-test-nn", "openblas", "8"]["speedup_vs_one_worker"], "8.0")
            self.assertEqual(rows["L3-dgemm-test-nn", "metal", "8"]["speedup_vs_one_worker"], "")


class VerdictTests(unittest.TestCase):
    def setUp(self):
        scope = REPORT["Scope"]("large", "routine", "comparison", 1)
        self.case = REPORT["Case"](scope, "3", "L3-sgemm-test-nn")

    def outcome(self, ratios, backend="metal", routes=("gpu",), failed=None, baseline_failed=None, notes=None):
        summary = REPORT["CaseSummary"]
        entries = [
            summary(self.case, "openblas", [100.] * 5, [1.] * 5, 0, ("openblas",), Counter(baseline_failed)),
            summary(self.case, backend, [100. / ratio for ratio in ratios], ratios, 0, routes, Counter(failed)),
        ]
        row, = REPORT["verdict_rows"](entries, 0.05, notes, confirm=True)
        return dict(zip(REPORT["VERDICT_FIELDS"], row))

    def test_speedup_and_practical_margin(self):
        for ratio, expected in ((1.15, "rust-faster"), (0.85, "rust-slower"), (1.02, "within-margin")):
            with self.subTest(ratio=ratio):
                self.assertEqual(self.outcome([ratio] * 6)["verdict"], expected)
        self.assertEqual(self.outcome([0.9, 0.95, 1.0, 1.05, 1.1, 1.2])["verdict"], "inconclusive")
        self.assertEqual(self.outcome([1.15] * 5)["verdict"], "pilot")

    def test_exact_interval_and_multiple_comparisons(self):
        self.assertEqual(REPORT["spread"](list(range(5)))[-2:], (None, None))
        self.assertEqual(REPORT["spread"](list(range(6)))[-2:], (0, 5))
        self.assertEqual(REPORT["spread"](list(range(10)))[-2:], (1, 8))
        self.assertEqual(REPORT["holm"]([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

        summary = REPORT["CaseSummary"]
        rows = []
        for index in range(2):
            case = REPORT["Case"](self.case.scope, self.case.level, f"L3-sgemm-{index}-nn")
            rows.extend((summary(case, "openblas", [100.] * 6, [1.] * 6, 0, ("openblas",), Counter()),
                         summary(case, "portable", [80.] * 6, [1.25] * 6, 0, ("portable",), Counter())))
        decisions = [dict(zip(REPORT["VERDICT_FIELDS"], row))
                     for row in REPORT["verdict_rows"](rows, 0.05, confirm=True)]
        self.assertTrue(all(row["verdict"] == "rust-faster" for row in decisions))
        self.assertTrue(all(row["familywise_verdict"] == "inconclusive" for row in decisions))
        self.assertEqual(self.outcome([1.25] * 10)["familywise_verdict"], "rust-faster")
        adaptive = self.outcome([1.25] * 10, notes={self.case: {"adaptive-sampling"}})
        self.assertEqual(adaptive["familywise_verdict"], "inconclusive")
        self.assertEqual(adaptive["confirmation_notes"], "adaptive-sampling")

    def test_gpu_claims_require_actual_gpu_route(self):
        gpu = self.outcome([1.15] * 5)
        fallback = self.outcome([1.15] * 5, routes=("sme",))
        mixed = self.outcome([1.15] * 5, routes=("gpu", "portable"))
        self.assertEqual(gpu["execution"], "metal-gpu")
        self.assertEqual(fallback["execution"], "sme-cpu-fallback")
        self.assertEqual(mixed["verdict"], "mixed-route")

    def test_unpaired_and_invalid_outcomes(self):
        self.assertEqual(self.outcome([])["verdict"], "unpaired")
        self.assertEqual(self.outcome([1.15] * 5, failed={"invalid": 1})["verdict"], "invalid")
        self.assertEqual(self.outcome([1.15] * 5, baseline_failed={"invalid": 1})["verdict"], "invalid")

    def test_raw_samples_match_floor_and_summary(self):
        attempt = REPORT["Attempt"]("ok", "portable", 100_000_000., "", "", "0", 1, 100_000_000., 100_000_000.)
        attempts = {self.case: {"portable": attempt}}
        header = "case,backend,round,actual,calls,timed_seconds,ns_per_call\n"
        row = f"{self.case.name},portable,1,portable,2,0.2,100000000\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = root / "samples.csv"
            samples.write_text(header + row)
            evidence, = REPORT["verify_samples"](root, attempts, 0.2)
            self.assertEqual(evidence[-5:], (1, 2, 0.2, 0.2, 0.2))
            with self.assertRaisesRegex(ValueError, "invalid raw sample"):
                list(REPORT["verify_samples"](root, attempts, 0.21))
            samples.write_text(header + row + row)
            with self.assertRaisesRegex(ValueError, "invalid raw sample"):
                list(REPORT["verify_samples"](root, attempts, 0.2))
            samples.write_text(header + row.replace("0.2,100000000", "0.4,200000000"))
            with self.assertRaisesRegex(ValueError, "summary and raw samples disagree"):
                list(REPORT["verify_samples"](root, attempts, 0.2))

    def test_intel_example_checks_call_count_instead_of_time_floor(self):
        scope = REPORT["Scope"]("onemkl-2026.2", "intel-100", "comparison", 1)
        case = REPORT["Case"](scope, "3", REPORT["INTEL_EXAMPLE"])
        attempt = REPORT["Attempt"]("ok", "gpu", 1_000_000., "", "", "0", 1, 1_000_000., 1_000_000.)
        attempts = {case: {"metal": attempt}}
        header = "case,backend,round,actual,calls,timed_seconds,ns_per_call\n"
        row = f"{case.name},metal,1,gpu,100,0.1,1000000\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = root / "samples.csv"
            samples.write_text(header + row)
            evidence, = REPORT["verify_samples"](root, attempts, 0.25)
            self.assertEqual(evidence[-5:], (1, 100, 0.1, 0.1, 0.))
            samples.write_text(header + row.replace(",100,0.1,", ",50,0.05,"))
            with self.assertRaisesRegex(ValueError, "invalid raw sample"):
                list(REPORT["verify_samples"](root, attempts, 0.25))

    def test_cohort_rejects_duplicate_order_or_a_changed_plan(self):
        attempt = REPORT["Attempt"]("ok", "portable", 1., "", "", "0", 3, 1., 1.)
        recording = REPORT["Recording"]
        def run(index, order, sample_ms):
            return recording(Path(str(index)), {"order_seed": str(order), "sample_ms": str(sample_ms)},
                             {self.case: {"portable": attempt}}, str(index), [])
        with self.assertRaisesRegex(ValueError, "repeated case-order seed"):
            REPORT["confirmation_notes"]([run(1, 50, 200), run(2, 50, 200)])
        with self.assertRaisesRegex(ValueError, "different sampling plan"):
            REPORT["confirmation_notes"]([run(1, 50, 200), run(2, 51, 100)])
        self.assertEqual(REPORT["confirmation_notes"]([run(1, 50, 200), run(2, 51, 200)]), {})


class PlannedReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plan_path = self.root / "plan.json"
        self.plan = {
            "arguments": ["--tier", "large", "--seed", "42", "--timing", "routine", "--threads", "1",
                          "--backend", "openblas", "--backend", "portable", "--sample-ms", "200", "--rounds", "5"],
            "cases": ["L3-sgemm-test-nn"], "repeats": 6, "margin_percent": 5, "first_order_seed": 50,
            "openblas_sha256": "a" * 64, "benchmark_sha256": "b" * 64, "revision": "example", "rustc": "rustc example",
        }

    def write_run(self, index, invalid=None, missing=None, rounds=5, sample_ms=200, route=None):
        path = self.root / f"run-{index + 1:02}"
        path.mkdir(exist_ok=True)
        order = str(self.plan["first_order_seed"] + index)
        arguments = self.plan["arguments"] + ["--case-file", "/archived/cases.txt", "--order-seed", order,
                                              "--out", f"/archived/run-{index + 1:02}"]
        metadata = {"status": "complete", "tier": "large", "seed": 42, "order_seed": order,
                    "case_count": len(self.plan["cases"]), "timing": "routine", "cpu_workers_requested": 1,
                    "openblas_threads": 1, "scaling": "false", "sample_ms": sample_ms, "rounds": 5,
                    "workflow_rounds": 5, "arguments": json.dumps(arguments),
                    "invalid_case_backend_pairs": int(invalid is not None)}
        for name in ("openblas_sha256", "benchmark_sha256", "revision", "rustc"):
            metadata[name] = self.plan[name]
        (path / "run.txt").write_text("".join(f"{key}={value}\n" for key, value in metadata.items()))
        (path / "cases.txt").write_text("\n".join(self.plan["cases"]) + "\n")
        summaries, comparisons, samples, failures = [], [], [], []
        backends = [value for value in REPORT["BACKENDS"] if value in self.plan["arguments"]]
        for case in self.plan["cases"]:
            level = REPORT["CASE_LEVELS"][case.partition("-")[0]]
            timing = "end-to-end" if level == "workflow" else "routine"
            columns = dict.fromkeys(REPORT["BACKENDS"], ("", ""))
            for backend in backends:
                if (case, backend) == missing:
                    continue
                backend_route = {"openblas": "openblas", "portable": "portable", "native": "sme", "metal": "gpu"}[backend]
                actual = route if route is not None and backend == "metal" else backend_route
                if (case, backend) == invalid:
                    summaries.append((case, level, backend, "invalid", "", 0, "", "", "", "", "", "", timing, 1))
                    columns[backend] = ("", "invalid")
                    failures.append((case, backend, actual, 0, 0, "1.2", "1.3"))
                    continue
                calls = 2 if backend == "openblas" else 4
                ns = 200_000_000 / calls
                summaries.append((case, level, backend, "ok", actual, rounds, ns, ns, ns, "", "", "0", timing, 1))
                columns[backend] = (ns / 1000, actual)
                for number in range(1, rounds + 1):
                    samples.append((case, number, backend, actual, calls, 0.2, ns, 0, timing, 1, 0.2001))
            comparisons.append((case, level, *(field for backend in REPORT["BACKENDS"] for field in columns[backend]), timing, 1))
        REPORT["csv_file"](path / "summary.csv", "case level backend status actual rounds median_ns min_ns max_ns rate_unit rate prepare_us timing cpu_workers".split(), summaries)
        REPORT["csv_file"](path / "comparison.csv", "case level openblas_us openblas_actual portable_us portable_actual native_us native_actual metal_us metal_actual timing cpu_workers".split(), comparisons)
        REPORT["csv_file"](path / "samples.csv", "case round backend actual calls timed_seconds ns_per_call prepare_us timing cpu_workers wall_seconds".split(), samples)
        with (path / "validation.tsv").open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(REPORT["VALIDATION_HEADER"])
            writer.writerows(failures)
        return path

    def invoke(self, out, paths, with_plan=True):
        arguments = ["report", "--out", str(out)]
        if with_plan:
            self.plan_path.write_text(json.dumps(self.plan))
            arguments += ["--plan", str(self.plan_path)]
        with patch("sys.argv", [*arguments, *map(str, paths)]):
            REPORT["main"]()

    def test_only_full_planned_report_confirms(self):
        paths = [self.write_run(index) for index in range(self.plan["repeats"])]
        for with_plan in (False, True):
            out = self.root / ("confirmed" if with_plan else "exploratory")
            self.invoke(out, reversed(paths), with_plan)
            row, = REPORT["read_rows"](out / "wins-losses.csv")
            self.assertEqual(row["verdict"], "rust-faster")
            text = (out / "report.md").read_text()
            if with_plan:
                self.assertEqual(row["familywise_verdict"], "rust-faster")
                self.assertIn("Frozen plan SHA-256", text)
                self.assertIn("Holm family contains 3 tests", text)
            else:
                self.assertEqual(row["familywise_verdict"], "inconclusive")
                self.assertEqual(row["confirmation_notes"], "no-confirmation-plan")
                self.assertIn("Exploratory report", text)
        out = self.root / "subset"
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            self.invoke(out, paths[:-1])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("expected 6 planned runs, got 5", stderr.getvalue())
        self.assertFalse(out.exists())

    def test_strict_plan_rejects_missing_arms_rounds_and_changed_metadata(self):
        case = self.plan["cases"][0]
        for options, reason in (({"missing": (case, "portable")}, "arms differ"),
                                ({"rounds": 4}, "route or round count"),
                                ({"sample_ms": 100}, "sample_ms differs")):
            with self.subTest(options=options):
                paths = [self.write_run(0, **options)] + [self.write_run(index) for index in range(1, 6)]
                stderr = StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    self.invoke(self.root / "rejected", paths)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(reason, stderr.getvalue())

    def test_invalid_and_mixed_arms_stay_in_the_registered_family(self):
        self.plan["cases"].append("L3-sgemm-mixed-nn")
        self.plan["arguments"] += ["--backend", "metal"]
        bad = self.plan["cases"][0], "portable"
        paths = [self.write_run(index, invalid=bad if index == 0 else None, route="portable" if index == 0 else "gpu")
                 for index in range(6)]
        out = self.root / "failure-report"
        self.invoke(out, paths)
        rows = {(row["case"], row["backend"]): row for row in REPORT["read_rows"](out / "wins-losses.csv")}
        self.assertEqual(rows[bad]["familywise_verdict"], "invalid")
        self.assertEqual(rows[self.plan["cases"][0], "metal"]["familywise_verdict"], "mixed-route")
        self.assertEqual(float(rows[bad]["holm_p_faster"]), 1.)
        self.assertEqual(float(rows[self.plan["cases"][1], "portable"]["holm_p_faster"]), 12 / 64)
        self.assertIn("Holm family contains 12 tests", (out / "report.md").read_text())

        (paths[0] / "validation.tsv").write_text("\t".join(REPORT["VALIDATION_HEADER"]) + "\n")
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            self.invoke(self.root / "missing-validation", paths)
        self.assertEqual(error.exception.code, 2)
        self.assertIn("validation failures disagree", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
