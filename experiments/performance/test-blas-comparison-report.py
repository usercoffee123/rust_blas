"""Regression checks for headline claims without running timing cases."""

from collections import Counter
from pathlib import Path
import runpy
import tempfile
import unittest


REPORT = runpy.run_path(str(Path(__file__).with_name("report-blas-comparison.py")))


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
        row, = REPORT["verdict_rows"](entries, 0.05, notes)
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
        decisions = [dict(zip(REPORT["VERDICT_FIELDS"], row)) for row in REPORT["verdict_rows"](rows, 0.05)]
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


if __name__ == "__main__":
    unittest.main()
