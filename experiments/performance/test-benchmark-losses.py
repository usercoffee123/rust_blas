"""Checks for complete-pair speedup counts and native latency rankings."""

from pathlib import Path
import runpy
import unittest


RANK = runpy.run_path(str(Path(__file__).with_name("rank-benchmark-losses.py")))
Plan = RANK["REPORT"]["Plan"]
Attempt = RANK["REPORT"]["Attempt"]


def analyze(pairs):
    providers = ["openblas", "native"]
    blocks = len(next(iter(pairs.values())))
    catalog = {name: dict(case=name, level="3", routine="gemm", precision="f32", protocol="routine")
               for name in pairs}
    schedule = {(name, provider): ("scheduled", "") for name in catalog for provider in providers}
    plan = Plan(catalog, providers, "openblas", blocks, schedule, "test")
    observations = {}
    for case, values in pairs.items():
        for i, block in enumerate(values, 1):
            for provider, elapsed in zip(providers, block):
                observations[i, case, provider] = (
                    elapsed if isinstance(elapsed, Attempt) else Attempt("ok", provider, elapsed, "")
                )
    return RANK["analyze"](plan, observations)


class LossRankingTests(unittest.TestCase):
    def test_strict_cutoffs_and_distinct_rankings(self):
        result = analyze({
            "big": [(10000, 12000)], "small": [(100, 400)], "equal": [(10, 10)],
            "threshold": [(105, 100)], "fast": [(106, 100)],
        })
        self.assertEqual((result["wins"], result["wins_5pct"], result["ties"]), (2, 1, 1))
        self.assertEqual(result["absolute"][0], ("big", 10 / 12, 2.0))
        self.assertEqual(result["relative"][0], ("small", 0.25, 0.3))

    def test_medians_are_paired_before_aggregating(self):
        # The difference of independent medians is 250 ns. The paired median is 200 ns.
        result = analyze({"case": [(100, 200), (150, 1000), (200, 400)]})
        self.assertEqual(result["absolute"], [("case", 0.5, 0.2)])

    def test_partial_invalid_and_unmatched_scopes_are_excluded(self):
        invalid = Attempt("invalid", "", None, "validation")
        mismatch = Attempt("ok", "native", 1, "", ("different",))
        result = analyze({
            "invalid": [(invalid, invalid), (200, 1)],
            "unmatched": [(100, mismatch), (200, 1)],
        })
        self.assertEqual(result["invalid"], ["invalid"])
        self.assertEqual(result["other_exclusions"], 1)
        self.assertEqual(result["valid"], 0)
        self.assertIn("median speedup n/a", RANK["render"](result, 3))

    def test_route_changes_exclude_the_whole_case(self):
        changed = Attempt("ok", "portable", 2, "")
        result = analyze({"mixed": [(100, 10), (100, changed)]})
        self.assertEqual(result["other_exclusions"], 1)
        self.assertEqual(result["wins"], 0)


if __name__ == "__main__":
    unittest.main()
