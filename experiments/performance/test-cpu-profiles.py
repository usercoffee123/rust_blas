"""Offline checks for the matched CPU profiles."""

from collections import Counter
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

PROFILES = runpy.run_path(str(Path(__file__).with_name("cpu-profiles.py")))


class ProfileTests(unittest.TestCase):
    def test_budget_and_counterbalanced_caps(self):
        for profile, seconds in (("small", 600), ("medium", 1800), ("large", 3600)):
            jobs = PROFILES["schedule"](profile)
            self.assertEqual(sum(j["seconds"] for j in jobs), seconds)
            caps = [1] if profile == "small" else [1, 2, 4, 8, 16]
            for level in PROFILES["LEVELS"]:
                subset = [j for j in jobs if j["level"] == level]
                self.assertEqual([j["cap"] for j in subset], caps + caps[::-1])
                self.assertEqual(Counter(j["order_seed"] for j in subset),
                                 {8241: len(caps), 8241 ^ (1 << 32): len(caps)})

    def test_profiles_are_nested_and_keep_each_precision(self):
        names = set((PROFILES["HERE"] / "cpu-baseline.txt").read_text().split())
        for key in ("MIXED_DOT", "MEDIUM", "LARGE"):
            names.update(PROFILES[key])
        catalog = [dict(level="3", routine="gemm", precision="f64", case=name,
                        protocol="routine", peak_bytes=16) for name in sorted(names)]
        catalog.extend([dict(level="2", routine="gemv", precision=precision,
                             case=precision, protocol="routine", peak_bytes=1)
                        for precision in ("f32", "f64", "c32", "c64")])
        previous = {"f32", "f64", "c32", "c64"}
        for profile in ("small", "medium", "large"):
            selected = {c["case"] for c in PROFILES["select"](catalog, profile)}
            self.assertLess(previous, selected)
            previous = selected
        with self.assertRaises(ValueError):
            PROFILES["select"](catalog[1:], "large")

    def test_pairing_scaling_and_exclusion(self):
        cases = [dict(level="3", routine="gemm", case=name) for name in ("ok", "missing")]
        times = {}
        for block, factor in ((1, 1), (2, 10)):
            for cap in (1, 2):
                times[block, cap, "ok", "portable"] = (1000 * factor / cap, 0.1)
                times[block, cap, "ok", "openblas"] = (600 * factor, 0.1)
        with TemporaryDirectory() as root:
            out = Path(root)
            PROFILES["report"](out, cases, [1, 2], times)
            rows = PROFILES["read_rows"](out / "comparison.csv")
            self.assertEqual(float(rows[2]["rust_speedup"]), 2.)
            self.assertEqual(float(rows[2]["openblas_speedup"]), 1.)
            self.assertAlmostEqual(float(rows[2]["rust_vs_openblas"]), 1.2)
            self.assertEqual(rows[3]["status"], "excluded")
            self.assertEqual(rows[3]["rust_vs_openblas"], "")

    def test_worker_evidence(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            (path / "cases.txt").write_text("test\n")
            (path / "validation.tsv").write_text("case\tbackend\n")
            (path / "run.txt").write_text(
                "status=complete\ncase_count=1\ncpu_sweep=true\ncompiled_threading=true\n"
                "cpu_workers_requested=2\nopenblas_threads=2\ntiming=routine\nrounds=3\n"
                "invalid_case_backend_pairs=0\n")
            samples = [dict(case="test", backend=p, actual=p, round=r, ns_per_call=2,
                            timed_seconds=0.1, calls=50000000, timing="routine", cpu_workers=2)
                       for p in ("portable", "openblas") for r in (1, 2, 3)]

            def collect(rows, cap=2):
                PROFILES["write_csv"](path / "samples.csv", rows)
                return PROFILES["collect"](path, dict(cap=cap, level="1"), ["test"], {}, False, 0)

            self.assertEqual(len(collect(samples)[0]), 2)
            with self.assertRaises(ValueError):
                collect(samples, 4)
            for change in (dict(actual="mixed"), dict(ns_per_call="nan"), dict(round=1)):
                with self.assertRaises(ValueError):
                    collect(samples[:-1] + [dict(samples[-1], **change)])
            with self.assertRaises(ValueError):
                collect(samples[:-1])


if __name__ == "__main__":
    unittest.main()
