"""Offline checks for workload selection, planning, and worker evidence."""

from argparse import Namespace
from contextlib import redirect_stderr
import fcntl
import os
from io import StringIO
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


LAUNCHER = runpy.run_path(str(Path(__file__).with_name("run-benchmark-suite.py")))
CORE = "L3-dgemm-128x128x128-nn"
DISPATCH = "L3-sgemm-2048x2048x2048-nn-dispatch"
WORKFLOW = "workflow-ndarray-dgemm-96x112x64-stepped-reused"
INTEL = "L3-sgemm-2000x2000x2000-nn"


def case(name=CORE, **options):
    return {"case": name, "level": "3", "routine": "gemm", "precision": "f64",
            "m": 128, "n": 128, "k": 128, "engine": "broad", "inc": 1,
            "protocol": "routine", "peak_bytes": 4096} | options


def selection(**options):
    return Namespace(**({"suite": ["core"], "tier": "standard", "case_id": [],
                         "case_file": None, "case": []} | options))


class CatalogTests(unittest.TestCase):
    def test_cli_normalizes_suite_defaults_and_rejects_unscoped_all_sizes(self):
        main = LAUNCHER["main"]
        captured = []
        with patch.dict(main.__globals__, {"run": captured.append}), patch(
            "sys.argv", ["benchmark", "--suite", "core", "--suite", "core", "--tier", "smoke", "--list"]
        ):
            main()
        args, = captured
        self.assertEqual((args.suite, args.sample_ms, args.rounds), (["core"], 20, 2))
        errors = StringIO()
        with patch("sys.argv", ["benchmark", "--all-sizes", "--list"]), redirect_stderr(errors):
            with self.assertRaises(SystemExit) as caught:
                main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--all-sizes requires --suite intel", errors.getvalue())

    def test_layout_fields_and_duplicate_inventory(self):
        header = "case\tlevel\troutine\tprecision\tm\tn\tk\tpad\tinc\ttransposes\tprotocol\tpeak_bytes\n"
        data = f"{CORE}\t3\tgemm\tf64\t128\t128\t128\t3\t-2\tNN\troutine\t4096\n"
        with patch("subprocess.check_output", return_value=header + data):
            entry, = LAUNCHER["load_catalog"](Path("worker"), ["--tier", "small"], "broad")
        self.assertEqual(tuple(entry[name] for name in ("m", "pad", "inc", "peak_bytes")), (128, 3, -2, 4096))
        self.assertEqual(entry["engine"], "broad")
        for output in (header, header + data + data):
            with self.subTest(output=output), patch("subprocess.check_output", return_value=output):
                with self.assertRaisesRegex(ValueError, "empty or contains duplicate IDs"):
                    LAUNCHER["load_catalog"](Path("worker"), [], "broad")

    def test_suite_filters_exact_substring_and_file(self):
        catalogs = {"broad": [case(), case(DISPATCH, precision="f32"), case(WORKFLOW, level="workflow")],
                    "intel": [case(INTEL, engine="intel", precision="f32")]}
        choose = LAUNCHER["select_cases"]
        for suite, expected in (("core", CORE), ("dispatch", DISPATCH), ("workflow", WORKFLOW), ("intel", INTEL)):
            result, = choose(selection(suite=[suite]), catalogs)
            self.assertEqual((result["case"], result["suite"]), (expected, suite))
        args = selection(suite=["core", "intel", "dispatch", "workflow"],
                         case_id=[INTEL], case=["stepped-reused"])
        self.assertEqual([row["case"] for row in choose(args, catalogs)], [INTEL, WORKFLOW])
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "cases.txt"
            manifest.write_text(f"# comment\n{CORE}\n")
            self.assertEqual([row["case"] for row in choose(selection(case_file=manifest), catalogs)], [CORE])
            manifest.write_text(f"{CORE}\n{CORE}\n")
            with self.assertRaisesRegex(ValueError, "unique case IDs"):
                choose(selection(case_file=manifest), catalogs)
        with self.assertRaisesRegex(ValueError, "unavailable case IDs"):
            choose(selection(case_id=[DISPATCH]), catalogs)
        with self.assertRaisesRegex(ValueError, "no selected benchmark cases"):
            choose(selection(case=["unavailable"]), catalogs)


class PlanTests(unittest.TestCase):
    def test_resume_rejects_an_output_directory_in_use(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (root / ".run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "another benchmark process is using"):
                    LAUNCHER["run"](Namespace(list=False, catalog=False, out=root, resume=True))

    def test_cuda_requires_a_device_and_an_fp32_product(self):
        def reason(entry, visible=True):
            paths = {"cuda": Path("worker")} if visible else {}
            return LAUNCHER["supported"](entry, "cuda", Namespace(threads=1), paths,
                                         set(), set(), False, False)

        product = case(DISPATCH, precision="f32")
        self.assertIn("NVIDIA", reason(product, visible=False))
        self.assertIn("FP32", reason(case()))
        self.assertEqual(reason(product), "")
        self.assertEqual(reason(case(INTEL, precision="f32", engine="intel")), "")

    def test_provider_capability_reasons(self):
        def supports(entry, provider, *, exports=(), faer_ids=(), threads=1):
            return LAUNCHER["supported"](entry, provider, Namespace(threads=threads), {},
                                         set(exports), set(faer_ids), False, False)

        dot = case("L1-cdotc-256-inc1", level="1", precision="c32", routine="dotc")
        self.assertEqual(supports(dot, "blis", exports=["cblas_cdotc_sub"]), "")
        self.assertEqual(supports(dot, "blis", exports=["cblas_cdotc"]), "missing cblas_cdotc_sub")
        self.assertIn("negative increment", supports(dot | {"inc": -1}, "blis", exports=["cblas_cdotc_sub"]))
        self.assertIn("no paired BLIS adapter", supports(case("LAPACK-dgetrf-128", level="LAPACK", routine="getrf"), "blis"))
        self.assertIn("no matched faer implementation", supports(case(), "faer", faer_ids=[("intel", CORE)]))
        self.assertEqual(supports(case(), "faer", faer_ids=[("broad", CORE)]), "")
        self.assertIn("CPU GEMM", supports(dot, "openblas", threads=2))

    def test_x86_workers_isolate_portable_vector_kernels(self):
        prepare = LAUNCHER["prepare"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "libopenblas"
            library.write_bytes(b"library")

            def build(target, features, out):
                worker = out / (target + ("-x86" if "x86" in features else ""))
                worker.write_text(",".join(features))
                return worker

            args = selection(provider=["portable", "native", "avx2"], baseline="portable",
                             threads=1, timing="routine", list=False, catalog=False,
                             max_memory_mib=4, rounds=1, repeats=1, sample_ms=10,
                             seed=0, order_seed=0, shard_size=1, validate_only=False)
            with patch.dict(prepare.__globals__, {
                "hardware": lambda args: (True, False), "x86_host": lambda: True,
                "build": build, "load_catalog": lambda *args: [case()], "info": lambda *args: "offline",
            }), patch.dict(LAUNCHER["LEGACY"], {
                "resolve_openblas": lambda args: root, "shared_library": lambda directory: library,
                "usable_openblas": lambda *args: True,
            }):
                _, plan, workers, _ = prepare(args, root)
                args.threads = 4
                args.provider.append("openblas")
                with patch.dict(os.environ, {}, clear=True):
                    _, threaded, _, _ = prepare(args, root)
                    os.environ["OPENBLAS_THREAD_TIMEOUT"] = "20"
                    _, custom, _, _ = prepare(args, root)
            self.assertEqual(threaded["providers_provenance"]["openblas"]["thread_timeout_by_provider"],
                             {"native": "4", "avx2": "4", "portable": "4", "openblas": None})
            self.assertEqual(custom["providers_provenance"]["openblas"]["thread_timeout_by_provider"],
                             dict.fromkeys(args.provider, "20"))
            self.assertNotIn("x86", workers["broad"].read_text())
            self.assertIn("x86", workers["broad-x86"].read_text())
            self.assertEqual(plan["providers_provenance"]["native"]["cpu_policy"], "auto")
            self.assertEqual(plan["providers_provenance"]["avx2"]["cpu_policy"], "avx2")
            self.assertTrue(all(row["status"] == "scheduled" for row in plan["schedule"]))

    def test_budget_is_distinct_from_missing_provider_capability(self):
        prepare = LAUNCHER["prepare"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            worker = root / "worker"
            worker.write_bytes(b"worker")
            library = root / "libopenblas"
            library.write_bytes(b"library")
            # The host inputs fit; the Metal planner also budgets provider staging.
            entry = case(precision="f32", peak_bytes=3 << 20)
            args = selection(provider=["openblas", "native", "metal"], baseline="openblas",
                             threads=1, timing="routine", list=False, catalog=False,
                             max_memory_mib=4, rounds=3, repeats=2, sample_ms=100,
                             seed=0, order_seed=0, shard_size=1, validate_only=False)
            with patch.dict(prepare.__globals__, {
                "hardware": lambda args: (False, True), "build": lambda *args: worker,
                "load_catalog": lambda *args: [entry], "info": lambda *command: "offline",
            }), patch.dict(LAUNCHER["LEGACY"], {
                "resolve_openblas": lambda args: root, "shared_library": lambda directory: library,
                "usable_openblas": lambda *args: True,
            }):
                _, plan, _, _ = prepare(args, root)
        rows = {row["provider"]: row for row in plan["schedule"]}
        self.assertEqual(rows["openblas"]["status"], "scheduled")
        self.assertEqual(rows["native"]["status"], "unsupported")
        self.assertIn("SME2", rows["native"]["reason"])
        self.assertEqual((rows["metal"]["status"], rows["metal"]["estimated_peak_bytes"]), ("memory-budget", 6 << 20))
        self.assertEqual(plan["minimum_timed_seconds"], .6)


class WorkerTests(unittest.TestCase):
    def test_idle_reference_threads_only_get_short_timeout_for_threaded_rust(self):
        env = LAUNCHER["provider_environment"]
        paths = {"openblas": Path("libopenblas"), "blis": Path("libblis")}
        key = "OPENBLAS_THREAD_TIMEOUT"
        with patch.dict(os.environ, {}, clear=True):
            for provider in ("native", "portable", "avx2"):
                self.assertEqual(env(provider, 4, paths)[key], "4")
                self.assertNotIn(key, env(provider, 1, paths))
            for provider in ("openblas", "blis", "faer", "mlx", "cuda", "metal"):
                self.assertNotIn(key, env(provider, 4, paths))
            self.assertNotIn(key, os.environ)
            os.environ[key] = "18"
            for provider in ("native", "portable", "avx2", "openblas"):
                self.assertEqual(env(provider, 4, paths)[key], "18")

    def test_raw_timing_enforces_rounds_floor_and_intel_call_count(self):
        check = LAUNCHER["check_worker_timing"]
        args = Namespace(rounds=2, sample_ms=20)
        cases = [case(), case(INTEL, protocol="intel-100")]
        with TemporaryDirectory() as directory:
            worker = Path(directory) / "batch"
            worker.mkdir()
            summary = worker / "summary.csv"
            summary.write_text(f"case,status,median_ns\n{CORE},ok,2150\n{INTEL},ok,100000\n")
            samples = (f"{CORE},1,10000,0.023,2300\n", f"{CORE},2,10000,0.020,2000\n",
                       f"{INTEL},1,100,0.01,100000\n", f"{INTEL},2,100,0.01,100000\n")
            def write(rows):
                (worker / "samples.csv").write_text("case,round,calls,timed_seconds,ns_per_call\n" + "".join(rows))

            write(samples)
            self.assertTrue(check(args, cases, worker))
            for malformed in (samples[:-1], samples + samples[:1],
                              samples[:1] + (f"{CORE},2,10000,0.019,1900\n",) + samples[2:],
                              samples[:-1] + (f"{INTEL},2,99,0.0099,100000\n",),
                              samples[:-1] + (f"{INTEL},2,100,0.01,123\n",)):
                with self.subTest(rows=malformed):
                    write(malformed)
                    self.assertFalse(check(args, cases, worker))
            write(samples)
            summary.write_text(f"case,status,median_ns\n{CORE},ok,2150\n")
            self.assertFalse(check(args, cases, worker))
            summary.write_text(f"case,status,median_ns\n{CORE},ok,2300\n{INTEL},ok,100000\n")
            self.assertFalse(check(args, cases, worker))

    def test_timed_worker_normalizes_valid_invalid_missing_and_failed_rows(self):
        cases = [case(), case(DISPATCH), case(WORKFLOW, protocol="end-to-end")]
        args = Namespace(validate_only=False)
        with TemporaryDirectory() as directory:
            worker = Path(directory) / "batch"
            worker.mkdir()
            (worker / "summary.csv").write_text(
                "case,backend,status,actual,median_ns,prepare_us\n"
                f"{CORE},openblas,ok,blis,321.5,2\n"
                f"{DISPATCH},openblas,invalid,,,\n"
            )
            rows = list(LAUNCHER["worker_rows"](args, 4, "blis", cases, worker, True))
            failed = list(LAUNCHER["worker_rows"](args, 4, "blis", cases, worker, False))
        valid, invalid, missing = rows
        fields = ("block", "provider", "status", "route", "median_ns", "prepare_us")
        self.assertEqual(tuple(valid[field] for field in fields), (4, "blis", "ok", "blis", "321.5", "2"))
        self.assertEqual((valid["rate_unit"], valid["rate"]), ("GFLOP/s", "13046.046656"))
        self.assertEqual((invalid["status"], invalid["median_ns"], invalid["reason"]),
                         ("invalid", "", str(worker / "validation.tsv")))
        self.assertEqual((missing["status"], missing["protocol"], missing["reason"]),
                         ("error", "end-to-end", str(worker.with_suffix(".log"))))
        self.assertTrue(all(row["status"] == "error" and not row["median_ns"] for row in failed))

    def test_validation_only_uses_failure_evidence(self):
        with TemporaryDirectory() as directory:
            worker = Path(directory)
            (worker / "validation.tsv").write_text(f"case\tbackend\n{CORE}\tfaer\n")
            rows = list(LAUNCHER["worker_rows"](Namespace(validate_only=True), 1, "faer",
                                                [case(), case(DISPATCH)], worker, True))
        self.assertEqual([row["status"] for row in rows], ["invalid", "validated"])


if __name__ == "__main__":
    unittest.main()
