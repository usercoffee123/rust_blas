#!/usr/bin/env python3
"""Plan, run, and report matched BLAS and LAPACK comparisons."""

import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import runpy
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LEGACY = runpy.run_path(str(HERE / "run-blas-comparison.py"))
PROVIDERS = ("openblas", "portable", "native", "avx2", "metal", "cuda", "blis", "faer", "mlx")
SUITES = ("core", "intel", "dispatch", "workflow")
TIERS = {"smoke": "small", "standard": "small", "extended": "medium", "exhaustive": "large"}
WORKER_FIELDS = (
    "block", "case", "provider", "status", "route", "median_ns", "reason",
    "protocol", "workers", "prepare_us", "rate_unit", "rate",
)
MIB = 1 << 20
SMOKE = (
    "L1-saxpy-32", "L1-daxpy-256", "L1-dsdot-", "L1-cdotc-", "L1-drotmg-",
    "L1-dnrm2-", "L2-dgemv-", "L2-sgemv-", "L2-zhemv-", "L2-dgbmv-",
    "L2-dtpsv-", "L2-sspr-", "L3-sgemm-", "L3-dgemm-", "L3-zgemm-",
    "L3-dtrsm-", "L3-zherk-", "LAPACK-dgetrf-", "LAPACK-dgetrs-", "LAPACK-dpotrf-",
    "LAPACK-dgeqrf-", "LAPACK-dgelss-", "LAPACK-zgesvd-", "LAPACK-dgtsv-",
    "LAPACK-dsytrf-", "LAPACK-dgecon-", "LAPACK-zgeev-",
    "workflow-ndarray-dgemm-96x112x64-stepped-reused",
    "workflow-prepared-banded-lu-", "workflow-regression-nist-longley",
    "workflow-pca-covariance-", "workflow-inference-sgemm-",
)
# These exercised CBLAS signatures are equivalent in the two implementations.
# Compatibility routines outside this set can be enabled after differential tests.
BLIS_ROUTINES = {"axpy", "dot", "dotc", "dotu", "gemv", "gemm", "trsm"}


def digest(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    value = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        value.update(block)
    return value.hexdigest()


def build(target, features, out):
    command = ["cargo", "bench", "--locked", "--bench", target, "--no-run", "--message-format=json"]
    if features:
        command += ["--features", ",".join(features)]
    log = out / f"{target}-build.log"
    with log.open("w") as errors:
        result = subprocess.run(command, cwd=REPO, text=True, stdout=subprocess.PIPE, stderr=errors)
    messages = [json.loads(line) for line in result.stdout.splitlines()]
    if result.returncode:
        diagnostics = [
            record["message"].get("rendered", "")
            for record in messages if record["reason"] == "compiler-message"
        ]
        with log.open("a") as errors:
            errors.writelines(diagnostics)
        raise ValueError(f"failed to build {target}\n{log.read_text()[-4000:]}")
    for record in messages:
        if record.get("executable") and record["target"]["name"] == target:
            return Path(record["executable"]).resolve(strict=True)
    raise ValueError(f"Cargo did not emit {target}; see {log}")


def info(*command):
    return LEGACY["command_info"](list(command))


def load_catalog(binary, arguments, source):
    output = subprocess.check_output([str(binary), *arguments, "--catalog"], cwd=REPO, text=True)
    cases = []
    for row in csv.DictReader(io.StringIO(output), delimiter="\t"):
        row["engine"] = source
        for field in ("m", "n", "k", "pad", "inc", "peak_bytes"):
            row[field] = int(row[field])
        cases.append(row)
    if not cases or len({case["case"] for case in cases}) != len(cases):
        raise ValueError(f"{source} catalog is empty or contains duplicate IDs")
    return cases


def select_cases(args, catalogs):
    selection = {}
    for suite in args.suite:
        for case in catalogs["intel" if suite == "intel" else "broad"]:
            case_id = case["case"]
            if ((suite == "workflow" and case["level"] != "workflow")
                or (suite == "core" and (case["level"] == "workflow" or case_id.endswith("-dispatch")))
                or (suite == "dispatch" and not case_id.endswith("-dispatch"))):
                continue
            selection.setdefault(case_id, dict(case, suite=suite))

    ids = set(args.case_id)
    if args.case_file:
        ids.update(LEGACY["frozen_cases"](args.case_file))
    if unknown := ids - selection.keys():
        raise ValueError(f"unavailable case IDs: {', '.join(sorted(unknown))}")
    if ids or args.case:
        selection = {key: case for key, case in selection.items()
                     if key in ids or any(query in key for query in args.case)}
    elif args.tier == "smoke":
        small = {}
        for prefix in SMOKE:
            anchor = next((case for case in selection.values() if case["case"].startswith(prefix)), None)
            if anchor is not None:
                small[anchor["case"]] = anchor
        for suite in ("dispatch", "intel"):
            matches = [case for case in selection.values() if case["suite"] == suite]
            if suite == "intel":
                # The historical quick comparison uses the five 2,000-square cases.
                if not args.all_sizes:
                    matches = [case for case in matches if "2000x2000" in case["case"]]
            limit = len(matches) if suite == "intel" and args.all_sizes else 8
            small.update((case["case"], case) for case in matches[:limit])
        selection = small
    if not selection:
        raise ValueError("no selected benchmark cases")
    return list(selection.values())


def symbols(library):
    args = ("-gU",) if sys.platform == "darwin" else ("-D", "--defined-only")
    output = subprocess.check_output(["nm", *args, str(library)], cwd=REPO, text=True)
    return {line.split()[-1].lstrip("_").split("@", 1)[0]
            for line in output.splitlines() if len(line.split()) >= 3}


def shell_environment(workers):
    env = os.environ.copy()
    for name in LEGACY["WORKER_ENV"] + ("BLIS_NUM_THREADS", "RAYON_NUM_THREADS"):
        env[name] = str(workers)
    # Each worker is given exactly one requested CBLAS image.
    env.pop("BLAS_COMPARE_CBLAS_LIBRARY", None)
    env.pop("BLAS_COMPARE_CBLAS_PROVIDER", None)
    env.pop("BLAS_COMPARE_OPENBLAS_SHA256", None)
    return env


def provider_environment(provider, workers, paths):
    env = shell_environment(workers)
    library = paths.get("blis" if provider == "blis" else "openblas")
    if library is not None and provider not in ("faer", "mlx"):
        env["BLAS_COMPARE_CBLAS_LIBRARY"] = str(library)
        env["BLAS_COMPARE_CBLAS_PROVIDER"] = "blis" if provider == "blis" else "openblas"
        # Idle OpenBLAS validation threads can spin through the first Rust
        # timing round. Leave the timed OpenBLAS process on its own policy.
        if workers > 1 and provider in ("portable", "native", "avx2"):
            env.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")
    return env


def supported(case, provider, args, paths, exports, faer_ids, native, gpu):
    level, name = case["level"], case["case"]
    broad = case["engine"] == "broad"
    if provider == "avx2" and not x86_host():
        return "AVX2 and FMA are unavailable"
    if provider == "native" and not native:
        return "the host does not expose SME2 with FP64 ZA or x86 AVX2 with FMA"
    if provider in ("metal", "cuda"):
        if provider == "cuda" and "cuda" not in paths:
            return "CUDA requires a visible NVIDIA GPU, driver and cuBLAS"
        if provider == "metal" and not gpu:
            return "Metal requires Apple Silicon macOS"
        if not (case["precision"] == "f32" and case["routine"] == "gemm"
                or name.startswith(("workflow-inference-", "workflow-reuse-sgemm-"))):
            return f"outside the FP32 {provider} comparison"
        if broad and args.threads > 1:
            return "the broad worker sweep covers CPU GEMM"
    if broad and args.threads > 1 and (
        level != "3" or case["routine"] != "gemm" or case["precision"] not in ("f32", "f64")
        or "-batch" in name or "-reuse-b" in name
    ) and provider not in ("faer", "mlx"):
        return "the broad worker sweep covers CPU GEMM"
    if provider == "blis":
        token = name.split("-", 2)[1]
        if level not in ("1", "2", "3") or case["routine"] not in BLIS_ROUTINES:
            return "no paired BLIS adapter for this routine"
        token += "_sub" if token in ("cdotc", "zdotc", "cdotu", "zdotu") else ""
        if f"cblas_{token}" not in exports:
            return f"missing cblas_{token}"
        if case["inc"] < 0 and case["routine"] != "axpy":
            return "negative increment contract not enabled for this BLIS routine"
    elif provider == "faer" and (case["engine"], name) not in faer_ids:
        return "no matched faer implementation for this case and output contract"
    elif provider == "mlx":
        if "mlx" not in paths:
            return "MLX is unavailable; supply an MLX Python environment"
        if not name.startswith("workflow-inference-sgemm-"):
            return "the MLX adapter measures synchronous FP32 inference workflows"
    return ""


def argv_for_engine(engine, args):
    return (["--all-sizes"] if args.all_sizes else []) if engine == "intel" else ["--tier", TIERS[args.tier]]


@lru_cache(maxsize=1)
def x86_host():
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    if sys.platform == "linux":
        try:
            with Path("/proc/cpuinfo").open() as cpuinfo:
                flags = next((line.split() for line in cpuinfo if line.startswith("flags")), [])
        except OSError:
            return False
        return "avx2" in flags and "fma" in flags
    return False


def hardware(args):
    is_mac = sys.platform == "darwin" and platform.machine() == "arm64"
    native = is_mac and all(info("sysctl", "-n", f"hw.optional.arm.FEAT_{name}") == "1"
                            for name in ("SME2", "SME_F64F64"))
    return native or x86_host(), is_mac


def selected_providers(args):
    if args.provider:
        return tuple(dict.fromkeys(args.provider))
    if args.mode:
        mode = LEGACY["automatic_mode"](False, args.thread_sweep) if args.mode == "auto" else args.mode
        return LEGACY["BACKENDS"][mode]
    return ("openblas", "portable")


def prepare(args, out):
    providers = selected_providers(args)
    if args.baseline not in providers:
        raise ValueError("--baseline must be among the selected providers")
    native, gpu = hardware(args)
    features = ["openblas-bench", "ndarray"]
    if native and gpu and set(providers) & {"native", "metal"}:
        features += ["sme2-gemm", "sme2-gemv"]
    if gpu and "metal" in providers:
        features.append("metal")
    if "cuda" in providers and sys.platform != "darwin":
        features.append("cuda")
    if args.threads > 1:
        features.append("threading")
    binaries = {}
    catalogs = {}
    for suite in args.suite:
        engine = "intel" if suite == "intel" else "broad"
        if engine in binaries:
            continue
        target = "blas_compare" if engine == "intel" else "blas_suite"
        binary = binaries[engine] = build(target, features, out)
        # Keep the portable binary free of x86 Level 1 runtime dispatch.
        if native and not gpu and set(providers) & {"native", "avx2"}:
            binaries[engine + "-x86"] = build(target, features + ["x86"], out)
        catalogs[engine] = load_catalog(binary, argv_for_engine(engine, args), engine)
    cases = select_cases(args, catalogs)
    for case in cases:
        if case["protocol"] == "routine" and args.timing == "include-reset" and case["engine"] == "broad":
            case["protocol"] = args.timing
    if args.list or args.catalog:
        return cases, None, None, None

    paths = {}
    provenance = {}
    if any(key.endswith("-x86") for key in binaries):
        for provider in set(providers) & {"native", "avx2"}:
            provenance[provider] = {"features": features + ["x86"],
                                    "cpu_policy": "avx2" if provider == "avx2" else "auto"}
    if "cuda" in features:
        worker = next(iter(binaries.values()))
        if subprocess.run([str(worker), "--probe-cuda"], cwd=REPO).returncode == 0:
            paths["cuda"] = worker
            provenance["cuda"] = {"compute": "FP32 pedantic",
                                  "devices": info("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader") if shutil.which("nvidia-smi") else "",
                                  "visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
    openblas_users = set(providers) & {"openblas", "portable", "native", "avx2", "metal", "cuda"}
    if openblas_users:
        directory = LEGACY["resolve_openblas"](args)
        library = paths["openblas"] = LEGACY["shared_library"](directory).resolve(strict=True)
        if not LEGACY["usable_openblas"](directory, args.threads):
            raise ValueError(f"the OpenBLAS image must provide LP64 CBLAS, LAPACKE, and {args.threads} workers")
        provenance["openblas"] = {"path": str(library), "sha256": digest(library),
                                  "configuration": "LP64 CBLAS and LAPACKE", "workers": args.threads}
        provenance["openblas"]["thread_timeout_by_provider"] = {
            provider: provider_environment(provider, args.threads, paths).get("OPENBLAS_THREAD_TIMEOUT")
            for provider in sorted(openblas_users)
        }
    exports = set()
    if "blis" in providers:
        helper = runpy.run_path(str(HERE / "benchmark-blis.py"))
        library, details = helper["resolve"](REPO, args.blis_lib)
        paths["blis"] = library
        provenance["blis"] = details | {"path": str(library), "sha256": digest(library)}
        exports = symbols(library)
    faer_ids = set()
    if "faer" in providers:
        binary = binaries["faer"] = build("blas_providers", ["bench-faer"], out)
        provenance["faer"] = {"version": "0.24.4", "features": ["std", "rayon", "linalg"]}
        for engine in catalogs:
            flags = argv_for_engine(engine, args) + (["--intel"] if engine == "intel" else [])
            result = subprocess.check_output([str(binary), *flags, "--list"], cwd=REPO, text=True)
            faer_ids.update((engine, name) for name in result.splitlines())
    if "mlx" in providers and gpu:
        python = args.mlx_python or Path(sys.executable)
        probe = subprocess.run([str(python), str(HERE / "benchmark-mlx.py"), "--probe"],
                               env=shell_environment(args.threads) | {"MLX_ENABLE_TF32": "0"},
                               cwd=REPO, capture_output=True, text=True)
        if probe.returncode == 0:
            # Keep the venv's entry point. Resolving its symlink drops the venv.
            paths["mlx"] = python.absolute()
            provenance["mlx"] = json.loads(probe.stdout) | {"python": str(paths["mlx"])}

    schedule = []
    timed_seconds = 0.
    fixed_call_samples = 0
    for case in cases:
        for provider in providers:
            reason = supported(case, provider, args, paths, exports, faer_ids, native, gpu)
            peak = case["peak_bytes"]
            # A worker may have both host-visible and provider-owned staging.
            if provider in ("metal", "cuda", "mlx") and case["engine"] == "broad":
                peak *= 2
            if reason:
                status = "unsupported"
            elif peak > args.max_memory_mib * MIB:
                status = "memory-budget"
                reason = f"estimated peak {peak / MIB:.0f} MiB exceeds {args.max_memory_mib} MiB"
            else:
                status = "scheduled"
                if not args.validate_only:
                    if case["protocol"] == "intel-100":
                        fixed_call_samples += args.rounds * args.repeats
                    else:
                        timed_seconds += args.sample_ms / 1000 * args.rounds * args.repeats
            schedule.append({"case": case["case"], "provider": provider, "status": status,
                             "reason": reason, "estimated_peak_bytes": peak})
    plan = {
        "schema_version": 2, "baseline": args.baseline, "providers": providers, "cases": cases,
        "repeats": args.repeats, "schedule": schedule, "rounds": args.rounds,
        "sample_ms": args.sample_ms, "seed": args.seed, "order_seed": args.order_seed,
        "workers": args.threads, "timing": args.timing, "shard_size": args.shard_size,
        "tier": args.tier, "validation_only": args.validate_only,
        "memory_budget_mib": args.max_memory_mib, "minimum_timed_seconds": round(timed_seconds, 6),
        "fixed_100_call_rounds": fixed_call_samples,
        "suite": args.suite, "revision": info("git", "rev-parse", "HEAD"),
        "working_tree": info("git", "status", "--porcelain"),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "cpu": info("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
                 "rustc": info("rustc", "--version"), "rust_features": features,
                 "rustflags": os.environ.get("RUSTFLAGS"),
                 "encoded_rustflags": os.environ.get("CARGO_ENCODED_RUSTFLAGS"),
                 "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE")},
        "providers_provenance": provenance,
        "workers_provenance": {engine: {"path": str(path), "sha256": digest(path)}
                               for engine, path in binaries.items()},
        "scripts_provenance": {name: digest(HERE / name) for name in (
            "run-benchmark-suite.py", "run-blas-comparison.py", "report-benchmark-suite.py",
            "report-blas-comparison.py", "benchmark-blis.py", "benchmark-mlx.py",
        )},
    }
    return cases, plan, binaries, paths


def record_manifest(out, plan, resume):
    path = out / "plan.json"
    contents = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    if resume and path.read_text() != contents:
        raise ValueError("saved plan differs in inputs, providers, binaries, or measurement settings")
    pending = path.with_suffix(".tmp")
    pending.write_text(contents)
    pending.replace(path)
    with (out / "catalog.tsv").open("w", newline="") as data:
        writer = csv.DictWriter(data, plan["cases"][0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(plan["cases"])


def get_layout(out, resume):
    if out is None:
        return LEGACY["result_directory"](argparse.Namespace(out=None, resume=False))
    path = out.resolve()
    if resume:
        if not path.is_dir():
            raise ValueError("results directory for --resume is missing")
    else:
        path.mkdir(parents=True, exist_ok=False)
    return path


def run_worker(args, engine, provider, cases, path, binary, paths, order_seed):
    ids = path.with_suffix(".cases.txt")
    listing = "".join(case["case"] + "\n" for case in cases)
    status = "validated" if args.validate_only else "complete"
    info = LEGACY["metadata"](path)
    def valid_evidence():
        return (check_worker_validation(cases, path)
                and (args.validate_only or check_worker_timing(args, cases, path)))

    if (args.resume and info.get("status") == status and ids.is_file()
            and ids.read_text() == listing and valid_evidence()):
        return True
    if path.exists():
        archive = path.with_name(f"{path.name}-interrupted-{time.time_ns()}")
        path.rename(archive)
        for old in (ids, path.with_suffix(".log")):
            if old.is_file():
                old.rename(archive.with_name(archive.name + old.name.removeprefix(path.name)))
    ids.write_text(listing)
    env = provider_environment(provider, args.threads, paths)
    env.pop("BLAS_COMPARE_X86", None)
    if provider == "avx2":
        env["BLAS_COMPARE_X86"] = "avx2"
    flags = argv_for_engine(engine, args)
    if provider == "faer":
        cmd = [str(binary), *flags, *(["--intel"] if engine == "intel" else []),
               "--timing", "routine" if engine == "intel" else args.timing]
    elif provider == "mlx":
        cmd = [str(paths["mlx"]), str(HERE / "benchmark-mlx.py")]
        env["MLX_ENABLE_TF32"] = "0"
    else:
        cmd = [str(binary), *flags, "--backend", {"blis": "openblas", "avx2": "native"}.get(provider, provider),
               "--order-seed", str(order_seed)]
        if engine == "broad":
            cmd += ["--timing", args.timing]
        if args.threads > 1:
            cmd += ["--threaded" if engine == "intel" else "--scaling"]
        library = paths.get("blis" if provider == "blis" else "openblas")
        if library is not None:
            env["BLAS_COMPARE_OPENBLAS_SHA256"] = digest(library)
    cmd += ["--case-file", str(ids), "--out", str(path), "--seed", str(args.seed),
            "--threads", str(args.threads), "--rounds", str(args.rounds), "--sample-ms", str(args.sample_ms)]
    if args.validate_only:
        cmd.append("--validate-only")
    with path.with_suffix(".log").open("w") as log:
        result = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    info = LEGACY["metadata"](path)
    completed = info.get("status") == status and (result.returncode == 0 or
                                                  info.get("invalid_case_backend_pairs", "0") != "0")
    return completed and valid_evidence()


def check_worker_validation(cases, path):
    names = {case["case"] for case in cases}
    try:
        with (path / "validation.tsv").open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if "case" not in (reader.fieldnames or []) or any(row["case"] not in names for row in reader):
                raise ValueError("invalid validation table")
    except (OSError, ValueError) as error:
        with path.with_suffix(".log").open("a") as stream:
            print(f"Validation evidence check failed: {error}", file=stream)
        return False
    return True


def check_worker_timing(args, cases, path):
    """Verify the raw timing contract before publishing a successful row."""
    intel_example = {case["case"] for case in cases if case["protocol"] == "intel-100"}
    expected_names = {case["case"] for case in cases}
    try:
        results = {}
        with (path / "summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                name, status = row["case"], row["status"]
                if name not in expected_names or name in results or status not in ("ok", "invalid"):
                    raise ValueError("unscheduled, duplicate, or invalid summary row")
                results[name] = float(row["median_ns"]) if status == "ok" else None
        if results.keys() != expected_names:
            raise ValueError("summary does not cover the scheduled cases")
        rounds = {name: {} for name, value in results.items() if value is not None}
        with (path / "samples.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["case"]
                if name not in rounds:
                    raise ValueError(f"unexpected sample for {name}")
                number = int(row["round"])
                calls = int(row["calls"])
                seconds = float(row["timed_seconds"])
                ns = float(row["ns_per_call"])
                if (number in rounds[name] or calls < 1 or not math.isfinite(seconds)
                        or seconds <= 0 or not math.isfinite(ns) or ns <= 0):
                    raise ValueError(f"invalid sample for {name}, round {number}")
                enough = calls == 100 if name in intel_example else seconds + 1e-9 >= args.sample_ms / 1000
                # Rust workers may round both seconds and nanoseconds per call for CSV.
                if not enough or not math.isclose(ns, seconds * 1e9 / calls, rel_tol=1e-15,
                                                  abs_tol=0.000501 * (1 + 1 / calls)):
                    raise ValueError(f"timing protocol mismatch for {name}, round {number}")
                rounds[name][number] = ns
        expected = set(range(1, args.rounds + 1))
        for name, samples in rounds.items():
            if samples.keys() != expected:
                raise ValueError(f"{name} is missing one or more measured rounds")
            if not math.isclose(median(samples.values()), results[name], rel_tol=1e-15, abs_tol=0.001001):
                raise ValueError(f"{name} median does not match the measured rounds")
    except (OSError, KeyError, TypeError, ValueError) as error:
        with path.with_suffix(".log").open("a") as stream:
            print(f"Timing evidence check failed: {error}", file=stream)
        return False
    return True


def worker_rows(args, block, provider, cases, path, complete):
    records = {}
    if args.validate_only:
        bad = set()
        complete = complete and (path / "validation.tsv").is_file()
        if complete:
            with (path / "validation.tsv").open(newline="") as data:
                bad = {row["case"] for row in csv.DictReader(data, delimiter="\t")}
        for case in cases:
            name = case["case"]
            yield {"block": block, "case": name, "provider": provider,
                   "status": ("invalid" if name in bad else "validated") if complete else "error",
                   "protocol": case["protocol"], "reason": "" if complete else str(path.with_suffix(".log"))}
        return
    if complete and (path / "summary.csv").is_file():
        with (path / "summary.csv").open(newline="") as data:
            for row in csv.DictReader(data):
                name = row["case"]
                if name in records:
                    raise ValueError(f"{path}: duplicate summary row for {name}")
                records[name] = row
    unknown = records.keys() - {case["case"] for case in cases}
    if unknown:
        raise ValueError(f"{path}: extra case rows in summary: {', '.join(sorted(unknown))}")
    for case in cases:
        name = case["case"]
        row = records.get(name)
        reported_protocol = row.get("timing", case["protocol"]) if row else case["protocol"]
        rate_unit, rate = (row.get("rate_unit", ""), row.get("rate", "")) if row else ("", "")
        if row and row["status"] == "ok" and row["median_ns"] and not rate and case["routine"] == "gemm":
            operations = (8 if case["precision"] in ("c32", "c64") else 2) * case["m"] * case["n"] * case["k"]
            prefix = "workflow-inference-sgemm-"
            if name.startswith(prefix):
                operations *= int(name.rsplit("-reuse", 1)[1])
            if operations:
                rate_unit, rate = "GFLOP/s", f"{operations / float(row['median_ns']):.6f}"
        yield {"block": block, "case": name, "provider": provider,
               "status": "ok" if row and row["status"] == "ok" else "invalid" if row else "error",
               "route": row.get("actual", "") if row else "", "median_ns": row.get("median_ns", "") if row else "",
               "reason": "" if row and row["status"] == "ok" else str(path / "validation.tsv") if row else str(path.with_suffix(".log")),
               "protocol": reported_protocol, "workers": row.get("cpu_workers", "") if row else "",
               "prepare_us": row.get("prepare_us", "") if row else "",
               "rate_unit": rate_unit if rate else "", "rate": rate}


def execute(args, out, plan, binaries, paths):
    rows_path = out / ("validation.csv" if args.validate_only else "observations.csv")
    scheduled = {(row["case"], row["provider"]) for row in plan["schedule"] if row["status"] == "scheduled"}
    failed = 0
    attempts = set()
    providers = plan["providers"]
    for engine, binary in binaries.items():
        if engine not in ("broad", "intel"):
            continue
        relevant = [case for case in plan["cases"] if case["engine"] == engine
                    and any((case["case"], provider) in scheduled for provider in providers)]
        for block in range(1, args.repeats + 1):
            order_seed = (args.order_seed + block - 1) % 2**64
            shuffled = list(relevant)
            random.Random(order_seed).shuffle(shuffled)
            provider_order = list(providers)
            random.Random(args.order_seed).shuffle(provider_order)
            block_dir = out / f"block-{block:02}"
            block_dir.mkdir(exist_ok=True)
            for start in range(0, len(shuffled), args.shard_size):
                shard = start // args.shard_size
                cases = shuffled[start:start + args.shard_size]
                offset = (block + shard - 1) % len(providers)
                order = provider_order[offset:] + provider_order[:offset]
                for provider in order:
                    active = [case for case in cases if (case["case"], provider) in scheduled]
                    if not active:
                        continue
                    path = block_dir / f"{engine}-{shard + 1:02}-{provider}"
                    print(f"Block {block}/{args.repeats} {provider} {engine} batch {shard + 1}: {len(active)} cases", flush=True)
                    worker = binaries.get(provider, binary)
                    if provider in ("native", "avx2"):
                        worker = binaries.get(engine + "-x86", worker)
                    complete = run_worker(args, engine, provider, active, path, worker,
                                          paths, (order_seed + shard) % 2**64)
                    for row in worker_rows(args, block, provider, active, path, complete):
                        attempts.add((block, row["case"], provider))
                        failed += row["status"] not in ("ok", "validated")
                        yield row
    expected = {(block, case, provider) for block in range(1, args.repeats + 1) for case, provider in scheduled}
    if attempts != expected:
        raise ValueError(f"incomplete run evidence for {rows_path}")
    if failed:
        print(f"{failed} attempts failed. See {rows_path} and the worker logs.", file=sys.stderr)


def run(args):
    if args.list or args.catalog:
        with TemporaryDirectory(prefix="blas-catalog-") as scratch:
            cases, _, _, _ = prepare(args, Path(scratch))
            if args.catalog:
                writer = csv.DictWriter(sys.stdout, cases[0].keys(), delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(cases)
            else:
                print("\n".join(case["case"] for case in cases))
        return

    out = get_layout(args.out, args.resume)
    import fcntl

    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another benchmark process is using {out}") from error
        run_planned(args, out)


def run_planned(args, out):
    _, plan, binaries, paths = prepare(args, out)
    record_manifest(out, plan, args.resume)
    scheduled = sum(row["status"] == "scheduled" for row in plan["schedule"])
    floor = plan["minimum_timed_seconds"] / 60
    print(f"{len(plan['cases'])} cases, {scheduled} scheduled case/provider pairs per block. "
          f"Timed floor {floor:.2f} minutes plus {plan['fixed_100_call_rounds']} fixed Intel rounds, "
          f"setup, validation and reset. Plan saved to {out / 'plan.json'}", flush=True)
    if args.plan:
        return
    rows_path = out / ("validation.csv" if args.validate_only else "observations.csv")
    failed = 0
    with rows_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, WORKER_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in execute(args, out, plan, binaries, paths):
            writer.writerow(row)
            stream.flush()
            failed += row["status"] not in ("ok", "validated")
    if not args.validate_only:
        report = out / "report"
        with TemporaryDirectory(prefix=".report-", dir=out) as temporary:
            staged = Path(temporary) / "report"
            subprocess.run([sys.executable, str(HERE / "report-benchmark-suite.py"),
                            "--out", str(staged), "--plan", str(out / "plan.json"),
                            "--observations", str(rows_path)], cwd=REPO, check=True)
            if report.exists():
                report.rename(out / f"report-previous-{time.time_ns()}")
            staged.rename(report)
        print(f"Report saved to {report / 'report.md'}")
    if failed:
        raise ValueError(f"{failed} failed attempts; see {rows_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    positive = LEGACY["positive"]
    parser.add_argument("--suite", choices=SUITES, action="append", default=[])
    parser.add_argument("--tier", choices=TIERS, default="standard")
    parser.add_argument("--provider", choices=PROVIDERS, action="append")
    parser.add_argument("--mode", choices=("auto", *LEGACY["BACKENDS"]))
    parser.add_argument("--baseline", choices=PROVIDERS, default="openblas")
    parser.add_argument("--openblas-dir", type=Path)
    parser.add_argument("--blis-lib", type=Path)
    parser.add_argument("--mlx-python", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--case-file", type=Path)
    parser.add_argument("--all-sizes", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--thread-sweep", action="store_true")
    parser.add_argument("--sample-ms", type=positive)
    parser.add_argument("--rounds", type=positive)
    parser.add_argument("--repeats", type=positive, default=1)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--order-seed", type=int, default=20261212)
    parser.add_argument("--shard-size", type=positive, default=12)
    parser.add_argument("--max-memory-mib", type=positive, default=4096)
    parser.add_argument("--timing", choices=("routine", "include-reset"), default="routine")
    action = parser.add_mutually_exclusive_group()
    for flag in ("list", "catalog", "plan", "validate-only"):
        action.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    args.suite = list(dict.fromkeys(args.suite)) or ["core"]
    args.sample_ms = args.sample_ms or {"smoke": 20, "standard": 100, "extended": 150, "exhaustive": 250}[args.tier]
    args.rounds = args.rounds or (2 if args.tier == "smoke" else 3)
    if args.resume and args.out is None:
        parser.error("--resume requires --out")
    if args.all_sizes and "intel" not in args.suite:
        parser.error("--all-sizes requires --suite intel")
    if args.timing == "include-reset" and args.suite == ["intel"]:
        parser.error("Intel workloads have a fixed timing protocol")
    if args.thread_sweep and (args.threads != 1 or args.list or args.catalog):
        parser.error("--thread-sweep sets the worker caps and requires a run or plan")
    if not all(0 <= seed < 2**64 for seed in (args.seed, args.order_seed)):
        parser.error("seeds must fit in u64")
    try:
        if args.thread_sweep:
            root = get_layout(args.out, args.resume)
            for cap in (1, 2, 4, 8):
                path = root / f"{cap}-threads"
                run(argparse.Namespace(**(vars(args) | {"threads": cap, "out": path,
                                                        "resume": args.resume and path.exists()})))
        else:
            run(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
