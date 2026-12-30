#!/usr/bin/env python3
"""Build a matched Rust/OpenBLAS suite, repeat it, and report wins and losses."""

import argparse
import csv
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITES = {"blas3": "L3-", "lapack": "LAPACK-"}
WORKER_ENV = ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "OMP_NUM_THREADS")
THREAD_SWEEP = (1, 2, 4, 8)
BACKENDS = {
    "portable": ("openblas", "portable"),
    "native": ("openblas", "native"),
    "accelerated": ("openblas", "native", "metal"),
    "all": ("openblas", "portable", "native", "metal"),
    "portable-metal": ("openblas", "portable", "metal"),
    "metal": ("openblas", "metal"),
}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def build_features(mode, threading):
    features = ["openblas-bench"]
    if "native" in BACKENDS[mode]:
        features.append("sme2-gemm")
    if "metal" in BACKENDS[mode]:
        features.append("metal")
    if threading:
        features.append("threading")
    return features


def automatic_mode(scaling, threaded=False):
    if sys.platform == "darwin" and platform.machine() == "arm64":
        if all(command_info(["sysctl", "-n", f"hw.optional.arm.FEAT_{feature}"]) == "1"
               for feature in ("SME2", "SME_F64F64")):
            if threaded:
                return "all"
            return "native" if scaling else "accelerated"
        if not scaling:
            return "portable-metal" if threaded else "metal"
    return "portable"


def build(out, features, env):
    command = ["cargo", "bench", "--locked", "--bench", "blas_compare", "--no-run",
               "--message-format=json-render-diagnostics", "--features", ",".join(features)]
    log_path = out / "build.log"
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=log, text=True)
    if result.returncode:
        raise ValueError(f"Cargo build failed with status {result.returncode}. See {log_path}")
    for line in result.stdout.splitlines():
        record = json.loads(line)
        if record.get("executable") and record["target"]["name"] == "blas_compare":
            return Path(record["executable"]).resolve(strict=True)
    raise ValueError(f"Cargo did not emit a blas_compare executable. See {log_path}")


def shared_library(directory):
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("the comparison runner supports macOS and Linux")
    return directory / ("libopenblas.dylib" if sys.platform == "darwin" else "libopenblas.so")


def usable_openblas(directory, threads):
    shared = shared_library(directory)
    if not shared.is_file():
        return False
    try:
        lib = ctypes.CDLL(str(shared))
        for name in ("cblas_sgemm", "cblas_dgemm", "LAPACKE_set_nancheck",
                     "LAPACKE_dgetrf", "LAPACKE_dpotrf", "LAPACKE_dgeqrf_work"):
            getattr(lib, name)
        lib.openblas_get_config.restype = ctypes.c_char_p
        config = lib.openblas_get_config().decode().split()
        max_threads = next((int(part.split("=", 1)[1]) for part in config
                            if part.startswith("MAX_THREADS=")), 1)
        return "USE64BITINT" not in config and threads <= max_threads
    except (AttributeError, OSError, ValueError):
        return False


def build_openblas(threads):
    import fcntl

    vendor = REPO / "vendor" / "openblas"
    revision = command_info(["git", "rev-parse", ":vendor/openblas"])
    if not revision:
        raise ValueError("cannot determine the pinned OpenBLAS revision; pass --openblas-dir")
    arm_mac = sys.platform == "darwin" and platform.machine() == "arm64"
    m4 = arm_mac and command_info(["sysctl", "-n", "machdep.cpu.brand_string"]).startswith("Apple M4")
    tuning = "VORTEXM4" if m4 else "auto"
    max_threads = max(4, threads)
    key = f"{revision}-{sys.platform}-{platform.machine()}-{tuning}-{max_threads}t"
    cache = REPO / "target" / "benchmark-openblas" / key
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if usable_openblas(cache, threads):
            return cache

        for tool in ("make", "gfortran", "tar"):
            if not shutil.which(tool):
                raise ValueError(f"building OpenBLAS requires {tool}; install it or pass --openblas-dir")
        print(f"Building pinned OpenBLAS in {cache}", flush=True)
        source_ready = cache / "source-ready"
        if not source_ready.exists():
            if not command_info(["git", "-C", str(vendor), "rev-parse", "--verify", f"{revision}^{{commit}}"]):
                if (vendor / ".git").exists():
                    subprocess.run(["git", "-C", str(vendor), "fetch", "origin", revision], check=True)
                else:
                    subprocess.run(["git", "submodule", "update", "--init", "vendor/openblas"], cwd=REPO, check=True)
            with TemporaryDirectory(prefix=".source-", dir=cache) as work:
                archive = Path(work) / "openblas.tar"
                subprocess.run(["git", "-C", str(vendor), "archive", "--output", str(archive), revision], check=True)
                subprocess.run(["tar", "-xf", str(archive), "-C", str(cache)], check=True)
            source_ready.touch()

        flags = ["FC=gfortran", "USE_THREAD=1", f"NUM_THREADS={max_threads}",
                 "INTERFACE64=0", "NO_LAPACK=0", "NO_LAPACKE=0"]
        if m4:
            flags.append("TARGET=VORTEXM4")
        jobs = min(8, os.cpu_count() or 1)
        log_path = cache / "build.log"
        with log_path.open("w") as log:
            result = subprocess.run(["make", "-j", str(jobs), "shared", *flags], cwd=cache,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not usable_openblas(cache, threads):
            raise ValueError(f"OpenBLAS build failed; see {log_path}")
    return cache


def resolve_openblas(args):
    directory = args.openblas_dir or os.environ.get("OPENBLAS_DIR")
    if directory:
        return Path(directory).resolve()
    legacy = REPO / "target" / "blas-compare-lapack-threaded"
    if usable_openblas(legacy, args.threads):
        return legacy
    return build_openblas(args.threads)


def environment(directory):
    shared = shared_library(directory)
    if not shared.is_file():
        raise ValueError(f"missing OpenBLAS linker name {shared}")
    env = os.environ.copy()
    env["BLAS_COMPARE_CBLAS_LIBRARY"] = str(shared.resolve(strict=True))
    env["BLAS_COMPARE_CBLAS_PROVIDER"] = "openblas"
    loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    env[loader] = os.pathsep.join([str(directory), *filter(None, [env.get(loader)])])
    # Cargo's encoded flags preserve paths containing spaces as single arguments.
    flags = env.get("CARGO_ENCODED_RUSTFLAGS")
    rustflags = flags.split("\x1f") if flags else shlex.split(env.get("RUSTFLAGS", ""))
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(["-L", f"native={directory}", *rustflags])
    return shared, env


def selected_cases(binary, common, args, env):
    ids = subprocess.check_output([str(binary), *common, "--list"], cwd=REPO, env=env, text=True).splitlines()
    if len(ids) != len(set(ids)):
        raise ValueError("the benchmark listed duplicate case IDs")
    prefixes = tuple(SUITES[suite] for suite in args.suite) if args.suite else tuple(SUITES.values())
    filtered = [case for case in ids if case.startswith(prefixes)]
    unknown = set(args.case_id) - set(filtered)
    if unknown:
        raise ValueError(f"unavailable case IDs: {', '.join(sorted(unknown))}")
    if args.case or args.case_id:
        filtered = [case for case in filtered if case in args.case_id or any(query in case for query in args.case)]
    elif args.quick and not args.all_sizes:
        filtered = [case for case in filtered if "2000x2000" in case]
    if not filtered:
        raise ValueError("the selected suites and case filters match no benchmark cases")
    return sorted(filtered)


def frozen_cases(path):
    ids = [line for raw in path.read_text().splitlines() if (line := raw.split("#", 1)[0].strip())]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path} must list unique case IDs")
    return ids


def metadata(path):
    log = path / "run.txt"
    return dict(line.split("=", 1) for line in log.read_text().splitlines() if "=" in line) if log.is_file() else {}


def command_info(command):
    result = subprocess.run(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return result.stdout.strip() if result.returncode == 0 else ""


def write_report(out, runs):
    with TemporaryDirectory(prefix=".report-", dir=out) as staging:
        pending = Path(staging) / "report"
        subprocess.run([sys.executable, str(HERE / "report-blas-comparison.py"), "--out", str(pending),
                        "--plan", str(out / "plan.json"), *map(str, runs)], cwd=REPO, check=True)

        report = out / "report"
        if report.exists():
            existing = sorted(path.name for path in report.iterdir())
            names = sorted(path.name for path in pending.iterdir())
            if existing == names and all((report / name).is_file()
                                         and (report / name).read_bytes() == (pending / name).read_bytes()
                                         for name in names):
                return report
            archive = out / f"report-previous-{time.time_ns()}"
            report.rename(archive)
            try:
                pending.rename(report)
            except OSError:
                archive.rename(report)
                raise
        else:
            pending.rename(report)
        return report


def print_comparison(report, mode):
    with (report / "case-results.csv").open(newline="") as data:
        cases = {}
        for row in csv.DictReader(data):
            cases.setdefault(row["case"], {})[row["backend"]] = row

    def cell(row):
        if row is None or not row["median_ns"] or int(row["failed_runs"]):
            return "invalid"
        latency = f"{float(row['median_ns']) / 1_000_000:,.2f}"
        if row["backend"] == "openblas":
            return latency
        speedup = f"{float(row['median_speedup']):.2f}x" if row["median_speedup"] else "n/a"
        return f"{latency} ({speedup}, {row['actual']})"

    backends = BACKENDS[mode]
    rows = [["Case", "OpenBLAS", *(backend.capitalize() for backend in backends[1:])]]
    for case, entries in cases.items():
        rows.append([case, *(cell(entries.get(backend)) for backend in backends)])
    widths = [max(map(len, column)) for column in zip(*rows)]
    print("\nMedian latency in ms (speedup vs OpenBLAS, actual route). Values above 1x favor Rust.")
    for label, *values in rows:
        columns = [label.ljust(widths[0]), *(value.rjust(width) for value, width in zip(values, widths[1:]))]
        print("  ".join(columns))


def result_directory(args):
    if args.out is None:
        results = REPO / "target" / "benchmarks"
        results.mkdir(parents=True, exist_ok=True)
        return Path(mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=results))
    out = args.out.resolve()
    if args.resume:
        if not out.is_dir():
            raise ValueError(f"results directory does not exist: {out}")
    else:
        out.mkdir(parents=True, exist_ok=False)
    return out


def run(args, show_comparison=True):
    shared, env = environment(resolve_openblas(args))
    print(f"Comparing {', '.join(BACKENDS[args.mode])} using {shared}", flush=True)
    out = result_directory(args)
    previous = json.loads((out / "plan.json").read_text()) if args.resume else None
    for name in WORKER_ENV:
        env[name] = str(args.threads)
    features = build_features(args.mode, args.scaling or args.threaded)
    binary = build(out, features, env)
    common = ["--seed", str(args.seed), "--threads", str(args.threads),
              "--sample-ms", str(args.sample_ms), "--rounds", str(args.rounds)]
    for backend in BACKENDS[args.mode]:
        common.extend(("--backend", backend))
    if args.all_sizes:
        common.append("--all-sizes")
    if args.scaling:
        common.append("--scaling")
    if args.threaded:
        common.append("--threaded")
    cases = selected_cases(binary, common, args, env)
    digest = sha256(shared.read_bytes()).hexdigest()
    env["BLAS_COMPARE_OPENBLAS_SHA256"] = digest
    first_order_seed = args.seed if args.order_start is None else args.order_start
    plan = {
        "workload": "onemkl-2026.2", "arguments": common, "cases": cases, "repeats": args.repeats, "margin_percent": args.margin_percent,
        "openblas_sha256": digest, "benchmark_sha256": sha256(binary.read_bytes()).hexdigest(),
        "openblas_coretype_override": env.get("OPENBLAS_CORETYPE"),
        "first_order_seed": first_order_seed,
    }
    provenance = {
        "revision": command_info(["git", "rev-parse", "HEAD"]),
        "rustc": command_info(["rustc", "--version"]),
        "cargo_features": features,
    }
    if previous is not None:
        # Plans made before provenance was recorded can still be resumed.
        plan.update({key: value for key, value in provenance.items() if key in previous})
        if previous != plan:
            raise ValueError("the saved plan differs in cases, binaries, provenance, or timing parameters")
    else:
        plan.update(provenance)
    temporary_plan = out / "plan.json.tmp"
    temporary_plan.write_text(json.dumps(plan, indent=2) + "\n")
    temporary_plan.replace(out / "plan.json")
    manifest = out / "cases.txt"
    manifest.write_text("\n".join(cases) + "\n")
    counts = ", ".join(f"{suite} {sum(case.startswith(prefix) for case in cases)}"
                       for suite, prefix in SUITES.items())
    print(f"{len(cases)} cases per invocation ({counts}). {manifest}", flush=True)
    if args.plan:
        return

    command = [str(binary), *common, "--case-file", str(manifest)]
    if args.validate_only:
        path = out / "validation"
        result = subprocess.run([*command, "--validate-only", "--out", str(path)], cwd=REPO, env=env)
        if result.returncode:
            raise ValueError(f"validation exited with status {result.returncode}. See {path / 'validation.tsv'}")
        return

    runs = []
    invalid = 0
    for repeat in range(args.repeats):
        path = out / f"run-{repeat + 1:02}"
        order_seed = (first_order_seed + repeat) % (2**64)
        runs.append(path)
        if metadata(path).get("status") != "complete":
            if path.exists():
                path.rename(out / f"{path.name}-interrupted-{time.time_ns()}")
            print(f"Timing process {repeat + 1}/{args.repeats}", flush=True)
            command_line = [*command, "--order-seed", str(order_seed), "--out", str(path)]
            result = subprocess.run(command_line, cwd=REPO, env=env)
            info = metadata(path)
            completed_with_failures = (
                result.returncode == 1 and info.get("status") == "complete"
                and int(info.get("invalid_case_backend_pairs", "0")) > 0
            )
            if result.returncode and not completed_with_failures:
                result.check_returncode()
        info = metadata(path)
        if (info.get("status") != "complete" or info.get("openblas_sha256") != digest
                or info.get("benchmark_sha256") != plan["benchmark_sha256"]
                or info.get("order_seed") != str(order_seed)
                or sorted((path / "cases.txt").read_text().splitlines()) != cases):
            raise ValueError(f"{path} does not match the plan or used a different OpenBLAS library")
        invalid += int(info["invalid_case_backend_pairs"])

    report = write_report(out, runs)
    if show_comparison:
        print_comparison(report, args.mode)
        comparison = runs[0] / "comparison.csv" if len(runs) == 1 else report / "case-results.csv"
        print(f"\nComparison CSV saved to {comparison}")
    print(f"Report saved to {report / 'report.md'}", flush=True)
    if invalid and show_comparison:
        raise ValueError(f"{invalid} case/backend validation failures. See {report / 'report.md'}")
    return report


def write_sweep(out, reports, mode):
    table = {}
    for workers, report in reports.items():
        with (report / "case-results.csv").open(newline="") as data:
            for row in csv.DictReader(data):
                table.setdefault((row["case"], row["backend"]), {})[workers] = row
    if any(rows.keys() != reports.keys() for rows in table.values()):
        raise ValueError("case inventories differ across worker limits")

    headings = ["Case", "Backend", *(f"{workers} CPU cap" for workers in reports)]
    lines = ["# CPU worker sweep", "",
             "Median latencies in milliseconds. Columns show requested CPU worker limits. "
             "GPU entries run on Metal. Routes and limits describe dispatch and configuration; "
             "the measurements do not count active OS threads.", "",
             "| " + " | ".join(headings) + " |",
             "| " + " | ".join(["---", "---", *["---:"] * len(reports)]) + " |"]
    backends = BACKENDS[mode]
    csv_path = out / "thread-sweep.csv"
    invalid = 0
    with csv_path.with_suffix(".tmp").open("w", newline="") as data:
        writer = csv.writer(data)
        writer.writerow(["case", "backend", "cpu_worker_cap", "configured_cpu_workers", "execution_route",
                         "median_ms", "paired_speedup_vs_openblas", "speedup_vs_one_worker",
                         "valid_runs", "failed_runs"])
        for case, backend in sorted(table, key=lambda key: (key[0], backends.index(key[1]))):
            cells = []
            rows = table[case, backend]
            baseline = rows[1]
            for workers, row in rows.items():
                route = row["actual"]
                failures = int(row["failed_runs"])
                invalid += failures
                valid = row["median_ns"] and not failures
                ms = float(row["median_ns"]) / 1_000_000 if valid else None
                cells.append(f"{ms:,.2f} ({route})" if valid else "invalid")
                configured = workers if valid and "gpu" not in route and "mixed" not in route else None
                same_cpu_path = configured is not None and route == baseline["actual"]
                one_worker_speedup = None
                if same_cpu_path and baseline["median_ns"] and not int(baseline["failed_runs"]):
                    one_worker_speedup = float(baseline["median_ns"]) / float(row["median_ns"])
                writer.writerow([case, backend, workers, configured, route, ms, row["median_speedup"] if valid else "",
                                 one_worker_speedup, row["valid_runs"], failures])
            lines.append("| " + " | ".join([case, backend, *cells]) + " |")
    csv_path.with_suffix(".tmp").replace(csv_path)
    path = out / "thread-sweep.md"
    path.with_suffix(".tmp").write_text("\n".join(lines) + "\n")
    path.with_suffix(".tmp").replace(path)
    print("\n".join(lines), flush=True)
    print(f"\nThread sweep CSV saved to {csv_path}\nThread sweep report saved to {path}", flush=True)
    if invalid:
        raise ValueError(f"{invalid} case/backend validation failures; see the per-cap reports in {out}")


def run_sweep(args):
    out = result_directory(args)
    # Resolve for the largest cap before making any measurements. Each worker
    # limit must use the same library build, including one-worker runs.
    shared = resolve_openblas(argparse.Namespace(**(vars(args) | {"threads": max(THREAD_SWEEP)})))
    if not usable_openblas(shared, max(THREAD_SWEEP)):
        raise ValueError(f"{shared} needs a LAPACKE-enabled LP64 OpenBLAS build with at least 8 workers")
    reports = {}
    for workers in THREAD_SWEEP:
        path = out / f"{workers}-threads"
        if args.resume and path.exists() and not (path / "plan.json").is_file():
            path.rename(out / f"{path.name}-interrupted-{time.time_ns()}")
        child = argparse.Namespace(**(vars(args) | {
            "out": path, "openblas_dir": shared, "threads": workers,
            "threaded": True, "resume": args.resume and path.exists(),
        }))
        print(f"\nCPU worker cap {workers}", flush=True)
        reports[workers] = run(child, show_comparison=False)
    if not (args.plan or args.validate_only):
        write_sweep(out, reports, args.mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openblas-dir", type=Path, help="use an LP64 OpenBLAS with LAPACKE instead of the cached build")
    parser.add_argument("--out", type=Path, help="results directory (default: a new directory in target/benchmarks)")
    parser.add_argument("--mode", choices=("auto", *BACKENDS), default="portable", help="choose Rust arms, or auto-detect acceleration")
    parser.add_argument("--quick", action="store_true", help="default to just the 2,000-square cases")
    parser.add_argument("--full", dest="quick", action="store_false", help="default to all 21 cases through order 8,000")
    parser.add_argument("--all-sizes", action="store_true", help="include every published chart size")
    parser.add_argument("--suite", choices=SUITES, action="append", default=[])
    parser.add_argument("--case", action="append", default=[], help="keep a case containing this text")
    parser.add_argument("--case-id", action="append", default=[], help="keep this exact case ID")
    parser.add_argument("--case-file", type=Path, help="freeze the comparison to these exact IDs, one per line")
    parser.add_argument("--sample-ms", type=positive, default=250, help="minimum measured ms for each chart case round")
    parser.add_argument("--rounds", type=positive, default=3, help="rounds per case in each process")
    parser.add_argument("--repeats", type=positive, default=1, help="independent processes (default: 1)")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--order-start", type=int, help="first case-order seed, independent of the fixture seed")
    parser.add_argument("--threads", type=positive, default=1)
    protocols = parser.add_mutually_exclusive_group()
    protocols.add_argument("--scaling", action="store_true", help="select the real GEMM CPU scaling cases")
    protocols.add_argument("--threaded", action="store_true", help="apply --threads to CPU GEMM and LAPACK workspaces")
    protocols.add_argument("--thread-sweep", action="store_true", help="compare all selected cases at 1, 2, 4, and 8 CPU workers")
    parser.add_argument("--margin-percent", type=float, default=5)
    parser.add_argument("--resume", action="store_true", help="reuse completed runs from the same plan")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--plan", action="store_true", help="build and list cases without timing")
    actions.add_argument("--validate-only", action="store_true", help="check numerical results without timing")
    args = parser.parse_args()
    if args.mode == "auto":
        args.mode = automatic_mode(args.scaling, args.threaded or args.thread_sweep)
    if not 0 <= args.seed < 2**64 or not 0 <= args.margin_percent < 100:
        parser.error("seed must fit in u64 and margin-percent must be in [0, 100)")
    if args.order_start is not None and not 0 <= args.order_start < 2**64:
        parser.error("order-start must fit in u64")
    if args.case_file and (args.case or args.case_id):
        parser.error("--case-file cannot be combined with --case or --case-id")
    if args.resume and args.out is None:
        parser.error("--resume requires --out pointing to the original results directory")
    if args.scaling and "metal" in BACKENDS[args.mode]:
        parser.error("--scaling requires --mode portable or native")
    if args.threads != 1 and not (args.scaling or args.threaded):
        parser.error("multiple workers require --scaling or --threaded; --thread-sweep sets the limits automatically")
    if args.suite and args.scaling and set(args.suite) != {"blas3"}:
        parser.error("--scaling selects only BLAS Level 3")
    try:
        if args.case_file:
            args.case_id = frozen_cases(args.case_file)
        # A library probe can initialize OpenBLAS before timing starts.
        for name in WORKER_ENV:
            os.environ[name] = "1"
        if args.thread_sweep:
            run_sweep(args)
        else:
            run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
