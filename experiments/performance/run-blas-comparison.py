#!/usr/bin/env python3
"""Build a matched Rust/OpenBLAS suite, repeat it, and report wins and losses."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITES = {"blas1": "L1-", "blas2": "L2-", "blas3": "L3-", "lapack": "LAPACK-", "workflows": "workflow-"}
BACKENDS = {
    "portable": ("openblas", "portable"),
    "native": ("openblas", "portable", "native"),
    "all": ("openblas", "portable", "native", "metal"),
    "metal": ("openblas", "portable", "metal"),
}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def build(out, mode, scaling, env):
    features = ["openblas-bench"]
    if mode in ("native", "all"):
        features.extend(("sme2-gemm", "sme2-gemv"))
    if mode in ("metal", "all"):
        features.append("metal")
    if scaling:
        features.append("threading")
    command = ["cargo", "bench", "--locked", "--bench", "blas_compare", "--no-run",
               "--message-format=json", "--features", ",".join(features)]
    log_path = out / "build.log"
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=log, text=True)
    result.check_returncode()
    for line in result.stdout.splitlines():
        record = json.loads(line)
        if record.get("executable") and record["target"]["name"] == "blas_compare":
            return Path(record["executable"]).resolve(strict=True)
    raise ValueError(f"Cargo did not emit a blas_compare executable. See {log_path}")


def environment(directory):
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("the comparison runner supports macOS and Linux")
    on_mac = sys.platform == "darwin"
    shared = directory / ("libopenblas.dylib" if on_mac else "libopenblas.so")
    if not shared.is_file():
        raise ValueError(f"missing OpenBLAS linker name {shared}")
    env = os.environ.copy()
    loader = "DYLD_LIBRARY_PATH" if on_mac else "LD_LIBRARY_PATH"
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


def run(args):
    out = args.out.resolve()
    shared, env = environment(args.openblas_dir.resolve())
    if args.resume:
        previous = json.loads((out / "plan.json").read_text())
    else:
        previous = None
        out.mkdir(parents=True, exist_ok=False)
    for name in ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "OMP_NUM_THREADS"):
        env[name] = str(args.threads)
    binary = build(out, args.mode, args.scaling, env)
    common = ["--tier", args.tier, "--seed", str(args.seed), "--timing", args.timing,
              "--threads", str(args.threads)]
    for backend in BACKENDS[args.mode]:
        common.extend(("--backend", backend))
    if args.seconds is not None:
        common.extend(("--seconds", str(args.seconds)))
    if args.sample_ms is not None:
        common.extend(("--sample-ms", str(args.sample_ms)))
    if args.rounds is not None:
        common.extend(("--rounds", str(args.rounds)))
    if args.scaling:
        common.append("--scaling")
    cases = selected_cases(binary, common, args, env)
    digest = sha256(shared.read_bytes()).hexdigest()
    env["BLAS_COMPARE_OPENBLAS_SHA256"] = digest
    first_order_seed = args.seed if args.order_start is None else args.order_start
    plan = {
        "arguments": common, "cases": cases, "repeats": args.repeats, "margin_percent": args.margin_percent,
        "openblas_sha256": digest, "benchmark_sha256": sha256(binary.read_bytes()).hexdigest(),
        "openblas_coretype_override": env.get("OPENBLAS_CORETYPE"),
        "first_order_seed": first_order_seed,
    }
    if previous is not None and previous != plan:
        raise ValueError("the saved plan differs in cases, binaries, or timing parameters")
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
    for repeat in range(args.repeats):
        path = out / f"run-{repeat + 1:02}"
        order_seed = (first_order_seed + repeat) % (2**64)
        runs.append(path)
        if metadata(path).get("status") != "complete":
            if path.exists():
                path.rename(out / f"{path.name}-interrupted-{time.time_ns()}")
            print(f"Timing process {repeat + 1}/{args.repeats}", flush=True)
            command_line = [*command, "--order-seed", str(order_seed), "--out", str(path)]
            subprocess.run(command_line, cwd=REPO, env=env, check=True)
        info = metadata(path)
        if (info.get("status") != "complete" or info.get("openblas_sha256") != digest
                or info.get("benchmark_sha256") != plan["benchmark_sha256"]
                or info.get("order_seed") != str(order_seed)
                or sorted((path / "cases.txt").read_text().splitlines()) != cases):
            raise ValueError(f"{path} does not match the plan or used a different OpenBLAS library")

    report = out / "report"
    outputs = ("wins-losses.csv", "routine-screen.csv", "routine-summary.csv", "sample-evidence.csv", "report.md")
    if not all((report / name).is_file() for name in outputs):
        if report.exists():
            report.rename(out / f"report-interrupted-{time.time_ns()}")
        subprocess.run([sys.executable, str(HERE / "report-blas-comparison.py"), "--out", str(report),
                        "--margin-percent", str(args.margin_percent), *map(str, runs)], cwd=REPO, check=True)
    print(report / "report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openblas-dir", type=Path, required=True, help="LP64 OpenBLAS with LAPACKE")
    parser.add_argument("--out", type=Path, required=True, help="new result directory or saved plan with --resume")
    parser.add_argument("--mode", choices=BACKENDS, default="portable")
    parser.add_argument("--tier", choices=("small", "medium", "large"), default="large")
    parser.add_argument("--suite", choices=SUITES, action="append", default=[])
    parser.add_argument("--case", action="append", default=[], help="keep a case containing this text")
    parser.add_argument("--case-id", action="append", default=[], help="keep this exact case ID")
    parser.add_argument("--case-file", type=Path, help="freeze the comparison to these exact IDs, one per line")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--seconds", type=positive, help="adaptive wall-time target per process")
    sampling.add_argument("--sample-ms", type=positive, help="minimum measured milliseconds per backend per round")
    parser.add_argument("--rounds", type=positive, help="rounds per case in each process")
    parser.add_argument("--repeats", type=positive, default=8, help="independent processes (default: 8)")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--order-start", type=int, help="first case-order seed, independent of the fixture seed")
    parser.add_argument("--timing", choices=("routine", "include-reset"), default="routine")
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--scaling", action="store_true", help="select the real GEMM CPU scaling cases")
    parser.add_argument("--margin-percent", type=float, default=5)
    parser.add_argument("--resume", action="store_true", help="reuse completed runs from the same plan")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--plan", action="store_true", help="build and list cases without timing")
    actions.add_argument("--validate-only", action="store_true", help="check numerical results without timing")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64 or not 0 <= args.margin_percent < 100:
        parser.error("seed must fit in u64 and margin-percent must be in [0, 100)")
    if args.order_start is not None and not 0 <= args.order_start < 2**64:
        parser.error("order-start must fit in u64")
    if args.case_file and (args.case or args.case_id):
        parser.error("--case-file cannot be combined with --case or --case-id")
    if args.scaling and args.mode in ("all", "metal"):
        parser.error("--scaling requires --mode portable or native")
    if args.threads != 1 and not args.scaling:
        parser.error("multiple workers require --scaling")
    if args.suite and args.scaling and set(args.suite) != {"blas3"}:
        parser.error("--scaling selects only BLAS Level 3")
    try:
        if args.case_file:
            args.case_id = frozen_cases(args.case_file)
        run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
