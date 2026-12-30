"""Resolve a BLIS shared library for the isolated benchmark worker."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


CONFIGURE = ("--enable-cblas", "--enable-threading=pthreads", "--enable-shared", "--disable-static")


def find_library(directory, name):
    candidates = (directory / name, directory / "lib" / name, *sorted(directory.glob(f"lib/*/{name}")))
    libraries = {path.resolve(strict=True) for path in candidates if path.is_file()}
    if len(libraries) > 1:
        raise ValueError(f"multiple BLIS libraries under {directory}; pass an exact file")
    return next(iter(libraries), None)


def pinned_revision(repo):
    result = subprocess.run(
        ["git", "rev-parse", "--verify", ":vendor/blis"], cwd=repo,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    revision = result.stdout.strip()
    if result.returncode or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision):
        raise ValueError("cannot determine the pinned vendor/blis revision")
    return revision


def extract_source(repo, cache, revision):
    vendor = repo / "vendor" / "blis"
    if not (vendor / ".git").exists():
        subprocess.run(["git", "submodule", "update", "--init", "vendor/blis"], cwd=repo, check=True)
    pinned = subprocess.run(["git", "cat-file", "-e", f"{revision}^{{commit}}"], cwd=vendor)
    if pinned.returncode:
        subprocess.run(["git", "fetch", "origin", revision], cwd=vendor, check=True)
    with TemporaryDirectory(prefix=".source-", dir=cache) as work:
        archive = Path(work) / "blis.tar"
        subprocess.run(["git", "archive", "--output", str(archive), revision], cwd=vendor, check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(cache)], check=True)


def build(repo, cache, revision, configure, name):
    for tool in ("make", "tar"):
        if shutil.which(tool) is None:
            raise ValueError(f"building pinned BLIS requires {tool}; pass an existing shared library to use it")
    print(f"Building pinned BLIS in {cache}", flush=True)
    in_progress = cache / "build-in-progress"
    in_progress.touch()
    source_ready = cache / "source-ready"
    if not source_ready.exists():
        extract_source(repo, cache, revision)
        source_ready.touch()
    log_path = cache / "build.log"
    with log_path.open("w") as log:
        for command in (["./configure", *configure], ["make", "-j", str(min(8, os.cpu_count() or 1))]):
            result = subprocess.run(command, cwd=cache, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise ValueError(f"BLIS build failed with status {result.returncode}; see {log_path}")
    library = find_library(cache, name)
    if library is None:
        raise ValueError(f"BLIS build did not produce {name}; see {log_path}")
    in_progress.unlink()
    return library


def resolve(repo: Path, explicit: Path | None) -> tuple[Path, dict]:
    """Return the shared-library file and build provenance for the plan."""
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("the BLIS benchmark supports macOS and Linux")
    name = "libblis.dylib" if sys.platform == "darwin" else "libblis.so"
    if explicit is not None:
        library = find_library(explicit, name) if explicit.is_dir() else explicit
        if library is None or not library.is_file():
            raise ValueError(f"BLIS shared library was not found at {explicit}")
        return library.resolve(strict=True), {"source": "explicit"}

    import fcntl

    repo = repo.resolve()
    revision = pinned_revision(repo)
    machine = platform.machine()
    arch = "firestorm" if sys.platform == "darwin" and machine == "arm64" else "auto"
    configure = [*CONFIGURE, arch]
    cache = repo / "target" / "benchmark-blis" / f"{revision}-{sys.platform}-{machine}-{arch}"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        library = find_library(cache, name)
        if library is None or (cache / "build-in-progress").exists():
            library = build(repo, cache, revision, configure, name)
    return library, {
        "source": "pinned",
        "revision": revision,
        "arch": arch,
        "configuration": library.parent.name,
        "configure": configure,
    }
