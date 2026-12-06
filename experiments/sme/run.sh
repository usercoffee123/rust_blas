#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "$(uname -s)/$(uname -m)" != Darwin/arm64 ]] ||
   [[ "$(sysctl -n hw.optional.arm.FEAT_SME 2>/dev/null || true)" != 1 ]]; then
    echo "Need arm64 macOS with a readable, enabled SME feature flag" >&2
    exit 1
fi
openblas="${OPENBLAS_LIB:-$PWD/vendor/openblas/libopenblas.0.dylib}"
[[ -f "$openblas" ]] || { echo "Build vendored OpenBLAS or set OPENBLAS_LIB" >&2; exit 1; }
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
OPENBLAS_NUM_THREADS=1 DYLD_LIBRARY_PATH="$(dirname "$openblas")" \
    cargo rustc --offline --release --manifest-path experiments/sme/Cargo.toml \
    --target-dir "$out/cargo" -- -C "link-arg=$openblas"
OPENBLAS_NUM_THREADS=1 DYLD_LIBRARY_PATH="$(dirname "$openblas")" \
    "$out/cargo/release/blas-sme-experiment" "$@"
