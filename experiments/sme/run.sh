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
bin=blas-sme-experiment
build_options=(--bin "$bin")
if [[ "${1:-}" == --gemv ]]; then
    bin=blas-sme-gemv-experiment
    build_options=(--bin "$bin" --features sme2-gemv)
    shift
elif [[ "${1:-}" == --dgemm ]]; then
    bin=blas-sme-dgemm-experiment
    build_options=(--bin "$bin" --features sme2-gemm)
    shift
fi
OPENBLAS_NUM_THREADS=1 DYLD_LIBRARY_PATH="$(dirname "$openblas")" \
    cargo rustc --offline --release --manifest-path experiments/sme/Cargo.toml \
    --target-dir "$out/cargo" "${build_options[@]}" -- -C "link-arg=$openblas"
OPENBLAS_NUM_THREADS=1 DYLD_LIBRARY_PATH="$(dirname "$openblas")" \
    "$out/cargo/release/$bin" "$@"
