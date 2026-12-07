#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "$(uname -s)/$(uname -m)" != Darwin/arm64 ]]; then
    echo "This prototype requires macOS arm64" >&2
    exit 1
fi
lib="${OPENBLAS_LIB:-$PWD/vendor/openblas/libopenblas.0.dylib}"
[[ -f "$lib" ]] || { echo "Build vendored OpenBLAS or set OPENBLAS_LIB" >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
clang -O3 -march=armv8.5-a+sme2+sme-f64f64 experiments/sme/native-triangular.c "$lib" -o "$work/native-triangular"
OPENBLAS_NUM_THREADS=1 DYLD_LIBRARY_PATH="$(dirname "$lib")" "$work/native-triangular"
