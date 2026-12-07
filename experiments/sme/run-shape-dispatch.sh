#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
lib="${OPENBLAS_LIB:-$root/vendor/openblas/libopenblas.0.dylib}"
if [[ "$lib" != /* ]]; then
    lib="$root/$lib"
fi
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
tar -cf - Cargo.toml Cargo.lock build.rs src backends benches experiments/sme | tar -xf - -C "$work"
(
    cd "$work"
    git apply --check experiments/sme/shape-dispatch.patch
    git apply experiments/sme/shape-dispatch.patch
    OPENBLAS_LIB="$lib" bash experiments/sme/run.sh "$@"
)
