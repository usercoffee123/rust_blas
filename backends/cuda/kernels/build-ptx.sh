#!/bin/sh
set -eu
cd "$(dirname "$0")"
rustc "+${RUST_PTX_TOOLCHAIN:-nightly}" --edition 2021 \
    --target nvptx64-nvidia-cuda --crate-type lib --emit asm \
    -O -C panic=abort sgemm.rs -o sgemm.ptx
