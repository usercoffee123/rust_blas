#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/blas-rust-package.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

# The native backend crates are unpublished. Package their exact sources and
# resolve them as local patches in the temporary downstream consumer.
cargo package --manifest-path "$repo/Cargo.toml" --locked --workspace \
  --allow-dirty --exclude-lockfile --no-verify --target-dir "$scratch/target"

mkdir "$scratch/sources" "$scratch/consumer"
for crate in "$scratch/target/package/"*.crate; do
  tar -xf "$crate" -C "$scratch/sources"
done

# Keep the consumer's original dependency versions and source. Point it at
# Cargo's normalized archives with patches, independent of the checkout.
cp -R "$repo/tests/ndarray-downstream/src" "$scratch/consumer/"
cp "$repo/tests/ndarray-downstream/Cargo.lock" "$scratch/consumer/"
root_archive=("$scratch/sources/"blas-rust-[0-9]*)
sed "s|path = \"../..\"|path = \"../sources/${root_archive[0]##*/}\"|" \
  "$repo/tests/ndarray-downstream/Cargo.toml" > "$scratch/consumer/Cargo.toml"
{
  printf '\n[patch.crates-io]\n'
  for archive in "$scratch/sources/"blas-rust-*-*; do
    name=${archive##*/}
    printf '%s = { path = "../sources/%s" }\n' "${name%-*}" "$name"
  done
} >> "$scratch/consumer/Cargo.toml"

# Resolve the extracted sources before checking that the consumer builds locked.
cargo metadata --format-version 1 --manifest-path "$scratch/consumer/Cargo.toml" >/dev/null
cargo run --locked --release --target-dir "$scratch/target" \
  --manifest-path "$scratch/consumer/Cargo.toml" "$@"
