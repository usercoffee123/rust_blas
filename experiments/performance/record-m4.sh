#!/bin/bash
# Run from the repository root with local access to Metal and Instruments.
set -euo pipefail

out=$(cd "$1" && pwd)
mode="${2:-all}"
case "$mode" in
    all|metal|cpu|native|gpu|gemv-n) ;;
    *) echo "Expected mode all, metal, cpu, native, gpu, or gemv-n" >&2; exit 2 ;;
esac
bench_path() {
    local path
    path=$(sed -n "s|.*Executable benches/$1.rs (\(.*\))|\1|p" "$out/$2")
    [[ -x "$path" ]] || { echo "Missing $1 executable from $2" >&2; return 1; }
    case "$path" in
        /*) printf '%s\n' "$path" ;;
        *)  printf '%s/%s\n' "$PWD" "$path" ;;
    esac
}
options="$PWD/experiments/performance/m4-counters.json"
export OPENBLAS_NUM_THREADS=1
export DYLD_LIBRARY_PATH="$out/link"

# End-to-end Metal with the same one-worker CPU baseline, both orders.
run_metal() {
    local direction="$1"
    shift
    "$metal" --require-metal --samples 7 --sample-ms 0 \
        --shape 2048x2048x2048 --shape 4096x4096x4096 --shape 2048x16x2048 \
        --shape 128x4096x2048 --backend openblas --backend prefer-sme \
        --backend metal-raw --backend metal-prepared --backend metal-policy \
        "$@" > "$out/metal-$direction.csv" 2> "$out/metal-$direction.log"
}
if [[ "$mode" == all || "$mode" == metal || "$mode" == gpu ]]; then
    metal=$(bench_path metal_gemm build.log)
fi
if [[ "$mode" == all || "$mode" == metal ]]; then
    run_metal forward
    run_metal reverse --reverse
fi
if [[ "$mode" == metal ]]; then exit 0; fi
if [[ "$mode" == all || "$mode" == gpu ]]; then
    "$metal" --shape 2048x2048x2048 --backend metal-raw --samples 1000 \
        --sample-ms 0 --require-metal > "$out/gpu-2048-workload.csv" \
        2> "$out/gpu-2048-workload.log" &
    pid=$!
    printf '%s\n' "$pid" > "$out/gpu-2048-pid.txt"
    status=0
    xcrun xctrace record --template 'Metal System Trace' --time-limit 5s \
        --no-prompt --attach "$pid" --output "$out/gpu-2048.trace" \
        > "$out/gpu-2048-record.log" 2>&1 || status=$?
    wait "$pid"
    if (( status != 0 )); then cat "$out/gpu-2048-record.log" >&2; exit "$status"; fi
    xcrun xctrace export --input "$out/gpu-2048.trace" \
        --xpath '/trace-toc/run/data/table[@schema="metal-gpu-intervals"]' \
        > "$out/gpu-2048-intervals.xml"
fi
if [[ "$mode" == gpu ]]; then exit 0; fi
probe=$(bench_path parity_probe build-probe.log)

record() {
    local name="$1" fixture="$2" backend="$3"
    local pid record_status=0
    echo "Recording $name"
    "$probe" --only "$fixture" --only ",$backend" --ms 9500 --samples 1 \
        > "$out/$name-workload.csv" 2> "$out/$name-workload.log" &
    pid=$!
    printf '%s\n' "$pid" > "$out/$name-pid.txt"
    xcrun xctrace record --template 'CPU Counters' --recording-options "$options" \
        --no-prompt --time-limit 6s --output "$out/$name.trace" --attach "$pid" \
        > "$out/$name-record.log" 2>&1 || record_status=$?
    wait "$pid"
    if (( record_status != 0 )); then
        cat "$out/$name-record.log" >&2
        return "$record_status"
    fi
    if ! awk -F, -v backend="$backend" '
        NR == 2 && $2 == backend { matched = 1 }
        END { exit !(matched && NR == 2) }
    ' "$out/$name-workload.csv"; then
        echo "Expected one $backend workload in $name-workload.csv" >&2
        return 1
    fi
    xcrun xctrace export --input "$out/$name.trace" --toc \
        > "$out/$name-toc.xml" 2> "$out/$name-export.log"
    xcrun xctrace export --input "$out/$name.trace" \
        --xpath '/trace-toc/run/data/table[@schema="counters-profile"]' \
        > "$out/$name-counters.xml" 2>> "$out/$name-export.log"
}

if [[ "$mode" == all || "$mode" == cpu ]]; then
    record pmu-dot-adjacent ddot-n4096-inc2047 strided
    record pmu-dot-page ddot-n4096-inc2048 strided
    record pmu-gemv-portable dgemv-T-n1024-lda1024-buffers1 portable
    record pmu-gemv-sme2 dgemv-T-n1024-lda1024-buffers1 sme2
    record pmu-gemv-openblas dgemv-T-n1024-lda1024-buffers1 openblas
    record pmu-complex-512 zgemm-TT-n512 portable
    record pmu-complex-513 zgemm-TT-n513 portable
fi
if [[ "$mode" == all || "$mode" == native ]]; then
    record pmu-tall-dense dgemm-NN-6144x1024x4096-ldb1024 native
    record pmu-tall-padded dgemm-NN-6144x1024x4096-ldb1032 native
    record pmu-tall-openblas dgemm-NN-6144x1024x4096-ldb1024 openblas
fi
if [[ "$mode" == gemv-n ]]; then
    record pmu-gemv-n-portable dgemv-N-n1024-lda1024-buffers1 portable
    record pmu-gemv-n-sme2 dgemv-N-n1024-lda1024-buffers1 sme2
    record pmu-gemv-n-openblas dgemv-N-n1024-lda1024-buffers1 openblas
fi
