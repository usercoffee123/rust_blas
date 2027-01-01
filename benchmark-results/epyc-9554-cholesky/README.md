# Sustained FP64 lower Cholesky on AMD EPYC 9554

[Run the benchmark](../../experiments/performance/README.md#sustained-fp64-cholesky)
or inspect the [per-round timings](samples.csv). Results use a single CPU
worker pinned to logical CPU 98 on Linux x86-64. The reference is LP64
OpenBLAS 0.3.34 via LAPACKE, reporting Cooperlake. Rustc 1.101.0 built
the portable kernels with default flags or with `-C target-cpu=native`.
Both builds use the same Rust implementation with no optional CPU backend.

## Single large factorization

| 6144 × 6144, kernels at `ed5a463` | Rust | OpenBLAS | Relative throughput |
| --- | ---: | ---: | ---: |
| Default | 4.119 s | 1.544 s | 37.5% |
| Host | 2.000 s | 1.539 s | 77.0% |

The three host Rust calls took 1.994–2.003 seconds each. Host compilation
more than doubled Rust throughput for this matrix. OpenBLAS remained faster.

## Repeated 512 × 512 factorizations

| Build and process | Previous Rust (`2368b7c`) | Updated Rust (`ed5a463`) | Updated vs OpenBLAS |
| --- | ---: | ---: | ---: |
| Default | 3.600 ms | 3.465 ms | 41.3% |
| Host, updated first | 2.322 ms | 2.470 ms | 58.4% |
| Host, previous first | 2.379 ms | 2.481 ms | 59.2% |

Default throughput improved by 3.9%. Host throughput fell by 6.0% in the
first comparison and 4.1% when the process order was reversed. The
15% improvement seen in short mixed-suite runs did not carry over to
this sustained case. The results do not isolate the cause. All eight
processes passed numerical validation.

## Method

The 512² case repeats factorizations for at least three timed seconds per
round and provider. The 6144² case measures one factorization per round.
Each process runs three rounds for both providers, rotating provider order.
The benchmark uses a condition-number-two fixture, data seed 20261212 and
order seed 8241. It checks the factorization using a matrix-vector product
before timing. Each call starts from a restored input in the provider's
layout. Timings exclude that copy, fixture generation and validation.

Take the median of the three per-call times for each provider in each
process. Relative throughput equals OpenBLAS time divided by Rust time.
The 512² runs used the saved workers from [the previous comparison](../epyc-9554-rust-cpu-pass3/README.md).
The 6144² runs used the same updated kernels with the new benchmark case.
The kernel revision in the CSV identifies the library code. The earlier
short-sample results remain separate because the duration and case mix
changed. The measurements describe one shared machine.
