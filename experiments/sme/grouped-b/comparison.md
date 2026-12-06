# Full GEMM comparison with the grouped-B SME prototype

Single-threaded Apple M4, FP32 NN GEMM. All times are median µs per call, from seven samples. Safe Rust, OpenBLAS, and the experimental SME variant were rerun together. The previous SME column comes from the earlier full sweep. This is a temporary benchmark build, not a change to the repository backend. The grouping is enabled only for large shapes with full 32-row and 32-column tiles in this trial, so the first 11 rows use the unmodified small-matrix path.

The prototype allocates and frees a bounded B scratch buffer on every grouped call. That cost, along with packing A and B, is included in both tables. The fresh-buffer table additionally includes per-call output and A scratch allocation.

## Reused output and A scratch

| M × N × K | Safe Rust | Previous SME | Prototype build | OpenBLAS |
| --- | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.58 | 0.12 | 0.13 | 0.10 |
| 8 × 128 × 64 | 3.52 | 0.36 | 0.36 | 0.44 |
| 128 × 8 × 64 | 16.56 | 1.81 | 1.82 | 0.76 |
| 24 × 40 × 64 | 4.33 | 0.39 | 0.39 | 0.34 |
| 40 × 24 × 64 | 6.22 | 0.49 | 1.31 | 0.39 |
| 63 × 65 × 67 | 22.41 | 1.82 | 1.85 | 0.80 |
| 128 × 128 × 128 | 120.46 | 5.08 | 5.22 | 2.66 |
| 256 × 256 × 256 | 960.73 | 27.73 | 27.97 | 19.01 |
| 384 × 640 × 256 | 3,694.20 | 78.55 | 78.69 | 66.95 |
| 512 × 512 × 512 | 7,660.83 | 168.12 | 169.88 | 150.53 |
| 1024 × 1024 × 1024 | 61,730.83 | 1,404.15 | 1,470.10 | 1,218.41 |
| 2048 × 2048 × 2048 | 548,630.71 | 26,297.44 | 12,843.58 | 10,736.19 |
| 4096 × 4096 × 4096 | 8,759,638.67 | 341,365.62 | 100,171.42 | 89,141.12 |

## Fresh output and A scratch

| M × N × K | Safe Rust | Previous SME | Prototype build | OpenBLAS |
| --- | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 | 0.60 | 1.08 | 1.02 | 0.12 |
| 8 × 128 × 64 | 3.60 | 1.40 | 1.37 | 1.05 |
| 128 × 8 × 64 | 17.17 | 4.14 | 4.21 | 1.77 |
| 24 × 40 × 64 | 4.47 | 1.33 | 1.29 | 0.44 |
| 40 × 24 × 64 | 6.17 | 1.37 | 1.35 | 1.21 |
| 63 × 65 × 67 | 22.51 | 2.19 | 2.22 | 1.99 |
| 128 × 128 × 128 | 121.67 | 9.92 | 10.53 | 4.46 |
| 256 × 256 × 256 | 963.94 | 32.68 | 33.29 | 25.04 |
| 384 × 640 × 256 | 3,696.37 | 88.95 | 87.41 | 75.25 |
| 512 × 512 × 512 | 7,668.62 | 181.31 | 183.84 | 158.65 |
| 1024 × 1024 × 1024 | 62,179.88 | 1,456.43 | 1,559.68 | 1,259.03 |
| 2048 × 2048 × 2048 | 562,290.08 | 26,837.15 | 13,203.68 | 10,947.93 |
| 4096 × 4096 × 4096 | 8,613,589.79 | 341,486.79 | 101,297.00 | 89,476.29 |

The usual 23 scalar reference cases passed. At 2048³ and 4096³, 16 selected output entries per shape also passed independent scalar f64 accumulation checks.
