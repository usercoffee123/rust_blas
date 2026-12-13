# Full Small OpenBLAS comparison

The run completed **271 cases** in **12 min 0.01 s** against a 12-minute target. **1084 of 1084 case/backend results passed validation.** Metal selected the GPU for **2 cases**.

Host **Apple M4** on `Darwin 27.2.0`. Baseline **OpenBLAS 0.3.34.dev NO_AFFINITY VORTEXM4 MAX_THREADS=4** with 1 CPU worker. The Rust portable, SME-enabled, and Metal arms ran in the same process with the same fixture inputs. The route columns identify CPU fallbacks.

| Phase | Cases | Budget | Elapsed |
| --- | ---: | ---: | ---: |
| BLAS 1–3 | 196 | 10 min 0.00 s | 10 min 0.00 s |
| LAPACK | 61 | 1 min 36.00 s | 1 min 36.00 s |
| Application workflows | 14 | 24.00 s | 24.00 s |

## Speedup by family

Each entry is the median of the per-case OpenBLAS latency divided by the Rust-arm latency. The win count includes valid pairs with a ratio above 1. Each case contributes one vote. This report contains one process run with up to five timing rounds per case.

| Family | Cases | Portable speedup and wins | SME-enabled speedup and wins | Metal speedup and wins |
| --- | ---: | ---: | ---: | ---: |
| BLAS Level 1 | 78 | 1.18× · 63/78 | 1.19× · 64/78 | 1.18× · 63/78 |
| BLAS Level 2 | 53 | 0.68× · 16/53 | 1.00× · 26/53 | 1.00× · 26/53 |
| BLAS Level 3 | 65 | 0.10× · 0/65 | 0.52× · 6/65 | 0.52× · 7/65 |
| LAPACK | 61 | 1.08× · 33/61 | 1.08× · 33/61 | 1.08× · 33/61 |
| Application workflows | 14 | 0.49× · 3/14 | 0.74× · 4/14 | 0.68× · 3/14 |

## Selected timings

| Case | OpenBLAS µs | Portable µs | SME-enabled µs | Metal µs | Native route | Metal route |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `L1-daxpy-1048576-inc1-reset` | 188.8454 | 173.0805 | 173.9019 | 172.7921 | portable | portable |
| `L2-dgemv-1024x1024-t` | 13.3434 | 92.6426 | 10.3506 | 10.3499 | sme | sme |
| `L3-sgemm-512x512x512-nn` | 152.0206 | 3,948.8440 | 169.6219 | 169.1335 | sme | sme |
| `L3-sgemm-2048x2048x2048-nn` | 10,664.6223 | 242,102.4170 | 11,785.0865 | 8,203.2851 | sme | gpu |
| `LAPACK-dgetrf-128x128-pivot` | 72.2080 | 80.2774 | 80.2272 | 80.3064 | portable | portable |
| `LAPACK-dgesvd-32x32-clustered-vectors` | 50.4973 | 23.9571 | 23.9431 | 23.9112 | portable | portable |
| `workflow-inference-sgemm-1x512x512-reuse1` | 7.8684 | 20.9799 | 11.4180 | 11.4173 | sme | sme |
| `L3-sgemm-128x4096x2048-nn` | 1,831.3092 | 35,496.1332 | 2,459.4402 | 2,188.5489 | sme | gpu |

Routine rows time the public calls with operands prepared and input resets outside the timer. Workflow rows measure end-to-end latency. A Metal GPU latency includes completion and host-visible output. Any separately recorded one-time preparation cost is in `summary.csv` as `prepare_us`.

## Reproduction

- Fixture seed `20261212`, order seed `20261212`, requested worker limit `1`.
- Rust base revision `2f9989fa391c873c423e00142c2020a04d76f5a5` with the local benchmark changes recorded in `run.txt`.
- Benchmark SHA-256 `588687f46d15f1eb8a36f196e67c108a35cbcf94fcb30ee327c13f1f50881fd6`.
- OpenBLAS source revision `93a2969ea669278b463ce8c73e501ca804ed9f56` and library SHA-256 `10dfdd335050241f901f3a792a67a4eb8fdee77b13bd83f215fc647e0caacd0d`.
- [Run metadata](results/run.txt) · [Per-round measurements](results/samples.csv.gz) · [Validation log](results/validation.tsv) · [Per-backend summary CSV](results/summary.csv) · [All timings CSV](results/comparison.csv)

## All case timings

### BLAS Level 1

| Case | OpenBLAS µs | Portable µs | SME-enabled µs | Metal µs | Native route | Metal route |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `L1-caxpy-100-inc1-reset` | 0.0235 | 0.0221 | 0.0224 | 0.0221 | portable | portable |
| `L1-caxpy-1000-inc1-reset` | 0.2050 | 0.2263 | 0.2260 | 0.2251 | portable | portable |
| `L1-caxpy-32-inc1-reset` | 0.0126 | 0.0085 | 0.0085 | 0.0085 | portable | portable |
| `L1-caxpy-4096-inc1-reset` | 0.8093 | 0.8993 | 0.8995 | 0.8978 | portable | portable |
| `L1-caxpy-8-inc1-reset` | 0.0062 | 0.0040 | 0.0041 | 0.0040 | portable | portable |
| `L1-ccopy-4096-inc1` | 0.5314 | 0.2830 | 0.2891 | 0.2928 | portable | portable |
| `L1-cdotc-32-inc1` | 0.0097 | 0.0082 | 0.0082 | 0.0082 | portable | portable |
| `L1-cdotc-4096-inc1` | 0.8088 | 0.6401 | 0.6400 | 0.6395 | portable | portable |
| `L1-cdotc-8-inc1` | 0.0082 | 0.0055 | 0.0055 | 0.0055 | portable | portable |
| `L1-cscal-4096-inc1-reset` | 0.6464 | 0.6487 | 0.6490 | 0.6472 | portable | portable |
| `L1-csrot-4096-inc1-reset` | 0.9991 | 1.0074 | 0.9837 | 0.9801 | portable | portable |
| `L1-daxpy-100-inc1-reset` | 0.0147 | 0.0144 | 0.0142 | 0.0142 | portable | portable |
| `L1-daxpy-1000-inc1-reset` | 0.1545 | 0.1535 | 0.1534 | 0.1545 | portable | portable |
| `L1-daxpy-1048576-inc1-reset` | 188.8454 | 173.0805 | 173.9019 | 172.7921 | portable | portable |
| `L1-daxpy-256-inc1-reset` | 0.0425 | 0.0420 | 0.0419 | 0.0418 | portable | portable |
| `L1-daxpy-32-inc1-reset` | 0.0080 | 0.0063 | 0.0062 | 0.0063 | portable | portable |
| `L1-daxpy-4096-inc1-reset` | 0.7073 | 0.6192 | 0.6197 | 0.6196 | portable | portable |
| `L1-daxpy-65536-inc1-reset` | 11.8608 | 10.7193 | 10.7304 | 10.7155 | portable | portable |
| `L1-daxpy-8-inc1-reset` | 0.0069 | 0.0032 | 0.0033 | 0.0033 | portable | portable |
| `L1-dcopy-4096-inc1` | 0.5459 | 0.3040 | 0.4585 | 0.3075 | portable | portable |
| `L1-ddot-1048576-inc1` | 157.1522 | 144.5401 | 145.0654 | 145.0098 | portable | portable |
| `L1-ddot-256-inc1` | 0.0321 | 0.0281 | 0.0280 | 0.0280 | portable | portable |
| `L1-ddot-32-inc1` | 0.0099 | 0.0056 | 0.0056 | 0.0056 | portable | portable |
| `L1-ddot-4096-inc1` | 0.6356 | 0.3559 | 0.3556 | 0.3557 | portable | portable |
| `L1-ddot-65536-inc1` | 9.6132 | 8.6402 | 8.6420 | 8.6399 | portable | portable |
| `L1-ddot-8-inc1` | 0.0077 | 0.0032 | 0.0032 | 0.0032 | portable | portable |
| `L1-dnrm2-1048576-inc1` | 1,032.9065 | 95.3448 | 95.3852 | 94.2354 | portable | portable |
| `L1-dnrm2-256-inc1` | 0.2089 | 0.0192 | 0.0192 | 0.0192 | portable | portable |
| `L1-dnrm2-32-inc1` | 0.0248 | 0.0042 | 0.0042 | 0.0042 | portable | portable |
| `L1-dnrm2-4096-inc1` | 3.9180 | 0.3618 | 0.3616 | 0.3611 | portable | portable |
| `L1-dnrm2-65536-inc1` | 64.9928 | 5.8927 | 5.8903 | 5.9033 | portable | portable |
| `L1-dnrm2-8-inc1` | 0.0063 | 0.0073 | 0.0072 | 0.0073 | portable | portable |
| `L1-drot-4096-inc1-reset` | 1.0914 | 0.9590 | 0.9593 | 0.9635 | portable | portable |
| `L1-dscal-4096-inc1-reset` | 0.4856 | 0.4581 | 0.4589 | 0.4589 | portable | portable |
| `L1-dznrm2-32-inc1` | 0.0483 | 0.0532 | 0.0529 | 0.0532 | portable | portable |
| `L1-dznrm2-4096-inc1` | 7.9146 | 5.8537 | 5.8846 | 5.8929 | portable | portable |
| `L1-dznrm2-8-inc1` | 0.0129 | 0.0127 | 0.0127 | 0.0127 | portable | portable |
| `L1-icamax-4096-inc1` | 0.2819 | 0.3720 | 0.3754 | 0.3702 | portable | portable |
| `L1-idamax-4096-inc1` | 0.4885 | 0.3607 | 0.3608 | 0.3616 | portable | portable |
| `L1-isamax-4096-inc1` | 0.3509 | 0.2015 | 0.2018 | 0.2021 | portable | portable |
| `L1-izamax-4096-inc1` | 0.5555 | 0.7295 | 0.7314 | 0.7293 | portable | portable |
| `L1-saxpy-100-inc1-reset` | 0.0117 | 0.0125 | 0.0125 | 0.0125 | portable | portable |
| `L1-saxpy-1000-inc1-reset` | 0.1023 | 0.0808 | 0.0803 | 0.0797 | portable | portable |
| `L1-saxpy-1048576-inc1-reset` | 105.3000 | 85.6004 | 85.7118 | 85.6813 | portable | portable |
| `L1-saxpy-256-inc1-reset` | 0.0272 | 0.0180 | 0.0180 | 0.0180 | portable | portable |
| `L1-saxpy-32-inc1-reset` | 0.0082 | 0.0043 | 0.0043 | 0.0043 | portable | portable |
| `L1-saxpy-4096-inc1-reset` | 0.4042 | 0.3096 | 0.3097 | 0.3097 | portable | portable |
| `L1-saxpy-65536-inc1-reset` | 6.5999 | 5.3484 | 5.3543 | 5.3507 | portable | portable |
| `L1-saxpy-8-inc1-reset` | 0.0051 | 0.0046 | 0.0046 | 0.0046 | portable | portable |
| `L1-scnrm2-32-inc1` | 0.0475 | 0.0476 | 0.0476 | 0.0476 | portable | portable |
| `L1-scnrm2-4096-inc1` | 8.0018 | 6.0982 | 6.1018 | 6.1019 | portable | portable |
| `L1-scnrm2-8-inc1` | 0.0124 | 0.0121 | 0.0120 | 0.0120 | portable | portable |
| `L1-scopy-4096-inc1` | 0.2720 | 0.2346 | 0.2199 | 0.2391 | portable | portable |
| `L1-sdot-1048576-inc1` | 77.1365 | 71.1182 | 71.1725 | 71.0685 | portable | portable |
| `L1-sdot-256-inc1` | 0.0183 | 0.0164 | 0.0163 | 0.0164 | portable | portable |
| `L1-sdot-32-inc1` | 0.0142 | 0.0040 | 0.0040 | 0.0040 | portable | portable |
| `L1-sdot-4096-inc1` | 0.2248 | 0.1820 | 0.1831 | 0.1820 | portable | portable |
| `L1-sdot-65536-inc1` | 4.8788 | 4.3724 | 4.3928 | 4.3738 | portable | portable |
| `L1-sdot-8-inc1` | 0.0073 | 0.0046 | 0.0045 | 0.0046 | portable | portable |
| `L1-snrm2-1048576-inc1` | 1,058.3234 | 98.6538 | 99.0415 | 98.9521 | portable | portable |
| `L1-snrm2-256-inc1` | 0.2252 | 0.0248 | 0.0248 | 0.0247 | portable | portable |
| `L1-snrm2-32-inc1` | 0.0244 | 0.0047 | 0.0050 | 0.0050 | portable | portable |
| `L1-snrm2-4096-inc1` | 3.8416 | 0.3831 | 0.3828 | 0.3837 | portable | portable |
| `L1-snrm2-65536-inc1` | 62.7798 | 6.1517 | 6.1632 | 6.1360 | portable | portable |
| `L1-snrm2-8-inc1` | 0.0071 | 0.0045 | 0.0045 | 0.0047 | portable | portable |
| `L1-srot-4096-inc1-reset` | 0.4993 | 0.4992 | 0.4953 | 0.4995 | portable | portable |
| `L1-sscal-4096-inc1-reset` | 0.2752 | 0.2319 | 0.2320 | 0.2321 | portable | portable |
| `L1-zaxpy-100-inc1-reset` | 0.0419 | 0.0443 | 0.0443 | 0.0443 | portable | portable |
| `L1-zaxpy-1000-inc1-reset` | 0.3843 | 0.4408 | 0.4407 | 0.4416 | portable | portable |
| `L1-zaxpy-32-inc1-reset` | 0.0165 | 0.0146 | 0.0146 | 0.0146 | portable | portable |
| `L1-zaxpy-4096-inc1-reset` | 1.5643 | 1.8241 | 1.8222 | 1.8199 | portable | portable |
| `L1-zaxpy-8-inc1-reset` | 0.0086 | 0.0056 | 0.0055 | 0.0056 | portable | portable |
| `L1-zcopy-4096-inc1` | 1.0544 | 0.8799 | 0.7900 | 0.8885 | portable | portable |
| `L1-zdotc-32-inc1` | 0.0139 | 0.0129 | 0.0129 | 0.0129 | portable | portable |
| `L1-zdotc-4096-inc1` | 1.6298 | 1.5458 | 1.5467 | 1.5469 | portable | portable |
| `L1-zdotc-8-inc1` | 0.0073 | 0.0052 | 0.0052 | 0.0052 | portable | portable |
| `L1-zdrot-4096-inc1-reset` | 1.8608 | 1.8849 | 1.8814 | 1.8847 | portable | portable |
| `L1-zscal-4096-inc1-reset` | 1.2900 | 1.2902 | 1.2921 | 1.2910 | portable | portable |

### BLAS Level 2

| Case | OpenBLAS µs | Portable µs | SME-enabled µs | Metal µs | Native route | Metal route |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `L2-cgbmv-100-bw1` | 0.3507 | 0.5207 | 0.5227 | 0.5204 | portable | portable |
| `L2-cgbmv-1000-bw1` | 3.4372 | 5.1776 | 5.1686 | 5.1490 | portable | portable |
| `L2-cgemv-1000x1000-n` | 369.8066 | 158.6575 | 158.5213 | 158.5369 | portable | portable |
| `L2-cgemv-100x100-n` | 2.2429 | 2.0334 | 2.0475 | 2.0791 | portable | portable |
| `L2-dgbmv-100-bw1` | 0.3692 | 0.2637 | 0.2640 | 0.2645 | portable | portable |
| `L2-dgbmv-1000-bw1` | 3.5073 | 2.5041 | 2.5039 | 2.5054 | portable | portable |
| `L2-dgemv-1000x1000-n` | 16.1023 | 90.6547 | 22.3898 | 22.2748 | sme | sme |
| `L2-dgemv-100x100-n` | 0.3192 | 0.6495 | 0.6569 | 0.6574 | portable | portable |
| `L2-dgemv-1024x1024-n` | 25.1469 | 92.8833 | 25.5767 | 25.8147 | sme | sme |
| `L2-dgemv-1024x1024-t` | 13.3434 | 92.6426 | 10.3506 | 10.3499 | sme | sme |
| `L2-dgemv-128x128-n` | 0.3824 | 1.1082 | 0.7248 | 0.7312 | sme | sme |
| `L2-dgemv-128x128-t` | 0.4513 | 1.0851 | 0.2588 | 0.2596 | sme | sme |
| `L2-dgemv-128x2048-n` | 5.1865 | 23.5925 | 5.6489 | 5.6537 | sme | sme |
| `L2-dgemv-128x2048-t` | 4.4476 | 25.8474 | 2.7258 | 2.7184 | sme | sme |
| `L2-dgemv-2048x128-n` | 5.7886 | 24.3118 | 11.0546 | 10.9794 | sme | sme |
| `L2-dgemv-2048x128-t` | 3.0265 | 23.9480 | 2.9429 | 2.9430 | sme | sme |
| `L2-dgemv-32x32-n` | 0.0800 | 0.0740 | 0.0781 | 0.0782 | portable | portable |
| `L2-dgemv-32x32-t` | 0.1468 | 0.0791 | 0.0811 | 0.0811 | portable | portable |
| `L2-dgemv-512x512-n` | 7.0018 | 24.1621 | 7.6254 | 7.6536 | sme | sme |
| `L2-dgemv-512x512-t` | 4.1585 | 22.5174 | 2.6102 | 2.6132 | sme | sme |
| `L2-dgemv-64x64-n` | 0.2311 | 0.2804 | 0.2889 | 0.2890 | portable | portable |
| `L2-dger-256x256-reset` | 9.7604 | 9.7900 | 9.7924 | 9.7980 | portable | portable |
| `L2-dsymv-1024` | 59.3965 | 69.8598 | 69.3656 | 69.4745 | portable | portable |
| `L2-dsymv-128` | 0.7989 | 1.1743 | 1.1734 | 1.1738 | portable | portable |
| `L2-dsymv-512` | 14.6847 | 17.8811 | 17.6597 | 17.6739 | portable | portable |
| `L2-dtbsv-256-bw8-reset` | 2.9593 | 3.5023 | 3.4983 | 3.4965 | portable | portable |
| `L2-dtrmv-256-reset` | 5.1272 | 4.3134 | 4.3397 | 4.2863 | portable | portable |
| `L2-dtrsv-1024-reset` | 47.0213 | 71.2350 | 72.0920 | 70.3860 | portable | portable |
| `L2-dtrsv-128-reset` | 3.9278 | 2.1797 | 2.1721 | 2.1715 | portable | portable |
| `L2-dtrsv-512-reset` | 19.7803 | 20.0693 | 20.1758 | 20.1260 | portable | portable |
| `L2-sgbmv-100-bw1` | 0.3389 | 0.2598 | 0.2598 | 0.2601 | portable | portable |
| `L2-sgbmv-1000-bw1` | 3.2650 | 2.5001 | 2.5023 | 2.4988 | portable | portable |
| `L2-sgemv-1000x1000-n` | 9.5602 | 44.3408 | 14.0440 | 13.8979 | sme | sme |
| `L2-sgemv-100x100-n` | 0.3186 | 0.4286 | 0.4320 | 0.4330 | portable | portable |
| `L2-sgemv-1024x1024-n` | 13.0123 | 48.1268 | 15.8788 | 15.8538 | sme | sme |
| `L2-sgemv-1024x1024-t` | 7.4122 | 48.4398 | 5.5241 | 5.5243 | sme | sme |
| `L2-sgemv-128x128-n` | 0.2928 | 0.5921 | 0.6061 | 0.5943 | portable | portable |
| `L2-sgemv-128x128-t` | 0.2463 | 0.4712 | 0.1795 | 0.1800 | sme | sme |
| `L2-sgemv-128x2048-n` | 2.6054 | 11.4973 | 3.2263 | 3.2324 | sme | sme |
| `L2-sgemv-128x2048-t` | 2.8830 | 11.5522 | 1.4454 | 1.4461 | sme | sme |
| `L2-sgemv-2048x128-n` | 4.4575 | 11.4485 | 11.4145 | 11.4128 | portable | portable |
| `L2-sgemv-2048x128-t` | 2.2200 | 10.9890 | 2.1359 | 2.1347 | sme | sme |
| `L2-sgemv-32x32-n` | 0.0515 | 0.0478 | 0.0506 | 0.0506 | portable | portable |
| `L2-sgemv-32x32-t` | 0.1122 | 0.0495 | 0.0523 | 0.0523 | portable | portable |
| `L2-sgemv-512x512-n` | 4.1027 | 11.6637 | 5.4791 | 5.4552 | sme | sme |
| `L2-sgemv-512x512-t` | 2.7260 | 11.2471 | 1.4267 | 1.4314 | sme | sme |
| `L2-sgemv-64x64-n` | 0.2070 | 0.1607 | 0.1643 | 0.1641 | portable | portable |
| `L2-zgbmv-100-bw1` | 0.3518 | 0.2795 | 0.2794 | 0.2795 | portable | portable |
| `L2-zgbmv-1000-bw1` | 3.3623 | 2.7044 | 2.7010 | 2.6995 | portable | portable |
| `L2-zgemv-1000x1000-n` | 415.3466 | 387.4761 | 387.9249 | 387.3998 | portable | portable |
| `L2-zgemv-100x100-n` | 3.2818 | 3.8999 | 3.9419 | 3.8969 | portable | portable |
| `L2-zgerc-256x256-reset` | 24.8785 | 33.6142 | 33.6409 | 33.6714 | portable | portable |
| `L2-zhemv-256` | 25.5584 | 29.6863 | 29.6371 | 29.7693 | portable | portable |

### BLAS Level 3

| Case | OpenBLAS µs | Portable µs | SME-enabled µs | Metal µs | Native route | Metal route |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `L3-cgemm-1000x1000x1000-nn` | 5,916.1443 | 97,014.4585 | 8,996.4805 | 9,016.0589 | sme | sme |
| `L3-cgemm-100x100x100-nn` | 16.0214 | 105.0441 | 105.1124 | 105.2515 | portable | portable |
| `L3-cgemm-128x128x128-nn` | 27.0200 | 206.3714 | 82.1243 | 82.1296 | sme | sme |
| `L3-cgemm-16x16x16-nn` | 1.2807 | 1.3975 | 1.3978 | 1.3986 | portable | portable |
| `L3-cgemm-256x256x256-nn` | 136.8359 | 1,611.9247 | 353.6113 | 353.4960 | sme | sme |
| `L3-cgemm-32x32x32-nn` | 1.8074 | 3.9003 | 3.9068 | 3.9056 | portable | portable |
| `L3-cgemm-512x512x512-nn` | 794.5057 | 13,017.8577 | 1,695.6056 | 1,703.8020 | sme | sme |
| `L3-cgemm-64x64x64-nn` | 5.2099 | 27.1259 | 27.1260 | 27.1156 | portable | portable |
| `L3-csyrk-1000x1000` | 2,723.8883 | 55,462.1113 | 55,439.0553 | 55,505.7500 | portable | portable |
| `L3-csyrk-100x100` | 12.6391 | 107.4378 | 107.5074 | 107.5180 | portable | portable |
| `L3-dgemm-1000x1000x1000-nn` | 4,535.6409 | 48,106.4477 | 5,157.9667 | 5,135.5680 | sme | sme |
| `L3-dgemm-100x100x100-nn` | 5.3166 | 66.3828 | 9.5142 | 9.4354 | sme | sme |
| `L3-dgemm-1024x1024x1024-nn` | 4,780.5548 | 51,534.8477 | 4,962.8333 | 4,978.4099 | sme | sme |
| `L3-dgemm-128x128x128-nn` | 9.3634 | 118.8197 | 9.5782 | 9.5773 | sme | sme |
| `L3-dgemm-16x16x16-nn` | 0.1799 | 0.6801 | 0.6786 | 0.6870 | portable | portable |
| `L3-dgemm-2048x2048x2048-nn` | 42,592.3906 | 414,176.0205 | 49,137.9947 | 48,560.3072 | sme | sme |
| `L3-dgemm-256x256x256-nn` | 70.9207 | 844.4974 | 73.5856 | 73.5734 | sme | sme |
| `L3-dgemm-32x32x32-nn` | 0.3900 | 3.7406 | 0.2589 | 0.2588 | sme | sme |
| `L3-dgemm-32x32x32-nn-batch1` | 0.3957 | 3.7637 | 0.2527 | 0.2542 | sme | sme |
| `L3-dgemm-32x32x32-nn-batch32` | 12.4110 | 121.7150 | 8.1236 | 7.9425 | sme | sme |
| `L3-dgemm-512x512x512-nn` | 552.4274 | 6,496.1597 | 569.9398 | 569.8928 | sme | sme |
| `L3-dgemm-64x64x64-nn` | 1.4371 | 19.7770 | 1.3910 | 1.3877 | sme | sme |
| `L3-dsyr2k-256x64` | 49.9598 | 496.6732 | 496.9648 | 494.5989 | portable | portable |
| `L3-dsyrk-1000x1000` | 2,721.8854 | 33,519.3086 | 33,477.1416 | 33,496.2250 | portable | portable |
| `L3-dsyrk-100x100` | 11.9751 | 55.4293 | 55.5184 | 55.5188 | portable | portable |
| `L3-dsyrk-128x128` | 18.0686 | 90.9803 | 90.9540 | 91.0444 | portable | portable |
| `L3-dsyrk-512x512` | 433.2348 | 4,521.5209 | 4,517.6422 | 4,517.2746 | portable | portable |
| `L3-dtrsm-128x64-reset` | 15.3626 | 37.0231 | 37.1132 | 37.2239 | portable | portable |
| `L3-dtrsm-128x8-reset` | 5.6986 | 6.6023 | 6.6215 | 6.5962 | portable | portable |
| `L3-dtrsm-512x64-reset` | 98.9826 | 504.7915 | 504.1589 | 505.2525 | portable | portable |
| `L3-dtrsm-512x8-reset` | 55.4158 | 94.6671 | 94.7069 | 94.7106 | portable | portable |
| `L3-sgemm-1000x1000x1000-nn` | 1,098.3895 | 28,282.8958 | 1,148.1761 | 1,150.1882 | sme | sme |
| `L3-sgemm-100x100x100-nn` | 1.9522 | 41.5038 | 3.7685 | 3.7693 | sme | sme |
| `L3-sgemm-1024x1024x1024-nn` | 1,200.3441 | 30,346.0002 | 1,365.2851 | 1,362.8791 | sme | sme |
| `L3-sgemm-128x128x128-nn` | 2.6317 | 71.3148 | 5.0395 | 5.0575 | sme | sme |
| `L3-sgemm-128x4096x2048-nn` | 1,831.3092 | 35,496.1332 | 2,459.4402 | 2,188.5489 | sme | gpu |
| `L3-sgemm-16x16x16-nn` | 0.0918 | 0.5201 | 0.0728 | 0.0773 | sme | sme |
| `L3-sgemm-2048x16x2048-nn` | 260.5629 | 3,748.9380 | 249.6716 | 237.6920 | sme | sme |
| `L3-sgemm-2048x2048x2048-nn` | 10,664.6223 | 242,102.4170 | 11,785.0865 | 8,203.2851 | sme | gpu |
| `L3-sgemm-2048x2048x64-nn` | 374.4646 | 9,109.7354 | 560.2620 | 564.3456 | sme | sme |
| `L3-sgemm-2048x64x2048-nn` | 461.1888 | 7,402.2400 | 1,402.3628 | 1,416.7678 | sme | sme |
| `L3-sgemm-256x256x256-nn` | 18.8504 | 505.1469 | 27.7830 | 27.7450 | sme | sme |
| `L3-sgemm-32x32x32-nn` | 0.1399 | 2.4170 | 0.1656 | 0.1701 | sme | sme |
| `L3-sgemm-512x512x512-nn` | 152.0206 | 3,948.8440 | 169.6219 | 169.1335 | sme | sme |
| `L3-sgemm-512x512x512-tt` | 154.3963 | 3,868.9542 | 168.3072 | 168.1241 | sme | sme |
| `L3-sgemm-64x2048x2048-nn` | 507.0211 | 9,208.7648 | 784.7153 | 779.1133 | sme | sme |
| `L3-sgemm-64x64x64-nn` | 0.5159 | 11.4817 | 1.5137 | 1.5141 | sme | sme |
| `L3-ssyrk-1000x1000` | 1,142.0996 | 20,373.6665 | 20,090.5520 | 20,036.1823 | portable | portable |
| `L3-ssyrk-100x100` | 3.0312 | 32.7788 | 32.9478 | 32.7544 | portable | portable |
| `L3-zgemm-1000x1000x1000-nn` | 20,490.6875 | 193,043.7090 | 29,793.3750 | 29,513.3473 | sme | sme |
| `L3-zgemm-100x100x100-nn` | 39.7358 | 197.0407 | 197.1664 | 197.2302 | portable | portable |
| `L3-zgemm-128x128x128-nn` | 69.1306 | 408.9148 | 111.6483 | 111.2059 | sme | sme |
| `L3-zgemm-16x16x16-nn` | 1.4821 | 2.5463 | 2.5408 | 2.5328 | portable | portable |
| `L3-zgemm-256x256x256-nn` | 418.9643 | 3,196.8411 | 571.0030 | 571.5390 | sme | sme |
| `L3-zgemm-32x32x32-nn` | 3.0705 | 7.0967 | 7.0979 | 7.0758 | portable | portable |
| `L3-zgemm-512x512x512-nn` | 2,659.4821 | 25,797.0070 | 3,391.4148 | 3,390.0010 | sme | sme |
| `L3-zgemm-64x64x64-nn` | 13.1183 | 52.6195 | 52.6510 | 52.6287 | portable | portable |
| `L3-zhemm-256x256` | 425.6176 | 3,319.1729 | 3,314.8263 | 3,326.9086 | portable | portable |
| `L3-zher2k-256x64` | 167.5660 | 1,670.8837 | 1,675.4789 | 1,668.9927 | portable | portable |
| `L3-zherk-1000x1000` | 11,337.4703 | 111,889.2085 | 111,749.5938 | 111,688.3332 | portable | portable |
| `L3-zherk-100x100` | 30.1152 | 196.5592 | 196.5600 | 196.6085 | portable | portable |
| `L3-zherk-128x128` | 47.3031 | 315.4144 | 315.3414 | 315.4226 | portable | portable |
| `L3-zherk-512x512` | 1,526.3142 | 15,936.1500 | 15,944.4918 | 15,987.0501 | portable | portable |
| `L3-zsyrk-1000x1000` | 11,247.7366 | 113,296.8960 | 112,080.8750 | 111,697.5420 | portable | portable |
| `L3-zsyrk-100x100` | 28.6953 | 196.7566 | 199.7872 | 197.3074 | portable | portable |

### LAPACK

| Case | OpenBLAS µs | Portable µs | SME-enabled µs | Metal µs | Native route | Metal route |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `LAPACK-cgels-64x64-1rhs-reset` | 83.7734 | 69.9510 | 69.9347 | 69.9213 | portable | portable |
| `LAPACK-dgbsv-kl1-ku1-256x256-1rhs` | 6.8184 | 4.6189 | 4.5417 | 4.5793 | portable | portable |
| `LAPACK-dgbsv-kl5-ku3-256x256-1rhs-reset` | 9.6593 | 11.0807 | 11.0784 | 11.0805 | portable | portable |
| `LAPACK-dgbtrf-kl1-ku1-256x256` | 3.7965 | 2.1212 | 2.1209 | 2.0715 | portable | portable |
| `LAPACK-dgbtrs-kl1-ku1-256x256-8rhs` | 13.5388 | 3.8268 | 3.8330 | 3.8291 | portable | portable |
| `LAPACK-dgecon-reused-lu-64x64` | 8.5774 | 6.3935 | 6.4158 | 6.4168 | portable | portable |
| `LAPACK-dgels-128x64-1rhs-reset` | 123.7459 | 94.0791 | 94.0895 | 93.9824 | portable | portable |
| `LAPACK-dgelss-rank-deficient-64x32-1rhs-reset` | 94.0945 | 291.8483 | 291.7452 | 292.1237 | portable | portable |
| `LAPACK-dgelsy-rank-deficient-64x128-1rhs-reset` | 298.3275 | 188.2072 | 188.0326 | 188.0869 | portable | portable |
| `LAPACK-dgeqp3-256x256` | 1,083.1864 | 1,912.9859 | 1,911.8608 | 1,935.9541 | portable | portable |
| `LAPACK-dgeqrf-256x256` | 647.8850 | 1,454.8340 | 904.7931 | 904.5417 | portable+sme | portable+sme |
| `LAPACK-dgerfs-reused-lu-64x64-1rhs-reset` | 14.6229 | 11.1501 | 11.1627 | 11.1555 | portable | portable |
| `LAPACK-dgesv-100x100-1rhs` | 51.7655 | 44.3456 | 44.3520 | 44.2096 | portable | portable |
| `LAPACK-dgesv-128x128-cond2-1rhs` | 88.6474 | 87.5896 | 87.5831 | 87.5381 | portable | portable |
| `LAPACK-dgesv-128x128-pivot-1rhs` | 75.3058 | 83.6001 | 83.7425 | 83.7071 | portable | portable |
| `LAPACK-dgesv-128x128-pivot-8rhs` | 83.5097 | 92.9086 | 92.8109 | 92.7910 | portable | portable |
| `LAPACK-dgesv-32x32-pivot-1rhs` | 3.9542 | 2.4492 | 2.4573 | 2.4484 | portable | portable |
| `LAPACK-dgesv-64x64-1rhs-reset` | 14.6173 | 12.4821 | 12.5160 | 12.5233 | portable | portable |
| `LAPACK-dgesvd-32x32-clustered-values` | 21.8105 | 21.8853 | 21.8946 | 21.9070 | portable | portable |
| `LAPACK-dgesvd-32x32-clustered-vectors` | 50.4973 | 23.9571 | 23.9431 | 23.9112 | portable | portable |
| `LAPACK-dgesvd-32x64-vectors-reset` | 146.7154 | 296.8074 | 296.7314 | 297.4696 | portable | portable |
| `LAPACK-dgesvd-64x32-values-reset` | 39.2670 | 276.0268 | 275.7573 | 275.6598 | portable | portable |
| `LAPACK-dgetrf-128x128-pivot` | 72.2080 | 80.2774 | 80.2272 | 80.3064 | portable | portable |
| `LAPACK-dgetrf-32x32-pivot` | 3.5087 | 1.7485 | 1.7551 | 1.7514 | portable | portable |
| `LAPACK-dgetrs-128x128-pivot-1rhs` | 4.2655 | 3.4913 | 3.4851 | 3.4873 | portable | portable |
| `LAPACK-dgetrs-128x128-pivot-8rhs` | 10.4208 | 12.3731 | 12.4610 | 12.3595 | portable | portable |
| `LAPACK-dgetrs-32x32-pivot-1rhs` | 0.5010 | 0.6972 | 0.6943 | 0.6938 | portable | portable |
| `LAPACK-dgtsv-256x256-1rhs-reset` | 2.5136 | 3.2092 | 3.2087 | 3.2087 | portable | portable |
| `LAPACK-dgtsv-256x256-pivot-1rhs` | 2.4671 | 3.1985 | 3.2004 | 3.1996 | portable | portable |
| `LAPACK-dgttrf-256x256-pivot` | 1.3455 | 1.2479 | 1.2417 | 1.2429 | portable | portable |
| `LAPACK-dgttrs-256x256-pivot-1rhs` | 1.3250 | 1.8348 | 1.8350 | 1.8348 | portable | portable |
| `LAPACK-dormqr-256x256-8rhs` | 94.1387 | 172.9712 | 173.1583 | 173.0661 | portable | portable |
| `LAPACK-dposv-128x128-cond2-1rhs` | 32.4944 | 61.5189 | 61.6007 | 61.6176 | portable | portable |
| `LAPACK-dposv-128x128-cond2-8rhs` | 32.1399 | 91.7584 | 91.7810 | 91.7895 | portable | portable |
| `LAPACK-dposv-32x32-cond2-1rhs` | 4.2516 | 2.8068 | 2.8094 | 2.8096 | portable | portable |
| `LAPACK-dpotrf-128x128-cond2` | 22.3300 | 58.8469 | 58.8491 | 58.9596 | portable | portable |
| `LAPACK-dpotrf-32x32-cond2` | 0.9799 | 2.2890 | 2.2920 | 2.2918 | portable | portable |
| `LAPACK-dpotrs-128x128-cond2-1rhs` | 10.8384 | 2.7140 | 2.7165 | 2.7116 | portable | portable |
| `LAPACK-dpotrs-128x128-cond2-8rhs` | 10.5558 | 34.5710 | 34.5717 | 34.5737 | portable | portable |
| `LAPACK-dpotrs-32x32-cond2-1rhs` | 3.5103 | 0.5414 | 0.5421 | 0.5410 | portable | portable |
| `LAPACK-dsyev-32x32-clustered-values` | 14.4453 | 9.4816 | 9.4677 | 9.4871 | portable | portable |
| `LAPACK-dsyev-32x32-clustered-vectors` | 30.5441 | 11.4510 | 11.4317 | 11.4516 | portable | portable |
| `LAPACK-dsyev-32x32-vectors-reset` | 46.6110 | 116.2768 | 116.3850 | 116.2643 | portable | portable |
| `LAPACK-dsysv-64x64-1rhs-reset` | 24.5242 | 36.8742 | 36.9302 | 36.8702 | portable | portable |
| `LAPACK-sgesv-100x100-1rhs` | 71.1852 | 29.0985 | 29.0453 | 29.1881 | portable | portable |
| `LAPACK-sgesv-128x128-cond2-1rhs` | 110.2379 | 54.4027 | 54.4710 | 54.3985 | portable | portable |
| `LAPACK-sposv-128x128-cond2-1rhs` | 30.5549 | 55.3538 | 55.3660 | 55.3426 | portable | portable |
| `LAPACK-sposv-64x64-1rhs-reset` | 12.8905 | 12.4913 | 12.5007 | 12.4937 | portable | portable |
| `LAPACK-zgees-32x32-vectors-reset` | 276.1332 | 236.5665 | 236.6729 | 237.0512 | portable | portable |
| `LAPACK-zgeev-32x32-values` | 194.1894 | 171.9194 | 171.7175 | 171.6931 | portable | portable |
| `LAPACK-zgeev-32x32-values-reset` | 196.5681 | 176.8616 | 176.8295 | 177.1120 | portable | portable |
| `LAPACK-zgeev-32x32-vectors` | 296.9510 | 256.6264 | 256.7830 | 256.1359 | portable | portable |
| `LAPACK-zgels-64x64-1rhs-reset` | 112.6073 | 113.5077 | 113.5380 | 113.5264 | portable | portable |
| `LAPACK-zgges-32x32-vectors-reset` | 490.1755 | 310.1384 | 309.2452 | 310.1352 | portable | portable |
| `LAPACK-zggev-32x32-values` | 271.2494 | 202.1300 | 201.9648 | 202.1392 | portable | portable |
| `LAPACK-zggev-32x32-values-reset` | 266.6226 | 205.4957 | 205.6643 | 205.4560 | portable | portable |
| `LAPACK-zggev-32x32-vectors` | 421.7484 | 288.6345 | 288.6203 | 288.3534 | portable | portable |
| `LAPACK-zheev-32x32-clustered-values` | 23.6780 | 23.9197 | 23.9257 | 23.9200 | portable | portable |
| `LAPACK-zheev-32x32-clustered-vectors` | 60.5764 | 34.2980 | 34.3205 | 34.2582 | portable | portable |
| `LAPACK-zheev-32x32-vectors-reset` | 93.6325 | 444.9809 | 444.8554 | 445.1212 | portable | portable |
| `LAPACK-zhesv-64x64-8rhs` | 37.1296 | 55.3432 | 55.3233 | 55.3353 | portable | portable |

### Application workflows

| Case | OpenBLAS µs | Portable µs | SME-enabled µs | Metal µs | Native route | Metal route |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `workflow-inference-sgemm-16x512x512-reuse1` | 10.2196 | 213.1673 | 11.0310 | 11.0478 | sme | sme |
| `workflow-inference-sgemm-16x512x512-reuse8` | 93.1495 | 1,715.0075 | 89.8191 | 146.5695 | sme | sme |
| `workflow-inference-sgemm-1x512x512-reuse1` | 7.8684 | 20.9799 | 11.4180 | 11.4173 | sme | sme |
| `workflow-inference-sgemm-1x512x512-reuse8` | 68.4080 | 167.6861 | 80.9770 | 138.0832 | sme | sme |
| `workflow-pca-covariance-512x32` | 70.9221 | 726.3683 | 726.3082 | 726.3545 | portable | portable |
| `workflow-pca-thin-svd-512x32` | 320.6031 | 1,166.1880 | 1,166.0732 | 1,165.8378 | portable | portable |
| `workflow-regression-gels-256x16-rhs1` | 20.6742 | 50.3440 | 50.4531 | 50.2316 | portable | portable |
| `workflow-regression-gelsy-rank-deficient-256x16-rhs1` | 32.7107 | 57.7315 | 57.7619 | 57.7412 | portable | portable |
| `workflow-regression-nist-longley` | 1.1502 | 1.4738 | 1.4721 | 1.4738 | portable | portable |
| `workflow-regression-nist-wampler1` | 1.1242 | 1.6572 | 1.6520 | 1.6558 | portable | portable |
| `workflow-solve-chol-128-rhs1-reuse1` | 44.9066 | 63.8673 | 63.8833 | 63.7606 | portable | portable |
| `workflow-solve-chol-128-rhs1-reuse8` | 121.5559 | 83.0573 | 83.2008 | 83.1061 | portable | portable |
| `workflow-solve-lu-128-rhs1-reuse1` | 100.1353 | 90.4253 | 90.6247 | 90.2736 | portable | portable |
| `workflow-solve-lu-128-rhs1-reuse8` | 130.1731 | 115.8962 | 116.0038 | 115.8272 | portable | portable |
