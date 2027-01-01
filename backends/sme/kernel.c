#include <arm_sme.h>
#include <stddef.h>
#include <string.h>
#include <sys/types.h>
#include <sys/sysctl.h>

int sme_f32_available(void) {
    int supported = 0;
    size_t size = sizeof(supported);
    return sysctlbyname("hw.optional.arm.FEAT_SME",
                        &supported, &size, NULL, 0) == 0 && supported;
}

int sme_single_performance_cluster_cores(void) {
    int cores = 0, per_cluster = 0;
    size_t len = sizeof(cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &len, NULL, 0) != 0 || cores <= 0)
        return 0;
    len = sizeof(per_cluster);
    if (sysctlbyname("hw.perflevel0.cpusperl2", &per_cluster, &len, NULL, 0) != 0 || per_cluster != cores)
        return 0;
    char secondary[32] = {0};
    len = sizeof(secondary) - 1;
    if (sysctlbyname("hw.perflevel1.name", secondary, &len, NULL, 0) != 0 ||
        strcmp(secondary, "Efficiency") != 0)
        return 0;
    return cores;
}

enum { A_PANEL_ROWS = 32 };

// A is depth-major in panels of up to 32 rows (src/packing.rs). B and C are row-major.
static inline __attribute__((always_inline))
void sme_sgemm_impl(size_t m, size_t n, size_t k, const float *a,
                    const float *b, float *c, int edges_only, size_t ldc,
                    int transpose_c) __arm_streaming __arm_inout("za") {
    const size_t lanes = svcntsw();
    const size_t block = 2 * lanes;
    const size_t full_m = block == A_PANEL_ROWS ? m / block * block : 0;
    const size_t full_n = n / block * block;
    // Reuse each loaded vector across two FMOPA updates in full blocks.
    const svbool_t all = svptrue_b32();
    for (size_t i = 0; !edges_only && i < full_m; i += block) {
        for (size_t j = 0; j < full_n; j += block) {
            svzero_za();
            for (size_t p = 0; p < k; ++p) {
                const float *ap = a + i*k + p*A_PANEL_ROWS;
                const float *bp = b + p*n + j;
                svfloat32_t a0 = svld1_f32(all, ap);
                svfloat32_t a1 = svld1_f32(all, ap + lanes);
                svfloat32_t b0 = svld1_f32(all, bp);
                svfloat32_t b1 = svld1_f32(all, bp + lanes);
                svmopa_za32_f32_m(0, all, all, a0, b0);
                svmopa_za32_f32_m(1, all, all, a0, b1);
                svmopa_za32_f32_m(2, all, all, a1, b0);
                svmopa_za32_f32_m(3, all, all, a1, b1);
            }
            if (transpose_c) {
                for (size_t r = 0; r < lanes; ++r) {
                    float *top = c + (j+r)*ldc + i;
                    float *bottom = c + (j+lanes+r)*ldc + i;
                    svst1_ver_za32(0, r, all, top);
                    svst1_ver_za32(1, r, all, bottom);
                    svst1_ver_za32(2, r, all, top + lanes);
                    svst1_ver_za32(3, r, all, bottom + lanes);
                }
                continue;
            }
            for (size_t r = 0; r < lanes; ++r) {
                float *top = c + (i+r)*n + j;
                float *bottom = c + (i+lanes+r)*n + j;
                svst1_hor_za32(0, r, all, top);
                svst1_hor_za32(1, r, all, top + lanes);
                svst1_hor_za32(2, r, all, bottom);
                svst1_hor_za32(3, r, all, bottom + lanes);
            }
        }
    }

    // Edge kernels only form pointers for the tiles actually present.
    // Specialize the tile count outside the depth loop, so it has no
    // per-depth branches and can share loads across the surviving tiles.
#define EDGE_TILES(ROW2, COL2) do {                                           \
    svzero_za();                                                              \
    for (size_t p = 0; p < k; ++p) {                                          \
        const float *ap = a + panel*k + p*width + i;                          \
        const float *bp = b + p*n + j;                                        \
        svfloat32_t a0 = svld1_f32(rows0, ap);                                \
        svfloat32_t b0 = svld1_f32(cols0, bp);                                \
        svmopa_za32_f32_m(0, rows0, cols0, a0, b0);                           \
        if (COL2) {                                                           \
            svfloat32_t b1 = svld1_f32(cols1, bp + lanes);                    \
            svmopa_za32_f32_m(1, rows0, cols1, a0, b1);                       \
            if (ROW2) {                                                       \
                svfloat32_t a1 = svld1_f32(rows1, ap + lanes);                \
                svmopa_za32_f32_m(2, rows1, cols0, a1, b0);                   \
                svmopa_za32_f32_m(3, rows1, cols1, a1, b1);                   \
            }                                                                 \
        } else if (ROW2) {                                                    \
            svfloat32_t a1 = svld1_f32(rows1, ap + lanes);                    \
            svmopa_za32_f32_m(2, rows1, cols0, a1, b0);                       \
        }                                                                     \
    }                                                                         \
    if (transpose_c) {                                                         \
        for (size_t r = 0; r < lanes && j + r < n; ++r) {                      \
            float *dst = c + (j+r)*ldc + panel + i;                            \
            svst1_ver_za32(0, r, rows0, dst);                                  \
            if (ROW2) svst1_ver_za32(2, r, rows1, dst + lanes);                \
        }                                                                      \
        if (COL2) {                                                            \
            for (size_t r = 0; r < lanes && j + lanes + r < n; ++r) {          \
                float *dst = c + (j+lanes+r)*ldc + panel + i;                  \
                svst1_ver_za32(1, r, rows0, dst);                              \
                if (ROW2) svst1_ver_za32(3, r, rows1, dst + lanes);            \
            }                                                                  \
        }                                                                      \
        break;                                                                 \
    }                                                                          \
    for (size_t r = 0; r < lanes && i + r < width; ++r) {                     \
        float *top = c + (panel+i+r)*n + j;                                   \
        svst1_hor_za32(0, r, cols0, top);                                     \
        if (COL2) svst1_hor_za32(1, r, cols1, top + lanes);                   \
    }                                                                         \
    if (ROW2) {                                                               \
        for (size_t r = 0; r < lanes && i + lanes + r < width; ++r) {         \
            float *bottom = c + (panel+i+lanes+r)*n + j;                      \
            svst1_hor_za32(2, r, cols0, bottom);                              \
            if (COL2) svst1_hor_za32(3, r, cols1, bottom + lanes);            \
        }                                                                     \
    }                                                                         \
} while (0)

    for (size_t panel = 0; panel < m; panel += A_PANEL_ROWS) {
        const size_t width = m - panel < A_PANEL_ROWS ? m - panel : A_PANEL_ROWS;
        for (size_t i = 0; i < width; i += block) {
            svbool_t rows0 = svwhilelt_b32_u64(i, width);
            svbool_t rows1 = svwhilelt_b32_u64(i + lanes, width);
            for (size_t j = panel < full_m ? full_n : 0; j < n; j += block) {
                svbool_t cols0 = svwhilelt_b32_u64(j, n);
                svbool_t cols1 = svwhilelt_b32_u64(j + lanes, n);
                if (width - i > lanes) {
                    if (n - j > lanes) { EDGE_TILES(1, 1); }
                    else { EDGE_TILES(1, 0); }
                } else {
                    if (n - j > lanes) { EDGE_TILES(0, 1); }
                    else { EDGE_TILES(0, 0); }
                }
            }
        }
    }
#undef EDGE_TILES
}

__arm_new("za") __arm_locally_streaming
static void sme_sgemm_sme1(size_t m, size_t n, size_t k, const float *a,
                           const float *b, float *c, int edges_only) {
    sme_sgemm_impl(m, n, k, a, b, c, edges_only, n, 0);
}

// Compute BA and write its transpose directly to row-major C.
__arm_new("za") __arm_locally_streaming
void sme_sgemm_transposed_output(size_t m, size_t n, size_t k, const float *a,
                                 const float *b, float *c, size_t ldc) {
    sme_sgemm_impl(m, n, k, a, b, c, 0, ldc, 1);
}

int sme_grouped_available(void) {
    return svcntsw() == 16;
}

int blas_rust_sme2_f32_available(void);

static inline __attribute__((always_inline, target("sme2")))
void sme2_outer_products(svbool_t all, svfloat32_t a0, svfloat32_t a1,
                         svfloat32_t b0, svfloat32_t b1)
                         __arm_streaming __arm_inout("za") {
    svmopa_za32_f32_m(0, all, all, a0, b0);
    svmopa_za32_f32_m(1, all, all, a0, b1);
    svmopa_za32_f32_m(2, all, all, a1, b0);
    svmopa_za32_f32_m(3, all, all, a1, b1);
}

// Two depth steps at a time keep the four output tiles live in ZA.
// Each load retrieves all packed A vectors for those steps. Packing B
// also makes its two steps contiguous and usable with a single load.
static inline __attribute__((always_inline, target("sme2")))
void sme2_sgemm_tile(size_t k, size_t ldb, size_t ldc, const float *a,
                     const float *b, float *c, int packed_b, float *pack)
                     __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32();
    const svcount_t multivector = svptrue_c32();
    svzero_za();
    size_t p = 0;
    for (; k - p >= 2; p += 2) {
        const svfloat32x4_t av = svld1_f32_x4(multivector, a + p*32);
        svfloat32_t b00, b01, b10, b11;
        const float *bp = b + p*ldb;
        if (packed_b) {
            const svfloat32x4_t bv = svld1_f32_x4(multivector, bp);
            b00 = svget4_f32(bv, 0);
            b01 = svget4_f32(bv, 1);
            b10 = svget4_f32(bv, 2);
            b11 = svget4_f32(bv, 3);
        } else {
            const svfloat32x2_t b0 = svld1_f32_x2(multivector, bp);
            const svfloat32x2_t b1 = svld1_f32_x2(multivector, bp + ldb);
            b00 = svget2_f32(b0, 0);
            b01 = svget2_f32(b0, 1);
            b10 = svget2_f32(b1, 0);
            b11 = svget2_f32(b1, 1);
            if (pack) {
                svst1_f32_x2(multivector, pack + p*32, b0);
                svst1_f32_x2(multivector, pack + (p+1)*32, b1);
            }
        }
        sme2_outer_products(all, svget4_f32(av, 0), svget4_f32(av, 1), b00, b01);
        sme2_outer_products(all, svget4_f32(av, 2), svget4_f32(av, 3), b10, b11);
    }
    if (p < k) {
        const float *ap = a + p*32;
        const float *bp = b + p*ldb;
        const svfloat32_t b0 = svld1_f32(all, bp), b1 = svld1_f32(all, bp + 16);
        sme2_outer_products(all, svld1_f32(all, ap), svld1_f32(all, ap + 16), b0, b1);
        if (pack) {
            svst1_f32(all, pack + p*32, b0);
            svst1_f32(all, pack + p*32 + 16, b1);
        }
    }
    for (size_t r = 0; r < 16; ++r) {
        float *top = c + r*ldc;
        float *bottom = c + (16 + r)*ldc;
        svst1_hor_za32(0, r, all, top);
        svst1_hor_za32(1, r, all, top + 16);
        svst1_hor_za32(2, r, all, bottom);
        svst1_hor_za32(3, r, all, bottom + 16);
    }
}

// Small dense products can pack A and compute in one streaming region.
// Retain the established depth-major panel layout for the masked edges.
__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming
int blas_rust_sme_compact_f32(size_t m, size_t n, size_t k, const float *a,
                             const float *b, float *c, float *packed) {
    const size_t lanes = 16;
    if (svcntsw() != lanes)
        return 0;
    const size_t full_n = n / A_PANEL_ROWS * A_PANEL_ROWS;
    for (size_t i = 0; i < m; i += A_PANEL_ROWS) {
        const size_t rows = m - i < A_PANEL_ROWS ? m - i : A_PANEL_ROWS;
        float *panel = packed + i*k;
        const svbool_t top = svwhilelt_b32_u64(0, rows);
        const svbool_t bottom = svwhilelt_b32_u64(lanes, rows);
        for (size_t p = 0; p < k; p += lanes) {
            const svbool_t depth = svwhilelt_b32_u64(p, k);
            for (size_t r = 0; r < rows && r < lanes; ++r)
                svld1_hor_za32(0, r, depth, a + (i+r)*k + p);
            for (size_t r = lanes; r < rows; ++r)
                svld1_hor_za32(1, r - lanes, depth, a + (i+r)*k + p);
            for (size_t q = 0; q < lanes && p + q < k; ++q) {
                float *out = panel + (p+q)*rows;
                svst1_ver_za32(0, q, top, out);
                if (rows > lanes)
                    svst1_ver_za32(1, q, bottom, out + lanes);
            }
        }
        if (rows == A_PANEL_ROWS)
            for (size_t j = 0; j < full_n; j += A_PANEL_ROWS)
                sme2_sgemm_tile(k, n, n, panel, b + j, c + i*n + j, 0, NULL);
    }
    if (m % A_PANEL_ROWS || n % A_PANEL_ROWS)
        sme_sgemm_impl(m, n, k, packed, b, c, 1, n, 0);
    return 1;
}

__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming
void blas_rust_sme2_sgemm_full_tiles(size_t m, size_t n, size_t k, const float *a,
                                 const float *b, float *c, size_t start,
                                 size_t end, int packed_b) {
    for (size_t i = 0; i < m; i += 32) {
        for (size_t j = start; j < end; j += 32) {
            if (packed_b) {
                sme2_sgemm_tile(k, 32, n, a + i*k, b + (j-start)*k,
                               c + i*n + j, 1, NULL);
            } else {
                sme2_sgemm_tile(k, n, n, a + i*k, b + j, c + i*n + j, 0, NULL);
            }
        }
    }
}

__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming
void blas_rust_sme2_ssyrk_tiles(size_t padded, size_t k, const float *a, float *c,
                             int upper) {
    for (size_t i = 0; i < padded; i += A_PANEL_ROWS) {
        const size_t start = upper ? i : 0;
        const size_t end = upper ? padded : i + A_PANEL_ROWS;
        for (size_t j = start; j < end; j += A_PANEL_ROWS)
            sme2_sgemm_tile(k, A_PANEL_ROWS, padded, a + i*k, a + j*k,
                           c + i*padded + j, 1, NULL);
    }
}

__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming
void blas_rust_sme2_sgemm_online_tiles(size_t m, size_t n, size_t k, const float *a,
                                    const float *b, float *c, float *panel,
                                    size_t start, size_t end) {
    for (size_t j = start; j < end; j += 32) {
        sme2_sgemm_tile(k, n, n, a, b + j, c + j, 0, panel);
        for (size_t i = 32; i < m; i += 32)
            sme2_sgemm_tile(k, 32, n, a + i*k, panel, c + i*n + j, 1, NULL);
    }
}

void sme_sgemm(size_t m, size_t n, size_t k, const float *a,
               const float *b, float *c, int edges_only) {
    if (!edges_only && m >= 1024 && n >= 1024 && k >= 1024 &&
        m % A_PANEL_ROWS == 0 && n % A_PANEL_ROWS == 0 &&
        sme_grouped_available() && blas_rust_sme2_f32_available()) {
        blas_rust_sme2_sgemm_full_tiles(m, n, k, a, b, c, 0, n, 0);
        return;
    }
    sme_sgemm_sme1(m, n, k, a, b, c, edges_only);
}

// Full 32 x 32 tiles with the complete depth live in ZA. B contains
// just this column group's packed panels, reused across all rows.
__arm_new("za") __arm_locally_streaming
void sme_sgemm_run_group(size_t m, size_t n, size_t k, const float *a,
                      const float *b, float *c, size_t start, size_t end) {
    const size_t lanes = 16, block = 32;
    const svbool_t all = svptrue_b32();
    for (size_t i = 0; i < m; i += block) {
        for (size_t j = start; j < end; j += block) {
            svzero_za();
            for (size_t p = 0; p < k; ++p) {
                const float *ap = a + i*k + p*A_PANEL_ROWS;
                const float *bp = b + (j-start)*k + p*32;
                svfloat32_t a0 = svld1_f32(all, ap);
                svfloat32_t a1 = svld1_f32(all, ap + lanes);
                svfloat32_t b0 = svld1_f32(all, bp);
                svfloat32_t b1 = svld1_f32(all, bp + lanes);
                svmopa_za32_f32_m(0, all, all, a0, b0);
                svmopa_za32_f32_m(1, all, all, a0, b1);
                svmopa_za32_f32_m(2, all, all, a1, b0);
                svmopa_za32_f32_m(3, all, all, a1, b1);
            }
            for (size_t r = 0; r < lanes; ++r) {
                float *top = c + (i+r)*n + j;
                float *bottom = c + (i+lanes+r)*n + j;
                svst1_hor_za32(0, r, all, top);
                svst1_hor_za32(1, r, all, top + lanes);
                svst1_hor_za32(2, r, all, bottom);
                svst1_hor_za32(3, r, all, bottom + lanes);
            }
        }
    }
}

// Adapted from OpenBLAS kernel/arm64/sme2_gemm_tile.h.
/***************************************************************************
Copyright (c) 2026, The OpenBLAS Project
All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:
1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in
the documentation and/or other materials provided with the
distribution.
3. Neither the name of the OpenBLAS project nor the names of
its contributors may be used to endorse or promote products
derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE OPENBLAS PROJECT OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*****************************************************************************/
__attribute__((always_inline, target("sme2")))
static inline void sgemm_load_four_rows(const float *c, size_t ldc, unsigned slice)
    __arm_streaming __arm_inout("za") {
    __asm__ volatile(
        "ptrue pn8.s\n"
        "ld1w {z16.s, z20.s, z24.s, z28.s}, pn8/z, [%[p0]]\n"
        "ld1w {z17.s, z21.s, z25.s, z29.s}, pn8/z, [%[p1]]\n"
        "ld1w {z18.s, z22.s, z26.s, z30.s}, pn8/z, [%[p2]]\n"
        "ld1w {z19.s, z23.s, z27.s, z31.s}, pn8/z, [%[p3]]\n"
        "mova za0h.s[%w[slice], 0:3], {z16.s-z19.s}\n"
        "mova za1h.s[%w[slice], 0:3], {z20.s-z23.s}\n"
        "mova za2h.s[%w[slice], 0:3], {z24.s-z27.s}\n"
        "mova za3h.s[%w[slice], 0:3], {z28.s-z31.s}\n"
        :
        : [p0] "r"(c), [p1] "r"(c + ldc), [p2] "r"(c + 2 * ldc),
          [p3] "r"(c + 3 * ldc), [slice] "Ucj"(slice)
        : "p8", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31", "memory");
}

__attribute__((always_inline, target("sme2")))
static inline void sgemm_store_four_rows(float *c, size_t ldc, unsigned slice)
    __arm_streaming __arm_inout("za") {
    __asm__ volatile(
        "ptrue pn8.s\n"
        "mova {z16.s-z19.s}, za0h.s[%w[slice], 0:3]\n"
        "mova {z20.s-z23.s}, za1h.s[%w[slice], 0:3]\n"
        "mova {z24.s-z27.s}, za2h.s[%w[slice], 0:3]\n"
        "mova {z28.s-z31.s}, za3h.s[%w[slice], 0:3]\n"
        "st1w {z16.s, z20.s, z24.s, z28.s}, pn8, [%[p0]]\n"
        "st1w {z17.s, z21.s, z25.s, z29.s}, pn8, [%[p1]]\n"
        "st1w {z18.s, z22.s, z26.s, z30.s}, pn8, [%[p2]]\n"
        "st1w {z19.s, z23.s, z27.s, z31.s}, pn8, [%[p3]]\n"
        :
        : [p0] "r"(c), [p1] "r"(c + ldc), [p2] "r"(c + 2 * ldc),
          [p3] "r"(c + 3 * ldc), [slice] "Ucj"(slice)
        : "p8", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31", "memory");
}

// 16-by-64 tiles reuse one A vector across four adjacent output tiles.
__attribute__((target("sme2")))
static void sgemm_16x64_tiles(size_t rows, size_t cols, size_t depth, const float *a,
                            const float *b, float *c, size_t ldc, int accumulate) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32();
    const svcount_t many = svptrue_c32();
    for (size_t i = 0; i < rows; i += 16) {
        for (size_t j = 0; j < cols; j += 64) {
            const float *ap = a + i * depth;
            const float *bp = b + j * depth;
            const size_t live = cols - j < 64 ? cols - j : 64;
            float *dst = c + i * ldc + j;
            const int next_column = cols - j > 64;
            if (next_column || rows - i > 16) {
                const float *next = next_column ? dst + 64 : c + (i + 16) * ldc;
                const size_t next_width = next_column ? cols - j - 64 : cols;
                for (size_t r = 0; r < 16; ++r) {
                    __builtin_prefetch(next + r * ldc, 0, 2);
                    if (next_width > 32)
                        __builtin_prefetch(next + r * ldc + 32, 0, 2);
                }
            }
            if (accumulate && live == 64) {
                for (unsigned r = 0; r < 16; r += 4)
                    sgemm_load_four_rows(dst + r * ldc, ldc, r);
            } else if (accumulate) {
                for (size_t r = 0; r < 16; ++r) {
                    float *out = dst + r * ldc;
                    svld1_hor_za32(0, r, all, out);
                    if (live > 16) svld1_hor_za32(1, r, all, out + 16);
                    if (live > 32) svld1_hor_za32(2, r, all, out + 32);
                    if (live > 48) svld1_hor_za32(3, r, all, out + 48);
                }
            } else {
                svzero_za();
            }
#define STEP(AV, BP) do { \
    const svfloat32x4_t bv = svld1_f32_x4(many, BP); \
    svmopa_za32_f32_m(0, all, all, AV, svget4_f32(bv, 0)); \
    svmopa_za32_f32_m(1, all, all, AV, svget4_f32(bv, 1)); \
    svmopa_za32_f32_m(2, all, all, AV, svget4_f32(bv, 2)); \
    svmopa_za32_f32_m(3, all, all, AV, svget4_f32(bv, 3)); \
} while (0)
            size_t p = 0;
            for (; depth - p >= 4; p += 4) {
                const svfloat32x4_t av = svld1_f32_x4(many, ap + p * 16);
                STEP(svget4_f32(av, 0), bp + p * 64);
                STEP(svget4_f32(av, 1), bp + (p + 1) * 64);
                STEP(svget4_f32(av, 2), bp + (p + 2) * 64);
                STEP(svget4_f32(av, 3), bp + (p + 3) * 64);
            }
            for (; p < depth; ++p) {
                const svfloat32_t av = svld1_f32(all, ap + p * 16);
                STEP(av, bp + p * 64);
            }
#undef STEP
            if (live == 64) {
                for (unsigned r = 0; r < 16; r += 4)
                    sgemm_store_four_rows(dst + r * ldc, ldc, r);
                continue;
            }
            for (size_t r = 0; r < 16; ++r) {
                float *out = dst + r * ldc;
                svst1_hor_za32(0, r, all, out);
                if (live > 16) svst1_hor_za32(1, r, all, out + 16);
                if (live > 32) svst1_hor_za32(2, r, all, out + 32);
                if (live > 48) svst1_hor_za32(3, r, all, out + 48);
            }
        }
    }
}

__attribute__((target("sme2")))
static void sgemm_pack_16_rows(size_t k, size_t lda, const float *a, float *packed) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32();
    const svcount_t many = svptrue_c32();
    for (size_t p = 0; p < k; p += 16) {
        const svbool_t live = svwhilelt_b32_u64(p, k);
        for (size_t i = 0; i < 16; ++i)
            svld1_hor_za32(0, i, live, a + i * lda + p);
        if (k - p >= 16) {
            svst1_f32_x4(many, packed + p * 16, svread_ver_za32_f32_vg4(0, 0));
            svst1_f32_x4(many, packed + (p + 4) * 16, svread_ver_za32_f32_vg4(0, 4));
            svst1_f32_x4(many, packed + (p + 8) * 16, svread_ver_za32_f32_vg4(0, 8));
            svst1_f32_x4(many, packed + (p + 12) * 16, svread_ver_za32_f32_vg4(0, 12));
        } else {
            for (size_t q = 0; p + q < k; ++q)
                svst1_ver_za32(0, q, all, packed + (p + q) * 16);
        }
    }
}

__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming
int blas_rust_sme2_sgemm_blocked(size_t m, size_t n, size_t k, const float *a, const float *b,
                                float *c, float *pa, float *pb, int accumulate,
                                 size_t row_block, size_t col_block, size_t depth_block) {
    if (svcntsw() != 16)
        return 0;
    const svcount_t many = svptrue_c32();
    for (size_t j0 = 0; j0 < n; j0 += col_block) {
        const size_t cols = n - j0 < col_block ? n - j0 : col_block;
        for (size_t p0 = 0; p0 < k; p0 += depth_block) {
            const size_t depth = k - p0 < depth_block ? k - p0 : depth_block;
            for (size_t p1 = 0; p1 < depth; p1 += 16) {
                const size_t end = p1 + 16 < depth ? p1 + 16 : depth;
                for (size_t j = 0; j < cols; j += 64) {
                    const svcount_t live = svwhilelt_c32_u64(j, cols, 4);
                    for (size_t p = p1; p < end; ++p) {
                        const float *input = b + (p0 + p) * n + j0 + j;
                        svst1_f32_x4(many, pb + j * depth + p * 64, svld1_f32_x4(live, input));
                    }
                }
            }
            for (size_t i0 = 0; i0 < m; i0 += row_block) {
                const size_t rows = m - i0 < row_block ? m - i0 : row_block;
                for (size_t i = 0; i < rows; i += 16)
                    sgemm_pack_16_rows(depth, k, a + (i0 + i) * k + p0, pa + i * depth);
                sgemm_16x64_tiles(rows, cols, depth, pa, pb, c + i0 * n + j0, n,
                              accumulate || p0 != 0);
            }
        }
    }
    return 1;
}
