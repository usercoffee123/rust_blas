#include <arm_sme.h>
#include <arm_neon.h>
#include <stddef.h>
#include <sys/types.h>
#include <sys/sysctl.h>

int sme_f32_available(void) {
    int supported = 0;
    size_t size = sizeof(supported);
    return sysctlbyname("hw.optional.arm.FEAT_SME",
                        &supported, &size, NULL, 0) == 0 && supported;
}

enum { A_PANEL_ROWS = 32 };

// Pack each up-to-32-row panel depth first. No padding is needed, so the
// public scratch requirement remains exactly m*k elements.
static inline __attribute__((always_inline))
void pack_a_panel(size_t width, size_t k, const float *a, float *panel) {
    const size_t width4 = width / 4 * 4;
    const size_t k4 = k / 4 * 4;
    for (size_t q = 0; q < k4; q += 4) {
        for (size_t r = 0; r < width4; r += 4) {
            const float32x4_t a0 = vld1q_f32(a + r*k + q);
            const float32x4_t a1 = vld1q_f32(a + (r+1)*k + q);
            const float32x4_t a2 = vld1q_f32(a + (r+2)*k + q);
            const float32x4_t a3 = vld1q_f32(a + (r+3)*k + q);
            const float64x2_t e01 = vreinterpretq_f64_f32(vtrn1q_f32(a0, a1));
            const float64x2_t o01 = vreinterpretq_f64_f32(vtrn2q_f32(a0, a1));
            const float64x2_t e23 = vreinterpretq_f64_f32(vtrn1q_f32(a2, a3));
            const float64x2_t o23 = vreinterpretq_f64_f32(vtrn2q_f32(a2, a3));
            vst1q_f32(panel + q*width + r, vreinterpretq_f32_f64(vzip1q_f64(e01, e23)));
            vst1q_f32(panel + (q+1)*width + r, vreinterpretq_f32_f64(vzip1q_f64(o01, o23)));
            vst1q_f32(panel + (q+2)*width + r, vreinterpretq_f32_f64(vzip2q_f64(e01, e23)));
            vst1q_f32(panel + (q+3)*width + r, vreinterpretq_f32_f64(vzip2q_f64(o01, o23)));
        }
    }
    for (size_t q = 0; q < k4; ++q)
        for (size_t r = width4; r < width; ++r)
            panel[q*width + r] = a[r*k + q];
    for (size_t q = k4; q < k; ++q)
        for (size_t r = 0; r < width; ++r)
            panel[q*width + r] = a[r*k + q];
}

void blas_rust_sme_pack_a(size_t m, size_t k, const float *a, float *packed) {
    const size_t full = m / A_PANEL_ROWS * A_PANEL_ROWS;
    for (size_t i = 0; i < full; i += A_PANEL_ROWS)
        pack_a_panel(A_PANEL_ROWS, k, a + i*k, packed + i*k);
    if (full < m)
        pack_a_panel(m - full, k, a + full*k, packed + full*k);
}

// A uses the panel layout above. B and C are row-major.
__arm_new("za") __arm_locally_streaming
void sme_sgemm(size_t m, size_t n, size_t k, const float *a,
                const float *b, float *c) {
    const size_t lanes = svcntsw();
    const size_t block = 2 * lanes;
    const size_t full_m = block == A_PANEL_ROWS ? m / block * block : 0;
    const size_t full_n = n / block * block;
    // Reuse each loaded vector across two FMOPA updates in full blocks.
    const svbool_t all = svptrue_b32();
    for (size_t i = 0; i < full_m; i += block) {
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
