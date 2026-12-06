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

// Transpose full 4 x 4 groups with NEON and pack tails without overreading.
void blas_rust_sme_pack_a(size_t m, size_t k, const float *a, float *packed) {
    const size_t m4 = m / 4 * 4;
    const size_t k4 = k / 4 * 4;
    for (size_t i = 0; i < m4; i += 32) {
        const size_t end = m4 - i < 32 ? m4 : i + 32;
        for (size_t p = 0; p < k4; p += 32) {
            const size_t stop = k4 - p < 32 ? k4 : p + 32;
            for (size_t q = p; q < stop; q += 4) {
                for (size_t r = i; r < end; r += 4) {
                    const float32x4_t a0 = vld1q_f32(a + r*k + q);
                    const float32x4_t a1 = vld1q_f32(a + (r+1)*k + q);
                    const float32x4_t a2 = vld1q_f32(a + (r+2)*k + q);
                    const float32x4_t a3 = vld1q_f32(a + (r+3)*k + q);
                    const float64x2_t e01 = vreinterpretq_f64_f32(vtrn1q_f32(a0, a1));
                    const float64x2_t o01 = vreinterpretq_f64_f32(vtrn2q_f32(a0, a1));
                    const float64x2_t e23 = vreinterpretq_f64_f32(vtrn1q_f32(a2, a3));
                    const float64x2_t o23 = vreinterpretq_f64_f32(vtrn2q_f32(a2, a3));
                    vst1q_f32(packed + q*m + r, vreinterpretq_f32_f64(vzip1q_f64(e01, e23)));
                    vst1q_f32(packed + (q+1)*m + r, vreinterpretq_f32_f64(vzip1q_f64(o01, o23)));
                    vst1q_f32(packed + (q+2)*m + r, vreinterpretq_f32_f64(vzip2q_f64(e01, e23)));
                    vst1q_f32(packed + (q+3)*m + r, vreinterpretq_f32_f64(vzip2q_f64(o01, o23)));
                }
            }
        }
    }
    for (size_t q = 0; q < k4; ++q)
        for (size_t r = m4; r < m; ++r)
            packed[q*m + r] = a[r*k + q];
    for (size_t q = k4; q < k; ++q)
        for (size_t r = 0; r < m; ++r)
            packed[q*m + r] = a[r*k + q];
}

// a is packed as K x M, b and c are row-major. The caller validates storage.
__arm_new("za") __arm_locally_streaming
void sme_sgemm(size_t m, size_t n, size_t k, const float *a,
               const float *b, float *c) {
    const size_t lanes = svcntsw();
    const size_t block = 2 * lanes;
    const size_t full_m = m / block * block;
    const size_t full_n = n / block * block;
    // Reuse each loaded vector across two FMOPA updates in full blocks.
    const svbool_t all = svptrue_b32();
    for (size_t i = 0; i < full_m; i += block) {
        for (size_t j = 0; j < full_n; j += block) {
            svzero_za();
            for (size_t p = 0; p < k; ++p) {
                const float *ap = a + p*m + i;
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

    // Cover the right edge and the bottom edge exactly once.
    for (size_t i = 0; i < m; i += lanes) {
        svbool_t rows = svwhilelt_b32_u64(i, m);
        for (size_t j = i < full_m ? full_n : 0; j < n; j += lanes) {
            svbool_t cols = svwhilelt_b32_u64(j, n);
            svzero_za();
            for (size_t p = 0; p < k; ++p) {
                svfloat32_t av = svld1_f32(rows, a + p*m + i);
                svfloat32_t bv = svld1_f32(cols, b + p*n + j);
                svmopa_za32_f32_m(0, rows, cols, av, bv);
            }
            for (size_t r = 0; r < lanes && i + r < m; ++r)
                svst1_hor_za32(0, r, cols, c + (i+r)*n + j);
        }
    }
}
