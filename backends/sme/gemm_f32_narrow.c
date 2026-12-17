#include <arm_sme.h>
#include <stddef.h>
#include <sys/sysctl.h>

enum { LANES = 16, ROWS = 64, DEPTH = 1024 };

int blas_rust_sme2_f32_available(void) {
    int supported = 0;
    size_t size = sizeof(supported);
    return sysctlbyname("hw.optional.arm.FEAT_SME2",
                        &supported, &size, NULL, 0) == 0 && supported;
}

static inline __attribute__((always_inline))
void mul_narrow_full_tiles(size_t n, size_t depth, size_t p,
                           const float *b, float *c, const float *packed)
    __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32();
    const svcount_t four = svptrue_c32();
    for (size_t i = 0; i < ROWS; i += 2 * LANES) {
        const float *packed_top = packed + i * depth;
        const float *packed_bottom = packed_top + LANES * depth;
        for (size_t j = 0; j < n; j += 2 * LANES) {
            if (p == 0) {
                svzero_za();
            } else {
                for (size_t r = 0; r < LANES; ++r) {
                    const float *top = c + (i + r) * n + j;
                    const float *bottom = top + LANES * n;
                    svld1_hor_za32(0, r, all, top);
                    svld1_hor_za32(1, r, all, top + LANES);
                    svld1_hor_za32(2, r, all, bottom);
                    svld1_hor_za32(3, r, all, bottom + LANES);
                }
            }
            for (size_t q = 0; q < depth; q += 4) {
                const svfloat32x4_t a0 = svld1_f32_x4(four, packed_top + q * LANES);
                const svfloat32x4_t a1 = svld1_f32_x4(four, packed_bottom + q * LANES);
#define MOPA_STEP(t) do {                                                     \
                const float *rhs = b + (p + q + t) * n + j;                   \
                const svfloat32x2_t bv = svld1_f32_x2(four, rhs);             \
                const svfloat32_t b0 = svget2_f32(bv, 0);                    \
                const svfloat32_t b1 = svget2_f32(bv, 1);                    \
                svmopa_za32_f32_m(0, all, all, svget4_f32(a0, t), b0);       \
                svmopa_za32_f32_m(1, all, all, svget4_f32(a0, t), b1);       \
                svmopa_za32_f32_m(2, all, all, svget4_f32(a1, t), b0);       \
                svmopa_za32_f32_m(3, all, all, svget4_f32(a1, t), b1);       \
            } while (0)
                MOPA_STEP(0);
                MOPA_STEP(1);
                MOPA_STEP(2);
                MOPA_STEP(3);
#undef MOPA_STEP
            }
            for (size_t r = 0; r < LANES; ++r) {
                float *top = c + (i + r) * n + j;
                float *bottom = top + LANES * n;
                svst1_hor_za32(0, r, all, top);
                svst1_hor_za32(1, r, all, top + LANES);
                svst1_hor_za32(2, r, all, bottom);
                svst1_hor_za32(3, r, all, bottom + LANES);
            }
        }
    }
}

// The checked caller guarantees a 512-bit streaming vector length,
// 1 <= n <= 16 or n divisible by 32, and m and k divisible by 64.
// Pack only the current depth block into the caller's A scratch. Each of its
// four 16-row panels is stored depth-first for grouped transfers between ZA
// and scratch.
__arm_new("za") __arm_locally_streaming
void blas_rust_sme_narrow_f32(size_t m, size_t n, size_t k,
                              const float *a, const float *b, float *c,
                              float *packed) {
    const svbool_t all = svptrue_b32();
    const svbool_t cols = svwhilelt_b32_u64(0, n);
    const svcount_t four = svptrue_c32();
    for (size_t i = 0; i < m; i += ROWS) {
        for (size_t p = 0; p < k; p += DEPTH) {
            const size_t depth = k - p < DEPTH ? k - p : DEPTH;
            for (size_t row = 0; row < ROWS; row += LANES) {
                for (size_t q = 0; q < depth; q += ROWS) {
                    for (size_t r = 0; r < LANES; ++r) {
                        const float *source = a + (i + row + r) * k + p + q;
                        if (q + ROWS < depth) {
                            __builtin_prefetch(source + ROWS, 0, 2);
                            __builtin_prefetch(source + ROWS + 2 * LANES, 0, 2);
                        }
                        svld1_hor_za32(0, r, all, source);
                        svld1_hor_za32(1, r, all, source + LANES);
                        svld1_hor_za32(2, r, all, source + 2 * LANES);
                        svld1_hor_za32(3, r, all, source + 3 * LANES);
                    }
                    for (size_t v = 0; v < LANES; v += 4) {
                        float *dst = packed + row * depth + (q + v) * LANES;
                        svst1_f32_x4(four, dst, svread_ver_za32_f32_vg4(0, v));
                        svst1_f32_x4(four, dst + LANES * LANES, svread_ver_za32_f32_vg4(1, v));
                        svst1_f32_x4(four, dst + 2 * LANES * LANES, svread_ver_za32_f32_vg4(2, v));
                        svst1_f32_x4(four, dst + 3 * LANES * LANES, svread_ver_za32_f32_vg4(3, v));
                    }
                }
            }
            // Reload the exact FP32 accumulators between blocks, so the
            // FMA sequence matches the unblocked overwrite kernel.
            if (n > LANES) {
                mul_narrow_full_tiles(n, depth, p, b, c + i * n, packed);
                continue;
            }
            if (p == 0) {
                svzero_za();
            } else {
                for (size_t row = 0; row < LANES; ++row) {
                    const float *src = c + (i + row) * n;
                    svld1_hor_za32(0, row, cols, src);
                    svld1_hor_za32(1, row, cols, src + LANES * n);
                    svld1_hor_za32(2, row, cols, src + 2 * LANES * n);
                    svld1_hor_za32(3, row, cols, src + 3 * LANES * n);
                }
            }
            for (size_t q = 0; q < depth; q += 4) {
                const float *av = packed + q * LANES;
                const svfloat32x4_t a0 = svld1_f32_x4(four, av);
                const svfloat32x4_t a1 = svld1_f32_x4(four, av + LANES * depth);
                const svfloat32x4_t a2 = svld1_f32_x4(four, av + 2 * LANES * depth);
                const svfloat32x4_t a3 = svld1_f32_x4(four, av + 3 * LANES * depth);
#define MOPA_STEP(t) do { \
                    const svfloat32_t v = svld1_f32(cols, b + (p + q + t) * n); \
                    svmopa_za32_f32_m(0, all, cols, svget4_f32(a0, t), v); \
                    svmopa_za32_f32_m(1, all, cols, svget4_f32(a1, t), v); \
                    svmopa_za32_f32_m(2, all, cols, svget4_f32(a2, t), v); \
                    svmopa_za32_f32_m(3, all, cols, svget4_f32(a3, t), v); \
                } while (0)
                MOPA_STEP(0);
                MOPA_STEP(1);
                MOPA_STEP(2);
                MOPA_STEP(3);
#undef MOPA_STEP
            }
            for (size_t row = 0; row < LANES; ++row) {
                float *dst = c + (i + row) * n;
                svst1_hor_za32(0, row, cols, dst);
                svst1_hor_za32(1, row, cols, dst + LANES * n);
                svst1_hor_za32(2, row, cols, dst + 2 * LANES * n);
                svst1_hor_za32(3, row, cols, dst + 3 * LANES * n);
            }
        }
    }
}
