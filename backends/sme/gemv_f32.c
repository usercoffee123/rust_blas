#include <arm_sme.h>
#include <stddef.h>

enum { GROUP_WIDTH = 64, GROUPS = 16, BLOCK = GROUP_WIDTH * GROUPS };

static inline __attribute__((always_inline))
svfloat32x4_t scale_four(svfloat32x4_t v, float beta) __arm_streaming {
    const svbool_t all = svptrue_b32();
    return svcreate4_f32(
        svmul_n_f32_x(all, svget4_f32(v, 0), beta),
        svmul_n_f32_x(all, svget4_f32(v, 1), beta),
        svmul_n_f32_x(all, svget4_f32(v, 2), beta),
        svmul_n_f32_x(all, svget4_f32(v, 3), beta));
}

static inline __attribute__((always_inline))
void accumulate(size_t m, size_t stride, const float *a, const float *x,
                float alpha, size_t width, size_t groups, int full)
                __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32();
    size_t i = 0;
    for (; i + 3 < m; i += 4) {
        const svfloat32_t weights = svmul_n_f32_x(all, svld1rq_f32(all, x + i), alpha);
        const float *r0 = a + i*stride;
        const float *r1 = a + (i+1)*stride;
        const float *r2 = a + (i+2)*stride;
        const float *r3 = a + (i+3)*stride;
        for (size_t g = 0; g < groups; ++g) {
            const size_t col = g * GROUP_WIDTH;
            const svcount_t pg = full ? svptrue_c32() : svwhilelt_c32_u64(col, width, 4);
            svmla_lane_za32_f32_vg1x4(g, svld1_f32_x4(pg, r0 + col), weights, 0);
            svmla_lane_za32_f32_vg1x4(g, svld1_f32_x4(pg, r1 + col), weights, 1);
            svmla_lane_za32_f32_vg1x4(g, svld1_f32_x4(pg, r2 + col), weights, 2);
            svmla_lane_za32_f32_vg1x4(g, svld1_f32_x4(pg, r3 + col), weights, 3);
        }
    }
    for (; i < m; ++i) {
        const svfloat32_t weight = svdup_n_f32(alpha*x[i]);
        const float *row = a + i*stride;
        for (size_t g = 0; g < groups; ++g) {
            const size_t col = g*GROUP_WIDTH;
            const svcount_t pg = full ? svptrue_c32() : svwhilelt_c32_u64(col, width, 4);
            svmla_lane_za32_f32_vg1x4(g, svld1_f32_x4(pg, row + col), weight, 0);
        }
    }
}

// The caller validates the buffers and verifies SME2.
// This kernel uses 512-bit streaming vectors and falls back at other widths.
__arm_new("za") __arm_locally_streaming
static int transposed(size_t m, size_t n, size_t stride, float alpha,
                       const float *a, const float *x, float beta, float *y) {
    if (svcntsw() != 16)
        return 0;
    for (size_t start = 0; start < n; start += BLOCK) {
        const size_t width = n - start < BLOCK ? n - start : BLOCK;
        const size_t groups = (width + GROUP_WIDTH - 1) / GROUP_WIDTH;
        if (beta == 0.0) {
            svzero_za();
        } else {
            for (size_t g = 0; g < groups; ++g) {
                const size_t col = g*GROUP_WIDTH;
                const svcount_t pg = svwhilelt_c32_u64(col, width, 4);
                svfloat32x4_t init = svld1_f32_x4(pg, y + start + col);
                if (beta != 1.0)
                    init = scale_four(init, beta);
                svwrite_za32_f32_vg1x4(g, init);
            }
        }
        // Constant-size full tiles let the compiler avoid testing predicates
        // inside the hot depth loop.
        if (width == BLOCK)
            accumulate(m, stride, a + start, x, alpha, BLOCK, GROUPS, 1);
        else
            accumulate(m, stride, a + start, x, alpha, width, groups, 0);
        for (size_t g = 0; g < groups; ++g) {
            const size_t col = g*GROUP_WIDTH;
            const svcount_t pg = svwhilelt_c32_u64(col, width, 4);
            svst1_f32_x4(pg, y + start + col, svread_za32_f32_vg1x4(g));
        }
    }
    return 1;
}

static inline __attribute__((always_inline))
void dot_accumulate_four(size_t rows, size_t n, size_t stride, const float *a,
                         const float *x) __arm_streaming __arm_inout("za") {
    const svcount_t full = svptrue_c32();
    const size_t end = n / GROUP_WIDTH * GROUP_WIDTH;
    for (size_t j = 0; j < end; j += GROUP_WIDTH) {
        const svfloat32x4_t v = svld1_f32_x4(full, x + j);
        for (size_t r = 0; r < rows; ++r)
            svmla_za32_f32_vg1x4(r, svld1_f32_x4(full, a + r * stride + j), v);
    }
    if (end < n) {
        const svcount_t tail = svwhilelt_c32_u64(end, n, 4);
        const svfloat32x4_t v = svld1_f32_x4(tail, x + end);
        for (size_t r = 0; r < rows; ++r)
            svmla_za32_f32_vg1x4(r, svld1_f32_x4(tail, a + r * stride + end), v);
    }
}


static void dot_block(size_t rows, size_t n, size_t stride, float alpha,
                      const float *a, const float *x, float beta, float *y)
                      __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b32();
    svzero_za();
    dot_accumulate_four(rows, n, stride, a, x);
    for (size_t r = 0; r < rows; ++r) {
        const svfloat32x4_t v = svread_za32_f32_vg1x4(r);
        const svfloat32_t lo = svadd_f32_x(all, svget4_f32(v, 0), svget4_f32(v, 1));
        const svfloat32_t hi = svadd_f32_x(all, svget4_f32(v, 2), svget4_f32(v, 3));
        const float dot = alpha * svaddv_f32(all, svadd_f32_x(all, lo, hi));
        y[r] = beta == 0.f ? dot : dot + beta * y[r];
    }
}

__arm_new("za") __arm_locally_streaming
static int notransposed(size_t m, size_t n, size_t stride, float alpha,
                          const float *a, const float *x, float beta, float *y) {
    if (svcntsw() != 16)
        return 0;
    for (size_t i = 0; i < m; i += GROUPS) {
        const size_t rows = m - i < GROUPS ? m - i : GROUPS;
        dot_block(rows, n, stride, alpha, a + i * stride, x, beta, y + i);
    }
    return 1;
}

int blas_rust_sme2_gemv_f32(size_t m, size_t n, size_t stride, float alpha,
                             const float *a, const float *x, float beta, float *y,
                             int transpose) {
    if (transpose)
        return transposed(m, n, stride, alpha, a, x, beta, y);
    return notransposed(m, n, stride, alpha, a, x, beta, y);
}
