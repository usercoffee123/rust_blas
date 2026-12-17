#include <arm_sme.h>
#include <stddef.h>
#include <sys/types.h>
#include <sys/sysctl.h>

#define DOT_SCALAR double
#define DOT_LANE "d"
#define DOT_LOAD "ld1d"
#include "gemv_dot_panel.h"
#undef DOT_LOAD
#undef DOT_LANE
#undef DOT_SCALAR

static int has_feature(const char *name) {
    int supported = 0;
    size_t size = sizeof(supported);
    return sysctlbyname(name, &supported, &size, NULL, 0) == 0 && supported;
}

int blas_sme2_f64_gemv_available(void) {
    return has_feature("hw.optional.arm.FEAT_SME2") &&
           has_feature("hw.optional.arm.FEAT_SME_F64F64");
}

enum { GROUP_WIDTH = 32, GROUPS = 16, BLOCK = GROUP_WIDTH * GROUPS };

static inline __attribute__((always_inline))
svfloat64x4_t scale_four(svfloat64x4_t v, double beta) __arm_streaming {
    const svbool_t all = svptrue_b64();
    return svcreate4_f64(
        svmul_n_f64_x(all, svget4_f64(v, 0), beta),
        svmul_n_f64_x(all, svget4_f64(v, 1), beta),
        svmul_n_f64_x(all, svget4_f64(v, 2), beta),
        svmul_n_f64_x(all, svget4_f64(v, 3), beta));
}

static inline __attribute__((always_inline))
void accumulate(size_t m, size_t stride, const double *a, const double *x,
                double alpha, size_t width, size_t groups, int full)
                __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    size_t i = 0;
    for (; i + 1 < m; i += 2) {
        const svfloat64_t weights = svmul_n_f64_x(all, svld1rq_f64(all, x + i), alpha);
        const double *r0 = a + i*stride;
        const double *r1 = a + (i+1)*stride;
        for (size_t g = 0; g < groups; ++g) {
            const size_t col = g * GROUP_WIDTH;
            const svcount_t pg = full ? svptrue_c64() : svwhilelt_c64_u64(col, width, 4);
            svmla_lane_za64_f64_vg1x4(g, svld1_f64_x4(pg, r0 + col), weights, 0);
            svmla_lane_za64_f64_vg1x4(g, svld1_f64_x4(pg, r1 + col), weights, 1);
        }
    }
    if (i < m) {
        const svfloat64_t weight = svdup_n_f64(alpha*x[i]);
        const double *row = a + i*stride;
        for (size_t g = 0; g < groups; ++g) {
            const size_t col = g*GROUP_WIDTH;
            const svcount_t pg = full ? svptrue_c64() : svwhilelt_c64_u64(col, width, 4);
            svmla_lane_za64_f64_vg1x4(g, svld1_f64_x4(pg, row + col), weight, 0);
        }
    }
}

// The caller validates the buffers and verifies SME2 plus SME_F64F64.
// This kernel uses 512-bit streaming vectors and falls back at other widths.
__arm_new("za") __arm_locally_streaming
int blas_sme2_f64_gemv(size_t m, size_t n, size_t stride, double alpha,
                       const double *a, const double *x, double beta, double *y) {
    if (svcntsd() != 8)
        return 0;
    for (size_t start = 0; start < n; start += BLOCK) {
        const size_t width = n - start < BLOCK ? n - start : BLOCK;
        const size_t groups = (width + GROUP_WIDTH - 1) / GROUP_WIDTH;
        if (beta == 0.0) {
            svzero_za();
        } else {
            for (size_t g = 0; g < groups; ++g) {
                const size_t col = g*GROUP_WIDTH;
                const svcount_t pg = svwhilelt_c64_u64(col, width, 4);
                svfloat64x4_t init = svld1_f64_x4(pg, y + start + col);
                if (beta != 1.0)
                    init = scale_four(init, beta);
                svwrite_za64_f64_vg1x4(g, init);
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
            const svcount_t pg = svwhilelt_c64_u64(col, width, 4);
            svst1_f64_x4(pg, y + start + col, svread_za64_f64_vg1x4(g));
        }
    }
    return 1;
}

static inline __attribute__((always_inline))
svfloat64_t dot_partials(size_t row, svbool_t all, int short_depth)
                          __arm_streaming __arm_in("za") {
    if (short_depth) {
        const svfloat64x2_t terms = svread_za64_f64_vg1x2(row);
        return svadd_f64_x(all, svget2_f64(terms, 0), svget2_f64(terms, 1));
    }
    const svfloat64x4_t terms = svread_za64_f64_vg1x4(row);
    const svfloat64_t lo = svadd_f64_x(all, svget4_f64(terms, 0), svget4_f64(terms, 1));
    const svfloat64_t hi = svadd_f64_x(all, svget4_f64(terms, 2), svget4_f64(terms, 3));
    return svadd_f64_x(all, lo, hi);
}

static inline __attribute__((always_inline))
svfloat64_t dot_reduce_four(size_t row, svbool_t all, int short_depth)
                             __arm_streaming __arm_in("za") {
    const svfloat64_t a = dot_partials(row, all, short_depth);
    const svfloat64_t b = dot_partials(row + 1, all, short_depth);
    const svfloat64_t c = dot_partials(row + 2, all, short_depth);
    const svfloat64_t d = dot_partials(row + 3, all, short_depth);
    const svfloat64_t ab = svaddp_f64_m(all, a, b);
    const svfloat64_t cd = svaddp_f64_m(all, c, d);
    return svaddp_f64_m(all, svuzp1_f64(ab, cd), svuzp2_f64(ab, cd));
}

static inline __attribute__((always_inline))
void dot_store_eight(size_t row, double alpha, double beta, double *y, int short_depth)
                     __arm_streaming __arm_in("za") {
    // Pairwise reductions leave two partial sums per output, in groups of
    // two rows. Gather the lower and upper halves in output order.
    static const uint64_t lower_lanes[] = {0, 1, 4, 5, 8, 9, 12, 13};
    const svbool_t all = svptrue_b64();
    const svuint64_t lower = svld1_u64(all, lower_lanes);
    const svuint64_t upper = svadd_n_u64_x(all, lower, 2);
    const svfloat64x2_t partials = svcreate2_f64(dot_reduce_four(row, all, short_depth),
                                                 dot_reduce_four(row + 4, all, short_depth));
    const svfloat64_t dot = svadd_f64_x(all, svtbl2_f64(partials, lower), svtbl2_f64(partials, upper));
    svfloat64_t result = svmul_n_f64_x(all, dot, alpha);
    if (beta != 0.0)
        result = svmla_n_f64_x(all, result, svld1_f64(all, y), beta);
    svst1_f64(all, y, result);
}

static inline __attribute__((always_inline))
void dot_accumulate_two(size_t rows, size_t n, size_t stride, const double *a,
                        const double *x) __arm_streaming __arm_inout("za") {
    const svcount_t full = svptrue_c64();
    const size_t step = GROUP_WIDTH / 2;
    const size_t end = n / step * step;
    for (size_t j = 0; j < end; j += step) {
        const svfloat64x2_t v = svld1_f64_x2(full, x + j);
        for (size_t r = 0; r < rows; ++r)
            svmla_za64_f64_vg1x2(r, svld1_f64_x2(full, a + r * stride + j), v);
    }
    if (end < n) {
        const svcount_t tail = svwhilelt_c64_u64(end, n, 2);
        const svfloat64x2_t v = svld1_f64_x2(tail, x + end);
        for (size_t r = 0; r < rows; ++r)
            svmla_za64_f64_vg1x2(r, svld1_f64_x2(tail, a + r * stride + end), v);
    }
}

static inline __attribute__((always_inline))
void dot_accumulate_four(size_t rows, size_t n, size_t stride, const double *a,
                         const double *x) __arm_streaming __arm_inout("za") {
    const svcount_t full = svptrue_c64();
    const size_t end = n / GROUP_WIDTH * GROUP_WIDTH;
    for (size_t j = 0; j < end; j += GROUP_WIDTH) {
        const svfloat64x4_t v = svld1_f64_x4(full, x + j);
        for (size_t r = 0; r < rows; ++r)
            svmla_za64_f64_vg1x4(r, svld1_f64_x4(full, a + r * stride + j), v);
    }
    if (end < n) {
        const svcount_t tail = svwhilelt_c64_u64(end, n, 4);
        const svfloat64x4_t v = svld1_f64_x4(tail, x + end);
        for (size_t r = 0; r < rows; ++r)
            svmla_za64_f64_vg1x4(r, svld1_f64_x4(tail, a + r * stride + end), v);
    }
}

static inline __attribute__((always_inline))
void dot_block(size_t rows, size_t n, size_t stride, const double *a,
               const double *x, double alpha, double beta, double *y)
               __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    // Share each input vector across rows without repacking the matrix.
    // Two vectors per ZA row reduce the epilogue cost on shorter dot products.
    const int short_depth = n <= 256;
    svzero_za();
    if (short_depth)
        dot_accumulate_two(rows, n, stride, a, x);
    else
        dot_accumulate_four(rows, n, stride, a, x);
    size_t r = 0;
    for (; r + 8 <= rows; r += 8)
        dot_store_eight(r, alpha, beta, y + r, short_depth);
    for (; r < rows; ++r) {
        const double dot = svaddv_f64(all, dot_partials(r, all, short_depth));
        y[r] = beta == 0.0 ? alpha * dot : alpha * dot + beta * y[r];
    }
}

static inline __attribute__((always_inline))
svfloat64_t sum_four(svfloat64x4_t terms) __arm_streaming {
    const svbool_t all = svptrue_b64();
    const svfloat64_t lo = svadd_f64_x(all, svget4_f64(terms, 0), svget4_f64(terms, 1));
    const svfloat64_t hi = svadd_f64_x(all, svget4_f64(terms, 2), svget4_f64(terms, 3));
    return svadd_f64_x(all, lo, hi);
}

static inline __attribute__((always_inline))
void dot_store_tile(svfloat64x4_t lo, svfloat64x4_t hi, double alpha, double beta,
                    double *y) __arm_streaming {
    const svbool_t all = svptrue_b64();
    svfloat64_t result = svmul_n_f64_x(all, svadd_f64_x(all, sum_four(lo), sum_four(hi)), alpha);
    if (beta != 0.0)
        result = svmla_n_f64_x(all, result, svld1_f64(all, y), beta);
    svst1_f64(all, y, result);
}

static inline __attribute__((always_inline))
void grouped_dot_block(size_t n, size_t stride, double alpha, const double *a,
                     const double *x, double beta, double *y)
                     __arm_streaming __arm_inout("za") {
    svzero_za();
    // Keep the short loop unrolled. Repeat the same compact load sequence
    // for longer rows to avoid growing the inner loop.
    if (n < 256) {
        for (size_t j = 0; j < n; j += GROUP_WIDTH)
            short_dot_panel(a + j, stride * sizeof(double), x + j, n - j);
    } else {
#pragma clang loop unroll(disable)
        for (size_t j = 0; j < n; j += GROUP_WIDTH)
            short_dot_panel(a + j, stride * sizeof(double), x + j, n - j);
    }

    // Transpose the partial sums for the 16 output rows through two ZA tiles.
    const svfloat64x4_t r0 = svread_za64_f64_vg1x4(0);
    const svfloat64x4_t r1 = svread_za64_f64_vg1x4(1);
    const svfloat64x4_t r2 = svread_za64_f64_vg1x4(2);
    const svfloat64x4_t r3 = svread_za64_f64_vg1x4(3);
    svwrite_hor_za64_f64_vg4(0, 0, r0);
    svwrite_hor_za64_f64_vg4(0, 4, r1);
    svwrite_hor_za64_f64_vg4(1, 0, r2);
    svwrite_hor_za64_f64_vg4(1, 4, r3);
    dot_store_tile(svread_ver_za64_f64_vg4(0, 0), svread_ver_za64_f64_vg4(0, 4), alpha, beta, y);
    dot_store_tile(svread_ver_za64_f64_vg4(1, 0), svread_ver_za64_f64_vg4(1, 4), alpha, beta, y + 8);
}

__arm_new("za") __arm_locally_streaming
static int notransposed_grouped(size_t m, size_t n, size_t stride, double alpha,
                             const double *a, const double *x, double beta, double *y) {
    if (svcntsd() != 8)
        return 0;
    const size_t end = m / GROUPS * GROUPS;
    for (size_t i = 0; i < end; i += GROUPS)
        grouped_dot_block(n, stride, alpha, a + i * stride, x, beta, y + i);
    if (end < m)
        dot_block(m - end, n, stride, a + end * stride, x, alpha, beta, y + end);
    return 1;
}

__arm_new("za") __arm_locally_streaming
static int notransposed(size_t m, size_t n, size_t stride, double alpha,
                               const double *a, const double *x, double beta, double *y) {
    if (svcntsd() != 8)
        return 0;
    const size_t end = m / GROUPS * GROUPS;
    for (size_t i = 0; i < end; i += GROUPS)
        dot_block(GROUPS, n, stride, a + i * stride, x, alpha, beta, y + i);
    if (end < m)
        dot_block(m - end, n, stride, a + end * stride, x, alpha, beta, y + end);
    return 1;
}

int blas_sme2_f64_gemv_notrans(size_t m, size_t n, size_t stride, double alpha,
                            const double *a, const double *x, double beta, double *y) {
    if (n <= 4096)
        return notransposed_grouped(m, n, stride, alpha, a, x, beta, y);
    return notransposed(m, n, stride, alpha, a, x, beta, y);
}
