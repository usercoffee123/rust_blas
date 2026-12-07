#include <arm_sme.h>
#include <stddef.h>
#include <sys/types.h>
#include <sys/sysctl.h>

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
