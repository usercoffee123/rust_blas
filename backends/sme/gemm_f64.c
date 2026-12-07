#include <arm_sme.h>
#include <stddef.h>
#include <sys/sysctl.h>

int blas_sme2_dgemm_available(void) {
    int sme2 = 0, f64 = 0;
    size_t len = sizeof(sme2);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &sme2, &len, NULL, 0) != 0)
        return 0;
    len = sizeof(f64);
    return sme2 &&
           sysctlbyname("hw.optional.arm.FEAT_SME_F64F64", &f64, &len, NULL, 0) == 0 &&
           f64;
}

// Contiguous row-major operands. Pack A in 16-row depth-major panels,
// keeping each depth step's row vectors adjacent. Scratch is exactly m*k.
__arm_new("za") __arm_locally_streaming
int blas_sme2_dgemm(size_t m, size_t n, size_t k, double alpha, const double *a,
                    const double *b, double beta, double *c, double *scratch) {
    if (svcntsd() != 8)
        return 0;
    for (size_t i = 0; i < m; i += 16) {
        const size_t rows = (m - i < 16) ? m - i : 16;
        const svbool_t ar0 = svwhilelt_b64_u64(0, rows);
        const svbool_t ar1 = svwhilelt_b64_u64(8, rows);
        double *panel = scratch + i * k;
        for (size_t p = 0; p < k; p += 8) {
            const svbool_t depth = svwhilelt_b64_u64(p, k);
            for (size_t r = 0; r < 8 && r < rows; ++r)
                svld1_hor_za64(0, r, depth, a + (i + r) * k + p);
            for (size_t r = 8; r < rows; ++r)
                svld1_hor_za64(1, r - 8, depth, a + (i + r) * k + p);
            for (size_t q = 0; q < 8 && p + q < k; ++q) {
                double *out = panel + (p + q) * rows;
                svst1_ver_za64(0, q, ar0, out);
                if (rows > 8)
                    svst1_ver_za64(1, q, ar1, out + 8);
            }
        }

        for (size_t j = 0; j < n; j += 16) {
            const svbool_t bc0 = svwhilelt_b64_u64(j, n);
            const svbool_t bc1 = svwhilelt_b64_u64(j + 8, n);
            const int right = n - j > 8;
            const int bottom = rows > 8;
            svzero_za();
            if (rows == 16 && n - j >= 16) {
                const svbool_t all = svptrue_b64();
                const double *ap = panel;
                for (size_t p = 0; p < k; ++p) {
                    const double *bp = b + p * n + j;
                    const svfloat64_t av0 = svld1_f64(all, ap);
                    const svfloat64_t av1 = svld1_f64(all, ap + 8);
                    const svfloat64_t bv0 = svld1_f64(all, bp);
                    const svfloat64_t bv1 = svld1_f64(all, bp + 8);
                    svmopa_za64_f64_m(0, all, all, av0, bv0);
                    svmopa_za64_f64_m(1, all, all, av0, bv1);
                    svmopa_za64_f64_m(2, all, all, av1, bv0);
                    svmopa_za64_f64_m(3, all, all, av1, bv1);
                    ap += 16;
                }
            } else for (size_t p = 0; p < k; ++p) {
                const double *bp = b + p * n + j;
                const double *ap = panel + p * rows;
                const svfloat64_t av0 = svld1_f64(ar0, ap);
                const svfloat64_t bv0 = svld1_f64(bc0, bp);
                svmopa_za64_f64_m(0, ar0, bc0, av0, bv0);
                if (right)
                    svmopa_za64_f64_m(1, ar0, bc1, av0, svld1_f64(bc1, bp + 8));
                if (bottom) {
                    const svfloat64_t av1 = svld1_f64(ar1, ap + 8);
                    svmopa_za64_f64_m(2, ar1, bc0, av1, bv0);
                    if (right)
                        svmopa_za64_f64_m(3, ar1, bc1, av1, svld1_f64(bc1, bp + 8));
                }
            }
#define STORE(TILE, ROW, COL, PRED) do {                                     \
    double *dst = c + (i + (ROW)) * n + j + (COL);                           \
    svfloat64_t z = svread_hor_za64_f64_m(svundef_f64(), PRED, TILE, (ROW)%8);\
    z = svmul_n_f64_x(PRED, z, alpha);                                       \
    if (beta != 0.)                                                         \
        z = svadd_f64_x(PRED, z, svmul_n_f64_x(PRED, svld1_f64(PRED, dst), beta)); \
    svst1_f64(PRED, dst, z);                                                 \
} while (0)
            for (size_t r = 0; r < 8 && r < rows; ++r) {
                STORE(0, r, 0, bc0);
                if (right) STORE(1, r, 8, bc1);
            }
            for (size_t r = 8; r < rows; ++r) {
                STORE(2, r, 0, bc0);
                if (right) STORE(3, r, 8, bc1);
            }
#undef STORE
        }
    }
    return 1;
}
