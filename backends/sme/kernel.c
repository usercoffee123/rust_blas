#include <arm_sme.h>
#include <stddef.h>
#include <sys/types.h>
#include <sys/sysctl.h>

int sme_f32_available(void) {
    int supported = 0;
    size_t size = sizeof(supported);
    return sysctlbyname("hw.optional.arm.FEAT_SME",
                        &supported, &size, NULL, 0) == 0 && supported;
}

// a is packed as K x M, b and c are row-major. The caller validates storage.
__arm_new("za") __arm_locally_streaming
void sme_sgemm(size_t m, size_t n, size_t k, const float *a,
               const float *b, float *c) {
    const size_t lanes = svcntsw();
    for (size_t i = 0; i < m; i += lanes) {
        svbool_t rows = svwhilelt_b32_u64(i, m);
        for (size_t j = 0; j < n; j += lanes) {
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
