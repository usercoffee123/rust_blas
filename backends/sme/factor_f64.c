#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <stddef.h>
#include <float.h>

// Pack eight rows into successive depth vectors. The caller also uses this
// to build 64-column panels by interleaving eight groups at each depth.
static void pack_rows(const double *a, size_t lda, size_t rows, size_t k,
                      size_t stride, double *out) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    if (rows < 8)
        svzero_za();
    for (size_t p = 0; p < k; p += 8) {
        const svbool_t depth = svwhilelt_b64_u64(p, k);
        for (size_t i = 0; i < rows; ++i)
            svld1_hor_za64(0, i, depth, a + i * lda + p);
        for (size_t q = 0; q < 8 && p + q < k; ++q)
            svst1_ver_za64(0, q, all, out + (p + q) * stride);
    }
}

static inline __attribute__((always_inline)) void subtract_8_by_64(
    size_t k, const double *a, const double *b
) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    const svcount_t vectors = svptrue_c64();
    size_t p = 0;
#define MOPS(A, B) do { \
    const svfloat64x4_t left = svld1_f64_x4(vectors, B); \
    const svfloat64x4_t right = svld1_f64_x4(vectors, (B) + 32); \
    svmops_za64_f64_m(0, all, all, A, svget4_f64(left, 0)); \
    svmops_za64_f64_m(1, all, all, A, svget4_f64(left, 1)); \
    svmops_za64_f64_m(2, all, all, A, svget4_f64(left, 2)); \
    svmops_za64_f64_m(3, all, all, A, svget4_f64(left, 3)); \
    svmops_za64_f64_m(4, all, all, A, svget4_f64(right, 0)); \
    svmops_za64_f64_m(5, all, all, A, svget4_f64(right, 1)); \
    svmops_za64_f64_m(6, all, all, A, svget4_f64(right, 2)); \
    svmops_za64_f64_m(7, all, all, A, svget4_f64(right, 3)); \
} while (0)
    for (; k - p >= 4; p += 4) {
        const svfloat64x4_t av = svld1_f64_x4(vectors, a + p * 8);
        MOPS(svget4_f64(av, 0), b + p * 64);
        MOPS(svget4_f64(av, 1), b + (p + 1) * 64);
        MOPS(svget4_f64(av, 2), b + (p + 2) * 64);
        MOPS(svget4_f64(av, 3), b + (p + 3) * 64);
    }
    for (; p < k; ++p) {
        const svfloat64_t av = svld1_f64(all, a + p * 8);
        MOPS(av, b + p * 64);
    }
#undef MOPS
}

static inline __attribute__((always_inline)) void update_tile(
    size_t i, size_t j, size_t n, size_t k, const double *a,
    const double *b, size_t ldc, double *c, int partial
) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    const size_t rows = n - i < 8 ? n - i : 8;
    const size_t cols = n - j < 64 ? n - j : 64;
    if (partial || rows < 8)
        svzero_za();
    for (size_t r = 0; r < rows; ++r) {
        double *row = c + (i + r) * ldc + j;
        const size_t live = partial && i + r - j + 1 < cols ? i + r - j + 1 : cols;
#define LOAD(T) do { \
    const size_t col = (T) * 8; \
    if (!partial) svld1_hor_za64(T, r, all, row + col); \
    else if (col < live) svld1_hor_za64(T, r, svwhilelt_b64_u64(col, live), row + col); \
} while (0)
        LOAD(0); LOAD(1); LOAD(2); LOAD(3);
        LOAD(4); LOAD(5); LOAD(6); LOAD(7);
#undef LOAD
    }
    subtract_8_by_64(k, a, b);
    for (size_t r = 0; r < rows; ++r) {
        double *row = c + (i + r) * ldc + j;
        const size_t live = partial && i + r - j + 1 < cols ? i + r - j + 1 : cols;
#define STORE(T) do { \
    const size_t col = (T) * 8; \
    if (!partial) svst1_hor_za64(T, r, all, row + col); \
    else if (col < live) svst1_hor_za64(T, r, svwhilelt_b64_u64(col, live), row + col); \
} while (0)
        STORE(0); STORE(1); STORE(2); STORE(3);
        STORE(4); STORE(5); STORE(6); STORE(7);
#undef STORE
    }
}

// Pack the row panels once and reuse each column panel for all lower tiles.
// Initialize ZA from C so the subtract accumulates directly into its triangle.
__arm_new("za") __arm_locally_streaming
int blas_sme2_dsyrk_lower_subtract(size_t n, size_t k, const double *a,
                                 size_t lda, double *c, size_t ldc,
                                 double *left, double *right) {
    if (svcntsd() != 8) return 0;
    const svbool_t all = svptrue_b64();
    for (size_t i = 0; i < n; i += 8) {
        const size_t rows = n - i < 8 ? n - i : 8;
        pack_rows(a + i * lda, lda, rows, k, 8, left + i * k);
    }
    for (size_t j = 0; j < n; j += 64) {
        const size_t cols = n - j < 64 ? n - j : 64;
        if (cols < 64)
            for (size_t p = 0; p < k * 64; ++p)
                right[p] = 0.;
        // Interleave the existing packed rows to form this column panel.
        for (size_t i = 0; i < cols; i += 8) {
            const double *packed = left + (j + i) * k;
            for (size_t p = 0; p < k; ++p)
                svst1_f64(all, right + p * 64 + i, svld1_f64(all, packed + p * 8));
        }
        const size_t diag_end = n - j < 64 ? n : j + 64;
        for (size_t i = j; i < diag_end; i += 8)
            update_tile(i, j, n, k, left + i * k, right, ldc, c, 1);
        for (size_t i = diag_end; i < n; i += 8)
            update_tile(i, j, n, k, left + i * k, right, ldc, c, 0);
    }
    return 1;
}

static inline __attribute__((always_inline)) void lower_solve_tile(
    size_t rows, size_t cols, size_t prev, const double *a, const double *inverse,
    double *b, size_t ldb, double *packed_rhs, int transposed
) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    const svbool_t height = svwhilelt_b64_u64(0, rows);
    svzero_za();
    if (transposed) {
        for (size_t col = 0; col < 8; ++col) {
#define LOAD(T) do { \
    const size_t lane = (T) * 8 + col; \
    if (lane < cols) svld1_ver_za64(T, col, height, b + lane * ldb); \
} while (0)
            LOAD(0); LOAD(1); LOAD(2); LOAD(3);
            LOAD(4); LOAD(5); LOAD(6); LOAD(7);
#undef LOAD
        }
    } else {
        for (size_t row = 0; row < rows; ++row) {
            const double *input = b + row * ldb;
#define LOAD(T) do { \
    const size_t lane = (T) * 8; \
    if (lane < cols) svld1_hor_za64(T, row, svwhilelt_b64_u64(lane, cols), input + lane); \
} while (0)
            LOAD(0); LOAD(1); LOAD(2); LOAD(3);
            LOAD(4); LOAD(5); LOAD(6); LOAD(7);
#undef LOAD
        }
    }
    subtract_8_by_64(prev, a, packed_rhs);
    for (size_t row = 0; row < rows; ++row) {
        const svbool_t below = svcmpgt_n_u64(height, svindex_u64(0, 1), row);
        const svfloat64_t weights = svld1_f64(all, a + (prev + row) * 8);
        double *packed = packed_rhs + (prev + row) * 64;
#define SOLVE(T) do { \
    const size_t lane = (T) * 8; \
    const svbool_t valid = svwhilelt_b64_u64(lane, cols); \
    const svfloat64_t rhs = svread_hor_za64_f64_m(svdup_f64(0.), valid, T, row); \
    const svfloat64_t x = svmul_n_f64_x(all, rhs, inverse[row]); \
    svst1_f64(all, packed + lane, x); \
    if (transposed) svwrite_hor_za64_f64_m(T, row, valid, x); \
    else if (lane < cols) svst1_f64(valid, b + row * ldb + lane, x); \
    svmops_za64_f64_m(T, below, valid, weights, x); \
} while (0)
        SOLVE(0); SOLVE(1); SOLVE(2); SOLVE(3);
        SOLVE(4); SOLVE(5); SOLVE(6); SOLVE(7);
#undef SOLVE
    }
    if (transposed) {
        for (size_t col = 0; col < 8; ++col) {
#define STORE(T) do { \
    const size_t lane = (T) * 8 + col; \
    if (lane < cols) svst1_ver_za64(T, col, height, b + lane * ldb); \
} while (0)
            STORE(0); STORE(1); STORE(2); STORE(3);
            STORE(4); STORE(5); STORE(6); STORE(7);
#undef STORE
        }
    }
}

__arm_new("za") __arm_locally_streaming
int blas_sme2_dtrsm_lower(size_t m, size_t n, const double *a, size_t lda,
                        double *b, size_t ldb, double *left,
                        double *right, int unit, int transposed, int retain_right) {
    if (svcntsd() != 8 || m > 512) return 0;
    double inverse[512];
    for (size_t i = 0; i < m; ++i) {
        const double diag = unit ? 1. : a[i * lda + i];
        if (!(diag >= DBL_MIN || diag <= -DBL_MIN) || diag > DBL_MAX || diag < -DBL_MAX)
            return 0;
        inverse[i] = 1. / diag;
    }
    for (size_t i = 0; i < m; i += 8) {
        const size_t rows = m - i < 8 ? m - i : 8;
        for (size_t p = 0; p < i + rows; ++p) {
            double *packed = left + i * m + p * 8;
            for (size_t r = 0; r < 8; ++r)
                packed[r] = r < rows && p < i + r ? a[(i + r) * lda + p] : 0.;
        }
    }
    for (size_t j = 0; j < n; j += 64) {
        const size_t cols = n - j < 64 ? n - j : 64;
        double *packed_rhs = retain_right ? right + j * m : right;
        for (size_t i = 0; i < m; i += 8) {
            const size_t rows = m - i < 8 ? m - i : 8;
            if (transposed)
                lower_solve_tile(rows, cols, i, left + i * m, inverse + i,
                                 b + j * ldb + i, ldb, packed_rhs, 1);
            else
                lower_solve_tile(rows, cols, i, left + i * m, inverse + i,
                                 b + i * ldb + j, ldb, packed_rhs, 0);
        }
    }
    return 1;
}

// Copy two source rows at a time through a 2-by-2 vector transpose.
static void lu_copy_to_columns(size_t m, size_t n, const double *a, size_t stride, double *columns) {
    for (size_t first = 0; first < m; first += 64) {
        const size_t last = m - first < 64 ? m : first + 64;
        for (size_t j = 0; j < n; j += 2) {
            double *left = columns + j * m;
            double *right = left + m;
            size_t i = first;
            for (; i + 1 < last; i += 2) {
                const float64x2_t top = vld1q_f64(a + i * stride + j);
                const float64x2_t bottom = vld1q_f64(a + (i + 1) * stride + j);
                vst1q_f64(left + i, vzip1q_f64(top, bottom));
                vst1q_f64(right + i, vzip2q_f64(top, bottom));
            }
            if (i < last) {
                left[i] = a[i * stride + j];
                right[i] = a[i * stride + j + 1];
            }
        }
    }
}

static void lu_copy_from_columns(size_t m, size_t n, const double *columns,
                                 double *a, size_t stride, double *panel) {
    for (size_t first = 0; first < m; first += 64) {
        const size_t last = m - first < 64 ? m : first + 64;
        for (size_t j = 0; j < n; j += 2) {
            const double *left = columns + j * m;
            const double *right = left + m;
            size_t i = first;
            for (; i + 1 < last; i += 2) {
                const float64x2_t low = vld1q_f64(left + i);
                const float64x2_t high = vld1q_f64(right + i);
                const float64x2_t top = vzip1q_f64(low, high);
                const float64x2_t second = vzip2q_f64(low, high);
                vst1q_f64(a + i * stride + j, top);
                vst1q_f64(a + (i + 1) * stride + j, second);
                vst1q_f64(panel + i * n + j, top);
                vst1q_f64(panel + (i + 1) * n + j, second);
            }
            if (i < last) {
                a[i * stride + j] = panel[i * n + j] = left[i];
                a[i * stride + j + 1] = panel[i * n + j + 1] = right[i];
            }
        }
    }
}

static size_t lu_col_pivot(const double *x, size_t begin, size_t end) {
    const double seed = fabs(x[begin]);
    if (isnan(seed))
        return begin;
    const float64x2_t init = vdupq_n_f64(seed);
    float64x2_t a = init, b = init, c = init, d = init;
    size_t i = begin;
    for (; end - i >= 8; i += 8) {
        a = vmaxq_f64(a, vabsq_f64(vld1q_f64(x + i)));
        b = vmaxq_f64(b, vabsq_f64(vld1q_f64(x + i + 2)));
        c = vmaxq_f64(c, vabsq_f64(vld1q_f64(x + i + 4)));
        d = vmaxq_f64(d, vabsq_f64(vld1q_f64(x + i + 6)));
    }
    double largest = vmaxvq_f64(vmaxq_f64(vmaxq_f64(a, b), vmaxq_f64(c, d)));
    // Recheck nonfinite data with ordered comparisons to preserve pivot selection.
    if (isnan(largest)) {
        largest = seed;
        i = begin;
    }
    for (; i < end; ++i) {
        const double value = fabs(x[i]);
        if (value > largest)
            largest = value;
    }
    // The first maximum matches the pivot order of the portable LU.
    for (i = begin; i < end; ++i)
        if (fabs(x[i]) == largest)
            return i;
    return begin;
}

static void lu_scale_column(double *x, size_t begin, size_t end, double diag) {
    const double reciprocal = isnormal(diag) ? 1. / diag : 0.;
    size_t i = begin;
    if (isnormal(reciprocal)) {
        for (; end - i >= 2; i += 2)
            vst1q_f64(x + i, vmulq_n_f64(vld1q_f64(x + i), reciprocal));
        for (; i < end; ++i)
            x[i] *= reciprocal;
    } else {
        const float64x2_t divisor = vdupq_n_f64(diag);
        for (; end - i >= 2; i += 2)
            vst1q_f64(x + i, vdivq_f64(vld1q_f64(x + i), divisor));
        for (; i < end; ++i)
            x[i] /= diag;
    }
}

static void lu_col_update(size_t m, size_t n, size_t pivot, const double *multipliers,
                          double *columns) {
    size_t j = pivot + 1;
    const size_t first = pivot + 1;
    for (; n - j >= 4; j += 4) {
        double *a = columns + j * m;
        double *b = a + m;
        double *c = b + m;
        double *d = c + m;
        const double u0 = a[pivot], u1 = b[pivot], u2 = c[pivot], u3 = d[pivot];
        size_t i = first;
        for (; m - i >= 2; i += 2) {
            const float64x2_t l = vld1q_f64(multipliers + i);
            vst1q_f64(a + i, vfmsq_n_f64(vld1q_f64(a + i), l, u0));
            vst1q_f64(b + i, vfmsq_n_f64(vld1q_f64(b + i), l, u1));
            vst1q_f64(c + i, vfmsq_n_f64(vld1q_f64(c + i), l, u2));
            vst1q_f64(d + i, vfmsq_n_f64(vld1q_f64(d + i), l, u3));
        }
        if (i < m) {
            const double l = multipliers[i];
            a[i] = fma(-l, u0, a[i]);
            b[i] = fma(-l, u1, b[i]);
            c[i] = fma(-l, u2, c[i]);
            d[i] = fma(-l, u3, d[i]);
        }
    }
    for (; j < n; ++j) {
        double *out = columns + j * m;
        const double u = out[pivot];
        size_t i = first;
        for (; m - i >= 2; i += 2) {
            const float64x2_t l = vld1q_f64(multipliers + i);
            vst1q_f64(out + i, vfmsq_n_f64(vld1q_f64(out + i), l, u));
        }
        if (i < m)
            out[i] = fma(-multipliers[i], u, out[i]);
    }
}

size_t blas_lu_leaf_columns_f64(size_t m, size_t n, double *a, size_t stride,
                               double *columns, double *panel, size_t *pivots) {
    lu_copy_to_columns(m, n, a, stride, columns);
    size_t singular = n;
    for (size_t k = 0; k < n; ++k) {
        double *x = columns + k * m;
        const size_t pivot = lu_col_pivot(x, k, m);
        pivots[k] = pivot;
        if (pivot != k)
            for (size_t j = 0; j < n; ++j) {
                double *column = columns + j * m;
                const double value = column[k];
                column[k] = column[pivot];
                column[pivot] = value;
            }
        const double diag = x[k];
        if (diag == 0.) {
            if (singular == n)
                singular = k;
            continue;
        }
        lu_scale_column(x, k + 1, m, diag);
        lu_col_update(m, n, k, x, columns);
    }
    lu_copy_from_columns(m, n, columns, a, stride, panel);
    return singular;
}
