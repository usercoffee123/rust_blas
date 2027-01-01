#include <arm_sme.h>
#include <stddef.h>

// Pack eight rows into successive depth vectors. The caller also uses this
// to build 64-column panels by interleaving eight groups at each depth.
static inline void pack_rows_ordered(const double *a, size_t lda, size_t rows, size_t k,
                                     size_t stride, double *out, int descending)
    __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    if (rows < 8)
        svzero_za();
    for (size_t p = 0; p < k; p += 8) {
        const svbool_t depth = svwhilelt_b64_u64(p, k);
        for (size_t i = 0; i < rows; ++i)
            svld1_hor_za64(0, i, depth, a + i * lda + p);
        for (size_t q = 0; q < 8 && p + q < k; ++q) {
            const size_t packed = descending ? k - 1 - p - q : p + q;
            svst1_ver_za64(0, q, all, out + packed * stride);
        }
    }
}

static void pack_rows(const double *a, size_t lda, size_t rows, size_t k,
                      size_t stride, double *out) __arm_streaming __arm_inout("za") {
    pack_rows_ordered(a, lda, rows, k, stride, out, 0);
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

static inline void pack_syrk_columns(size_t n, size_t k, size_t j,
                                     const double *left, double *right)
    __arm_streaming {
    const svbool_t all = svptrue_b64();
    const size_t cols = n - j < 64 ? n - j : 64;
    if (cols < 64)
        for (size_t p = 0; p < k * 64; ++p)
            right[p] = 0.;
    // Interleave the existing packed rows to form this column panel.
    for (size_t col = 0; col < cols; col += 8) {
        const double *packed = left + (j + col) * k;
        for (size_t p = 0; p < k; ++p)
            svst1_f64(all, right + p * 64 + col, svld1_f64(all, packed + p * 8));
    }
}

// Pack the rows once and reuse adjacent column panels over blocks of C.
// Initialize ZA from C so the subtract accumulates directly into its triangle.
__arm_new("za") __arm_locally_streaming
int blas_sme2_dsyrk_lower_subtract(size_t n, size_t k, const double *a,
                                 size_t lda, double *c, size_t ldc,
                                 double *left, double *right,
                                 size_t right_columns) {
    if (svcntsd() != 8) return 0;
    for (size_t i = 0; i < n; i += 8) {
        const size_t rows = n - i < 8 ? n - i : 8;
        pack_rows(a + i * lda, lda, rows, k, 8, left + i * k);
    }
    // Visit adjacent output columns while a row block's translations and
    // packed input rows are still hot. One column panel needs only one pass.
    const size_t row_block = right_columns == 64 ? n : 64;
    for (size_t first = 0; first < n; first += right_columns) {
        const size_t end = n - first < right_columns ? n : first + right_columns;
        for (size_t j = first; j < end; j += 64)
            pack_syrk_columns(n, k, j, left, right + (j - first) * k);
        for (size_t row = first; row < n; row += row_block) {
            const size_t row_end = n - row < row_block ? n : row + row_block;
            const size_t col_end = end < row_end ? end : row_end;
            for (size_t j = first; j < col_end; j += 64) {
                const double *b = right + (j - first) * k;
                const size_t diag_end = row_end - j < 64 ? row_end : j + 64;
                size_t i = row > j ? row : j;
                for (; i < diag_end; i += 8)
                    update_tile(i, j, n, k, left + i * k, b, ldc, c, 1);
                for (; i < row_end; i += 8)
                    update_tile(i, j, n, k, left + i * k, b, ldc, c, 0);
            }
        }
    }
    return 1;
}

static inline __attribute__((always_inline)) void solve_triangular_tile(
    size_t rows, size_t cols, size_t prev, const double *a, const double *inverse,
    double *b, size_t ldb, double *packed_rhs, int transposed, int upper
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
    for (size_t index = 0; index < rows; ++index) {
        const size_t row = upper ? rows - 1 - index : index;
        const svbool_t peers = upper
            ? svcmplt_n_u64(height, svindex_u64(0, 1), row)
            : svcmpgt_n_u64(height, svindex_u64(0, 1), row);
        const svfloat64_t weights = svld1_f64(all, a + (prev + index) * 8);
        double *packed = packed_rhs + (prev + index) * 64;
#define SOLVE(T) do { \
    const size_t lane = (T) * 8; \
    const svbool_t valid = svwhilelt_b64_u64(lane, cols); \
    const svfloat64_t rhs = svread_hor_za64_f64_m(svdup_f64(0.), valid, T, row); \
    const svfloat64_t x = svmul_n_f64_x(all, rhs, inverse[row]); \
    svst1_f64(all, packed + lane, x); \
    if (transposed) svwrite_hor_za64_f64_m(T, row, valid, x); \
    else if (lane < cols) svst1_f64(valid, b + row * ldb + lane, x); \
    svmops_za64_f64_m(T, peers, valid, weights, x); \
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
int blas_sme2_dtrsm_lower(size_t m, size_t n, const double *inverse,
                        double *b, size_t ldb, const double *left,
                        double *right, int transposed, int retain_right) {
    if (svcntsd() != 8) return 0;
    for (size_t j = 0; j < n; j += 64) {
        const size_t cols = n - j < 64 ? n - j : 64;
        double *packed_rhs = retain_right ? right + j * m : right;
        for (size_t i = 0; i < m; i += 8) {
            const size_t rows = m - i < 8 ? m - i : 8;
            if (transposed)
                solve_triangular_tile(rows, cols, i, left + i * m, inverse + i,
                                 b + j * ldb + i, ldb, packed_rhs, 1, 0);
            else
                solve_triangular_tile(rows, cols, i, left + i * m, inverse + i,
                                 b + i * ldb + j, ldb, packed_rhs, 0, 0);
        }
    }
    return 1;
}

// Each upper panel stores its solved coefficients in substitution order.
// Adjacent RHS strips reuse those coefficients.
__arm_new("za") __arm_locally_streaming
int blas_sme2_dtrsm_upper(size_t m, size_t n, const double *a, size_t lda,
                        double *b, size_t ldb, double *left,
                        double *right, const double *inverse) {
    if (svcntsd() != 8) return 0;
    for (size_t first = 0; first < m; first += 8) {
        const size_t rows = m - first < 8 ? m - first : 8;
        const size_t i = m - first - rows;
        double *left_tile = left + first * (first + 8) / 2;
        if (first)
            pack_rows_ordered(a + i * lda + i + rows, lda, rows, first, 8, left_tile, 1);
    }
    for (size_t j = 0; j < n; j += 64) {
        const size_t cols = n - j < 64 ? n - j : 64;
        for (size_t first = 0; first < m; first += 8) {
            const size_t rows = m - first < 8 ? m - first : 8;
            const size_t i = m - first - rows;
            solve_triangular_tile(rows, cols, first, left + first * (first + 8) / 2,
                                  inverse + i, b + i * ldb + j, ldb, right, 0, 1);
        }
    }
    return 1;
}

// Keep the solved RHS in its row-major view. Each ZA tile updates eight
// destination rows using one eight-column slice.
__arm_new("za") __arm_locally_streaming
int blas_sme2_dtrsm_narrow(size_t m, size_t n, const double *a, size_t lda,
                          double *b, size_t ldb, double *left,
                          int unit, int upper) {
    if (svcntsd() != 8) return 0;
    const svbool_t all = svptrue_b64();
    const svcount_t vectors = svptrue_c64();
    const svbool_t right = svwhilelt_b64_u64(8, n);
    for (size_t first = 0; first < m; first += 8) {
        const size_t rows = m - first < 8 ? m - first : 8;
        const size_t i = upper ? m - first - rows : first;
        const size_t peer = upper ? i + rows : 0;
        const svbool_t height = svwhilelt_b64_u64(0, rows);
        const double *panel = a + i * lda;
        pack_rows(panel + peer, lda, rows, first, 8, left);
        for (size_t r = 0; r < rows; ++r) {
            const double *rhs = b + (i + r) * ldb;
            svld1_hor_za64(0, r, all, rhs);
            svld1_hor_za64(1, r, right, rhs + 8);
        }
        // Separate odd and even depth steps into independent accumulators.
        svzero_mask_za(12);
        for (size_t p = 0; p < first; p += 2) {
            const svfloat64x2_t weights = svld1_f64_x2(vectors, left + p * 8);
            const double *even = b + (peer + p) * ldb;
            const double *odd = even + ldb;
            svmops_za64_f64_m(0, height, all, svget2_f64(weights, 0), svld1_f64(all, even));
            svmops_za64_f64_m(1, height, right, svget2_f64(weights, 0), svld1_f64(right, even + 8));
            svmops_za64_f64_m(2, height, all, svget2_f64(weights, 1), svld1_f64(all, odd));
            svmops_za64_f64_m(3, height, right, svget2_f64(weights, 1), svld1_f64(right, odd + 8));
        }
        for (size_t k = 0; k < rows; ++k) {
            const size_t r = upper ? rows - k - 1 : k;
            const size_t diagonal = i + r;
            double *rhs = b + diagonal * ldb;
            const svfloat64_t x = svread_hor_za64_f64_m(svdup_f64(0.), all, 0, r);
            const svfloat64_t y = svread_hor_za64_f64_m(svdup_f64(0.), right, 1, r);
            const svfloat64_t xodd = svread_hor_za64_f64_m(svdup_f64(0.), all, 2, r);
            const svfloat64_t yodd = svread_hor_za64_f64_m(svdup_f64(0.), right, 3, r);
            const double inv = unit ? 1. : 1. / a[diagonal * lda + diagonal];
            const svfloat64_t xsol = svmul_n_f64_x(all, svadd_f64_x(all, x, xodd), inv);
            const svfloat64_t ysol = svmul_n_f64_x(right, svadd_f64_x(right, y, yodd), inv);
            svst1_f64(all, rhs, xsol);
            svst1_f64(right, rhs + 8, ysol);
            if (k + 1 < rows) {
                double local[8];
                const size_t begin = upper ? 0 : r + 1;
                const size_t end = upper ? r : rows;
                for (size_t q = begin; q < end; ++q)
                    local[q] = panel[q * lda + diagonal];
                const svbool_t mask = svand_b_z(all,
                    svcmpge_n_u64(height, svindex_u64(0, 1), begin),
                    svcmplt_n_u64(height, svindex_u64(0, 1), end));
                const svfloat64_t weights = svld1_f64(mask, local);
                svmops_za64_f64_m(0, mask, all, weights, xsol);
                svmops_za64_f64_m(1, mask, right, weights, ysol);
            }
        }
    }
    return 1;
}

// The LU strip driver reuses the triangular diagonal for every strip.
void blas_sme2_lu_pack_diagonal(size_t k, const double *a, size_t lda,
                                double *packed) __arm_streaming __arm_inout("za") {
    for (size_t i = 0; i < k; i += 8) {
        const size_t rows = k - i < 8 ? k - i : 8;
        pack_rows(a + i * lda, lda, rows, i + rows, 8, packed + i * k);
    }
}

void blas_sme2_lu_solve_strip(size_t k, size_t n, double *u, size_t ldu,
                               const double *diagonal, double *right)
    __arm_streaming __arm_inout("za") {
    const double unit[] = {1., 1., 1., 1., 1., 1., 1., 1.};
    for (size_t j = 0; j < n; j += 64) {
        const size_t cols = n - j < 64 ? n - j : 64;
        for (size_t i = 0; i < k; i += 8) {
            const size_t rows = k - i < 8 ? k - i : 8;
            solve_triangular_tile(rows, cols, i, diagonal + i * k, unit, u + i * ldu + j,
                             ldu, right + j * k, 0, 0);
        }
    }
}
