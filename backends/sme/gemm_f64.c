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

// The narrow kernel also handles the rows and columns left by the wide kernel.
static void narrow(size_t m, size_t n, size_t k, double alpha, const double *a,
                   const double *b, double beta, double *c, double *scratch,
                   size_t lda, size_t ldb, size_t ldc, int ta, int packed) __arm_streaming __arm_inout("za") {
    for (size_t i = 0; i < m; i += 16) {
        const size_t rows = (m - i < 16) ? m - i : 16;
        const svbool_t ar0 = svwhilelt_b64_u64(0, rows);
        const svbool_t ar1 = svwhilelt_b64_u64(8, rows);
        const double *panel = packed ? scratch + i * k : scratch;
        if (!packed && ta) {
            for (size_t p = 0; p < k; ++p)
                __builtin_memcpy(scratch + p * rows, a + p * lda + i, rows * sizeof(double));
        } else if (!packed) {
            for (size_t p = 0; p < k; p += 8) {
                const svbool_t depth = svwhilelt_b64_u64(p, k);
                for (size_t r = 0; r < 8 && r < rows; ++r)
                    svld1_hor_za64(0, r, depth, a + (i + r) * lda + p);
                for (size_t r = 8; r < rows; ++r)
                    svld1_hor_za64(1, r - 8, depth, a + (i + r) * lda + p);
                for (size_t q = 0; q < 8 && p + q < k; ++q) {
                    double *out = scratch + (p + q) * rows;
                    svst1_ver_za64(0, q, ar0, out);
                    if (rows > 8)
                        svst1_ver_za64(1, q, ar1, out + 8);
                }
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
                    const double *bp = b + p * ldb + j;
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
                const double *bp = b + p * ldb + j;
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
    double *dst = c + (i + (ROW)) * ldc + j + (COL);                           \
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
}

// Convert row-major B^T to a depth-major panel. A partial last group
// writes only the live columns.
static void pack_b_transposed(size_t cols, size_t k, const double *b, size_t ldb,
                              double *packed) __arm_streaming __arm_inout("za") {
    for (size_t col = 0; col < cols; col += 8) {
        const size_t count = cols - col < 8 ? cols - col : 8;
        const svbool_t live = svwhilelt_b64_u64(0, count);
        for (size_t p = 0; p < k; p += 8) {
            const svbool_t depth = svwhilelt_b64_u64(p, k);
            for (size_t r = 0; r < count; ++r)
                svld1_hor_za64(0, r, depth, b + (col + r) * ldb + p);
            for (size_t q = 0; q < 8 && q < k - p; ++q)
                svst1_ver_za64(0, q, live, packed + (p + q) * cols + col);
        }
    }
}

static void fringe(size_t m, size_t n, size_t k, double alpha, const double *a,
                   const double *b, double beta, double *c, double *scratch,
                   double *bpbuf, size_t lda, size_t ldb, size_t ldc, int ta,
                   int tb) __arm_streaming __arm_inout("za") {
    if (!tb) {
        narrow(m, n, k, alpha, a, b, beta, c, scratch, lda, ldb, ldc, ta, 0);
        return;
    }
    for (size_t j = 0; j < n; j += 32) {
        const size_t cols = n - j < 32 ? n - j : 32;
        pack_b_transposed(cols, k, b + j * ldb, ldb, bpbuf);
        narrow(m, cols, k, alpha, a, bpbuf, beta, c + j, scratch, lda, cols, ldc, ta, 0);
    }
}

static void pack_a_wide(size_t m, size_t k, const double *a, size_t lda, int ta,
                        double *scratch) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    for (size_t i = 0; i < m; i += 16) {
        double *panel = scratch + i * k;
        if (ta) {
            for (size_t p = 0; p < k; ++p) {
                const double *row = a + p * lda + i;
                svst1_f64(all, panel + p * 16, svld1_f64(all, row));
                svst1_f64(all, panel + p * 16 + 8, svld1_f64(all, row + 8));
            }
        } else {
            for (size_t p = 0; p < k; p += 8) {
                const svbool_t depth = svwhilelt_b64_u64(p, k);
                for (size_t r = 0; r < 8; ++r)
                    svld1_hor_za64(0, r, depth, a + (i + r) * lda + p);
                for (size_t r = 0; r < 8; ++r)
                    svld1_hor_za64(1, r, depth, a + (i + r + 8) * lda + p);
                for (size_t q = 0; q < 8 && q < k - p; ++q) {
                    svst1_ver_za64(0, q, all, panel + (p + q) * 16);
                    svst1_ver_za64(1, q, all, panel + (p + q) * 16 + 8);
                }
            }
        }
    }
}

static void pack_b_wide(size_t n, size_t k, const double *b, size_t ldb, int tb,
                        double *scratch) __arm_streaming __arm_inout("za") {
    const svcount_t multivector = svptrue_c64();
    for (size_t j = 0; j < n; j += 32) {
        double *panel = scratch + j * k;
        if (tb) {
            pack_b_transposed(32, k, b + j * ldb, ldb, panel);
        } else {
            for (size_t p = 0; p < k; ++p)
                svst1_f64_x4(multivector, panel + p * 32,
                            svld1_f64_x4(multivector, b + p * ldb + j));
        }
    }
}

static inline __attribute__((always_inline))
void update_packed_tile(size_t k, const double *a, const double *b, double *c,
                        size_t ldc, size_t packed_stride, int accumulate, int subtract)
    __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    const svcount_t multivector = svptrue_c64();
    if (accumulate) {
        for (size_t r = 0; r < 8; ++r) {
            double *top = c + r * ldc;
            double *bottom = top + 8 * ldc;
            svld1_hor_za64(0, r, all, top);
            svld1_hor_za64(1, r, all, top + 8);
            svld1_hor_za64(2, r, all, top + 16);
            svld1_hor_za64(3, r, all, top + 24);
            svld1_hor_za64(4, r, all, bottom);
            svld1_hor_za64(5, r, all, bottom + 8);
            svld1_hor_za64(6, r, all, bottom + 16);
            svld1_hor_za64(7, r, all, bottom + 24);
        }
    } else {
        svzero_za();
    }

#define UPDATE(OP, A0, A1, B) do {                                           \
    OP(0, all, all, A0, svget4_f64(B, 0));                                    \
    OP(4, all, all, A1, svget4_f64(B, 0));                                    \
    OP(1, all, all, A0, svget4_f64(B, 1));                                    \
    OP(5, all, all, A1, svget4_f64(B, 1));                                    \
    OP(2, all, all, A0, svget4_f64(B, 2));                                    \
    OP(6, all, all, A1, svget4_f64(B, 2));                                    \
    OP(3, all, all, A0, svget4_f64(B, 3));                                    \
    OP(7, all, all, A1, svget4_f64(B, 3));                                    \
} while (0)
#define MULTIPLY(OP) do {                                                    \
    size_t p = 0;                                                           \
    for (; k - p >= 2; p += 2) {                                             \
        const svfloat64x4_t av = svld1_f64_x4(multivector, a + p * 16);        \
        const svfloat64x4_t b0 = svld1_f64_x4(multivector, b + p * packed_stride); \
        const svfloat64x4_t b1 = svld1_f64_x4(multivector, b + (p + 1) * packed_stride); \
        UPDATE(OP, svget4_f64(av, 0), svget4_f64(av, 1), b0);                  \
        UPDATE(OP, svget4_f64(av, 2), svget4_f64(av, 3), b1);                  \
    }                                                                       \
    if (p < k) {                                                            \
        const svfloat64_t a0 = svld1_f64(all, a + p * 16);                    \
        const svfloat64_t a1 = svld1_f64(all, a + p * 16 + 8);                \
        const svfloat64x4_t bv = svld1_f64_x4(multivector, b + p * packed_stride); \
        UPDATE(OP, a0, a1, bv);                                              \
    }                                                                       \
} while (0)
    if (subtract)
        MULTIPLY(svmops_za64_f64_m);
    else
        MULTIPLY(svmopa_za64_f64_m);
#undef MULTIPLY
#undef UPDATE

    for (size_t r = 0; r < 8; ++r) {
        double *top = c + r * ldc;
        double *bottom = top + 8 * ldc;
        svst1_hor_za64(0, r, all, top);
        svst1_hor_za64(1, r, all, top + 8);
        svst1_hor_za64(2, r, all, top + 16);
        svst1_hor_za64(3, r, all, top + 24);
        svst1_hor_za64(4, r, all, bottom);
        svst1_hor_za64(5, r, all, bottom + 8);
        svst1_hor_za64(6, r, all, bottom + 16);
        svst1_hor_za64(7, r, all, bottom + 24);
    }
}

// Pack reusable depth panels and keep the strided input walks out of the
// microkernel. ZA resumes from the output after the first depth panel, so
// no extra output-sized scratch is needed to accumulate a BLAS update.
__arm_new("za") __arm_locally_streaming
int blas_sme2_dgemm_blocked(size_t m, size_t n, size_t k, double alpha,
                            const double *a, const double *b, double beta,
                            double *c, double *apack, double *bpack,
                            size_t lda, size_t ldb, size_t ldc, int ta, int tb,
                            size_t row_block, size_t col_block, size_t depth_block) {
    if (svcntsd() != 8)
        return 0;
    const size_t mw = m / 16 * 16;
    const size_t nw = n / 32 * 32;
    for (size_t j0 = 0; j0 < nw; j0 += col_block) {
        const size_t cols = nw - j0 < col_block ? nw - j0 : col_block;
        for (size_t p0 = 0; p0 < k; p0 += depth_block) {
            const size_t depth = k - p0 < depth_block ? k - p0 : depth_block;
            pack_b_wide(cols, depth, b + (tb ? j0 * ldb + p0 : p0 * ldb + j0),
                        ldb, tb, bpack);
            for (size_t i0 = 0; i0 < mw; i0 += row_block) {
                const size_t rows = mw - i0 < row_block ? mw - i0 : row_block;
                pack_a_wide(rows, depth, a + (ta ? p0 * lda + i0 : i0 * lda + p0),
                            lda, ta, apack);
                for (size_t j = 0; j < cols; j += 32)
                    for (size_t i = 0; i < rows; i += 16)
                        update_packed_tile(depth, apack + i * depth, bpack + j * depth,
                                           c + (i0 + i) * ldc + j0 + j, ldc, 32,
                                           p0 != 0 || beta != 0., alpha < 0.);
            }
        }
    }
    if (nw < n)
        fringe(m, n - nw, k, alpha, a, b + (tb ? nw * ldb : nw), beta,
               c + nw, apack, bpack, lda, ldb, ldc, ta, tb);
    if (mw < m)
        fringe(m - mw, nw, k, alpha, a + (ta ? mw : mw * lda), b, beta,
               c + mw * ldc, apack, bpack, lda, ldb, ldc, ta, tb);
    return 1;
}

// Each 64-column strip from the triangular solve supplies two 32-column tiles.
static inline __attribute__((always_inline))
void update_lu_rectangle(size_t rows, size_t first_col, size_t end_col, size_t k,
                         const double *apack, const double *packed_rhs,
                         double *c, size_t ldc) __arm_streaming __arm_inout("za") {
    for (size_t i = 0; i < rows; i += 16)
        for (size_t col = first_col; col < end_col; col += 32) {
            const double *rhs = packed_rhs + (col / 64) * (64 * k) + col % 64;
            update_packed_tile(k, apack + i * k, rhs, c + i * ldc + col, ldc, 64, 1, 1);
        }
}

static void lu_subtract_packed(size_t m, size_t n, size_t k,
                               const double *a, size_t lda, const double *b, size_t ldb,
                               double *c, size_t ldc, double *apack, const double *packed_rhs,
                               size_t row_block, size_t col_block)
    __arm_streaming __arm_inout("za") {
    const size_t mw = m / 16 * 16;
    const size_t nw = n / 32 * 32;
    if (nw >= 2 * col_block && mw <= 2 * row_block) {
        // Wide worker shards can reuse a packed left slab across all columns.
        // Keep neighboring output pages hot by updating 64 rows at a time.
        const size_t tile_rows = 64;
        const size_t tile_cols = 128;
        for (size_t i0 = 0; i0 < mw; i0 += row_block) {
            const size_t rows = mw - i0 < row_block ? mw - i0 : row_block;
            pack_a_wide(rows, k, a + i0 * lda, lda, 0, apack);
            for (size_t i = 0; i < rows; i += tile_rows) {
                const size_t height = rows - i < tile_rows ? rows - i : tile_rows;
                for (size_t j = 0; j < nw; j += tile_cols) {
                    const size_t end = nw - j < tile_cols ? nw : j + tile_cols;
                    update_lu_rectangle(height, j, end, k, apack + i * k, packed_rhs,
                                        c + (i0 + i) * ldc, ldc);
                }
            }
        }
    } else {
        for (size_t j0 = 0; j0 < nw; j0 += col_block) {
            const size_t end = nw - j0 < col_block ? nw : j0 + col_block;
            for (size_t i0 = 0; i0 < mw; i0 += row_block) {
                const size_t rows = mw - i0 < row_block ? mw - i0 : row_block;
                pack_a_wide(rows, k, a + i0 * lda, lda, 0, apack);
                update_lu_rectangle(rows, j0, end, k, apack, packed_rhs, c + i0 * ldc, ldc);
            }
        }
    }
    if (nw < n)
        fringe(m, n - nw, k, -1., a, b + nw, 1., c + nw, apack, NULL,
               lda, ldb, ldc, 0, 0);
    if (mw < m)
        fringe(m - mw, nw, k, -1., a + mw * lda, b, 1., c + mw * ldc, apack, NULL,
               lda, ldb, ldc, 0, 0);
}

__arm_new("za") __arm_locally_streaming
int blas_sme2_lu_subtract_packed(size_t m, size_t n, size_t k,
                                const double *a, size_t lda, const double *b, size_t ldb,
                                double *c, size_t ldc, double *apack, const double *packed_rhs,
                                size_t row_block, size_t col_block) {
    if (svcntsd() != 8)
        return 0;
    lu_subtract_packed(m, n, k, a, lda, b, ldb, c, ldc, apack, packed_rhs, row_block, col_block);
    return 1;
}

void blas_sme2_lu_pack_diagonal(size_t k, const double *a, size_t lda,
                                double *packed) __arm_streaming __arm_inout("za");

void blas_sme2_lu_solve_strip(size_t k, size_t n, double *u, size_t ldu,
                               const double *diagonal, double *right)
    __arm_streaming __arm_inout("za");

// Complete one column strip before reusing its packed RHS buffer.
__arm_new("za") __arm_locally_streaming
int blas_sme2_lu_update_strips(size_t m, size_t n, size_t k,
                               const double *a, size_t lda, const double *l, size_t ldl,
                               double *u, size_t ldu, double *c, size_t ldc,
                               double *diagonal, double *left, double *right,
                               size_t row_block, size_t strip_cols) {
    if (svcntsd() != 8)
        return 0;
    blas_sme2_lu_pack_diagonal(k, a, lda, diagonal);
    for (size_t j = 0; j < n; j += strip_cols) {
        const size_t cols = n - j < strip_cols ? n - j : strip_cols;
        blas_sme2_lu_solve_strip(k, cols, u + j, ldu, diagonal, right);
        lu_subtract_packed(m, cols, k, l, ldl, u + j, ldu, c + j, ldc,
                           left, right, row_block, strip_cols);
    }
    return 1;
}

#define OUTER_16_BY_32(A0, A1, B) do {                                       \
    svmopa_za64_f64_m(0, all, all, A0, svget4_f64(B, 0));                     \
    svmopa_za64_f64_m(4, all, all, A1, svget4_f64(B, 0));                     \
    svmopa_za64_f64_m(1, all, all, A0, svget4_f64(B, 1));                     \
    svmopa_za64_f64_m(5, all, all, A1, svget4_f64(B, 1));                     \
    svmopa_za64_f64_m(2, all, all, A0, svget4_f64(B, 2));                     \
    svmopa_za64_f64_m(6, all, all, A1, svget4_f64(B, 2));                     \
    svmopa_za64_f64_m(3, all, all, A0, svget4_f64(B, 3));                     \
    svmopa_za64_f64_m(7, all, all, A1, svget4_f64(B, 3));                     \
} while (0)

static inline __attribute__((always_inline))
void accumulate_strided_overwrite(size_t k, const double *a, const double *b, size_t ldb)
    __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b64();
    const svcount_t vectors = svptrue_c64();
    const size_t prefetch_rows = 48;
    size_t p = 0;
    for (; k - p >= 4; p += 4) {
        // Issue the four strided RHS loads before using them, and prefetch
        // later rows into L2 well ahead of the SME accumulator.
        if (k - p >= prefetch_rows + 4) {
            for (size_t q = 0; q < 4; ++q) {
                const double *next = b + (p + prefetch_rows + q) * ldb;
                __builtin_prefetch(next, 0, 2);
                __builtin_prefetch(next + 16, 0, 2);
            }
        }
        const svfloat64x4_t a01 = svld1_f64_x4(vectors, a + p * 16);
        const svfloat64x4_t a23 = svld1_f64_x4(vectors, a + (p + 2) * 16);
        const svfloat64x4_t b0 = svld1_f64_x4(vectors, b + p * ldb);
        const svfloat64x4_t b1 = svld1_f64_x4(vectors, b + (p + 1) * ldb);
        const svfloat64x4_t b2 = svld1_f64_x4(vectors, b + (p + 2) * ldb);
        const svfloat64x4_t b3 = svld1_f64_x4(vectors, b + (p + 3) * ldb);
        OUTER_16_BY_32(svget4_f64(a01, 0), svget4_f64(a01, 1), b0);
        OUTER_16_BY_32(svget4_f64(a01, 2), svget4_f64(a01, 3), b1);
        OUTER_16_BY_32(svget4_f64(a23, 0), svget4_f64(a23, 1), b2);
        OUTER_16_BY_32(svget4_f64(a23, 2), svget4_f64(a23, 3), b3);
    }
    for (; p < k; ++p) {
        const svfloat64x2_t av = svld1_f64_x2(vectors, a + p * 16);
        const svfloat64x4_t bv = svld1_f64_x4(vectors, b + p * ldb);
        OUTER_16_BY_32(svget2_f64(av, 0), svget2_f64(av, 1), bv);
    }
}
#undef OUTER_16_BY_32

// Full 16-by-32 output tiles use all eight double-precision ZA tiles,
// sharing each B vector between the top and bottom halves. Transposed B
// uses a reusable column panel so the depth loop can load contiguous rows.
__arm_new("za") __arm_locally_streaming
int blas_sme2_dgemm_strided(size_t m, size_t n, size_t k, double alpha,
                            const double *a, const double *b, double beta,
                            double *c, double *scratch, double *bpbuf,
                            size_t lda, size_t ldb, size_t ldc, int ta, int tb, int pack_b) {
    if (svcntsd() != 8)
        return 0;
    const size_t mw = m / 16 * 16;
    const size_t nw = n / 32 * 32;
    if (nw == 0) {
        fringe(m, n, k, alpha, a, b, beta, c, scratch, bpbuf, lda, ldb, ldc, ta, tb);
        return 1;
    }
    const svbool_t all = svptrue_b64();
    const svcount_t vectors = svptrue_c64();
    pack_a_wide(mw, k, a, lda, ta, scratch);
    const int online_b = pack_b && !tb && alpha == 1. && beta == 0. && n >= 2048;
    for (size_t j = 0; j < nw; j += 32) {
        if (tb)
            pack_b_transposed(32, k, b + j * ldb, ldb, bpbuf);
        else if (pack_b && !online_b)
            for (size_t p = 0; p < k; ++p)
                __builtin_memcpy(bpbuf + p * 32, b + p * ldb + j, 32 * sizeof(double));
        for (size_t i = 0; i < mw; i += 16) {
            const int pack_now = online_b && i == 0;
            const int use_packed = (tb || pack_b) && !pack_now;
            const double *rhs = use_packed ? bpbuf : b + j;
            const size_t stride = use_packed ? 32 : ldb;
            const double *panel = scratch + i * k;
            const int prefetch = !use_packed && stride >= 1024 && k >= 1024;
            svzero_za();
            if (prefetch && !pack_now && !ta && alpha == 1. && beta == 0.) {
                accumulate_strided_overwrite(k, panel, rhs, stride);
            } else for (size_t p = 0; p < k; ++p) {
                // A strided panel can touch a new page on each depth step.
                // Start the next group of row loads ahead of the SME loop.
                if (prefetch && (p & 3) == 0 && k - p > 24)
                    for (size_t q = 16; q < 20; ++q) {
                        const double *next = rhs + (p + q) * stride;
                        __builtin_prefetch(next, 0, 2);
                        __builtin_prefetch(next + 16, 0, 2);
                    }
                const svfloat64x2_t av = svld1_f64_x2(vectors, panel + p * 16);
                const svfloat64_t av0 = svget2_f64(av, 0);
                const svfloat64_t av1 = svget2_f64(av, 1);
                const svfloat64x4_t bv = svld1_f64_x4(vectors, rhs + p * stride);
                const svfloat64_t b0 = svget4_f64(bv, 0);
                svmopa_za64_f64_m(0, all, all, av0, b0);
                svmopa_za64_f64_m(4, all, all, av1, b0);
                const svfloat64_t b1 = svget4_f64(bv, 1);
                svmopa_za64_f64_m(1, all, all, av0, b1);
                svmopa_za64_f64_m(5, all, all, av1, b1);
                const svfloat64_t b2 = svget4_f64(bv, 2);
                svmopa_za64_f64_m(2, all, all, av0, b2);
                svmopa_za64_f64_m(6, all, all, av1, b2);
                const svfloat64_t b3 = svget4_f64(bv, 3);
                svmopa_za64_f64_m(3, all, all, av0, b3);
                svmopa_za64_f64_m(7, all, all, av1, b3);
                if (pack_now)
                    svst1_f64_x4(vectors, bpbuf + p * 32, bv);
            }
            // The overwrite case can store ZA directly without reading C
            // or moving accumulators into vector registers to scale them.
            if (alpha == 1. && beta == 0.) {
                for (size_t r = 0; r < 8; ++r) {
                    double *dst = c + (i + r) * ldc + j;
                    double *bottom = dst + 8 * ldc;
                    svst1_hor_za64(0, r, all, dst);
                    svst1_hor_za64(1, r, all, dst + 8);
                    svst1_hor_za64(2, r, all, dst + 16);
                    svst1_hor_za64(3, r, all, dst + 24);
                    svst1_hor_za64(4, r, all, bottom);
                    svst1_hor_za64(5, r, all, bottom + 8);
                    svst1_hor_za64(6, r, all, bottom + 16);
                    svst1_hor_za64(7, r, all, bottom + 24);
                }
                continue;
            }
            for (size_t r = 0; r < 8; ++r) {
                double *dst = c + (i + r) * ldc + j;
#define WRITE(T) do { \
    double *out = dst + ((T) / 4) * 8 * ldc + ((T) % 4) * 8; \
    svfloat64_t z = svmul_n_f64_x(all, svread_hor_za64_f64_m(svundef_f64(), all, T, r), alpha); \
    if (beta != 0.) \
        z = svadd_f64_x(all, z, svmul_n_f64_x(all, svld1_f64(all, out), beta)); \
    svst1_f64(all, out, z); \
} while (0)
                WRITE(0); WRITE(1); WRITE(2); WRITE(3);
                WRITE(4); WRITE(5); WRITE(6); WRITE(7);
#undef WRITE
            }
        }
    }
    // The untransposed RHS tail can consume the packed full A tiles
    // before the bottom row fringe reuses their scratch.
    if (nw < n && mw != 0 && !tb) {
        narrow(mw, n - nw, k, alpha, a, b + nw, beta, c + nw,
               scratch, lda, ldb, ldc, ta, 1);
        if (mw < m)
            narrow(m - mw, n - nw, k, alpha, a + (ta ? mw : mw * lda),
                   b + nw, beta, c + mw * ldc + nw, scratch, lda, ldb, ldc, ta, 0);
    } else if (nw < n) {
        fringe(m, n - nw, k, alpha, a, b + (tb ? nw * ldb : nw), beta,
               c + nw, scratch, bpbuf, lda, ldb, ldc, ta, tb);
    }
    if (mw < m)
        fringe(m - mw, nw, k, alpha, a + (ta ? mw : mw * lda), b, beta,
               c + mw * ldc, scratch, bpbuf, lda, ldb, ldc, ta, tb);
    return 1;
}

// Transpose complete depth groups four ZA slices at a time. A partial
// panel uses the same depth-major layout with only its live rows.
static void pack_eight_rows(size_t rows, size_t k, size_t lda, const double *a,
                            double *panel) __arm_streaming __arm_inout("za") {
    const svbool_t live = svwhilelt_b64_u64(0, rows);
    for (size_t p = 0; p < k; p += 8) {
        const svbool_t depth = svwhilelt_b64_u64(p, k);
        for (size_t r = 0; r < rows; ++r)
            svld1_hor_za64(0, r, depth, a + r * lda + p);
        if (rows == 8) {
            svst1_f64_x4(svwhilelt_c64_u64(p * 8, k * 8, 4), panel + p * 8,
                         svread_ver_za64_f64_vg4(0, 0));
            if (p + 4 < k)
                svst1_f64_x4(svwhilelt_c64_u64((p + 4) * 8, k * 8, 4), panel + (p + 4) * 8,
                             svread_ver_za64_f64_vg4(0, 4));
        } else {
            for (size_t q = 0; q < 8 && p + q < k; ++q)
                svst1_ver_za64(0, q, live, panel + (p + q) * rows);
        }
    }
}

static inline __attribute__((always_inline))
void small_tile(const int tiles, size_t rows, size_t cols, size_t k,
                const double *a, const double *b, double *c, size_t ldb,
                size_t ldc) __arm_streaming __arm_inout("za") {
    const svbool_t live = svwhilelt_b64_u64(0, rows);
    const svbool_t all = svptrue_b64();
    const svcount_t left = svwhilelt_c64_u64(0, cols, 4);
    const svcount_t right = svwhilelt_c64_u64(32, cols, 4);
    const svbool_t first = svwhilelt_b64_u64(0, cols);
    const svbool_t fifth = svwhilelt_b64_u64(32, cols);
    svzero_za();
    size_t p = 0;
#define MOPA_STEP(ap, bp) do {                                               \
    if (tiles == 1) {                                                       \
        svmopa_za64_f64_m(0, live, all, ap, svld1_f64(first, bp));            \
    } else {                                                               \
        const svfloat64x4_t bv = svld1_f64_x4(left, bp);                      \
        svmopa_za64_f64_m(0, live, all, ap, svget4_f64(bv, 0));               \
        svmopa_za64_f64_m(1, live, all, ap, svget4_f64(bv, 1));               \
        svmopa_za64_f64_m(2, live, all, ap, svget4_f64(bv, 2));               \
        svmopa_za64_f64_m(3, live, all, ap, svget4_f64(bv, 3));               \
    }                                                                      \
    if (tiles == 5) {                                                       \
        svmopa_za64_f64_m(4, live, all, ap, svld1_f64(fifth, (bp) + 32));    \
    } else if (tiles == 8) {                                                \
        const svfloat64x4_t tail = svld1_f64_x4(right, (bp) + 32);            \
        svmopa_za64_f64_m(4, live, all, ap, svget4_f64(tail, 0));             \
        svmopa_za64_f64_m(5, live, all, ap, svget4_f64(tail, 1));             \
        svmopa_za64_f64_m(6, live, all, ap, svget4_f64(tail, 2));             \
        svmopa_za64_f64_m(7, live, all, ap, svget4_f64(tail, 3));             \
    }                                                                      \
} while (0)
    if (rows == 8) {
        const svcount_t four = svptrue_c64();
        for (; k - p >= 4; p += 4) {
            const svfloat64x4_t av = svld1_f64_x4(four, a + p * 8);
            const double *rhs = b + p * ldb;
            MOPA_STEP(svget4_f64(av, 0), rhs);
            MOPA_STEP(svget4_f64(av, 1), rhs + ldb);
            MOPA_STEP(svget4_f64(av, 2), rhs + 2 * ldb);
            MOPA_STEP(svget4_f64(av, 3), rhs + 3 * ldb);
        }
    }
    for (; p < k; ++p) {
        const svfloat64_t av = svld1_f64(live, a + p * rows);
        MOPA_STEP(av, b + p * ldb);
    }
#undef MOPA_STEP
    for (size_t r = 0; r < rows; ++r) {
        double *dst = c + r * ldc;
#define STORE(tile) do {                                                     \
    if (cols > (tile) * 8)                                                   \
        svst1_hor_za64(tile, r, svwhilelt_b64_u64((tile) * 8, cols),            \
                      dst + (tile) * 8);                                    \
} while (0)
        STORE(0);
        if (tiles >= 4) {
            STORE(1); STORE(2); STORE(3);
        }
        if (tiles >= 5)
            STORE(4);
        if (tiles == 8) {
            STORE(5); STORE(6); STORE(7);
        }
#undef STORE
    }
}

// The compact overwrite path needs one eight-row A panel. Complete
// 64-column blocks and shorter tails use different numbers of ZA tiles.
__arm_new("za") __arm_locally_streaming
int blas_rust_sme_dgemm_small(size_t m, size_t n, size_t k, const double *a,
                             const double *b, double *c, double *scratch,
                             size_t lda, size_t ldb, size_t ldc) {
    if (svcntsd() != 8)
        return 0;
    for (size_t i = 0; i < m; i += 8) {
        const size_t rows = m - i < 8 ? m - i : 8;
        pack_eight_rows(rows, k, lda, a + i * lda, scratch);
        for (size_t j = 0; j < n; j += 64) {
            const size_t cols = n - j < 64 ? n - j : 64;
            const double *rhs = b + j;
            double *dst = c + i * ldc + j;
            if (cols > 40)
                small_tile(8, rows, cols, k, scratch, rhs, dst, ldb, ldc);
            else if (cols > 32)
                small_tile(5, rows, cols, k, scratch, rhs, dst, ldb, ldc);
            else if (cols > 8)
                small_tile(4, rows, cols, k, scratch, rhs, dst, ldb, ldc);
            else
                small_tile(1, rows, cols, k, scratch, rhs, dst, ldb, ldc);
        }
    }
    return 1;
}
