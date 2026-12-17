#include <arm_sme.h>
#include <stdbool.h>
#include <stddef.h>

// A uses split depth-major panels and B uses interleaved column panels.
// Rank-k reads both operands from A and skips tiles outside the triangle.
// The caller masks diagonal tiles when scaling the interleaved product.
// Input magnitudes are bounded so the four accumulators can be combined.
static inline __attribute__((always_inline)) int cgemm_split(
    size_t m, size_t n, size_t k, const float *ar, const float *ai,
    const float *b, float *c, bool rank_k, bool upper, bool adjoint,
    size_t start)
    __arm_streaming __arm_inout("za") {
  const size_t l = 16;
  if (svcntsw() != l)
    return 0;
  for (size_t j = start; j < n; j += l)
    for (size_t i = 0; i < m; i += l) {
      const size_t h = m - i < l ? m - i : l;
      const size_t w = n - j < l ? n - j : l;
      if (rank_k && (upper ? i >= j + w : j >= i + h))
        continue;
      const svbool_t rows = svwhilelt_b32_u64(i, m);
      const svbool_t pg = svwhilelt_b32_u64(j, n);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const svfloat32_t r = svld1_f32(rows, ar + i * k + p * h),
                          u = svld1_f32(rows, ai + i * k + p * h);
        svfloat32_t br, bi;
        if (!rank_k) {
          const svfloat32x2_t pairs = svld2_f32(pg, b + 2 * (j * k + p * w));
          br = svget2_f32(pairs, 0);
          bi = svget2_f32(pairs, 1);
        } else {
          br = svld1_f32(pg, ar + j * k + p * w);
          bi = svld1_f32(pg, ai + j * k + p * w);
          if (adjoint)
            bi = svneg_f32_x(pg, bi);
        }
        svmopa_za32_f32_m(0, rows, pg, r, br);
        svmopa_za32_f32_m(1, rows, pg, u, bi);
        svmopa_za32_f32_m(2, rows, pg, r, bi);
        svmopa_za32_f32_m(3, rows, pg, u, br);
      }
      for (size_t r = 0; r < l && i + r < m; ++r) {
        const svfloat32_t re =
            svsub_f32_x(pg, svread_hor_za32_f32_m(svundef_f32(), pg, 0, r),
                        svread_hor_za32_f32_m(svundef_f32(), pg, 1, r));
        const svfloat32_t im =
            svadd_f32_x(pg, svread_hor_za32_f32_m(svundef_f32(), pg, 2, r),
                        svread_hor_za32_f32_m(svundef_f32(), pg, 3, r));
        svst2_f32(pg, c + 2 * ((i + r) * n + j), svcreate2_f32(re, im));
      }
    }
  return 1;
}

__arm_new("za") __arm_locally_streaming int blas_rust_cgemm_split(
    size_t m, size_t n, size_t k, const float *ar, const float *ai,
    const float *b, float *c) {
  const size_t lanes = 16;
  if (svcntsw() != lanes)
    return 0;
  const svbool_t all = svptrue_b32();
  // Add and subtract directly into the real and imaginary tiles. This
  // leaves room for two RHS panels and shares each left operand load.
  for (size_t j = 0; j + 2 * lanes <= n; j += 2 * lanes) {
    const float *left = b + 2 * j * k;
    const float *right = left + 2 * lanes * k;
    for (size_t i = 0; i < m; i += lanes) {
      const size_t h = m - i < lanes ? m - i : lanes;
      const svbool_t rows = svwhilelt_b32_u64(0, h);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const size_t offset = i * k + p * h;
        const svfloat32_t x = svld1_f32(rows, ar + offset);
        const svfloat32_t y = svld1_f32(rows, ai + offset);
        const svfloat32x2_t b0 = svld2_f32(all, left + 2 * p * lanes);
        const svfloat32x2_t b1 = svld2_f32(all, right + 2 * p * lanes);
#define COMPLEX32(TILE, B) do {                                               \
          const svfloat32_t br = svget2_f32(B, 0), bi = svget2_f32(B, 1);       \
          svmopa_za32_f32_m(TILE, rows, all, x, br);                           \
          svmops_za32_f32_m(TILE, rows, all, y, bi);                           \
          svmopa_za32_f32_m(TILE + 1, rows, all, x, bi);                       \
          svmopa_za32_f32_m(TILE + 1, rows, all, y, br);                       \
        } while (0)
        COMPLEX32(0, b0);
        COMPLEX32(2, b1);
#undef COMPLEX32
      }
      for (size_t r = 0; r < h; ++r) {
        float *dst = c + 2 * ((i + r) * n + j);
#define STORE32(TILE, DST) do {                                               \
          const svfloat32_t re =                                              \
              svread_hor_za32_f32_m(svundef_f32(), all, TILE, r);               \
          const svfloat32_t im =                                              \
              svread_hor_za32_f32_m(svundef_f32(), all, TILE + 1, r);           \
          svst2_f32(all, DST, svcreate2_f32(re, im));                           \
        } while (0)
        STORE32(0, dst);
        STORE32(2, dst + 2 * lanes);
#undef STORE32
      }
    }
  }
  // The old one-panel kernel handles the final one or two column tiles.
  const size_t end = n / (2 * lanes) * (2 * lanes);
  return cgemm_split(m, n, k, ar, ai, b, c, false, false, false, end);
}

__arm_new("za") __arm_locally_streaming int blas_rust_c_rank_k_split(
    size_t n, size_t k, const float *ar, const float *ai, float *c, bool upper,
    bool adjoint) {
  return cgemm_split(n, n, k, ar, ai, NULL, c, true, upper, adjoint, 0);
}

__arm_new("za") __arm_locally_streaming int blas_rust_zgemm_split(
    size_t m, size_t n, size_t k, const double *ar, const double *ai,
    const double *b, double *c) {
  const size_t l = 8;
  if (svcntsd() != l)
    return 0;
  for (size_t j = 0; j < n; j += l)
    for (size_t i = 0; i < m; i += l) {
      const size_t h = m - i < l ? m - i : l;
      const size_t w = n - j < l ? n - j : l;
      const svbool_t rows = svwhilelt_b64_u64(i, m);
      const svbool_t pg = svwhilelt_b64_u64(j, n);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const svfloat64_t r = svld1_f64(rows, ar + i * k + p * h),
                          u = svld1_f64(rows, ai + i * k + p * h);
        const svfloat64x2_t pairs = svld2_f64(pg, b + 2 * (j * k + p * w));
        const svfloat64_t v = svget2_f64(pairs, 0), w = svget2_f64(pairs, 1);
        svmopa_za64_f64_m(0, rows, pg, r, v);
        svmopa_za64_f64_m(1, rows, pg, u, w);
        svmopa_za64_f64_m(2, rows, pg, r, w);
        svmopa_za64_f64_m(3, rows, pg, u, v);
      }
      for (size_t r = 0; r < l && i + r < m; ++r) {
        const svfloat64_t re =
            svsub_f64_x(pg, svread_hor_za64_f64_m(svundef_f64(), pg, 0, r),
                        svread_hor_za64_f64_m(svundef_f64(), pg, 1, r));
        const svfloat64_t im =
            svadd_f64_x(pg, svread_hor_za64_f64_m(svundef_f64(), pg, 2, r),
                        svread_hor_za64_f64_m(svundef_f64(), pg, 3, r));
        svst2_f64(pg, c + 2 * ((i + r) * n + j), svcreate2_f64(re, im));
      }
    }
  return 1;
}

// Wide A panels have up to sixteen rows per depth. Share each RHS load
// between the two halves and keep all eight FP64 accumulator tiles live.
static inline __attribute__((always_inline)) int zgemm_wide_split(
    size_t m, size_t n, size_t k, const double *ar, const double *ai,
    const double *b, double *c, bool rank_k, bool upper, bool adjoint,
    size_t start)
    __arm_streaming __arm_inout("za") {
  const size_t lanes = 8;
  if (svcntsd() != lanes)
    return 0;
  for (size_t j = start; j < n; j += lanes) {
    const size_t cols = n - j < lanes ? n - j : lanes;
    const svbool_t columns = svwhilelt_b64_u64(j, n);
    const size_t panel = j / (2 * lanes) * (2 * lanes);
    const size_t panel_rows = n - panel < 2 * lanes ? n - panel : 2 * lanes;
    for (size_t i = 0; i < m; i += 2 * lanes) {
      const size_t rows = m - i < 2 * lanes ? m - i : 2 * lanes;
      if (rank_k && (upper ? i >= j + cols : j >= i + rows))
        continue;
      const svbool_t top = svwhilelt_b64_u64(0, rows);
      const svbool_t bottom = svwhilelt_b64_u64(lanes, rows);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const double *re = ar + i * k + p * rows;
        const double *im = ai + i * k + p * rows;
        svfloat64_t br, bi;
        if (!rank_k) {
          const svfloat64x2_t pairs = svld2_f64(columns, b + 2 * (j * k + p * cols));
          br = svget2_f64(pairs, 0);
          bi = svget2_f64(pairs, 1);
        } else {
          const size_t offset = panel * k + p * panel_rows + j - panel;
          br = svld1_f64(columns, ar + offset);
          bi = svld1_f64(columns, ai + offset);
          if (adjoint)
            bi = svneg_f64_x(columns, bi);
        }
        const svfloat64_t ar0 = svld1_f64(top, re);
        const svfloat64_t ai0 = svld1_f64(top, im);
        svmopa_za64_f64_m(0, top, columns, ar0, br);
        svmopa_za64_f64_m(1, top, columns, ai0, bi);
        svmopa_za64_f64_m(2, top, columns, ar0, bi);
        svmopa_za64_f64_m(3, top, columns, ai0, br);
        if (rows > lanes) {
          const svfloat64_t ar1 = svld1_f64(bottom, re + lanes);
          const svfloat64_t ai1 = svld1_f64(bottom, im + lanes);
          svmopa_za64_f64_m(4, bottom, columns, ar1, br);
          svmopa_za64_f64_m(5, bottom, columns, ai1, bi);
          svmopa_za64_f64_m(6, bottom, columns, ar1, bi);
          svmopa_za64_f64_m(7, bottom, columns, ai1, br);
        }
      }
#define STORE_COMPLEX(RR, II, RI, IR, ROW, LANE) do {                          \
    const svfloat64_t re = svsub_f64_x(columns,                               \
        svread_hor_za64_f64_m(svundef_f64(), columns, RR, LANE),                \
        svread_hor_za64_f64_m(svundef_f64(), columns, II, LANE));               \
    const svfloat64_t im = svadd_f64_x(columns,                               \
        svread_hor_za64_f64_m(svundef_f64(), columns, RI, LANE),                \
        svread_hor_za64_f64_m(svundef_f64(), columns, IR, LANE));               \
    svst2_f64(columns, c + 2 * ((i + (ROW)) * n + j), svcreate2_f64(re, im));  \
  } while (0)
      for (size_t r = 0; r < lanes && r < rows; ++r)
        STORE_COMPLEX(0, 1, 2, 3, r, r);
      for (size_t r = lanes; r < rows; ++r)
        STORE_COMPLEX(4, 5, 6, 7, r, r - lanes);
#undef STORE_COMPLEX
    }
  }
  return 1;
}

__arm_new("za") __arm_locally_streaming int blas_rust_zgemm_wide_split(
    size_t m, size_t n, size_t k, const double *ar, const double *ai,
    const double *b, double *c) {
  const size_t lanes = 8;
  if (svcntsd() != lanes)
    return 0;
  const svbool_t all = svptrue_b64();
  // Use two row panels and two column panels in eight ZA tiles.
  for (size_t j = 0; j + 2 * lanes <= n; j += 2 * lanes) {
    const double *left = b + 2 * j * k;
    const double *right = left + 2 * lanes * k;
    for (size_t i = 0; i < m; i += 2 * lanes) {
      const size_t h = m - i < 2 * lanes ? m - i : 2 * lanes;
      const svbool_t top = svwhilelt_b64_u64(0, h);
      const svbool_t bottom = svwhilelt_b64_u64(lanes, h);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const size_t offset = i * k + p * h;
        const svfloat64x2_t b0 = svld2_f64(all, left + 2 * p * lanes);
        const svfloat64x2_t b1 = svld2_f64(all, right + 2 * p * lanes);
        const svfloat64_t x0 = svld1_f64(top, ar + offset);
        const svfloat64_t y0 = svld1_f64(top, ai + offset);
#define COMPLEX64(TILE, ROWS, X, Y, B) do {                                    \
          const svfloat64_t br = svget2_f64(B, 0), bi = svget2_f64(B, 1);       \
          svmopa_za64_f64_m(TILE, ROWS, all, X, br);                           \
          svmops_za64_f64_m(TILE, ROWS, all, Y, bi);                           \
          svmopa_za64_f64_m(TILE + 1, ROWS, all, X, bi);                       \
          svmopa_za64_f64_m(TILE + 1, ROWS, all, Y, br);                       \
        } while (0)
        COMPLEX64(0, top, x0, y0, b0);
        COMPLEX64(2, top, x0, y0, b1);
        if (h > lanes) {
          const svfloat64_t x1 = svld1_f64(bottom, ar + offset + lanes);
          const svfloat64_t y1 = svld1_f64(bottom, ai + offset + lanes);
          COMPLEX64(4, bottom, x1, y1, b0);
          COMPLEX64(6, bottom, x1, y1, b1);
        }
#undef COMPLEX64
      }
#define STORE64(TILE, DST, ROW) do {                                         \
        const svfloat64_t re =                                                \
            svread_hor_za64_f64_m(svundef_f64(), all, TILE, ROW);               \
        const svfloat64_t im =                                                \
            svread_hor_za64_f64_m(svundef_f64(), all, TILE + 1, ROW);           \
        svst2_f64(all, DST, svcreate2_f64(re, im));                             \
      } while (0)
      for (size_t r = 0; r < lanes && r < h; ++r) {
        double *dst = c + 2 * ((i + r) * n + j);
        STORE64(0, dst, r);
        STORE64(2, dst + 2 * lanes, r);
      }
      for (size_t r = lanes; r < h; ++r) {
        double *dst = c + 2 * ((i + r) * n + j);
        STORE64(4, dst, r - lanes);
        STORE64(6, dst + 2 * lanes, r - lanes);
      }
#undef STORE64
    }
  }
  const size_t end = n / (2 * lanes) * (2 * lanes);
  return zgemm_wide_split(m, n, k, ar, ai, b, c, false, false, false, end);
}

__arm_new("za") __arm_locally_streaming int blas_rust_z_rank_k_split(
    size_t n, size_t k, const double *ar, const double *ai, double *c, bool upper,
    bool adjoint) {
  return zgemm_wide_split(n, n, k, ar, ai, NULL, c, true, upper, adjoint, 0);
}
