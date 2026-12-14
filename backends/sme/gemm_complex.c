#include <arm_sme.h>
#include <stddef.h>

// A uses split real and imaginary depth-major panels. B uses packed
// column panels of interleaved pairs. C uses row-major pairs. The caller bounds the input magnitudes so
// the four real accumulators can be combined without spurious overflow.
__arm_new("za") __arm_locally_streaming int blas_rust_cgemm_split(
    size_t m, size_t n, size_t k, const float *ar, const float *ai,
    const float *b, float *c) {
  const size_t l = 16;
  if (svcntsw() != l)
    return 0;
  for (size_t j = 0; j < n; j += l)
    for (size_t i = 0; i < m; i += l) {
      const size_t h = m - i < l ? m - i : l;
      const size_t w = n - j < l ? n - j : l;
      const svbool_t rows = svwhilelt_b32_u64(i, m);
      const svbool_t pg = svwhilelt_b32_u64(j, n);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const svfloat32_t r = svld1_f32(rows, ar + i * k + p * h),
                          u = svld1_f32(rows, ai + i * k + p * h);
        const svfloat32x2_t pairs = svld2_f32(pg, b + 2 * (j * k + p * w));
        const svfloat32_t v = svget2_f32(pairs, 0), w = svget2_f32(pairs, 1);
        svmopa_za32_f32_m(0, rows, pg, r, v);
        svmopa_za32_f32_m(1, rows, pg, u, w);
        svmopa_za32_f32_m(2, rows, pg, r, w);
        svmopa_za32_f32_m(3, rows, pg, u, v);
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
__arm_new("za") __arm_locally_streaming int blas_rust_zgemm_wide_split(
    size_t m, size_t n, size_t k, const double *ar, const double *ai,
    const double *b, double *c) {
  const size_t lanes = 8;
  if (svcntsd() != lanes)
    return 0;
  for (size_t j = 0; j < n; j += lanes) {
    const size_t cols = n - j < lanes ? n - j : lanes;
    const svbool_t columns = svwhilelt_b64_u64(j, n);
    for (size_t i = 0; i < m; i += 2 * lanes) {
      const size_t rows = m - i < 2 * lanes ? m - i : 2 * lanes;
      const svbool_t top = svwhilelt_b64_u64(0, rows);
      const svbool_t bottom = svwhilelt_b64_u64(lanes, rows);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const double *re = ar + i * k + p * rows;
        const double *im = ai + i * k + p * rows;
        const svfloat64x2_t pairs = svld2_f64(columns, b + 2 * (j * k + p * cols));
        const svfloat64_t br = svget2_f64(pairs, 0);
        const svfloat64_t bi = svget2_f64(pairs, 1);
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
