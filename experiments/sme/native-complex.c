#include <arm_sme.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>
#include <time.h>
static int feature(const char *n) {
  int flag = 0;
  size_t len = sizeof(flag);
  return sysctlbyname(n, &flag, &len, 0, 0) == 0 && flag;
}
static double now(void) {
  return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-3;
}
static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
extern void openblas_set_num_threads(int);

extern void cblas_cgemm(int, int, int, int, int, int, const void *,
                        const void *, int, const void *, int, const void *,
                        void *, int);
__arm_new("za") __arm_locally_streaming static void complex_32(
    size_t m, size_t n, size_t k, const float *ar, const float *ai,
    const float *b, float *c) {
  const size_t l = svcntsw();
  for (size_t i = 0; i < m; i += l)
    for (size_t j = 0; j < n; j += l) {
      const svbool_t rows = svwhilelt_b32_u64(i, m);
      const svbool_t pg = svwhilelt_b32_u64(j, n);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const svfloat32_t r = svld1_f32(rows, ar + p * m + i),
                          u = svld1_f32(rows, ai + p * m + i);
        const svfloat32x2_t pairs = svld2_f32(pg, b + 2 * (p * n + j));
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
}
static void pack_32(size_t m, size_t k, const float *a, float *ar, float *ai) {
  for (size_t p = 0; p < k; ++p)
    for (size_t i = 0; i < m; ++i) {
      ar[p * m + i] = a[2 * (i * k + p)];
      ai[p * m + i] = a[2 * (i * k + p) + 1];
    }
}
static void bench_32(int m, int n, int k) {
  const size_t ae = (size_t)m * k, be = (size_t)k * n, e = (size_t)m * n;
  float *a = calloc(2 * ae, sizeof(*a)), *b = calloc(2 * be, sizeof(*b));
  float *ar = calloc(ae, sizeof(*ar)), *ai = calloc(ae, sizeof(*ai));
  float *c = calloc(2 * e, sizeof(*c)), *ref = calloc(2 * e, sizeof(*ref));
  assert(a && b && ar && ai && c && ref);
  for (size_t i = 0; i < 2 * ae; ++i)
    a[i] = ((int)(i % 29) - 14) * 0.03125;
  for (size_t i = 0; i < 2 * be; ++i)
    b[i] = ((int)(i % 19) - 9) * 0.03125;
  const float one[2] = {1, 0}, zero[2] = {0, 0};
  cblas_cgemm(101, 111, 111, m, n, k, one, a, k, b, n, zero, ref, n);
  pack_32(m, k, a, ar, ai);
  complex_32(m, n, k, ar, ai, b, c);
  for (size_t i = 0; i < 2 * e; ++i)
    assert(fabs(c[i] - ref[i]) < 1e-4);
  double ts[3][6];
  for (int r = 0; r < 6; ++r)
    for (int j = 0; j < 3; ++j) {
      int pass = (r + j) % 3;
      double start = now();
      int count = 0;
      do {
        if (pass == 2)
          cblas_cgemm(101, 111, 111, m, n, k, one, a, k, b, n, zero, c, n);
        else {
          if (pass == 0)
            pack_32(m, k, a, ar, ai);
          complex_32(m, n, k, ar, ai, b, c);
        }
        ++count;
      } while (now() - start < 40000);
      ts[pass][r] = (now() - start) / count;
    }
  for (int pass = 0; pass < 3; ++pass)
    qsort(ts[pass], 6, sizeof(double), cmp);
  printf("c,%d,%d,%d,%.3f,%.3f,%.3f\n", m, n, k, ts[0][3], ts[1][3], ts[2][3]);
  free(a);
  free(b);
  free(ar);
  free(ai);
  free(c);
  free(ref);
}

extern void cblas_zgemm(int, int, int, int, int, int, const void *,
                        const void *, int, const void *, int, const void *,
                        void *, int);
__arm_new("za") __arm_locally_streaming static void complex_64(
    size_t m, size_t n, size_t k, const double *ar, const double *ai,
    const double *b, double *c) {
  const size_t l = svcntsd();
  for (size_t i = 0; i < m; i += l)
    for (size_t j = 0; j < n; j += l) {
      const svbool_t rows = svwhilelt_b64_u64(i, m);
      const svbool_t pg = svwhilelt_b64_u64(j, n);
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const svfloat64_t r = svld1_f64(rows, ar + p * m + i),
                          u = svld1_f64(rows, ai + p * m + i);
        const svfloat64x2_t pairs = svld2_f64(pg, b + 2 * (p * n + j));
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
}
static void pack_64(size_t m, size_t k, const double *a, double *ar,
                    double *ai) {
  for (size_t p = 0; p < k; ++p)
    for (size_t i = 0; i < m; ++i) {
      ar[p * m + i] = a[2 * (i * k + p)];
      ai[p * m + i] = a[2 * (i * k + p) + 1];
    }
}
static void bench_64(int m, int n, int k) {
  const size_t ae = (size_t)m * k, be = (size_t)k * n, e = (size_t)m * n;
  double *a = calloc(2 * ae, sizeof(*a)), *b = calloc(2 * be, sizeof(*b));
  double *ar = calloc(ae, sizeof(*ar)), *ai = calloc(ae, sizeof(*ai));
  double *c = calloc(2 * e, sizeof(*c)), *ref = calloc(2 * e, sizeof(*ref));
  assert(a && b && ar && ai && c && ref);
  for (size_t i = 0; i < 2 * ae; ++i)
    a[i] = ((int)(i % 29) - 14) * 0.03125;
  for (size_t i = 0; i < 2 * be; ++i)
    b[i] = ((int)(i % 19) - 9) * 0.03125;
  const double one[2] = {1, 0}, zero[2] = {0, 0};
  cblas_zgemm(101, 111, 111, m, n, k, one, a, k, b, n, zero, ref, n);
  pack_64(m, k, a, ar, ai);
  complex_64(m, n, k, ar, ai, b, c);
  for (size_t i = 0; i < 2 * e; ++i)
    assert(fabs(c[i] - ref[i]) < 1e-4);
  double ts[3][6];
  for (int r = 0; r < 6; ++r)
    for (int j = 0; j < 3; ++j) {
      int pass = (r + j) % 3;
      double start = now();
      int count = 0;
      do {
        if (pass == 2)
          cblas_zgemm(101, 111, 111, m, n, k, one, a, k, b, n, zero, c, n);
        else {
          if (pass == 0)
            pack_64(m, k, a, ar, ai);
          complex_64(m, n, k, ar, ai, b, c);
        }
        ++count;
      } while (now() - start < 40000);
      ts[pass][r] = (now() - start) / count;
    }
  for (int pass = 0; pass < 3; ++pass)
    qsort(ts[pass], 6, sizeof(double), cmp);
  printf("z,%d,%d,%d,%.3f,%.3f,%.3f\n", m, n, k, ts[0][3], ts[1][3], ts[2][3]);
  free(a);
  free(b);
  free(ar);
  free(ai);
  free(c);
  free(ref);
}
int main(void) {
  if (!feature("hw.optional.arm.FEAT_SME2") ||
      !feature("hw.optional.arm.FEAT_SME_F64F64"))
    return 2;
  openblas_set_num_threads(1);
  puts("precision,m,n,k,pack+kernel_us,prepacked_us,OpenBLAS_us");
  const int shapes[][3] = {{32, 32, 32},    {127, 129, 65},  {128, 128, 128},
                           {256, 256, 256}, {512, 512, 512}, {65, 131, 259}};
  for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
    bench_32(shapes[i][0], shapes[i][1], shapes[i][2]);
    bench_64(shapes[i][0], shapes[i][1], shapes[i][2]);
  }
}
