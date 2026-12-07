#include <arm_sme.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
extern void openblas_set_num_threads(int);
extern void cblas_dtrmm(int, int, int, int, int, int, int, double,
                        const double *, int, double *, int);
extern void cblas_dtrsm(int, int, int, int, int, int, int, double,
                        const double *, int, double *, int);

__arm_new("za") __arm_locally_streaming static void update(
    size_t m, size_t n, size_t k, const double *at, const double *b, double *c,
    size_t stride, int subtract) {
  const svbool_t pg = svptrue_b64();
  for (size_t i = 0; i < m; i += 8)
    for (size_t j = 0; j < n; j += 32) {
      svzero_za();
      for (size_t p = 0; p < k; ++p) {
        const svfloat64_t a = svld1_f64(pg, at + p * stride + i);
        const double *row = b + p * n + j;
        svmopa_za64_f64_m(0, pg, pg, a, svld1_f64(pg, row));
        svmopa_za64_f64_m(1, pg, pg, a, svld1_f64(pg, row + 8));
        svmopa_za64_f64_m(2, pg, pg, a, svld1_f64(pg, row + 16));
        svmopa_za64_f64_m(3, pg, pg, a, svld1_f64(pg, row + 24));
      }
#define STORE(t)                                                               \
  do {                                                                         \
    double *dst = c + (i + r) * n + j + 8 * (t);                               \
    const svfloat64_t old = svld1_f64(pg, dst);                                \
    const svfloat64_t v = svread_hor_za64_f64_m(svundef_f64(), pg, (t), r);    \
    svst1_f64(pg, dst,                                                         \
              subtract ? svsub_f64_x(pg, old, v) : svadd_f64_x(pg, old, v));   \
  } while (0)
      for (size_t r = 0; r < 8; ++r) {
        STORE(0);
        STORE(1);
        STORE(2);
        STORE(3);
      }
#undef STORE
    }
}

static void tri(size_t n, const double *a, double *at, double *b, int solve) {
  const size_t block = 32;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i; j < n; ++j)
      at[j * n + i] = a[i * n + j];
  if (solve) {
    for (size_t end = n; end > 0; end -= block) {
      const size_t first = end - block;
      for (size_t i = end; i-- > first;) {
        for (size_t p = i + 1; p < end; ++p)
          for (size_t j = 0; j < n; ++j)
            b[i * n + j] -= a[i * n + p] * b[p * n + j];
        for (size_t j = 0; j < n; ++j)
          b[i * n + j] /= a[i * n + i];
      }
      if (first)
        update(first, n, block, at + first * n, b + first * n, b, n, 1);
    }
  } else {
    for (size_t first = 0; first < n; first += block) {
      const size_t end = first + block;
      for (size_t i = first; i < end; ++i) {
        for (size_t j = 0; j < n; ++j)
          b[i * n + j] *= a[i * n + i];
        for (size_t p = i + 1; p < end; ++p)
          for (size_t j = 0; j < n; ++j)
            b[i * n + j] += a[i * n + p] * b[p * n + j];
      }
      if (end < n)
        update(block, n, n - end, at + end * n + first, b + end * n,
               b + first * n, n, 0);
    }
  }
}
static double now(void) {
  return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000.;
}
static int cmp(const void *l, const void *r) {
  return (*(const double *)l > *(const double *)r) -
         (*(const double *)l < *(const double *)r);
}
static void bench(int n, int solve) {
  size_t cells = (size_t)n * n, bytes = cells * sizeof(double);
  double *a = malloc(bytes), *at = malloc(bytes), *init = malloc(bytes),
         *b = malloc(bytes), *ref = malloc(bytes);
  assert(a && at && init && b && ref);
  for (size_t i = 0; i < cells; ++i) {
    a[i] =
        i / n == i % n ? 2. : (i % n > i / n ? (double)(i % 17) / 512. : NAN);
    init[i] = (double)(i % 11) / 16.;
  }
  void (*oracle)(int, int, int, int, int, int, int, double, const double *, int,
                 double *, int) = solve ? cblas_dtrsm : cblas_dtrmm;
  memcpy(b, init, bytes);
  memcpy(ref, init, bytes);
  tri(n, a, at, b, solve);
  oracle(101, 141, 121, 111, 131, n, n, 1., a, n, ref, n);
  for (size_t i = 0; i < cells; ++i)
    assert(fabs(b[i] - ref[i]) < 1e-10);
  double ms[2][6];
  for (int r = 0; r < 6; ++r)
    for (int s = 0; s < 2; ++s) {
      int which = (r + s) % 2;
      double t = now();
      int count = 0;
      do {
        memcpy(b, init, bytes);
        if (which)
          oracle(101, 141, 121, 111, 131, n, n, 1., a, n, b, n);
        else
          tri(n, a, at, b, solve);
        ++count;
      } while (now() - t < 40000.);
      ms[which][r] = (now() - t) / count;
    }
  for (int which = 0; which < 2; ++which)
    qsort(ms[which], 6, sizeof(double), cmp);
  printf("%s,%d,%.3f,%.3f\n", solve ? "trsm" : "trmm", n, ms[0][3], ms[1][3]);
  free(a);
  free(at);
  free(init);
  free(b);
  free(ref);
}
int main(void) {
  int flag = 0;
  size_t len = sizeof(flag);
  if (sysctlbyname("hw.optional.arm.FEAT_SME_F64F64", &flag, &len, 0, 0) ||
      !flag)
    return 2;
  if (svcntsd() != 8)
    return 2;
  openblas_set_num_threads(1);
  puts("operation,n,native_us,OpenBLAS_us");
  for (int n = 32; n <= 512; n *= 2) {
    bench(n, 0);
    bench(n, 1);
  }
}
