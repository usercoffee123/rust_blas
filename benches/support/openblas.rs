#[link(name = "openblas")]
extern "C" {
    fn cblas_daxpy(n: i32, alpha: f64, x: *const f64, inc_x: i32, y: *mut f64, inc_y: i32);
    fn cblas_ddot(n: i32, x: *const f64, inc_x: i32, y: *const f64, inc_y: i32) -> f64;
    fn cblas_dasum(n: i32, x: *const f64, inc_x: i32) -> f64;
    fn cblas_dnrm2(n: i32, x: *const f64, inc_x: i32) -> f64;
    fn openblas_set_num_threads(num_threads: i32);
}

pub(super) fn set_num_threads(num_threads: i32) {
    // SAFETY: OpenBLAS accepts any positive thread count; the benchmark uses 1.
    unsafe { openblas_set_num_threads(num_threads) }
}

pub(super) fn axpy(n: i32, alpha: f64, x: &[f64], y: &mut [f64]) {
    // SAFETY: the CBLAS calls access `n` contiguous elements; the benchmark
    // creates both slices with exactly that length and keeps them alive.
    unsafe { cblas_daxpy(n, alpha, x.as_ptr(), 1, y.as_mut_ptr(), 1) }
}

pub(super) fn dot(n: i32, x: &[f64], y: &[f64]) -> f64 {
    // SAFETY: both slices contain `n` contiguous elements and remain alive.
    unsafe { cblas_ddot(n, x.as_ptr(), 1, y.as_ptr(), 1) }
}

pub(super) fn asum(n: i32, x: &[f64]) -> f64 {
    // SAFETY: the slice contains `n` contiguous elements and remains alive.
    unsafe { cblas_dasum(n, x.as_ptr(), 1) }
}

pub(super) fn nrm2(n: i32, x: &[f64]) -> f64 {
    // SAFETY: the slice contains `n` contiguous elements and remains alive.
    unsafe { cblas_dnrm2(n, x.as_ptr(), 1) }
}
