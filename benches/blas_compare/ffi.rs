use std::ffi::c_char;

pub(super) const ROW_MAJOR: i32 = 101;
pub(super) const NO_TRANS: i32 = 111;

#[link(name = "openblas")]
extern "C" {
    pub(super) fn openblas_set_num_threads(threads: i32);
    pub(super) fn openblas_get_config() -> *const c_char;
    pub(super) fn openblas_get_corename() -> *const c_char;
    pub(super) fn openblas_get_num_threads() -> i32;
    pub(super) fn cblas_sgemm(
        layout: i32,
        op_a: i32,
        op_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    pub(super) fn cblas_dgemm(
        layout: i32,
        op_a: i32,
        op_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}
