#![allow(dead_code)]
use blas_rust::{Complex32, Complex64};

pub const ROW_MAJOR: i32 = 101;
pub const NO_TRANS: i32 = 111;
pub const TRANS: i32 = 112;
pub const CONJ_TRANS: i32 = 113;
pub const UPPER: i32 = 121;
pub const LOWER: i32 = 122;
pub const NON_UNIT: i32 = 131;
pub const UNIT: i32 = 132;
pub const LEFT: i32 = 141;
pub const RIGHT: i32 = 142;

#[cfg_attr(feature = "openblas-bench", link(name = "openblas"))]
extern "C" {
    #[cfg(feature = "openblas-bench")]
    pub fn openblas_set_num_threads(threads: i32);
    #[cfg(feature = "openblas-bench")]
    pub fn openblas_get_config() -> *const std::ffi::c_char;
    pub fn cblas_sgemm(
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
    pub fn cblas_dgemm(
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
    pub fn cblas_cgemm(
        layout: i32,
        op_a: i32,
        op_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const Complex32,
        a: *const Complex32,
        lda: i32,
        b: *const Complex32,
        ldb: i32,
        beta: *const Complex32,
        c: *mut Complex32,
        ldc: i32,
    );
    pub fn cblas_zgemm(
        layout: i32,
        op_a: i32,
        op_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        b: *const Complex64,
        ldb: i32,
        beta: *const Complex64,
        c: *mut Complex64,
        ldc: i32,
    );
    pub fn cblas_dsymm(
        layout: i32,
        side: i32,
        uplo: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
    pub fn cblas_zhemm(
        layout: i32,
        side: i32,
        uplo: i32,
        m: i32,
        n: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        b: *const Complex64,
        ldb: i32,
        beta: *const Complex64,
        c: *mut Complex64,
        ldc: i32,
    );
    pub fn cblas_dsyrk(
        layout: i32,
        uplo: i32,
        op: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
    pub fn cblas_dsyr2k(
        layout: i32,
        uplo: i32,
        op: i32,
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
    pub fn cblas_zherk(
        layout: i32,
        uplo: i32,
        op: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const Complex64,
        lda: i32,
        beta: f64,
        c: *mut Complex64,
        ldc: i32,
    );
    pub fn cblas_zher2k(
        layout: i32,
        uplo: i32,
        op: i32,
        n: i32,
        k: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        b: *const Complex64,
        ldb: i32,
        beta: f64,
        c: *mut Complex64,
        ldc: i32,
    );
    pub fn cblas_dtrmm(
        layout: i32,
        side: i32,
        uplo: i32,
        op: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
    );
    pub fn cblas_ztrmm(
        layout: i32,
        side: i32,
        uplo: i32,
        op: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        b: *mut Complex64,
        ldb: i32,
    );
    pub fn cblas_dtrsm(
        layout: i32,
        side: i32,
        uplo: i32,
        op: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
    );
    pub fn cblas_ztrsm(
        layout: i32,
        side: i32,
        uplo: i32,
        op: i32,
        diag: i32,
        m: i32,
        n: i32,
        alpha: *const Complex64,
        a: *const Complex64,
        lda: i32,
        b: *mut Complex64,
        ldb: i32,
    );
}
