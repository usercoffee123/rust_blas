use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;

macro_rules! lapacke_fn {
    ($lib:expr, $name:literal, $($arg:ty),+ $(,)?) => {{
        let address = $lib.symbol($name);
        // LAPACKE is loaded from the same LP64 OpenBLAS image as CBLAS.
        unsafe { std::mem::transmute::<_, unsafe extern "C" fn($($arg),+) -> i32>(address) }
    }};
}

pub(super) use lapacke_fn;

macro_rules! binding {
    ($method:ident, $name:literal, $($arg:ty),+ $(,)?) => {
        pub(super) fn $method(&self) -> unsafe extern "C" fn($($arg),+) -> i32 {
            lapacke_fn!(self, $name, $($arg),+)
        }
    };
}

pub(super) const COL: i32 = 102;

pub(crate) struct Lapacke;

pub(crate) fn openblas_image() -> PathBuf {
    super::compare_library::image()
}

impl Lapacke {
    binding!(
        dgetrf,
        c"LAPACKE_dgetrf",
        i32,
        i32,
        i32,
        *mut f64,
        i32,
        *mut i32
    );
    binding!(
        dgetrs,
        c"LAPACKE_dgetrs",
        i32,
        c_char,
        i32,
        i32,
        *const f64,
        i32,
        *const i32,
        *mut f64,
        i32
    );
    binding!(dpotrf, c"LAPACKE_dpotrf", i32, c_char, i32, *mut f64, i32);
    binding!(
        dpotrs,
        c"LAPACKE_dpotrs",
        i32,
        c_char,
        i32,
        i32,
        *const f64,
        i32,
        *mut f64,
        i32
    );

    pub(crate) fn open() -> Self {
        assert!(
            !super::compare_library::is_blis(),
            "BLIS supplies CBLAS only"
        );
        let library = Self;
        let nancheck = library.symbol(c"LAPACKE_set_nancheck");
        let nancheck: unsafe extern "C" fn(i32) = unsafe { std::mem::transmute(nancheck) };
        unsafe { nancheck(0) };
        library
    }

    pub(crate) fn symbol(&self, name: &CStr) -> *mut c_void {
        super::compare_library::symbol(name)
    }
}
