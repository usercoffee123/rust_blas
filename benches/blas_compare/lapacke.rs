use std::ffi::{c_char, c_int, c_void, CStr};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::ptr;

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

#[repr(C)]
struct DlInfo {
    filename: *const c_char,
    base: *mut c_void,
    symbol: *const c_char,
    address: *mut c_void,
}

#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub(super) const COL: i32 = 102;

pub(crate) struct Lapacke(*mut c_void);

fn openblas_info() -> DlInfo {
    let mut info = DlInfo {
        filename: ptr::null(),
        base: ptr::null_mut(),
        symbol: ptr::null(),
        address: ptr::null_mut(),
    };
    let address = super::ffi::openblas_get_config as *const c_void;
    let found = unsafe { dladdr(address, &mut info) };
    assert!(
        found != 0 && !info.filename.is_null(),
        "cannot locate the linked OpenBLAS dylib"
    );
    info
}

pub(crate) fn openblas_image() -> PathBuf {
    let filename = unsafe { CStr::from_ptr(openblas_info().filename) };
    PathBuf::from(std::ffi::OsStr::from_bytes(filename.to_bytes()))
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
        let info = openblas_info();
        // Resolve LAPACKE from the same image as CBLAS, even when another
        // LAPACK implementation is loaded into the process.
        let library = Self(unsafe { dlopen(info.filename, 2) }); // RTLD_NOW
        assert!(
            !library.0.is_null(),
            "cannot open the linked OpenBLAS dylib"
        );
        let nancheck = library.symbol(c"LAPACKE_set_nancheck");
        let nancheck: unsafe extern "C" fn(i32) = unsafe { std::mem::transmute(nancheck) };
        unsafe { nancheck(0) };
        library
    }

    pub(crate) fn symbol(&self, name: &CStr) -> *mut c_void {
        let address = unsafe { dlsym(self.0, name.as_ptr()) };
        assert!(
            !address.is_null(),
            "OpenBLAS is missing {}. Use a LAPACK/LAPACKE-enabled OpenBLAS build or pass --blas-only.",
            name.to_string_lossy()
        );
        address
    }
}

impl Drop for Lapacke {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { dlclose(self.0) };
        }
    }
}
