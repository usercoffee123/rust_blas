//! Optional Instruments intervals around individual timed benchmark calls.

#[cfg(target_os = "macos")]
mod mac {
    use std::ffi::{c_char, c_void, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::ptr::NonNull;

    extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    pub struct Markers {
        library: NonNull<c_void>,
        begin: unsafe extern "C" fn(*const c_char) -> u64,
        end: unsafe extern "C" fn(u64),
    }

    pub struct Interval<'a> {
        markers: &'a Markers,
        id: u64,
    }

    impl Markers {
        pub fn from_env() -> Option<Self> {
            let path = std::env::var_os("BLAS_PROFILE_MARKERS")?;
            let path = CString::new(path.as_bytes()).expect("invalid profile marker path");
            // SAFETY: path is NUL-terminated. The supplied library must be
            // built from blas-profile-markers.c, which defines both signatures.
            let markers = unsafe {
                let library =
                    NonNull::new(dlopen(path.as_ptr(), 2)).expect("open profile marker library");
                let begin = dlsym(library.as_ptr(), c"blas_profile_begin".as_ptr());
                let end = dlsym(library.as_ptr(), c"blas_profile_end".as_ptr());
                if begin.is_null() || end.is_null() {
                    dlclose(library.as_ptr());
                    panic!("profile marker functions are missing");
                }
                Self {
                    library,
                    begin: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*const c_char) -> u64,
                    >(begin),
                    end: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u64)>(end),
                }
            };
            if let Ok(delay) = std::env::var("BLAS_PROFILE_START_DELAY_MS") {
                let millis = delay
                    .parse()
                    .expect("integer profile attach delay in milliseconds");
                std::thread::sleep(std::time::Duration::from_millis(millis));
            }
            Some(markers)
        }

        pub fn begin(&self, case: &str) -> Interval<'_> {
            let name = CString::new(case).expect("invalid fixture ID");
            // SAFETY: The shim reads the name synchronously. The guard
            // borrows self so the library remains loaded until the interval ends.
            let id = unsafe { (self.begin)(name.as_ptr()) };
            Interval { markers: self, id }
        }
    }

    impl Drop for Interval<'_> {
        fn drop(&mut self) {
            // SAFETY: The matching begin function returned this ID.
            unsafe { (self.markers.end)(self.id) };
        }
    }

    impl Drop for Markers {
        fn drop(&mut self) {
            // SAFETY: This is the handle returned by dlopen, with no live guards.
            unsafe { dlclose(self.library.as_ptr()) };
        }
    }
}

#[cfg(target_os = "macos")]
pub use mac::Markers;

#[cfg(not(target_os = "macos"))]
pub struct Markers;

#[cfg(not(target_os = "macos"))]
pub struct Interval;

#[cfg(not(target_os = "macos"))]
impl Markers {
    pub fn from_env() -> Option<Self> {
        assert!(
            std::env::var_os("BLAS_PROFILE_MARKERS").is_none(),
            "Instruments profiles require macOS"
        );
        None
    }

    pub fn begin(&self, _: &str) -> Interval {
        unreachable!()
    }
}
