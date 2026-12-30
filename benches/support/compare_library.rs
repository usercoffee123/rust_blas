//! Load exactly one CBLAS implementation in each benchmark worker.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::OnceLock;

#[repr(C)]
struct DlInfo {
    filename: *const c_char,
    base: *mut c_void,
    symbol: *const c_char,
    address: *mut c_void,
}

#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
}

struct Library(NonNull<c_void>);

// The loader synchronizes symbol lookup. The single handle stays open until exit.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

fn library() -> &'static Library {
    static LIBRARY: OnceLock<Library> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let path = std::env::var_os("BLAS_COMPARE_CBLAS_LIBRARY");
        let default = if cfg!(target_os = "macos") {
            "libopenblas.dylib"
        } else {
            "libopenblas.so"
        };
        let path = CString::new(path.as_ref().map_or(default.as_bytes(), |p| p.as_bytes()))
            .expect("invalid CBLAS library path");
        // RTLD_NOW is 2 on macOS and Linux. Local visibility is the default.
        unsafe {
            NonNull::new(dlopen(path.as_ptr(), 2)).map(Library).unwrap_or_else(|| {
                let error = dlerror();
                let message = if error.is_null() {
                    "dynamic loader gave no error".into()
                } else {
                    CStr::from_ptr(error).to_string_lossy()
                };
                panic!("cannot load {:?}: {message}. Set BLAS_COMPARE_CBLAS_LIBRARY to the shared library", path);
            })
        }
    })
}

pub fn find(name: &CStr) -> Option<NonNull<c_void>> {
    // The static library handle and the NUL-terminated symbol name are live.
    unsafe { NonNull::new(dlsym(library().0.as_ptr(), name.as_ptr())) }
}

pub fn symbol(name: &CStr) -> *mut c_void {
    find(name)
        .unwrap_or_else(|| panic!("CBLAS library is missing {}", name.to_string_lossy()))
        .as_ptr()
}

pub fn is_blis() -> bool {
    std::env::var("BLAS_COMPARE_CBLAS_PROVIDER").as_deref() == Ok("blis")
}

#[allow(dead_code)]
pub fn image() -> PathBuf {
    let address = symbol(if is_blis() {
        c"bli_info_get_version_str"
    } else {
        c"openblas_get_config"
    });
    let mut info = std::mem::MaybeUninit::uninit();
    // The address came from dlsym on the selected image.
    unsafe {
        assert_ne!(
            dladdr(address, info.as_mut_ptr()),
            0,
            "cannot locate the CBLAS image"
        );
        let info = info.assume_init();
        let path = CStr::from_ptr(info.filename);
        PathBuf::from(std::ffi::OsStr::from_bytes(path.to_bytes()))
    }
}

macro_rules! cblas_symbols {
    ($($(#[$meta:meta])* $vis:vis fn $name:ident($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)?;)*) => {
        $(
            $(#[$meta])*
            $vis unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
                type Entry = unsafe extern "C" fn($($ty),*) $(-> $ret)?;
                static ENTRY: std::sync::OnceLock<Entry> = std::sync::OnceLock::new();
                let entry = ENTRY.get_or_init(|| {
                    let name = std::ffi::CStr::from_bytes_with_nul(
                        concat!(stringify!($name), "\0").as_bytes()
                    ).expect("a CBLAS symbol name");
                    // The declaration supplies the checked native ABI for this symbol.
                    unsafe { std::mem::transmute::<*mut std::ffi::c_void, Entry>(
                        crate::compare_library::symbol(name)
                    ) }
                });
                unsafe { entry($($arg),*) }
            }
        )*
    };
}

#[allow(dead_code)]
pub fn blis_configuration(workers: usize) -> (String, String, i32) {
    cblas_symbols! {
        fn bli_info_get_int_type_size_str() -> *const c_char;
        fn bli_info_get_version_str() -> *const c_char;
        fn bli_arch_query_id() -> c_int;
        fn bli_arch_string(id: c_int) -> *const c_char;
    }
    // BLIS uses its configured internal integer width for these functions,
    // independently of the CBLAS integer width.
    macro_rules! configure {
        ($integer:ty) => {{
            cblas_symbols! {
                fn bli_info_get_blas_int_type_size() -> $integer;
                fn bli_thread_get_num_threads() -> $integer;
                fn bli_thread_set_num_threads(workers: $integer);
            }
            assert_eq!(
                bli_info_get_blas_int_type_size(),
                32,
                "CBLAS requires LP64 BLIS"
            );
            bli_thread_set_num_threads(workers.try_into().expect("BLIS worker count"));
            bli_thread_get_num_threads()
                .try_into()
                .expect("BLIS worker count")
        }};
    }
    unsafe {
        let width = CStr::from_ptr(bli_info_get_int_type_size_str());
        let threads = match width.to_bytes() {
            b"32" => configure!(i32),
            b"64" => configure!(i64),
            _ => panic!("unknown BLIS integer width {width:?}"),
        };
        let version = CStr::from_ptr(bli_info_get_version_str()).to_string_lossy();
        let core = CStr::from_ptr(bli_arch_string(bli_arch_query_id())).to_string_lossy();
        (format!("BLIS {version}"), core.into_owned(), threads)
    }
}
