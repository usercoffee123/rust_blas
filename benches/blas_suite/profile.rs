//! Signposted profiling intervals around the original benchmark calls.

use super::{Backend, Route};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

#[cfg(target_os = "macos")]
mod markers {
    use std::ffi::{c_char, c_void, CString};

    extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub struct Markers {
        begin: unsafe extern "C" fn(*const c_char) -> u64,
        end: unsafe extern "C" fn(u64),
    }

    impl Markers {
        pub fn load() -> Self {
            let path = std::env::var("BLAS_PROFILE_MARKERS")
                .expect("set BLAS_PROFILE_MARKERS to the path of blas-profile-markers.dylib");
            let path = CString::new(path).expect("marker library path contains a NUL");
            // The experiment script builds this library from blas-profile-markers.c.
            // Keep its handle open for the lifetime of the benchmark process.
            let library = unsafe { dlopen(path.as_ptr(), 2) };
            assert!(!library.is_null(), "cannot load marker library");
            let begin = unsafe { dlsym(library, c"blas_profile_begin".as_ptr()) };
            let end = unsafe { dlsym(library, c"blas_profile_end".as_ptr()) };
            assert!(
                !begin.is_null() && !end.is_null(),
                "missing signpost functions"
            );
            // The C source declares these exact signatures.
            unsafe {
                Self {
                    begin: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(*const c_char) -> u64,
                    >(begin),
                    end: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u64)>(end),
                }
            }
        }

        pub fn begin(&self, fixture: &str) -> u64 {
            let fixture = CString::new(fixture).expect("fixture ID contains a NUL");
            unsafe { (self.begin)(fixture.as_ptr()) }
        }

        pub fn end(&self, id: u64) {
            unsafe { (self.end)(id) }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod markers {
    pub struct Markers;

    impl Markers {
        pub fn load() -> Self {
            panic!("signposted profiles require macOS")
        }
        pub fn begin(&self, _: &str) -> u64 {
            unreachable!()
        }
        pub fn end(&self, _: u64) {
            unreachable!()
        }
    }
}

pub struct Profile {
    markers: markers::Markers,
    target: Duration,
    phases: BufWriter<File>,
}

impl Profile {
    pub fn new(out: &Path, ms: u64) -> Self {
        let mut phases = BufWriter::new(File::create(out.join("phases.csv")).unwrap());
        writeln!(
            phases,
            "case,backend,actual,validation,calls,elapsed_ns,prepare_us"
        )
        .unwrap();
        let profile = Self {
            markers: markers::Markers::load(),
            target: Duration::from_millis(ms),
            phases,
        };
        if let Ok(delay) = std::env::var("BLAS_PROFILE_START_DELAY_MS") {
            let ms = delay
                .parse()
                .expect("integer profile startup delay in milliseconds");
            std::thread::sleep(Duration::from_millis(ms));
        }
        profile
    }

    pub fn measure(
        &mut self,
        case: &str,
        backend: Backend,
        valid: bool,
        prepare_us: f64,
        mut call: impl FnMut(usize) -> Route,
    ) {
        let id = self.markers.begin(case);
        let start = Instant::now();
        let mut calls = 0usize;
        let mut batch = 1;
        let mut routes = 0;
        loop {
            let batch_start = Instant::now();
            for i in calls..calls + batch {
                routes |= call(i) as u8;
            }
            calls += batch;
            if start.elapsed() >= self.target {
                break;
            }
            let call_time = batch_start.elapsed().as_secs_f64() / batch as f64;
            batch = ((0.002 / call_time.max(1e-10)) as usize).clamp(1, (batch * 8).min(65_536));
        }
        let elapsed = start.elapsed();
        self.markers.end(id);
        writeln!(
            self.phases,
            "{case},{},{},{},{calls},{},{prepare_us:.3}",
            backend.name(),
            Route::name(routes),
            if valid { "ok" } else { "invalid" },
            elapsed.as_nanos()
        )
        .unwrap();
        self.phases.flush().unwrap();
    }
}
