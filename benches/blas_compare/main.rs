#[cfg(all(any(feature = "metal", feature = "cuda"), feature = "threading"))]
use blas_rust::GemmWorkspace;
use blas_rust::{GemmBackend, LinearAlgebraWorkspace};
use cases::Case;
#[cfg(any(feature = "metal", feature = "cuda"))]
use gpu::Workspace as GpuWorkspace;
use std::env;
use std::ffi::CStr;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[macro_use]
#[path = "../support/compare_library.rs"]
mod compare_library;
mod cases;
mod ffi;
mod fixture_data;
#[path = "../support/gpu.rs"]
mod gpu;
mod kernels;
mod lapack_cases;
mod lapack_fixture;
mod lapacke;
mod profile;

const INTEL_WARMUP_CALLS: usize = 1;
const INTEL_TIMED_CALLS: usize = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    OpenBlas,
    Portable,
    Native,
    Gpu,
}

impl Backend {
    const ALL: [Self; 4] = [Self::OpenBlas, Self::Portable, Self::Native, Self::Gpu];

    fn name(self) -> &'static str {
        match self {
            Self::OpenBlas => "openblas",
            Self::Portable => "portable",
            Self::Native => "native",
            Self::Gpu => gpu::NAME,
        }
    }

    fn compiled(self) -> bool {
        match self {
            Self::OpenBlas | Self::Portable => true,
            Self::Native => cfg!(any(
                feature = "sme2-gemm",
                all(feature = "x86", target_arch = "x86_64")
            )),
            Self::Gpu => cfg!(any(feature = "metal", feature = "cuda")),
        }
    }
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum Route {
    OpenBlas = 1,
    Portable = 2,
    Sme = 4,
    X86 = 128,
    #[cfg(any(feature = "metal", feature = "cuda"))]
    Gpu = 8,
    Lapacke = 16,
    LapackSme = 32,
    Custom = 64,
}

impl Route {
    fn name(bits: u8) -> &'static str {
        match bits {
            1 if compare_library::is_blis() => "blis",
            1 => "openblas",
            2 => "portable",
            4 => "sme",
            128 => x86_name(),
            8 => gpu::ROUTE,
            16 => "openblas-lapacke",
            32 if cfg!(all(feature = "x86", target_arch = "x86_64")) => "portable+x86",
            32 => "portable+sme",
            64 => "custom",
            _ => "mixed",
        }
    }

    fn cpu(backend: GemmBackend) -> Self {
        match backend {
            GemmBackend::Portable => Self::Portable,
            GemmBackend::Sme => Self::Sme,
            GemmBackend::Custom("avx2" | "avx512") => Self::X86,
            GemmBackend::Custom(_) => Self::Custom,
        }
    }
}

#[path = "../support/x86.rs"]
mod x86;
use x86::x86_name;

struct Context {
    portable: LinearAlgebraWorkspace,
    native: LinearAlgebraWorkspace,
    #[cfg(any(feature = "metal", feature = "cuda"))]
    gpu: GpuWorkspace,
}

struct Options {
    sample_ms: NonZeroUsize,
    rounds: usize,
    backends: Vec<Backend>,
    filters: Vec<String>,
    exact_cases: Vec<String>,
    out: Option<PathBuf>,
    seed: u64,
    order_seed: u64,
    all_sizes: bool,
    scaling: bool,
    threaded: bool,
    workers: NonZeroUsize,
    list: bool,
    catalog: bool,
    validate_only: bool,
}

impl Options {
    fn parse() -> Option<Self> {
        let mut options = Self {
            sample_ms: NonZeroUsize::new(250).unwrap(),
            rounds: 3,
            backends: Vec::new(),
            filters: Vec::new(),
            exact_cases: Vec::new(),
            out: None,
            seed: 20261212,
            order_seed: 20261212,
            all_sizes: false,
            scaling: false,
            threaded: false,
            workers: NonZeroUsize::MIN,
            list: false,
            catalog: false,
            validate_only: false,
        };
        let mut args = env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .unwrap_or_else(|| panic!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--sample-ms" => {
                    options.sample_ms = value().parse().expect("positive sample duration")
                }
                "--rounds" => {
                    options.rounds = value()
                        .parse::<NonZeroUsize>()
                        .expect("positive rounds")
                        .get()
                }
                "--backend" => {
                    let name = value();
                    let mode = Backend::ALL
                        .into_iter()
                        .find(|b| b.name() == name)
                        .unwrap_or_else(|| panic!("unknown backend {name}"));
                    assert!(
                        !options.backends.contains(&mode),
                        "duplicate backend {name}"
                    );
                    options.backends.push(mode);
                }
                "--case" => options.filters.push(value()),
                "--case-id" => options.exact_cases.push(value()),
                "--case-file" => {
                    let path = value();
                    let contents = fs::read_to_string(&path)
                        .unwrap_or_else(|error| panic!("cannot read case list {path}: {error}"));
                    let ids: Vec<_> = contents
                        .lines()
                        .map(|line| line.split('#').next().unwrap().trim())
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                        .collect();
                    assert!(!ids.is_empty(), "case list {path} is empty");
                    options.exact_cases.extend(ids);
                }
                "--out" => options.out = Some(value().into()),
                "--seed" => options.seed = value().parse().expect("integer seed"),
                "--order-seed" => options.order_seed = value().parse().expect("integer order seed"),
                "--all-sizes" => options.all_sizes = true,
                "--scaling" => options.scaling = true,
                "--threaded" => options.threaded = true,
                "--threads" => {
                    options.workers = value().parse().expect("positive CPU worker count")
                }
                "--list" => options.list = true,
                "--catalog" => options.catalog = true,
                "--validate-only" => options.validate_only = true,
                "--bench" => {}
                "--help" | "-h" => {
                    println!("blas_compare [--list | --catalog | --validate-only] [--out DIRECTORY]\n  [--all-sizes] [--sample-ms N] [--rounds N] [--seed N] [--order-seed N]\n  [--backend openblas|portable|native|metal|cuda ...]\n  [--case SUBSTRING ...] [--case-id ID ...] [--case-file FILE]\n  [--scaling for CPU GEMM | --threaded for all cases] [--threads N]");
                    return None;
                }
                _ => panic!("unknown argument {arg}"),
            }
        }
        if options.backends.is_empty() {
            options.backends = Backend::ALL
                .into_iter()
                .filter(|&mode| mode.compiled() && (!options.scaling || mode != Backend::Gpu))
                .collect();
        }
        for &mode in &options.backends {
            assert!(
                mode.compiled(),
                "{} backend was not compiled in",
                mode.name()
            );
        }
        assert!(
            options.workers.get() == 1 || options.scaling || options.threaded,
            "multiple CPU workers require --scaling or --threaded"
        );
        assert!(
            !options.scaling || !options.threaded,
            "--scaling and --threaded select different protocols"
        );
        assert!(
            !options.scaling || !options.backends.contains(&Backend::Gpu),
            "--scaling compares CPU arms"
        );
        assert!(
            options.workers.get() == 1 || cfg!(feature = "threading"),
            "multiple CPU workers require the threading feature"
        );
        Some(options)
    }

    fn select(&self) -> Vec<Case> {
        let mut selected = cases::inventory(self.all_sizes);
        selected.retain(|case| {
            (!self.scaling || case.routine.is_gemm())
                && (self.filters.is_empty() && self.exact_cases.is_empty()
                    || self.exact_cases.contains(&case.id)
                    || self.filters.iter().any(|filter| case.id.contains(filter)))
        });
        for id in &self.exact_cases {
            assert!(
                selected.iter().any(|case| &case.id == id),
                "case {id} is unavailable; see --list or --all-sizes --list"
            );
        }
        assert!(!selected.is_empty(), "no matching cases");
        shuffle(&mut selected, self.order_seed);
        selected
    }
}

fn shuffle<T>(items: &mut [T], mut state: u64) {
    for end in (1..items.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        items.swap(end, ((state >> 32) as usize) % (end + 1));
    }
}

#[derive(Clone, Copy)]
struct Sample {
    seconds: f64,
    calls: usize,
    routes: u8,
    wall_seconds: f64,
}

impl Sample {
    fn ns(self) -> f64 {
        self.seconds * 1e9 / self.calls as f64
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.
}

struct Runner {
    options: Options,
    ctx: Context,
    raw: BufWriter<File>,
    summary: BufWriter<File>,
    comparison: BufWriter<File>,
    validation: BufWriter<File>,
    invalid: usize,
    profile: Option<profile::Markers>,
}

impl Runner {
    fn invalid(&mut self, case: &Case, mode: Backend, route: u8, message: &str) {
        self.invalid += 1;
        writeln!(
            self.validation,
            "{}\t{}\t{}\t0\t{message}",
            case.id,
            mode.name(),
            Route::name(route)
        )
        .unwrap();
        self.validation.flush().unwrap();
        eprintln!("{} {} failed validation: {message}", case.id, mode.name());
    }

    fn validate(
        &mut self,
        case: &Case,
        mut check: impl FnMut(&mut Context, Backend) -> (Route, Option<String>),
    ) -> Vec<bool> {
        let mut valid = Vec::new();
        for mode in self.options.backends.clone() {
            let (route, error) = check(&mut self.ctx, mode);
            if let Some(message) = error {
                self.invalid(case, mode, route as u8, &message);
                valid.push(false);
            } else {
                valid.push(true);
            }
        }
        valid
    }

    fn measure<T>(
        &mut self,
        case: &Case,
        valid: &[bool],
        state: &mut T,
        mut reset: impl FnMut(&mut T, Backend),
        mut call: impl FnMut(&mut Context, Backend, &mut T) -> Route,
        check_sample: impl Fn(&T) -> Option<String>,
    ) {
        if self.options.validate_only {
            return;
        }
        let modes = self.options.backends.clone();
        let mut samples = vec![Vec::new(); modes.len()];
        let mut failed: Vec<_> = valid.iter().map(|valid| !valid).collect();
        let mut order: Vec<_> = (0..modes.len()).filter(|&i| valid[i]).collect();
        shuffle(
            &mut order,
            fixture_data::keyed_seed(self.options.order_seed, &case.id),
        );
        let floor = Duration::from_millis(self.options.sample_ms.get() as u64);
        for round in 0..self.options.rounds {
            let n = order.len();
            for offset in 0..n {
                // Rotate the start backend, and reverse on alternate groups of rotations.
                let position = if (round / n) % 2 == 0 {
                    offset
                } else {
                    n - 1 - offset
                };
                let index = order[(position + round) % n];
                if failed[index] {
                    continue;
                }
                let mode = modes[index];
                let mut routes = 0;
                let wall = Instant::now();
                let (seconds, calls) = if case.intel_example {
                    reset(state, mode);
                    for _ in 0..INTEL_WARMUP_CALLS {
                        call(&mut self.ctx, mode, state);
                    }
                    let marker = self.profile.as_ref().map(|markers| markers.begin(&case.id));
                    let start = Instant::now();
                    for _ in 0..INTEL_TIMED_CALLS {
                        routes |= call(&mut self.ctx, mode, state) as u8;
                    }
                    let elapsed = start.elapsed();
                    drop(marker);
                    (elapsed.as_secs_f64(), INTEL_TIMED_CALLS)
                } else {
                    let mut timed = Duration::ZERO;
                    let mut calls = 0;
                    while timed < floor {
                        reset(state, mode);
                        let marker = self.profile.as_ref().map(|markers| markers.begin(&case.id));
                        let start = Instant::now();
                        routes |= call(&mut self.ctx, mode, state) as u8;
                        timed += start.elapsed();
                        drop(marker);
                        calls += 1;
                    }
                    (timed.as_secs_f64(), calls)
                };
                let wall_seconds = wall.elapsed().as_secs_f64();
                if let Some(message) = check_sample(state) {
                    self.invalid(case, mode, routes, &message);
                    failed[index] = true;
                    samples[index].clear();
                } else {
                    samples[index].push(Sample {
                        seconds,
                        calls,
                        routes,
                        wall_seconds,
                    });
                }
            }
        }
        self.write_case(case, &samples);
    }

    fn write_case(&mut self, case: &Case, samples: &[Vec<Sample>]) {
        let baseline = self
            .options
            .backends
            .iter()
            .position(|&b| b == Backend::OpenBlas);
        let timing = case.timing();
        let workers = self.options.workers;
        let level = case.level();
        let mut columns = [const { None }; 4];
        for (&mode, group) in self.options.backends.iter().zip(samples) {
            let backend = mode.name();
            let column = Backend::ALL.iter().position(|&b| b == mode).unwrap();
            if group.is_empty() {
                writeln!(
                    self.summary,
                    "{},{level},{backend},invalid,,0,,,,,GFLOP/s,,,{timing},{workers}",
                    case.id
                )
                .unwrap();
                columns[column] = Some((String::new(), "invalid"));
                continue;
            }
            for (round, sample) in group.iter().enumerate() {
                writeln!(
                    self.raw,
                    "{},{},{backend},{},{},{},{:.3},0,{timing},{workers},{:.9}",
                    case.id,
                    round + 1,
                    Route::name(sample.routes),
                    sample.calls,
                    sample.seconds,
                    sample.ns(),
                    sample.wall_seconds
                )
                .unwrap();
            }
            let times: Vec<_> = group.iter().map(|s| s.ns()).collect();
            let center = median(times.clone());
            let min = times.iter().copied().fold(f64::INFINITY, f64::min);
            let max = times.iter().copied().fold(0., f64::max);
            let speedup = baseline
                .filter(|&i| !samples[i].is_empty())
                .map(|i| {
                    median(
                        samples[i]
                            .iter()
                            .zip(group)
                            .map(|(b, r)| b.ns() / r.ns())
                            .collect(),
                    )
                })
                .map(|value| format!("{value:.5}"))
                .unwrap_or_default();
            let rate = case.flops() / center;
            let route = Route::name(group.iter().fold(0, |bits, sample| bits | sample.routes));
            columns[column] = Some((format!("{:.6}", center / 1000.), route));
            writeln!(self.summary,
                "{},{level},{backend},ok,{route},{},{center:.3},{min:.3},{max:.3},{speedup},GFLOP/s,{rate:.4},0,{timing},{workers}",
                case.id, group.len()).unwrap();
        }
        write!(self.comparison, "{},{level}", case.id).unwrap();
        for column in columns {
            let (us, route) = column.unwrap_or_else(|| (String::new(), ""));
            write!(self.comparison, ",{us},{route}").unwrap();
        }
        writeln!(self.comparison, ",{timing},{workers}").unwrap();
        self.raw.flush().unwrap();
        self.summary.flush().unwrap();
        self.comparison.flush().unwrap();
    }
}

fn command_info(program: &str, args: &[&str]) -> String {
    std::process::Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_default()
}

fn file_hash(path: &std::path::Path) -> String {
    let Some(path) = path.to_str() else {
        return String::new();
    };
    let mut hash = command_info("shasum", &["-a", "256", path]);
    if hash.is_empty() {
        hash = command_info("sha256sum", &[path]);
    }
    hash.split_whitespace()
        .next()
        .unwrap_or_default()
        .to_owned()
}

fn main() -> std::process::ExitCode {
    #[cfg(feature = "cuda")]
    if env::args().nth(1).as_deref() == Some("--probe-cuda") {
        return if blas_rust::CudaWorkspace::new().is_available() {
            std::process::ExitCode::SUCCESS
        } else {
            std::process::ExitCode::FAILURE
        };
    }
    let Some(options) = Options::parse() else {
        return std::process::ExitCode::SUCCESS;
    };
    let cases = options.select();
    if options.catalog {
        cases::write_catalog(&cases).expect("write case catalog");
        return std::process::ExitCode::SUCCESS;
    }
    if options.list {
        for case in &cases {
            println!("{}", case.id);
        }
        return std::process::ExitCode::SUCCESS;
    }

    let start = Instant::now();
    let (portable, native) = (
        LinearAlgebraWorkspace::portable(),
        LinearAlgebraWorkspace::new(),
    );
    #[cfg(feature = "threading")]
    let (portable, native) = {
        let (mut portable, mut native) = (portable, native);
        if options.workers.get() > 1 {
            if options.backends.contains(&Backend::Portable) {
                portable
                    .gemm_workspace()
                    .set_num_threads(options.workers)
                    .expect("initialize portable CPU workers");
            }
            if options.backends.contains(&Backend::Native)
                || options.backends.contains(&Backend::Gpu)
            {
                native
                    .gemm_workspace()
                    .set_num_threads(options.workers)
                    .expect("initialize native CPU workers");
            }
        }
        (portable, native)
    };
    let ctx = Context {
        portable,
        native,
        #[cfg(any(feature = "metal", feature = "cuda"))]
        gpu: {
            #[cfg(feature = "threading")]
            {
                let mut fallback = GemmWorkspace::new();
                if options.backends.contains(&Backend::Gpu) {
                    fallback
                        .set_num_threads(options.workers)
                        .expect("initialize GPU fallback CPU workers");
                }
                GpuWorkspace::with_cpu_fallback(fallback)
            }
            #[cfg(not(feature = "threading"))]
            GpuWorkspace::new()
        },
    };
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    if options.backends.contains(&Backend::Native) {
        assert_ne!(x86_name(), "unavailable");
    }
    #[cfg(all(feature = "sme", not(all(feature = "x86", target_arch = "x86_64"))))]
    if options.backends.contains(&Backend::Native) {
        assert!(
            blas_rust::sme::Sme::detect().is_some(),
            "SME unavailable; select CPU portable or OpenBLAS"
        );
    }
    #[cfg(any(feature = "metal", feature = "cuda"))]
    if options.backends.contains(&Backend::Gpu)
        && cases
            .iter()
            .any(|case| case.routine == cases::Routine::Sgemm)
    {
        assert!(
            ctx.gpu.is_available(),
            "GPU unavailable; select CPU backends"
        );
    }
    let (vendor, core, threads) = if compare_library::is_blis() {
        assert!(
            cases.iter().all(|case| case.routine.is_gemm()),
            "BLIS supplies CBLAS only"
        );
        assert_eq!(
            options.backends,
            [Backend::OpenBlas],
            "select a single BLIS arm"
        );
        compare_library::blis_configuration(options.workers.get())
    } else {
        unsafe {
            let workers =
                i32::try_from(options.workers.get()).expect("OpenBLAS worker count fits i32");
            ffi::openblas_set_num_threads(workers);
            (
                CStr::from_ptr(ffi::openblas_get_config())
                    .to_string_lossy()
                    .into_owned(),
                CStr::from_ptr(ffi::openblas_get_corename())
                    .to_string_lossy()
                    .into_owned(),
                ffi::openblas_get_num_threads(),
            )
        }
    };
    assert_eq!(
        threads as usize,
        options.workers.get(),
        "OpenBLAS did not accept the requested worker limit"
    );
    assert!(
        !vendor.contains("USE64BITINT"),
        "the benchmark requires the 32-bit CBLAS integer ABI"
    );
    let lapack = cases
        .iter()
        .any(|case| !case.routine.is_gemm())
        .then(lapacke::Lapacke::open);
    let out = options.out.clone().unwrap_or_else(|| {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        PathBuf::from(format!("target/blas-compare-{suffix}"))
    });
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).unwrap();
    }
    fs::create_dir(&out).expect("output directory must be new");
    let mut manifest = BufWriter::new(File::create(out.join("cases.txt")).unwrap());
    for case in &cases {
        writeln!(manifest, "{}", case.id).unwrap();
    }
    manifest.flush().unwrap();

    let image = lapacke::openblas_image();
    let hash = file_hash(&image);
    if let Ok(expected) = env::var("BLAS_COMPARE_OPENBLAS_SHA256") {
        assert_eq!(
            hash,
            expected,
            "loaded a different OpenBLAS library at {}",
            image.display()
        );
    }
    let mut metadata = File::create(out.join("run.txt")).unwrap();
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let case_count = cases.len();
    writeln!(metadata,
        "arguments={arguments:?}\ntier=large\nworkload=onemkl-2026.2\nall_sizes={}\nrounds={}\nseed={}\ncase_count={case_count}\nopenblas_config={vendor}\nopenblas_core={core}\nopenblas_threads={threads}\nopenblas_image={}\nopenblas_sha256={hash}\nbenchmark_sha256={}",
        options.all_sizes, options.rounds, options.seed, image.display(), file_hash(&env::current_exe().unwrap())).unwrap();
    writeln!(metadata,
        "architecture={}\nos={}\ncpu={}\nrevision={}\nrustc={}\nworking_tree={:?}\ncompiled_sme2_gemm={}\ncompiled_metal={}\ncompiled_cuda={}\ncompiled_threading={}",
        env::consts::ARCH, command_info("uname", &["-sr"]),
        command_info("sysctl", &["-n", "machdep.cpu.brand_string"]),
        command_info("git", &["rev-parse", "HEAD"]), command_info("rustc", &["--version"]),
        command_info("git", &["status", "--porcelain"]), cfg!(feature = "sme2-gemm"),
        cfg!(feature = "metal"), cfg!(feature = "cuda"), cfg!(feature = "threading")).unwrap();
    writeln!(metadata,
        "workflow_rounds={}\norder_seed={}\ntiming=routine\ncpu_workers_requested={}\nscaling={}\nthreaded_workspaces={}\nsample_ms={}\nintel_warmup_calls={INTEL_WARMUP_CALLS}\nintel_timed_calls={INTEL_TIMED_CALLS}",
        options.rounds, options.order_seed, options.workers, options.scaling || options.threaded,
        options.threaded, options.sample_ms).unwrap();

    let mut raw = BufWriter::new(File::create(out.join("samples.csv")).unwrap());
    let mut summary = BufWriter::new(File::create(out.join("summary.csv")).unwrap());
    let mut comparison = BufWriter::new(File::create(out.join("comparison.csv")).unwrap());
    let mut validation = BufWriter::new(File::create(out.join("validation.tsv")).unwrap());
    writeln!(raw, "case,round,backend,actual,calls,timed_seconds,ns_per_call,prepare_us,timing,cpu_workers,wall_seconds").unwrap();
    writeln!(summary, "case,level,backend,status,actual,rounds,median_ns,min_ns,max_ns,paired_speedup_vs_openblas,rate_unit,rate,prepare_us,timing,cpu_workers").unwrap();
    writeln!(comparison, "case,level,openblas_us,openblas_actual,portable_us,portable_actual,native_us,native_actual,{0}_us,{0}_actual,timing,cpu_workers", gpu::NAME).unwrap();
    writeln!(
        validation,
        "case\tbackend\tactual\tinput_variant\toutput_index\tactual_value\treference_value"
    )
    .unwrap();
    raw.flush().unwrap();
    summary.flush().unwrap();
    comparison.flush().unwrap();
    validation.flush().unwrap();

    let mut runner = Runner {
        options,
        ctx,
        raw,
        summary,
        comparison,
        validation,
        invalid: 0,
        profile: profile::Markers::from_env(),
    };
    for (index, case) in cases.iter().enumerate() {
        if case.routine.is_gemm() {
            kernels::run(&mut runner, case);
        } else {
            lapack_cases::run(&mut runner, case, lapack.as_ref().unwrap());
        }
        eprintln!(
            "{} completed at {:.1}s ({}/{case_count})",
            case.id,
            start.elapsed().as_secs_f64(),
            index + 1
        );
    }
    let elapsed = start.elapsed().as_secs_f64();
    let status = if runner.options.validate_only {
        "validated"
    } else {
        "complete"
    };
    writeln!(
        metadata,
        "elapsed_seconds={elapsed:.6}\ninvalid_case_backend_pairs={}\nstatus={status}",
        runner.invalid
    )
    .unwrap();
    eprintln!(
        "Completed in {elapsed:.1}s with {} validation failures. Results in {}",
        runner.invalid,
        out.display()
    );
    if runner.invalid != 0 {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}
