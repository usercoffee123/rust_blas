use blas_rust::{GemmBackend, GemmWorkspace, MetalWorkspace};
use std::env;
use std::ffi::CStr;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod cases;
#[path = "../support/level3_ffi.rs"]
mod ffi;
mod kernels;
mod profile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    OpenBlas,
    Portable,
    Native,
    Metal,
}
impl Backend {
    const ALL: [Self; 4] = [Self::OpenBlas, Self::Portable, Self::Native, Self::Metal];

    fn name(self) -> &'static str {
        match self {
            Self::OpenBlas => "openblas",
            Self::Portable => "portable",
            Self::Native => "native",
            Self::Metal => "metal",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Route {
    OpenBlas = 1,
    Portable = 2,
    Sme = 4,
    Gpu = 8,
}
impl Route {
    fn name(bits: u8) -> &'static str {
        match bits {
            1 => "openblas",
            2 => "portable",
            4 => "sme",
            8 => "gpu",
            _ => "mixed",
        }
    }
    fn cpu(backend: GemmBackend) -> Self {
        match backend {
            GemmBackend::Sme => Self::Sme,
            _ => Self::Portable,
        }
    }
}

struct Context {
    portable: GemmWorkspace,
    native: GemmWorkspace,
    metal: MetalWorkspace,
    sme: Option<blas_rust::sme::Sme>,
}

struct Options {
    tier: usize,
    time: Duration,
    rounds: usize,
    backends: Vec<Backend>,
    filter: Vec<String>,
    out: Option<PathBuf>,
    seed: u64,
    list: bool,
    profile_ms: Option<u64>,
}
impl Options {
    fn parse() -> Option<Self> {
        let mut options = Self {
            tier: 0,
            time: Duration::ZERO,
            rounds: 0,
            backends: Vec::new(),
            filter: Vec::new(),
            out: None,
            seed: 20261212,
            list: false,
            profile_ms: None,
        };
        let mut args = env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .unwrap_or_else(|| panic!("missing value for {arg}"))
            };
            match arg.as_str() {
                "--tier" => {
                    options.tier = match value().as_str() {
                        "small" => 0,
                        "medium" => 1,
                        "large" => 2,
                        tier => panic!("unknown tier {tier}"),
                    }
                }
                "--seconds" => {
                    options.time = Duration::from_secs(value().parse().expect("positive seconds"))
                }
                "--rounds" => options.rounds = value().parse().expect("positive rounds"),
                "--profile-ms" => {
                    let ms = value().parse().expect("positive milliseconds");
                    assert!(ms > 0, "profiling duration must be positive");
                    options.profile_ms = Some(ms);
                }
                "--backend" => {
                    let name = value();
                    let backend = Backend::ALL
                        .into_iter()
                        .find(|b| b.name() == name)
                        .unwrap_or_else(|| panic!("unknown backend {name}"));
                    if !options.backends.contains(&backend) {
                        options.backends.push(backend);
                    }
                }
                "--case" => options.filter.push(value()),
                "--out" => options.out = Some(value().into()),
                "--seed" => options.seed = value().parse().expect("integer seed"),
                "--list" => options.list = true,
                "--bench" => {}
                "--help" | "-h" => {
                    println!("blas_compare [--tier small|medium|large] [--out DIRECTORY]\n  [--seconds N] [--rounds N] [--seed N] [--list]\n  [--backend openblas|portable|native|metal ...] [--case SUBSTRING ...]\n  [--profile-ms N with exactly one --backend and the signpost library]");
                    return None;
                }
                _ => panic!("unknown argument {arg}"),
            }
        }
        if options.time.is_zero() {
            options.time = Duration::from_secs([600, 1800, 3600][options.tier]);
        }
        if options.rounds == 0 {
            options.rounds = [5, 7, 9][options.tier];
        }
        if options.backends.is_empty() {
            options.backends = Backend::ALL.to_vec();
        }
        assert!(
            options.profile_ms.is_none() || options.backends.len() == 1,
            "--profile-ms requires exactly one selected backend"
        );
        Some(options)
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
    start: Instant,
    remaining: usize,
    raw: BufWriter<File>,
    summary: BufWriter<File>,
    comparison: BufWriter<File>,
    validation: BufWriter<File>,
    invalid: usize,
    profile: Option<profile::Profile>,
}

impl Runner {
    fn compare<T: Copy + std::fmt::Debug>(
        &mut self,
        case: &cases::Case,
        seed: &[T],
        copy: bool,
        variants: usize,
        setup_us: f64,
        close: impl Fn(T, T) -> bool,
        mut call: impl FnMut(&mut Context, Backend, &mut [T], usize) -> Route,
    ) {
        let mut output = seed.to_vec();
        let mut reference = seed.to_vec();
        let modes = &self.options.backends;
        let mut samples = vec![Vec::with_capacity(self.options.rounds); modes.len()];
        let mut valid = vec![true; modes.len()];
        // Every rotating buffer gets checked with a separate, identical seed.
        for variant in 0..variants {
            reference.copy_from_slice(seed);
            call(&mut self.ctx, Backend::OpenBlas, &mut reference, variant);
            for (index, &mode) in modes.iter().enumerate() {
                if mode == Backend::OpenBlas || !valid[index] {
                    continue;
                }
                output.copy_from_slice(seed);
                let route = call(&mut self.ctx, mode, &mut output, variant);
                if let Some((i, (&got, &expected))) = output
                    .iter()
                    .zip(&reference)
                    .enumerate()
                    .find(|(_, (got, expected))| !close(**got, **expected))
                {
                    valid[index] = false;
                    self.invalid += 1;
                    writeln!(
                        self.validation,
                        "{}\t{}\t{}\t{}\t{}\t{got:?}\t{expected:?}",
                        case.id(),
                        mode.name(),
                        Route::name(route as u8),
                        variant,
                        i
                    )
                    .unwrap();
                }
            }
        }
        if let Some(profile) = &mut self.profile {
            let mode = modes[0];
            output.copy_from_slice(seed);
            profile.measure(case.id(), mode, valid[0], setup_us, |i| {
                if copy {
                    output.copy_from_slice(black_box(seed));
                }
                let route = call(&mut self.ctx, mode, black_box(&mut output), i % variants);
                black_box(&output);
                route
            });
            self.validation.flush().unwrap();
            self.remaining -= 1;
            return;
        }
        let mut mode_order: Vec<_> = (0..modes.len()).filter(|&i| valid[i]).collect();
        let case_budget = self
            .options
            .time
            .saturating_sub(self.start.elapsed())
            .as_secs_f64()
            / self.remaining as f64;
        let seconds = case_budget / (mode_order.len().max(1) * self.options.rounds) as f64;
        shuffle(&mut mode_order, self.options.seed ^ self.remaining as u64);
        for round in 0..self.options.rounds {
            // Rotate the starting backend and reverse alternate groups of rotations.
            for offset in 0..mode_order.len() {
                let n = mode_order.len();
                let position = if (round / n) % 2 == 0 {
                    offset
                } else {
                    n - 1 - offset
                };
                let index = mode_order[(position + round) % n];
                let mode = modes[index];
                let mut sample = Sample {
                    seconds: 0.,
                    calls: 0,
                    routes: 0,
                };
                let mut batch = 1;
                output.copy_from_slice(seed);
                let wall = Instant::now();
                loop {
                    let start = Instant::now();
                    for i in sample.calls..sample.calls + batch {
                        if copy {
                            output.copy_from_slice(black_box(seed));
                        }
                        let route = call(&mut self.ctx, mode, black_box(&mut output), i % variants);
                        sample.routes |= route as u8;
                        black_box(&output);
                    }
                    let elapsed = start.elapsed().as_secs_f64();
                    sample.seconds += elapsed;
                    sample.calls += batch;
                    let remain = seconds - wall.elapsed().as_secs_f64();
                    if remain <= 0. {
                        break;
                    }
                    let desired = 0.005_f64.min(remain);
                    batch = ((desired / (elapsed / batch as f64).max(1e-10)) as usize)
                        .clamp(1, (batch * 8).min(65_536));
                }
                samples[index].push(sample);
                writeln!(
                    self.raw,
                    "{},{},{},{},{},{},{:.3},{:.3}",
                    case.id(),
                    round + 1,
                    mode.name(),
                    Route::name(sample.routes),
                    sample.calls,
                    sample.seconds,
                    sample.ns(),
                    if mode == Backend::Metal { setup_us } else { 0. }
                )
                .unwrap();
            }
        }
        let baseline = self
            .options
            .backends
            .iter()
            .position(|&b| b == Backend::OpenBlas);
        let mut columns = [const { None }; 4];
        for (&mode, group) in modes.iter().zip(&samples) {
            let column = Backend::ALL.iter().position(|&b| b == mode).unwrap();
            if group.is_empty() {
                writeln!(
                    self.summary,
                    "{},{},{},invalid,,0,,,,,{},,",
                    case.id(),
                    case.level(),
                    mode.name(),
                    case.unit
                )
                .unwrap();
                columns[column] = Some((String::new(), "invalid"));
                continue;
            }
            let times: Vec<_> = group.iter().map(|s| s.ns()).collect();
            let center = median(times.clone());
            let min = times.iter().copied().fold(f64::INFINITY, f64::min);
            let max = times.iter().copied().fold(0., f64::max);
            let speedup = baseline.map(|i| {
                median(
                    samples[i]
                        .iter()
                        .zip(group)
                        .map(|(b, r)| b.ns() / r.ns())
                        .collect(),
                )
            });
            let rate = if case.work == 0. {
                String::new()
            } else {
                format!("{:.4}", case.work / center)
            };
            let route = Route::name(group.iter().fold(0, |a, s| a | s.routes));
            columns[column] = Some((format!("{:.6}", center / 1000.), route));
            writeln!(
                self.summary,
                "{},{},{},ok,{},{},{:.3},{:.3},{:.3},{},{},{},{}",
                case.id(),
                case.level(),
                mode.name(),
                route,
                group.len(),
                center,
                min,
                max,
                speedup.map(|v| format!("{v:.5}")).unwrap_or_default(),
                case.unit,
                rate,
                if mode == Backend::Metal { setup_us } else { 0. }
            )
            .unwrap();
        }
        write!(self.comparison, "{},{}", case.id(), case.level()).unwrap();
        for column in columns {
            let (us, route) = column.unwrap_or_else(|| (String::new(), ""));
            write!(self.comparison, ",{us},{route}").unwrap();
        }
        writeln!(self.comparison).unwrap();
        self.raw.flush().unwrap();
        self.summary.flush().unwrap();
        self.comparison.flush().unwrap();
        self.validation.flush().unwrap();
        self.remaining -= 1;
        eprintln!(
            "{} completed at {:.1}s ({} cases left)",
            case.id(),
            self.start.elapsed().as_secs_f64(),
            self.remaining
        );
    }
}

fn main() {
    let Some(options) = Options::parse() else {
        return;
    };
    let mut fixtures = cases::inventory(options.tier);
    fixtures
        .retain(|c| options.filter.is_empty() || options.filter.iter().any(|f| c.id().contains(f)));
    assert!(!fixtures.is_empty(), "no matching cases");
    shuffle(&mut fixtures, options.seed);
    if options.list {
        for case in fixtures {
            println!("{}", case.id());
        }
        return;
    }
    let start = Instant::now();
    let ctx = Context {
        portable: GemmWorkspace::portable(),
        native: GemmWorkspace::prefer_sme(),
        metal: MetalWorkspace::new(),
        sme: blas_rust::sme::Sme::detect(),
    };
    if options
        .backends
        .iter()
        .any(|b| matches!(b, Backend::Native | Backend::Metal))
    {
        assert!(
            ctx.sme.is_some(),
            "SME unavailable; select portable and/or openblas"
        );
    }
    if options.backends.contains(&Backend::Metal) {
        assert!(
            ctx.metal.is_available(),
            "Metal unavailable; run with GPU access or select CPU backends"
        );
    }
    let config = std::env::var("OPENBLAS_VERBOSE").unwrap_or_default();
    let (vendor, core, threads) = unsafe {
        ffi::openblas_set_num_threads(1);
        (
            CStr::from_ptr(ffi::openblas_get_config()).to_string_lossy(),
            CStr::from_ptr(kernels::openblas_get_corename()).to_string_lossy(),
            kernels::openblas_get_num_threads(),
        )
    };
    assert_eq!(threads, 1, "OpenBLAS did not accept the one-worker limit");
    assert!(
        !vendor.contains("USE64BITINT"),
        "the benchmark requires the 32-bit CBLAS integer ABI"
    );
    let out = options.out.clone().unwrap_or_else(|| {
        PathBuf::from(format!(
            "target/blas-compare-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    });
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).unwrap();
    }
    fs::create_dir(&out).expect("output directory must be new");
    let command_info = |program: &str, args: &[&str]| {
        std::process::Command::new(program)
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
            .unwrap_or_default()
    };
    let mut metadata = File::create(out.join("run.txt")).unwrap();
    writeln!(metadata, "arguments={:?}\ntier={}\ntarget_seconds={}\nrounds={}\nseed={}\ncase_count={}\nopenblas_config={}\nopenblas_core={}\nopenblas_threads={}\nopenblas_verbose={}\narchitecture={}\nos={}\nrevision={}\nrustc={}",
        env::args().skip(1).collect::<Vec<_>>(), ["small","medium","large"][options.tier],
        options.time.as_secs(), options.rounds, options.seed, fixtures.len(), vendor, core, threads,
        config, env::consts::ARCH, command_info("uname", &["-sr"]), command_info("git", &["rev-parse","HEAD"]),
        command_info("rustc", &["--version"])).unwrap();
    writeln!(
        metadata,
        "cpu={}\nworking_tree={:?}\nvendored_openblas_revision={}\nrustflags={:?}",
        command_info("sysctl", &["-n", "machdep.cpu.brand_string"]),
        command_info("git", &["status", "--porcelain"]),
        command_info("git", &["-C", "vendor/openblas", "rev-parse", "HEAD"]),
        env::var_os("RUSTFLAGS")
    )
    .unwrap();
    if let Ok(exe) = env::current_exe() {
        if let Some(exe) = exe.to_str() {
            for line in command_info("otool", &["-L", exe])
                .lines()
                .filter(|s| s.contains("openblas"))
            {
                writeln!(metadata, "openblas_link={}", line.trim()).unwrap();
            }
        }
    }
    let mut raw = BufWriter::new(File::create(out.join("samples.csv")).unwrap());
    let mut summary = BufWriter::new(File::create(out.join("summary.csv")).unwrap());
    let mut comparison = BufWriter::new(File::create(out.join("comparison.csv")).unwrap());
    let mut validation = BufWriter::new(File::create(out.join("validation.tsv")).unwrap());
    writeln!(
        raw,
        "case,round,backend,actual,calls,timed_seconds,ns_per_call,prepare_us"
    )
    .unwrap();
    writeln!(summary,"case,level,backend,status,actual,rounds,median_ns,min_ns,max_ns,paired_speedup_vs_openblas,rate_unit,rate,prepare_us").unwrap();
    writeln!(comparison,"case,level,openblas_us,openblas_actual,portable_us,portable_actual,native_us,native_actual,metal_us,metal_actual").unwrap();
    writeln!(
        validation,
        "case\tbackend\tactual\tinput_variant\toutput_index\tactual_value\topenblas_value"
    )
    .unwrap();
    let profile = options.profile_ms.map(|ms| profile::Profile::new(&out, ms));
    let mut runner = Runner {
        options,
        ctx,
        start,
        remaining: fixtures.len(),
        raw,
        summary,
        comparison,
        validation,
        invalid: 0,
        profile,
    };
    for case in fixtures {
        kernels::run(&mut runner, &case);
    }
    writeln!(
        metadata,
        "elapsed_seconds={:.6}\ninvalid_case_backend_pairs={}\nstatus=complete",
        start.elapsed().as_secs_f64(),
        runner.invalid
    )
    .unwrap();
    eprintln!(
        "Completed in {:.1}s with {} validation failures. Results in {}",
        start.elapsed().as_secs_f64(),
        runner.invalid,
        out.display()
    );
}
