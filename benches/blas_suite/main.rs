#[cfg(all(
    feature = "cuda",
    any(not(feature = "metal"), not(target_os = "macos"))
))]
use blas_rust::CudaRhs as GpuRhs;
#[cfg(all(feature = "metal", any(not(feature = "cuda"), target_os = "macos")))]
use blas_rust::MetalRhs as GpuRhs;
use blas_rust::{GemmBackend, GemmWorkspace};
#[cfg(any(feature = "metal", feature = "cuda"))]
use gpu::Workspace as GpuWorkspace;
use std::env;
use std::ffi::CStr;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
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
mod lapacke;
mod profile;
mod workflows;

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
                feature = "sme",
                all(feature = "x86", target_arch = "x86_64")
            )),
            Self::Gpu => cfg!(any(feature = "metal", feature = "cuda")),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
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
    Mixed = 64,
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
            _ => "mixed",
        }
    }
    fn cpu(backend: GemmBackend) -> Self {
        match backend {
            GemmBackend::Sme => Self::Sme,
            GemmBackend::Custom("avx2" | "avx512") => Self::X86,
            _ => Self::Portable,
        }
    }
}

#[path = "../support/x86.rs"]
mod x86;
use x86::x86_name;

struct Context {
    portable: GemmWorkspace,
    native: GemmWorkspace,
    #[cfg(any(feature = "metal", feature = "cuda"))]
    gpu: GpuWorkspace,
}

struct Options {
    tier: usize,
    time: Duration,
    sample_floor: Option<Duration>,
    rounds: usize,
    explicit_rounds: bool,
    backends: Vec<Backend>,
    filter: Vec<String>,
    exact_cases: Vec<String>,
    out: Option<PathBuf>,
    seed: u64,
    order_seed: u64,
    timing: Timing,
    scaling: bool,
    cpu_sweep: bool,
    workers: NonZeroUsize,
    list: bool,
    catalog: bool,
    validate_only: bool,
    profile_ms: Option<u64>,
    blas_only: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Timing {
    Routine,
    IncludeReset,
}

impl Timing {
    fn name(self) -> &'static str {
        match self {
            Self::Routine => "routine",
            Self::IncludeReset => "include-reset",
        }
    }
}

impl Options {
    fn parse() -> Option<Self> {
        let mut options = Self {
            tier: 0,
            time: Duration::ZERO,
            sample_floor: None,
            rounds: 0,
            explicit_rounds: false,
            backends: Vec::new(),
            filter: Vec::new(),
            exact_cases: Vec::new(),
            out: None,
            seed: 20261212,
            order_seed: 20261212,
            timing: Timing::Routine,
            scaling: false,
            cpu_sweep: false,
            workers: NonZeroUsize::MIN,
            list: false,
            catalog: false,
            validate_only: false,
            profile_ms: None,
            blas_only: false,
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
                    let seconds = value().parse().expect("positive seconds");
                    assert!(seconds > 0, "seconds must be positive");
                    options.time = Duration::from_secs(seconds);
                }
                "--sample-ms" => {
                    let ms = value().parse().expect("positive milliseconds");
                    assert!(ms > 0, "sample duration must be positive");
                    options.sample_floor = Some(Duration::from_millis(ms));
                }
                "--rounds" => {
                    options.rounds = value().parse().expect("positive rounds");
                    assert!(options.rounds > 0, "rounds must be positive");
                    options.explicit_rounds = true;
                }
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
                "--case-id" => options.exact_cases.push(value()),
                "--case-file" => {
                    let path = value();
                    let contents = fs::read_to_string(&path)
                        .unwrap_or_else(|error| panic!("cannot read case list {path}: {error}"));
                    let before = options.exact_cases.len();
                    options.exact_cases.extend(
                        contents
                            .lines()
                            .map(|line| line.split('#').next().unwrap().trim())
                            .filter(|id| !id.is_empty())
                            .map(str::to_owned),
                    );
                    assert!(
                        options.exact_cases.len() > before,
                        "case list {path} is empty"
                    );
                }
                "--out" => options.out = Some(value().into()),
                "--blas-only" => options.blas_only = true,
                "--seed" => options.seed = value().parse().expect("integer seed"),
                "--order-seed" => options.order_seed = value().parse().expect("integer order seed"),
                "--timing" => {
                    options.timing = match value().as_str() {
                        "routine" => Timing::Routine,
                        "include-reset" => Timing::IncludeReset,
                        other => panic!("unknown timing mode {other}"),
                    }
                }
                "--cpu-sweep" => options.cpu_sweep = true,
                "--scaling" => options.scaling = true,
                "--threads" => {
                    options.workers = value().parse().expect("positive CPU worker count")
                }
                "--list" => options.list = true,
                "--catalog" => options.catalog = true,
                "--validate-only" => options.validate_only = true,
                "--bench" => {}
                "--help" | "-h" => {
                    println!("blas_suite [--tier small|medium|large] [--out DIRECTORY]\n  [--seconds N | --sample-ms N] [--rounds N] [--seed N] [--order-seed N]\n  [--list | --catalog | --validate-only] [--blas-only]\n  [--timing routine|include-reset] [--scaling | --cpu-sweep] [--threads N]\n  [--backend openblas|portable|native|metal|cuda ...]\n  [--case SUBSTRING ...] [--case-id ID ...] [--case-file FILE]\n  [--profile-ms N with exactly one --backend and the signpost library]");
                    return None;
                }
                _ => panic!("unknown argument {arg}"),
            }
        }
        if options.rounds == 0 {
            options.rounds = [5, 7, 9][options.tier];
        }
        if options.backends.is_empty() {
            options.backends = Backend::ALL
                .into_iter()
                .filter(|&mode| mode.compiled() && (!options.scaling || mode != Backend::Gpu))
                .collect();
        }
        for &backend in &options.backends {
            assert!(
                backend.compiled(),
                "{} backend was not compiled in",
                backend.name()
            );
        }
        assert!(
            options.workers.get() == 1 || options.scaling || options.cpu_sweep,
            "multiple CPU workers require --scaling or --cpu-sweep"
        );
        assert!(
            !options.cpu_sweep
                || (!options.scaling
                    && cfg!(feature = "threading")
                    && matches!(
                        options.backends.as_slice(),
                        [Backend::OpenBlas, Backend::Portable | Backend::Native]
                    )),
            "--cpu-sweep requires threading and OpenBLAS paired with portable or native Rust"
        );
        assert!(
            !options.scaling || !options.backends.contains(&Backend::Gpu),
            "--scaling compares the three CPU arms"
        );
        assert!(
            options.workers.get() == 1 || cfg!(feature = "threading"),
            "multiple CPU workers require the threading feature"
        );
        assert!(
            options.profile_ms.is_none() || options.backends.len() == 1,
            "--profile-ms requires exactly one selected backend"
        );
        assert!(
            !options.validate_only || options.profile_ms.is_none(),
            "--validate-only and --profile-ms are mutually exclusive"
        );
        assert!(
            options.sample_floor.is_none()
                || options.time.is_zero() && options.profile_ms.is_none(),
            "--sample-ms is mutually exclusive with --seconds and --profile-ms"
        );
        assert!(
            usize::from(options.list)
                + usize::from(options.catalog)
                + usize::from(options.validate_only)
                <= 1,
            "--list, --catalog, and --validate-only are mutually exclusive"
        );
        Some(options)
    }

    fn rounds_for(&self, workflow: bool) -> usize {
        if workflow && !self.explicit_rounds {
            self.rounds.min(5)
        } else {
            self.rounds
        }
    }

    fn budgets(&self, blas: usize, lapack: usize, workflow: usize) -> [Duration; 3] {
        if let Some(floor) = self.sample_floor {
            let estimate = |cases: usize, workflow| {
                let samples =
                    cases as f64 * self.backends.len() as f64 * self.rounds_for(workflow) as f64;
                floor.mul_f64(samples)
            };
            return [
                estimate(blas, false),
                estimate(lapack, false),
                estimate(workflow, true),
            ];
        }
        let base = Duration::from_secs([600, 1800, 3600][self.tier]);
        let mut weights = match (lapack > 0, workflow > 0) {
            (true, true) => [25, 4, 1],
            (true, false) => [25, 5, 0],
            (false, true) => [25, 0, 5],
            (false, false) => [25, 0, 0],
        };
        if blas == 0 {
            weights[0] = 0;
        }
        if self.time.is_zero() {
            return weights.map(|weight| (base / 25) * weight);
        }
        let total: u32 = weights.iter().sum();
        let mut budgets = weights.map(|weight| (self.time / total) * weight);
        let first = weights.iter().position(|&weight| weight != 0).unwrap();
        budgets[first] += self.time - budgets.iter().sum::<Duration>();
        budgets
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
    phase_start: Instant,
    phase_budget: Duration,
    remaining: usize,
    raw: BufWriter<File>,
    summary: BufWriter<File>,
    comparison: BufWriter<File>,
    validation: BufWriter<File>,
    invalid: usize,
    profile: Option<profile::Profile>,
}

struct Workload<'a> {
    id: &'a str,
    level: &'a str,
    work: f64,
    unit: &'a str,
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
        call: impl FnMut(&mut Context, Backend, &mut [T], usize) -> Route,
    ) {
        self.compare_with_reference(case, seed, copy, variants, setup_us, close, None, call);
    }

    fn compare_with_reference<T: Copy + std::fmt::Debug>(
        &mut self,
        case: &cases::Case,
        seed: &[T],
        copy: bool,
        variants: usize,
        setup_us: f64,
        close: impl Fn(T, T) -> bool,
        independent_reference: Option<&[T]>,
        mut call: impl FnMut(&mut Context, Backend, &mut [T], usize) -> Route,
    ) {
        let mut output = seed.to_vec();
        let mut reference = seed.to_vec();
        let modes = &self.options.backends;
        let mut valid = vec![true; modes.len()];
        if let Some(expected) = independent_reference {
            assert_eq!(
                expected.len(),
                seed.len().checked_mul(variants).expect("reference size"),
                "an independent reference is needed for every variant"
            );
        }
        let reference_mode = if compare_library::is_blis() {
            Backend::Portable
        } else {
            Backend::OpenBlas
        };
        // Every rotating buffer gets checked with a separate, identical seed.
        for variant in 0..variants {
            reference.copy_from_slice(seed);
            if let Some(expected) = independent_reference {
                let first = variant * seed.len();
                reference.copy_from_slice(&expected[first..first + seed.len()]);
            } else {
                call(&mut self.ctx, reference_mode, &mut reference, variant);
            }
            for (index, &mode) in modes.iter().enumerate() {
                if (mode == reference_mode && independent_reference.is_none()) || !valid[index] {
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
        if self.options.validate_only {
            self.remaining -= 1;
            return;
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
        let workload = Workload {
            id: case.id(),
            level: ["", "1", "2", "3"][usize::from(case.level())],
            work: case.work,
            unit: case.unit,
        };
        let preparations =
            if cfg!(all(feature = "x86", target_arch = "x86_64")) && modes == &[Backend::Native] {
                [0., 0., setup_us, 0.]
            } else {
                [0., 0., 0., setup_us]
            };
        if copy && self.options.timing == Timing::Routine {
            // Reset a bounded pool of destinations before timing a batch.
            // This keeps per-call timer overhead out of small BLAS samples.
            let row_bytes = std::mem::size_of_val(seed).max(1);
            let batch_limit = ((8 << 20) / row_bytes).clamp(1, 128);
            let mut outputs = vec![output; batch_limit];
            self.measure_batches(
                workload,
                &valid,
                preparations,
                &mut outputs,
                batch_limit,
                |_, _| {},
                |ctx, mode, outputs, calls| {
                    let count = calls.len();
                    let outputs = &mut outputs[..count];
                    for output in outputs.iter_mut() {
                        output.copy_from_slice(black_box(seed));
                    }
                    let mut routes = 0;
                    let start = Instant::now();
                    for (i, output) in calls.zip(outputs) {
                        routes |=
                            call(ctx, mode, black_box(output.as_mut_slice()), i % variants) as u8;
                        black_box(output);
                    }
                    (start.elapsed(), routes)
                },
            );
            return;
        }
        self.measure(
            workload,
            &valid,
            preparations,
            &mut output,
            |output, _| {
                output.copy_from_slice(black_box(seed));
            },
            |ctx, mode, output, i| {
                if copy {
                    output.copy_from_slice(black_box(seed));
                }
                let route = call(ctx, mode, black_box(output.as_mut_slice()), i % variants);
                black_box(output);
                route
            },
        );
    }

    fn measure<T>(
        &mut self,
        case: Workload<'_>,
        valid: &[bool],
        preparations: [f64; 4],
        state: &mut T,
        start_sample: impl FnMut(&mut T, Backend),
        mut call: impl FnMut(&mut Context, Backend, &mut T, usize) -> Route,
    ) {
        self.measure_batches(
            case,
            valid,
            preparations,
            state,
            65_536,
            start_sample,
            |ctx, mode, state, calls| {
                let mut routes = 0;
                let start = Instant::now();
                for i in calls {
                    routes |= call(ctx, mode, state, i) as u8;
                }
                (start.elapsed(), routes)
            },
        );
    }

    fn measure_with_prepare<T>(
        &mut self,
        case: Workload<'_>,
        valid: &[bool],
        setup_us: f64,
        state: &mut T,
        mut prepare: impl FnMut(&mut T, Backend, usize),
        mut call: impl FnMut(&mut Context, Backend, &mut T, usize) -> Route,
    ) {
        let preparations = [0., 0., 0., setup_us];
        if self.options.timing == Timing::IncludeReset {
            self.measure(
                case,
                valid,
                preparations,
                state,
                |_, _| {},
                |ctx, mode, state, i| {
                    prepare(state, mode, i);
                    call(ctx, mode, state, i)
                },
            );
        } else {
            self.measure_batches(
                case,
                valid,
                preparations,
                state,
                65_536,
                |_, _| {},
                |ctx, mode, state, calls| {
                    let mut routes = 0;
                    let mut elapsed = Duration::ZERO;
                    for i in calls {
                        prepare(state, mode, i);
                        let start = Instant::now();
                        routes |= call(ctx, mode, state, i) as u8;
                        elapsed += start.elapsed();
                    }
                    (elapsed, routes)
                },
            );
        }
    }

    fn measure_batches<T>(
        &mut self,
        case: Workload<'_>,
        valid: &[bool],
        preparations: [f64; 4],
        state: &mut T,
        batch_limit: usize,
        mut start_sample: impl FnMut(&mut T, Backend),
        mut run_batch: impl FnMut(&mut Context, Backend, &mut T, Range<usize>) -> (Duration, u8),
    ) {
        if self.options.validate_only {
            self.remaining -= 1;
            return;
        }
        let modes = &self.options.backends;
        let measurement = if case.level == "workflow" {
            "end-to-end"
        } else {
            self.options.timing.name()
        };
        let rounds = self.options.rounds_for(case.level == "workflow");
        let mut samples = vec![Vec::with_capacity(rounds); modes.len()];
        let mut mode_order: Vec<_> = (0..modes.len()).filter(|&i| valid[i]).collect();
        let case_budget = self
            .phase_budget
            .saturating_sub(self.phase_start.elapsed())
            .as_secs_f64()
            / self.remaining as f64;
        let fixed_timing = self.options.sample_floor.is_some();
        let seconds = self.options.sample_floor.map_or_else(
            || case_budget / mode_order.len().max(1) as f64 / rounds as f64,
            |duration| duration.as_secs_f64(),
        );
        let case_seed = fixture_data::keyed_seed(self.options.order_seed, case.id);
        shuffle(&mut mode_order, case_seed);
        let case_start = Instant::now();
        for round in 0..rounds {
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
                start_sample(state, mode);
                let wall = Instant::now();
                loop {
                    let start = Instant::now();
                    let (timed, routes) = run_batch(
                        &mut self.ctx,
                        mode,
                        state,
                        sample.calls..sample.calls + batch,
                    );
                    let batch_wall = start.elapsed().as_secs_f64();
                    sample.routes |= routes;
                    sample.seconds += timed.as_secs_f64();
                    sample.calls += batch;
                    let sample_time = if fixed_timing {
                        sample.seconds
                    } else {
                        wall.elapsed().as_secs_f64()
                    };
                    let remain = seconds - sample_time;
                    if remain <= 0. && sample.seconds > 0. {
                        break;
                    }
                    let desired = remain.clamp(0., 0.005);
                    let batch_time = if fixed_timing {
                        timed.as_secs_f64()
                    } else {
                        batch_wall
                    };
                    batch = ((desired / (batch_time / batch as f64).max(1e-10)) as usize)
                        .clamp(1, (batch * 8).min(batch_limit));
                }
                samples[index].push(sample);
                writeln!(
                    self.raw,
                    "{},{},{},{},{},{},{:.3},{:.3},{measurement},{},{:.6}",
                    case.id,
                    round + 1,
                    mode.name(),
                    Route::name(sample.routes),
                    sample.calls,
                    sample.seconds,
                    sample.ns(),
                    preparations[mode as usize],
                    self.options.workers,
                    wall.elapsed().as_secs_f64(),
                )
                .unwrap();
            }
            // Stop a time-limited case between complete backend rounds.
            if !fixed_timing
                && !self.options.explicit_rounds
                && case_start.elapsed().as_secs_f64() >= case_budget
            {
                break;
            }
        }
        self.write_summary(case, &samples, preparations, measurement);
    }

    fn write_summary(
        &mut self,
        case: Workload<'_>,
        samples: &[Vec<Sample>],
        preparations: [f64; 4],
        measurement: &str,
    ) {
        let modes = &self.options.backends;
        let baseline = self
            .options
            .backends
            .iter()
            .position(|&b| b == Backend::OpenBlas);
        let mut columns = [const { None }; 4];
        for (&mode, group) in modes.iter().zip(samples) {
            let column = Backend::ALL.iter().position(|&b| b == mode).unwrap();
            if group.is_empty() {
                writeln!(
                    self.summary,
                    "{},{},{},invalid,,0,,,,,{},,,{measurement},{}",
                    case.id,
                    case.level,
                    mode.name(),
                    case.unit,
                    self.options.workers,
                )
                .unwrap();
                columns[column] = Some((String::new(), "invalid"));
                continue;
            }
            let times: Vec<_> = group.iter().map(|s| s.ns()).collect();
            let center = median(times.clone());
            let min = times.iter().copied().fold(f64::INFINITY, f64::min);
            let max = times.iter().copied().fold(0., f64::max);
            let speedup = baseline.filter(|&i| !samples[i].is_empty()).map(|i| {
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
                let scale = if case.unit == "problems/s" { 1e9 } else { 1. };
                format!("{:.4}", scale * case.work / center)
            };
            let route = Route::name(group.iter().fold(0, |a, s| a | s.routes));
            columns[column] = Some((format!("{:.6}", center / 1000.), route));
            writeln!(
                self.summary,
                "{},{},{},ok,{},{},{:.3},{:.3},{:.3},{},{},{},{},{measurement},{}",
                case.id,
                case.level,
                mode.name(),
                route,
                group.len(),
                center,
                min,
                max,
                speedup.map(|v| format!("{v:.5}")).unwrap_or_default(),
                case.unit,
                rate,
                preparations[mode as usize],
                self.options.workers,
            )
            .unwrap();
        }
        write!(self.comparison, "{},{}", case.id, case.level).unwrap();
        for column in columns {
            let (us, route) = column.unwrap_or_else(|| (String::new(), ""));
            write!(self.comparison, ",{us},{route}").unwrap();
        }
        writeln!(self.comparison, ",{measurement},{}", self.options.workers).unwrap();
        self.raw.flush().unwrap();
        self.summary.flush().unwrap();
        self.comparison.flush().unwrap();
        self.validation.flush().unwrap();
        self.remaining -= 1;
        eprintln!(
            "{} completed at {:.1}s ({} cases left)",
            case.id,
            self.start.elapsed().as_secs_f64(),
            self.remaining
        );
    }
}

struct Selection {
    fixtures: Vec<cases::Case>,
    lapack: Vec<lapack_cases::Case>,
    application: Vec<workflows::Case>,
}

impl Selection {
    fn ids(&self) -> impl Iterator<Item = &str> {
        self.fixtures
            .iter()
            .map(cases::Case::id)
            .chain(self.lapack.iter().map(|case| case.id.as_str()))
            .chain(self.application.iter().map(workflows::Case::id))
    }

    fn write_catalog(&self, timing: Timing, mut output: impl Write) -> std::io::Result<()> {
        writeln!(
            output,
            "case\tlevel\troutine\tprecision\tm\tn\tk\tpad\tinc\ttransposes\tprotocol\tpeak_bytes"
        )?;
        for case in &self.fixtures {
            let transposes = match case.op {
                cases::Op::Gemm => format!("{}{}", cases::letter(case.ta), cases::letter(case.tb)),
                cases::Op::Gemv
                | cases::Op::Gbmv
                | cases::Op::Trmv
                | cases::Op::Trsv
                | cases::Op::Tbmv
                | cases::Op::Tbsv
                | cases::Op::Tpmv
                | cases::Op::Tpsv
                | cases::Op::Trmm
                | cases::Op::Trsm
                | cases::Op::Syrk
                | cases::Op::Syr2k
                | cases::Op::Herk
                | cases::Op::Her2k => cases::letter(case.ta).to_string(),
                _ => String::new(),
            };
            writeln!(
                output,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                case.id(),
                case.level(),
                case.routine(),
                case.precision.name(),
                case.m,
                case.n,
                case.k,
                case.pad,
                case.inc,
                transposes,
                timing.name(),
                case.peak_bytes()
            )?;
        }
        for case in &self.lapack {
            let (routine, precision, m, n, rhs, peak) = case.catalog();
            writeln!(
                output,
                "{}\tLAPACK\t{routine}\t{precision}\t{m}\t{n}\t{rhs}\t0\t1\t{}\t{}\t{peak}",
                case.id,
                case.transposes(),
                timing.name()
            )?;
        }
        for case in &self.application {
            let (routine, precision, m, n, k, peak) = case.catalog();
            writeln!(
                output,
                "{}\tworkflow\t{routine}\t{precision}\t{m}\t{n}\t{k}\t0\t1\t\tend-to-end\t{peak}",
                case.id()
            )?;
        }
        Ok(())
    }
}

fn select_cases(options: &Options) -> Selection {
    let any_filter = !options.filter.is_empty() || !options.exact_cases.is_empty();
    let selected = |id: &str| {
        !any_filter
            || options.filter.iter().any(|f| id.contains(f))
            || options.exact_cases.iter().any(|f| f == id)
    };
    let mut fixtures = cases::inventory(options.tier);
    fixtures.retain(|case| {
        if !selected(case.id()) {
            return false;
        }
        if !options.scaling {
            return true;
        }
        case.op == cases::Op::Gemm
            && matches!(case.precision, cases::Precision::S | cases::Precision::D)
            && !case.prepared
            && case.batch == 0
            && (any_filter
                || (case.m == case.n
                    && case.n == case.k
                    && matches!(case.n, 512 | 1024 | 2048 | 4096)
                    && case.ta == blas_rust::Transpose::None
                    && case.tb == blas_rust::Transpose::None
                    && case.pad == 0
                    && case.blocks == 1
                    && !case.scaled
                    && !case.accumulate))
    });
    let blas_only = options.blas_only || options.profile_ms.is_some() || options.scaling;
    let mut lapack = if blas_only {
        Vec::new()
    } else {
        lapack_cases::inventory(options.tier, &options.exact_cases)
    };
    lapack.retain(|case| selected(&case.id));
    let mut application = if blas_only || options.cpu_sweep {
        Vec::new()
    } else {
        workflows::inventory(options.tier)
    };
    application.retain(|case| selected(case.id()));
    let selected = Selection {
        fixtures,
        lapack,
        application,
    };
    let mut ids = std::collections::HashSet::new();
    for id in selected.ids() {
        assert!(ids.insert(id), "duplicate case ID {id}");
    }
    for id in &options.exact_cases {
        assert!(
            ids.contains(id.as_str()),
            "case {id} is unavailable in this tier and mode"
        );
    }
    assert!(!ids.is_empty(), "no matching cases");
    let mut selected = selected;
    shuffle(&mut selected.fixtures, options.order_seed);
    shuffle(&mut selected.lapack, options.order_seed);
    shuffle(&mut selected.application, options.order_seed);
    selected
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
    let selected = select_cases(&options);
    if options.list {
        for id in selected.ids() {
            println!("{id}");
        }
        return std::process::ExitCode::SUCCESS;
    }
    if options.catalog {
        selected
            .write_catalog(options.timing, std::io::stdout().lock())
            .unwrap();
        return std::process::ExitCode::SUCCESS;
    }
    let Selection {
        ref fixtures,
        ref lapack,
        ref application,
    } = selected;
    let [blas_budget, lapack_budget, workflow_budget] =
        options.budgets(fixtures.len(), lapack.len(), application.len());
    let case_count = fixtures.len() + lapack.len() + application.len();
    let start = Instant::now();
    let (portable, native) = (GemmWorkspace::portable(), GemmWorkspace::new());
    #[cfg(feature = "threading")]
    let (portable, native) = {
        let (mut portable, mut native) = (portable, native);
        if options.workers.get() > 1 {
            if options.backends.contains(&Backend::Portable) {
                portable
                    .set_num_threads(options.workers)
                    .expect("initialize portable GEMM workers");
            }
            if options.backends.contains(&Backend::Native) {
                native
                    .set_num_threads(options.workers)
                    .expect("initialize native GEMM workers");
            }
        }
        (portable, native)
    };
    if options.cpu_sweep {
        #[cfg(feature = "threading")]
        {
            let active = if options.backends.contains(&Backend::Native) {
                &native
            } else {
                &portable
            };
            assert_eq!(active.num_threads(), options.workers);
        }
    }
    let ctx = Context {
        portable,
        native,
        #[cfg(any(feature = "metal", feature = "cuda"))]
        gpu: GpuWorkspace::new(),
    };
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    if options.backends.contains(&Backend::Native) {
        assert_ne!(x86_name(), "unavailable");
    }
    #[cfg(all(feature = "sme", not(all(feature = "x86", target_arch = "x86_64"))))]
    if options.backends.contains(&Backend::Native) {
        assert!(
            blas_rust::sme::Sme::detect().is_some(),
            "SME unavailable; select portable and/or openblas"
        );
    }
    #[cfg(any(feature = "metal", feature = "cuda"))]
    if (!fixtures.is_empty() || !application.is_empty()) && options.backends.contains(&Backend::Gpu)
    {
        assert!(
            ctx.gpu.is_available(),
            "GPU unavailable; run with GPU access or select CPU backends"
        );
    }
    let config = std::env::var("OPENBLAS_VERBOSE").unwrap_or_default();
    let (vendor, core, threads) = if compare_library::is_blis() {
        assert!(
            lapack.is_empty() && application.is_empty(),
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
            ffi::openblas_set_num_threads(
                i32::try_from(options.workers.get()).expect("OpenBLAS worker count fits i32"),
            );
            (
                CStr::from_ptr(ffi::openblas_get_config())
                    .to_string_lossy()
                    .into_owned(),
                CStr::from_ptr(kernels::openblas_get_corename())
                    .to_string_lossy()
                    .into_owned(),
                kernels::openblas_get_num_threads(),
            )
        }
    };
    assert_eq!(threads as usize, options.workers.get(), "OpenBLAS did not accept the requested worker limit. Use a thread-enabled build for --scaling --threads N.");
    assert!(
        !vendor.contains("USE64BITINT"),
        "the benchmark requires the 32-bit CBLAS integer ABI"
    );
    let lapacke = (!lapack.is_empty() || !application.is_empty()).then(lapacke::Lapacke::open);
    let out = options.out.clone().unwrap_or_else(|| {
        PathBuf::from(format!(
            "target/blas-suite-{}",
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
    let mut manifest = BufWriter::new(File::create(out.join("cases.txt")).unwrap());
    for id in selected.ids() {
        writeln!(manifest, "{id}").unwrap();
    }
    manifest.flush().unwrap();
    let command_info = |program: &str, args: &[&str]| {
        std::process::Command::new(program)
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
            .unwrap_or_default()
    };
    let file_hash = |path: &str| {
        let mut hash = command_info("shasum", &["-a", "256", path]);
        if hash.is_empty() {
            hash = command_info("sha256sum", &[path]);
        }
        hash.split_whitespace()
            .next()
            .unwrap_or_default()
            .to_owned()
    };
    let mut cpu = command_info("sysctl", &["-n", "machdep.cpu.brand_string"]);
    if cpu.is_empty() {
        if let Ok(info) = fs::read_to_string("/proc/cpuinfo") {
            cpu = info
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(key, _)| key.trim() == "model name")
                .map_or_else(String::new, |(_, value)| value.trim().to_owned());
        }
    }
    let mut metadata = File::create(out.join("run.txt")).unwrap();
    writeln!(metadata, "arguments={:?}\ntier={}\ntarget_seconds={}\nrounds={}\nseed={}\ncase_count={}\nopenblas_config={}\nopenblas_core={}\nopenblas_threads={}\nopenblas_verbose={}\narchitecture={}\nos={}\nrevision={}\nrustc={}",
        env::args().skip(1).collect::<Vec<_>>(), ["small","medium","large"][options.tier],
        (blas_budget + lapack_budget + workflow_budget).as_secs_f64(), options.rounds, options.seed, case_count, vendor, core, threads,
        config, env::consts::ARCH, command_info("uname", &["-sr"]), command_info("git", &["rev-parse","HEAD"]),
        command_info("rustc", &["--version"])).unwrap();
    writeln!(
        metadata,
        "cpu={}\nworking_tree={:?}\nvendored_openblas_revision={}\nrustflags={:?}\nencoded_rustflags={:?}",
        cpu,
        command_info("git", &["status", "--porcelain"]),
        command_info("git", &["-C", "vendor/openblas", "rev-parse", "HEAD"]),
        env::var_os("RUSTFLAGS"),
        env::var_os("CARGO_ENCODED_RUSTFLAGS"),
    )
    .unwrap();
    writeln!(
        metadata,
        "compiled_sme={}\ncompiled_sme2_gemv={}\ncompiled_sme2_gemm={}\ncompiled_metal={}\ncompiled_cuda={}\ncompiled_threading={}",
        cfg!(feature = "sme"),
        cfg!(feature = "sme2-gemv"),
        cfg!(feature = "sme2-gemm"),
        cfg!(feature = "metal"), cfg!(feature = "cuda"),
        cfg!(feature = "threading"),
    )
    .unwrap();
    writeln!(metadata, "blas_case_count={}\nlapack_case_count={}\nworkflow_case_count={}\nblas_target_seconds={}\nlapack_target_seconds={}\nworkflow_target_seconds={}",
        fixtures.len(), lapack.len(), application.len(), blas_budget.as_secs_f64(), lapack_budget.as_secs_f64(), workflow_budget.as_secs_f64()).unwrap();
    let image = lapacke::openblas_image();
    if let Some(path) = image.to_str() {
        let hash = file_hash(path);
        writeln!(metadata, "openblas_image={path}\nopenblas_sha256={}", hash).unwrap();
        if let Ok(expected) = env::var("BLAS_COMPARE_OPENBLAS_SHA256") {
            assert_eq!(
                hash, expected,
                "loaded a different OpenBLAS library at {path}"
            );
        }
    }
    writeln!(
        metadata,
        "workflow_rounds={}\norder_seed={}\ntiming={}\ncpu_workers_requested={}\nscaling={}\nsample_ms={}",
        options.rounds_for(true),
        options.order_seed,
        if options.profile_ms.is_some() {
            "profile-include-reset"
        } else {
            options.timing.name()
        },
        options.workers,
        options.scaling,
        options.sample_floor.map_or(0, |duration| duration.as_millis()),
    )
    .unwrap();
    writeln!(metadata, "cpu_sweep={}", options.cpu_sweep).unwrap();
    writeln!(metadata, "x86_dispatch={}", x86_name()).unwrap();
    if let Ok(flags) = env::var("OPENBLAS_BUILD_FLAGS") {
        writeln!(metadata, "openblas_build_flags={flags:?}").unwrap();
    }
    let worker_environment = [
        "OPENBLAS_NUM_THREADS",
        "OPENBLAS_DEFAULT_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_CORETYPE",
        "OPENBLAS_MAIN_FREE",
        "OMP_PROC_BIND",
        "OMP_PLACES",
        "GOMP_CPU_AFFINITY",
    ]
    .map(|key| (key, env::var_os(key)));
    writeln!(metadata, "worker_environment={worker_environment:?}").unwrap();
    writeln!(
        metadata,
        "load_start={:?}\nthermal_start={:?}\npower_start={:?}\nhardware_model={:?}",
        command_info("sysctl", &["-n", "vm.loadavg"]),
        command_info("pmset", &["-g", "therm"]),
        command_info("pmset", &["-g", "batt"]),
        command_info("sysctl", &["-n", "hw.model"]),
    )
    .unwrap();
    if let Ok(exe) = env::current_exe() {
        if let Some(exe) = exe.to_str() {
            let hash = file_hash(exe);
            writeln!(metadata, "benchmark_sha256={}", hash).unwrap();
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
        "case,round,backend,actual,calls,timed_seconds,ns_per_call,prepare_us,timing,cpu_workers,wall_seconds"
    )
    .unwrap();
    writeln!(summary,"case,level,backend,status,actual,rounds,median_ns,min_ns,max_ns,paired_speedup_vs_openblas,rate_unit,rate,prepare_us,timing,cpu_workers").unwrap();
    writeln!(comparison,"case,level,openblas_us,openblas_actual,portable_us,portable_actual,native_us,native_actual,{0}_us,{0}_actual,timing,cpu_workers", gpu::NAME).unwrap();
    writeln!(
        validation,
        "case\tbackend\tactual\tinput_variant\toutput_index\tactual_value\treference_value"
    )
    .unwrap();
    let profile = options.profile_ms.map(|ms| profile::Profile::new(&out, ms));
    let Selection {
        fixtures,
        lapack,
        application,
    } = selected;
    let mut runner = Runner {
        options,
        ctx,
        start,
        phase_start: start,
        phase_budget: blas_budget,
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
    let blas_elapsed = if blas_budget.is_zero() {
        Duration::ZERO
    } else {
        start.elapsed()
    };
    let mut lapack_elapsed = Duration::ZERO;
    let mut workflow_elapsed = Duration::ZERO;
    if let Some(lapacke) = lapacke.as_ref() {
        if !lapack.is_empty() {
            runner.phase_start = if blas_budget.is_zero() {
                start
            } else {
                Instant::now()
            };
            runner.phase_budget = lapack_budget;
            runner.remaining = lapack.len();
            for case in &lapack {
                lapack_cases::run(&mut runner, case, lapacke);
            }
            lapack_elapsed = runner.phase_start.elapsed();
        }
        if !application.is_empty() {
            runner.phase_start = if blas_budget.is_zero() && lapack_budget.is_zero() {
                start
            } else {
                Instant::now()
            };
            runner.phase_budget = workflow_budget;
            runner.remaining = application.len();
            for case in &application {
                workflows::run(&mut runner, case, lapacke);
            }
            workflow_elapsed = runner.phase_start.elapsed();
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    writeln!(
        metadata,
        "elapsed_seconds={elapsed:.6}\nblas_elapsed_seconds={:.6}\nlapack_elapsed_seconds={:.6}\nworkflow_elapsed_seconds={:.6}\ninvalid_case_backend_pairs={}\nload_end={:?}\nthermal_end={:?}\npower_end={:?}\nstatus={}",
        blas_elapsed.as_secs_f64(),
        lapack_elapsed.as_secs_f64(),
        workflow_elapsed.as_secs_f64(),
        runner.invalid,
        command_info("sysctl", &["-n", "vm.loadavg"]),
        command_info("pmset", &["-g", "therm"]),
        command_info("pmset", &["-g", "batt"]),
        if runner.options.validate_only { "validated" } else { "complete" },
    )
    .unwrap();
    eprintln!(
        "Completed in {:.1}s with {} validation failures. Results in {}",
        elapsed,
        runner.invalid,
        out.display()
    );
    if runner.invalid != 0 {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}
