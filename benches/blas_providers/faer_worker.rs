use blas_rust::Transpose::{self, ConjugateTranspose as H, None as N};
use faer::{linalg::matmul::matmul_with_conj, Accum, Conj, MatMut, MatRef, Par};
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

#[path = "../blas_suite/cases.rs"]
#[allow(dead_code)]
mod broad;
#[path = "../blas_suite/fixture_data.rs"]
#[allow(dead_code)]
mod fixture_data;
#[path = "../blas_compare/cases.rs"]
#[allow(dead_code)]
mod intel;
use fixture_data::Data;
use intel as cases;
#[path = "factors.rs"]
mod factors;
#[path = "../blas_compare/lapack_fixture.rs"]
mod lapack_fixture;

struct Case {
    id: String,
    precision: broad::Precision,
    m: usize,
    n: usize,
    k: usize,
    ta: Transpose,
    tb: Transpose,
    pad: usize,
    variants: usize,
    alpha: f64,
    beta: f64,
    intel: bool,
    intel_example: bool,
}

fn inventory(tier: usize, use_intel: bool, all_sizes: bool) -> Vec<Case> {
    if use_intel {
        return intel::inventory(all_sizes)
            .into_iter()
            .filter(|case| case.routine.is_gemm())
            .map(|case| Case {
                id: case.id,
                precision: if case.routine == intel::Routine::Sgemm {
                    broad::Precision::S
                } else {
                    broad::Precision::D
                },
                m: case.m,
                n: case.n,
                k: case.k,
                ta: N,
                tb: N,
                pad: 0,
                variants: 1,
                alpha: 1.,
                beta: f64::from(case.intel_example),
                intel: true,
                intel_example: case.intel_example,
            })
            .collect();
    }
    broad::inventory(tier)
        .into_iter()
        .filter(|case| case.op == broad::Op::Gemm && case.batch == 0 && !case.prepared)
        .map(|case| {
            let (alpha, beta) = if case.accumulate {
                (1., 1.)
            } else if case.scaled {
                (0.75, -0.25)
            } else {
                (1., 0.)
            };
            Case {
                id: case.id().into(),
                precision: case.precision,
                m: case.m,
                n: case.n,
                k: case.k,
                ta: case.ta,
                tb: case.tb,
                pad: case.pad,
                variants: case.blocks,
                alpha,
                beta,
                intel: false,
                intel_example: false,
            }
        })
        .collect()
}

struct Options {
    tier: usize,
    intel: bool,
    all_sizes: bool,
    list: bool,
    validate_only: bool,
    include_reset: bool,
    cases: Option<PathBuf>,
    out: Option<PathBuf>,
    seed: u64,
    sample: Duration,
    rounds: usize,
    workers: usize,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self {
            tier: 0,
            intel: false,
            all_sizes: false,
            list: false,
            validate_only: false,
            include_reset: false,
            cases: None,
            out: None,
            seed: 20261212,
            sample: Duration::from_millis(100),
            rounds: 3,
            workers: 1,
        };
        let mut args = std::env::args().skip(1);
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
                        other => panic!("unknown tier {other}"),
                    }
                }
                "--intel" => options.intel = true,
                "--all-sizes" => options.all_sizes = true,
                "--list" => options.list = true,
                "--validate-only" => options.validate_only = true,
                "--timing" => {
                    options.include_reset = match value().as_str() {
                        "routine" => false,
                        "include-reset" => true,
                        other => panic!("unknown timing {other}"),
                    }
                }
                "--case-file" => options.cases = Some(value().into()),
                "--out" => options.out = Some(value().into()),
                "--seed" => options.seed = value().parse().expect("integer seed"),
                "--sample-ms" => options.sample = Duration::from_millis(value().parse().unwrap()),
                "--rounds" => options.rounds = value().parse().unwrap(),
                "--threads" => options.workers = value().parse().unwrap(),
                "--bench" => {}
                _ => panic!("unknown argument {arg}"),
            }
        }
        assert!(!options.sample.is_zero() && options.rounds > 0 && options.workers > 0);
        options
    }
}

trait Scalar: faer::traits::ComplexField + Copy {
    const EPSILON: f64;
    fn new(re: f64, im: f64) -> Self;
    fn parts(self) -> (f64, f64);
    fn scale(self, by: f64) -> Self {
        let (re, im) = self.parts();
        Self::new(re * by, im * by)
    }
}

macro_rules! scalar {
    ($real:ty, $complex:ty) => {
        impl Scalar for $real {
            const EPSILON: f64 = <$real>::EPSILON as f64;
            fn new(re: f64, _: f64) -> Self {
                re as Self
            }
            fn parts(self) -> (f64, f64) {
                (self as f64, 0.)
            }
        }
        impl Scalar for $complex {
            const EPSILON: f64 = <$real>::EPSILON as f64;
            fn new(re: f64, im: f64) -> Self {
                Self::new(re as $real, im as $real)
            }
            fn parts(self) -> (f64, f64) {
                (self.re as f64, self.im as f64)
            }
        }
    };
}
scalar!(f32, faer::c32);
scalar!(f64, faer::c64);

struct Product<'a, V: Scalar> {
    case: &'a Case,
    left: Vec<MatRef<'a, V>>,
    right: MatRef<'a, V>,
    seed: &'a [V],
    par: Par,
}

fn operand<V: Scalar>(
    data: &[V],
    rows: usize,
    cols: usize,
    pad: usize,
    op: Transpose,
) -> MatRef<'_, V> {
    let view = if op == N {
        MatRef::from_row_major_slice_with_stride(data, rows, cols, cols + pad)
    } else {
        MatRef::from_row_major_slice_with_stride(data, cols, rows, rows + pad).transpose()
    };
    view.as_dyn_stride()
}

impl<V: Scalar> Product<'_, V> {
    fn call(&self, variant: usize, out: &mut [V]) {
        let Case {
            m,
            n,
            pad,
            ta,
            tb,
            alpha,
            beta,
            ..
        } = *self.case;
        let mut out =
            MatMut::from_column_major_slice_with_stride_mut(out, n, m, n + pad).transpose_mut();
        if beta != 0. && beta != 1. {
            for j in 0..n {
                for i in 0..m {
                    out[(i, j)] = out[(i, j)].scale(beta);
                }
            }
        }
        matmul_with_conj(
            out,
            if beta == 0. {
                Accum::Replace
            } else {
                Accum::Add
            },
            self.left[variant],
            if ta == H { Conj::Yes } else { Conj::No },
            self.right,
            if tb == H { Conj::Yes } else { Conj::No },
            V::new(alpha, 0.),
            self.par,
        );
    }

    fn check(&self, variant: usize, out: &[V], repetitions: usize) -> Result<(), String> {
        let Case {
            m,
            n,
            k,
            pad,
            ta,
            tb,
            alpha,
            beta,
            ..
        } = *self.case;
        let extent = |n: usize| -> Vec<usize> {
            let mut indices = (0..9).map(|i| i * (n - 1) / 8).collect::<Vec<_>>();
            indices.extend([15, 16, 31, 32, 63, 64].into_iter().filter(|&i| i < n));
            indices.sort_unstable();
            indices.dedup();
            indices
        };
        // A common bound keeps small rectangular cases on the full-output check.
        let small = m.saturating_mul(n).saturating_mul(k) <= 1_000_000;
        let rows = if small { (0..m).collect() } else { extent(m) };
        let cols = if small { (0..n).collect() } else { extent(n) };
        let bound = 32. * V::EPSILON * (2. + (k as f64).log2());
        for i in rows {
            for &j in &cols {
                let mut re = 0.;
                let mut im = 0.;
                let mut magnitude = 0.;
                for p in 0..k {
                    let (ar, mut ai) = self.left[variant][(i, p)].parts();
                    let (br, mut bi) = self.right[(p, j)].parts();
                    if ta == H {
                        ai = -ai;
                    }
                    if tb == H {
                        bi = -bi;
                    }
                    re += ar * br - ai * bi;
                    im += ar * bi + ai * br;
                    magnitude += (ar.abs() + ai.abs()) * (br.abs() + bi.abs());
                }
                let index = i * (n + pad) + j;
                let (got_re, got_im) = out[index].parts();
                let (seed_re, seed_im) = self.seed[index].parts();
                let factor = alpha * repetitions as f64;
                let re = factor * re + beta * seed_re;
                let im = factor * im + beta * seed_im;
                let scale =
                    1. + factor.abs() * magnitude + beta.abs() * (seed_re.abs() + seed_im.abs());
                let error = (got_re - re).abs().max((got_im - im).abs());
                if !error.is_finite() || error > bound * scale {
                    return Err(format!(
                        "element {i},{j}: error={error}, tolerance={}",
                        bound * scale
                    ));
                }
            }
        }
        for (row, initial) in out
            .chunks_exact(n + pad)
            .zip(self.seed.chunks_exact(n + pad))
        {
            if row[n..]
                .iter()
                .zip(&initial[n..])
                .any(|(&a, &b)| a.parts() != b.parts())
            {
                return Err("output padding changed".into());
            }
        }
        Ok(())
    }
}

fn matrix<V: Scalar>(data: &mut Data, rows: usize, cols: usize, pad: usize) -> Vec<V> {
    (0..rows * (cols + pad))
        .map(|i| {
            let (re, im) = (data.next(), data.next());
            if i % (cols + pad) < cols {
                V::new(re, im)
            } else {
                V::new(-33., 15.)
            }
        })
        .collect()
}

fn run<V: Scalar>(
    case: &Case,
    options: &Options,
    samples: &mut impl Write,
) -> Result<Vec<f64>, String> {
    let Case {
        m,
        n,
        k,
        pad,
        ta,
        tb,
        variants,
        beta,
        ..
    } = *case;
    let (ar, ac) = if ta == N { (m, k) } else { (k, m) };
    let (br, bc) = if tb == N { (k, n) } else { (n, k) };
    let mut data = Data::new(options.seed, &case.id);
    let left: Vec<Vec<V>> = if case.intel_example {
        vec![(0..m * k)
            .map(|p| V::new((p / k + p % k * m + 1) as f64, 0.))
            .collect()]
    } else {
        (0..variants)
            .map(|_| matrix(&mut data, ar, ac, pad))
            .collect()
    };
    let right: Vec<V> = if case.intel_example {
        (0..k * n)
            .map(|p| V::new(-((p / n + p % n * k + 1) as f64), 0.))
            .collect()
    } else {
        matrix(&mut data, br, bc, pad)
    };
    let seed = if case.intel {
        vec![V::new(0., 0.); m * n]
    } else {
        matrix(&mut data, m, n, pad)
    };
    let product = Product {
        case,
        left: left
            .iter()
            .map(|data| operand(data, m, k, pad, ta))
            .collect(),
        right: operand(&right, k, n, pad, tb),
        seed: &seed,
        par: if options.workers == 1 {
            Par::Seq
        } else {
            Par::rayon(options.workers)
        },
    };
    let mut out = seed.clone();
    for i in 0..variants {
        out.copy_from_slice(&seed);
        product.call(i, &mut out);
        product.check(i, &out, 1)?;
    }
    if options.validate_only {
        return Ok(Vec::new());
    }
    let reset = beta != 0.;
    let outputs_per_batch = if reset {
        ((8 << 20) / std::mem::size_of_val(seed.as_slice())).clamp(1, 128)
    } else {
        1
    };
    let mut outputs = vec![
        out;
        if case.intel_example {
            1
        } else {
            outputs_per_batch
        }
    ];
    let batch = if m.saturating_mul(n).saturating_mul(k) <= 262_144 {
        128
    } else {
        1
    };
    let route = if beta == 0. || beta == 1. {
        "faer"
    } else {
        "faer-composed-beta"
    };
    let mut times = Vec::new();
    for round in 1..=options.rounds {
        let mut elapsed = Duration::ZERO;
        let mut calls = 0;
        let wall = Instant::now();
        if case.intel_example {
            let out = &mut outputs[0];
            out.copy_from_slice(&seed);
            product.call(0, out);
            let start = Instant::now();
            for _ in 0..100 {
                product.call(0, black_box(out));
            }
            elapsed = start.elapsed();
            calls = 100;
            product.check(0, out, 101)?;
        } else {
            while elapsed < options.sample {
                let count = if reset {
                    batch.min(outputs.len())
                } else {
                    batch
                };
                if reset && !options.include_reset {
                    for out in &mut outputs[..count] {
                        out.copy_from_slice(&seed);
                    }
                }
                let start = Instant::now();
                for i in 0..count {
                    let out = &mut outputs[if reset { i } else { 0 }];
                    if reset && options.include_reset {
                        out.copy_from_slice(&seed);
                    }
                    product.call((calls + i) % variants, black_box(out));
                    black_box(out);
                }
                elapsed += start.elapsed();
                calls += count;
            }
        }
        let seconds = elapsed.as_secs_f64();
        let ns = seconds * 1e9 / calls as f64;
        let wall = wall.elapsed().as_secs_f64();
        writeln!(
            samples,
            "{},{round},faer,{route},{calls},{seconds},{ns},0,{wall}",
            case.id
        )
        .expect("write raw sample");
        times.push(ns);
    }
    Ok(times)
}

struct SolveCase {
    id: String,
    order: usize,
    rhs: usize,
    reuse: usize,
    cholesky: bool,
}

fn solve_all(
    factor: &impl faer::linalg::solvers::Solve<f64>,
    input: &[f64],
    order: usize,
    rhs: usize,
) -> Vec<f64> {
    let mut solutions = input.to_vec();
    for x in solutions.chunks_exact_mut(order * rhs) {
        factor.solve_in_place(MatMut::from_row_major_slice_mut(x, order, rhs));
    }
    solutions
}

fn solve_inventory(tier: usize) -> Vec<SolveCase> {
    let mut cases = Vec::new();
    for (level, (order, rhs)) in [(128, 1), (512, 8), (2048, 8)]
        .into_iter()
        .enumerate()
        .take(tier + 1)
    {
        let counts: &[usize] = if level == 0 { &[1, 8] } else { &[1, 8, 32] };
        for (family, cholesky) in [("lu", false), ("chol", true)] {
            cases.extend(counts.iter().map(|&reuse| SolveCase {
                id: format!("workflow-solve-{family}-{order}-rhs{rhs}-reuse{reuse}"),
                order,
                rhs,
                reuse,
                cholesky,
            }));
        }
    }
    cases
}

fn run_solve(
    case: &SolveCase,
    options: &Options,
    samples: &mut impl Write,
) -> Result<Vec<f64>, String> {
    let SolveCase {
        order,
        rhs,
        reuse,
        cholesky,
        ..
    } = *case;
    let mut data = Data::new(options.seed, &case.id);
    // Match the repeated-solve workload's original coefficient and solution generators.
    let mut a: Vec<_> = (0..order * order)
        .map(|_| data.next() / order as f64)
        .collect();
    if cholesky {
        for i in 0..order {
            for j in 0..i {
                a[i * order + j] = a[j * order + i];
            }
        }
    }
    for i in 0..order {
        a[i * order + i] = 2. + data.next().abs();
    }
    if !cholesky {
        a.rotate_left(order * 3);
    }
    let expected: Vec<_> = (0..reuse * order * rhs).map(|_| data.next()).collect();
    let mut right_hand_sides = Vec::with_capacity(expected.len());
    for x in expected.chunks_exact(order * rhs) {
        for row in a.chunks_exact(order) {
            for j in 0..rhs {
                right_hand_sides.push(
                    row.iter()
                        .zip(x.iter().skip(j).step_by(rhs))
                        .map(|(&a, &x)| a * x)
                        .sum::<f64>(),
                );
            }
        }
    }
    let a = MatRef::from_row_major_slice(&a, order, order);
    let call = || {
        if cholesky {
            a.llt(faer::Side::Lower)
                .map(|factor| solve_all(&factor, &right_hand_sides, order, rhs))
                .map_err(|error| format!("{error:?}"))
        } else {
            Ok(solve_all(
                &a.partial_piv_lu(),
                &right_hand_sides,
                order,
                rhs,
            ))
        }
    };
    for (i, (got, expected)) in call()?.into_iter().zip(expected).enumerate() {
        if !got.is_finite() || (got - expected).abs() > 2e-10 * (1. + expected.abs()) {
            return Err(format!(
                "solution entry {i}: {got:e} differs from {expected:e}"
            ));
        }
    }
    if options.validate_only {
        return Ok(Vec::new());
    }
    let mut times = Vec::new();
    for round in 1..=options.rounds {
        let start = Instant::now();
        let mut calls = 0;
        while start.elapsed() < options.sample || calls == 0 {
            black_box(call()?);
            calls += 1;
        }
        let elapsed = start.elapsed().as_secs_f64();
        let ns = elapsed * 1e9 / f64::from(calls);
        writeln!(
            samples,
            "{},{round},faer,faer,{calls},{elapsed},{ns},0,{elapsed}",
            case.id
        )
        .expect("write raw sample");
        times.push(ns);
    }
    Ok(times)
}

pub fn main() -> ExitCode {
    let options = Options::parse();
    let available = inventory(options.tier, options.intel, options.all_sizes);
    let solves = if options.intel {
        Vec::new()
    } else {
        solve_inventory(options.tier)
    };
    let factors = if options.intel {
        factors::inventory(options.all_sizes)
    } else {
        Vec::new()
    };
    if options.list {
        for case in available {
            println!("{}", case.id);
        }
        for case in solves {
            println!("{}", case.id);
        }
        for case in factors {
            println!("{}", case.id);
        }
        return ExitCode::SUCCESS;
    }
    faer::set_global_parallelism(if options.workers == 1 {
        Par::Seq
    } else {
        Par::rayon(options.workers)
    });
    let cases = fs::read_to_string(options.cases.as_ref().expect("a case manifest"))
        .expect("read case manifest");
    let out = options.out.as_ref().expect("an output directory");
    fs::create_dir(out).expect("create fresh output directory");
    let mut samples = BufWriter::new(File::create(out.join("samples.csv")).unwrap());
    let mut summary = BufWriter::new(File::create(out.join("summary.csv")).unwrap());
    let mut validation = BufWriter::new(File::create(out.join("validation.tsv")).unwrap());
    writeln!(
        samples,
        "case,round,backend,actual,calls,timed_seconds,ns_per_call,prepare_us,wall_seconds"
    )
    .unwrap();
    writeln!(summary, "case,backend,status,actual,median_ns,prepare_us").unwrap();
    writeln!(validation, "case\tmessage").unwrap();
    let mut invalid = 0;
    for id in cases.lines() {
        let (result, route) = if let Some(case) = available.iter().find(|case| case.id == id) {
            use broad::Precision::*;
            let result = match case.precision {
                S => run::<f32>(case, &options, &mut samples),
                D => run::<f64>(case, &options, &mut samples),
                C => run::<faer::c32>(case, &options, &mut samples),
                Z => run::<faer::c64>(case, &options, &mut samples),
            };
            let route = if case.beta == 0. || case.beta == 1. {
                "faer"
            } else {
                "faer-composed-beta"
            };
            (result, route)
        } else if let Some(case) = solves.iter().find(|case| case.id == id) {
            (run_solve(case, &options, &mut samples), "faer")
        } else {
            let case = factors
                .iter()
                .find(|case| case.id == id)
                .expect("unsupported faer case");
            (factors::run(case, &options, &mut samples), "faer")
        };
        match result {
            Ok(mut times) if !times.is_empty() => {
                times.sort_by(f64::total_cmp);
                let median = (times[(times.len() - 1) / 2] + times[times.len() / 2]) * 0.5;
                writeln!(summary, "{id},faer,ok,{route},{median},0").unwrap();
            }
            Ok(_) => {}
            Err(error) => {
                invalid += 1;
                writeln!(validation, "{id}\t{error}").unwrap();
                writeln!(summary, "{id},faer,invalid,{route},,0").unwrap();
            }
        }
        samples.flush().unwrap();
        summary.flush().unwrap();
        validation.flush().unwrap();
    }
    let status = if options.validate_only {
        "validated"
    } else {
        "complete"
    };
    fs::write(
        out.join("run.txt"),
        format!("status={status}\ninvalid_case_backend_pairs={invalid}\n"),
    )
    .unwrap();
    if invalid == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
