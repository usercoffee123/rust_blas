use super::lapack_cases::Lapacke;
use super::{Backend, Context, Route, Runner, Workload};
use blas_rust::{MatrixMut, MatrixRef};
use std::hint::black_box;
use std::io::Write;

const COLUMN_MAJOR: i32 = 102;

macro_rules! lapacke_fn {
    ($library:expr, $symbol:literal, $($parameter:ty),+ $(,)?) => {{
        let address = $library.symbol($symbol);
        // LAPACKE is loaded from the same LP64 OpenBLAS image as CBLAS.
        unsafe { std::mem::transmute::<_, unsafe extern "C" fn($($parameter),+) -> i32>(address) }
    }};
}

#[path = "workflows/inference.rs"]
mod inference;
#[path = "workflows/linear.rs"]
mod linear;
#[path = "workflows/pca.rs"]
mod pca;

pub(super) struct Case {
    id: String,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    RepeatedSolve {
        order: usize,
        rhs: usize,
        reuse: usize,
        positive_definite: bool,
    },
    Regression {
        m: usize,
        n: usize,
        rhs: usize,
        rank_deficient: bool,
    },
    RegressionAnchor(linear::Anchor),
    Pca {
        rows: usize,
        cols: usize,
        use_svd: bool,
    },
    Inference {
        rows: usize,
        width: usize,
        reuse: usize,
    },
}

impl Case {
    pub(super) fn id(&self) -> &str {
        &self.id
    }
}

pub(super) fn inventory(tier: usize) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut push = |id, kind| cases.push(Case { id, kind });
    for level in 0..=tier {
        let (order, rhs) = [(128, 1), (512, 8), (2048, 8)][level];
        let reuses: &[usize] = if level == 0 { &[1, 8] } else { &[1, 8, 32] };
        for positive_definite in [false, true] {
            let factor = if positive_definite { "chol" } else { "lu" };
            for &reuse in reuses {
                push(
                    format!("workflow-solve-{factor}-{order}-rhs{rhs}-reuse{reuse}"),
                    Kind::RepeatedSolve {
                        order,
                        rhs,
                        reuse,
                        positive_definite,
                    },
                );
            }
        }

        let (m, n) = [(256, 16), (4096, 128), (8192, 256)][level];
        let rhs_counts: &[usize] = if level == 0 { &[1] } else { &[1, 8] };
        for &rhs in rhs_counts {
            for rank_deficient in [false, true] {
                let method = if rank_deficient {
                    "gelsy-rank-deficient"
                } else {
                    "gels"
                };
                push(
                    format!("workflow-regression-{method}-{m}x{n}-rhs{rhs}"),
                    Kind::Regression {
                        m,
                        n,
                        rhs,
                        rank_deficient,
                    },
                );
            }
        }

        let (rows, cols) = [(512, 32), (4096, 128), (8192, 256)][level];
        for &use_svd in if level == 2 {
            &[false][..]
        } else {
            &[false, true][..]
        } {
            let method = if use_svd { "thin-svd" } else { "covariance" };
            push(
                format!("workflow-pca-{method}-{rows}x{cols}"),
                Kind::Pca {
                    rows,
                    cols,
                    use_svd,
                },
            );
        }

        let width = [512, 2048, 4096][level];
        let rows: &[usize] = if level == 0 { &[1, 16] } else { &[1, 16, 256] };
        for &rows in rows {
            for reuse in [1, 8] {
                push(
                    format!("workflow-inference-sgemm-{rows}x{width}x{width}-reuse{reuse}"),
                    Kind::Inference { rows, width, reuse },
                );
            }
        }
    }
    push(
        "workflow-regression-nist-longley".into(),
        Kind::RegressionAnchor(linear::Anchor::Longley),
    );
    push(
        "workflow-regression-nist-wampler1".into(),
        Kind::RegressionAnchor(linear::Anchor::Wampler1),
    );
    cases
}

pub(super) fn run(runner: &mut Runner, case: &Case, lapacke: &Lapacke) {
    let data = Data::new(runner.options.seed, case.id());
    match case.kind {
        Kind::RepeatedSolve {
            order,
            rhs,
            reuse,
            positive_definite,
        } => {
            linear::repeated_solve(
                runner,
                case,
                lapacke,
                data,
                order,
                rhs,
                reuse,
                positive_definite,
            );
        }
        Kind::Regression {
            m,
            n,
            rhs,
            rank_deficient,
        } => {
            linear::regression(runner, case, lapacke, data, m, n, rhs, rank_deficient);
        }
        Kind::RegressionAnchor(anchor) => linear::regression_anchor(runner, case, lapacke, anchor),
        Kind::Pca {
            rows,
            cols,
            use_svd,
        } => pca::run(runner, case, lapacke, rows, cols, use_svd),
        Kind::Inference { rows, width, reuse } => {
            inference::run(runner, case, data, rows, width, reuse)
        }
    }
}

struct Data(u64);

impl Data {
    fn new(seed: u64, id: &str) -> Self {
        Self(id.bytes().fold(seed, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(1099511628211)
        }))
    }

    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 48) as f64 - 32768.) / 32768.
    }
}

type CallResult<T> = Result<(T, Route), String>;

fn measure<T>(
    runner: &mut Runner,
    case: &Case,
    work: f64,
    unit: &str,
    mut call: impl FnMut(&mut Context, Backend) -> CallResult<T>,
    validate: impl Fn(&T) -> Result<(), String>,
) {
    let mut valid = vec![true; runner.options.backends.len()];
    for (index, &mode) in runner.options.backends.iter().enumerate() {
        let (error, route) = match call(&mut runner.ctx, mode) {
            Ok((result, route)) => (validate(&result).err(), Route::name(route as u8)),
            Err(error) => (Some(error), ""),
        };
        if let Some(error) = error {
            valid[index] = false;
            runner.invalid += 1;
            writeln!(
                runner.validation,
                "{}\t{}\t{}\t0\t\t{}\tvalidated result",
                case.id(),
                mode.name(),
                route,
                error
            )
            .unwrap();
        }
    }
    runner.measure(
        Workload {
            id: case.id(),
            level: "workflow",
            work,
            unit,
        },
        &valid,
        0.,
        &mut (),
        |_, _| {},
        |ctx, mode, _, _| {
            let (result, route) = call(ctx, mode)
                .unwrap_or_else(|error| panic!("{}: {}: {error}", case.id(), mode.name()));
            black_box(result);
            route
        },
    );
}

fn compare_values(got: &[f64], expected: &[f64], tolerance: f64) -> Result<(), String> {
    if got.len() != expected.len() {
        return Err(format!(
            "output length {}, expected {}",
            got.len(),
            expected.len()
        ));
    }
    for (i, (&got, &expected)) in got.iter().zip(expected).enumerate() {
        if !got.is_finite() || (got - expected).abs() > tolerance * (1. + expected.abs()) {
            return Err(format!("entry {i} is {got:e}, expected {expected:e}"));
        }
    }
    Ok(())
}

fn transpose<T: Copy>(a: &[T], m: usize, n: usize) -> Vec<T> {
    (0..n * m).map(|p| a[(p % m) * n + p / m]).collect()
}

fn transpose_into<T: Copy>(a: &[T], m: usize, n: usize, out: &mut [T]) {
    debug_assert_eq!(out.len(), m * n);
    for (p, value) in out.iter_mut().enumerate() {
        *value = a[(p % m) * n + p / m];
    }
}

fn mat<T>(values: &[T], rows: usize, cols: usize) -> MatrixRef<'_, T> {
    MatrixRef::new(values, rows, cols).unwrap()
}

fn mat_mut<T>(values: &mut [T], rows: usize, cols: usize) -> MatrixMut<'_, T> {
    MatrixMut::new(values, rows, cols).unwrap()
}

fn check_info(info: i32) -> Result<(), String> {
    if info == 0 {
        Ok(())
    } else {
        Err(format!("LAPACKE info {info}"))
    }
}
