use super::fixture_data::{column_major as transpose, Data};
use super::lapacke::{lapacke_fn, Lapacke, COL as COLUMN_MAJOR};
use super::{Backend, Context, Route, Runner, Workload};
use blas_rust::{MatrixMut, MatrixRef};
use std::hint::black_box;
use std::io::Write;

#[path = "workflows/inference.rs"]
mod inference;
#[path = "workflows/linear.rs"]
mod linear;
#[cfg(feature = "ndarray")]
#[path = "workflows/ndarray.rs"]
mod ndarray_workflow;
#[path = "workflows/pca.rs"]
mod pca;
#[path = "workflows/reuse.rs"]
mod reuse;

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
    PreparedSolve {
        kind: reuse::Solve,
        order: usize,
        rhs: usize,
        reuse: usize,
    },
    FixedProduct {
        shape: (usize, usize, usize),
        fixed: reuse::Fixed,
        reuse: usize,
        ready: bool,
    },
    #[cfg(feature = "ndarray")]
    NdarrayGemm {
        shape: (usize, usize, usize),
        variant: ndarray_workflow::Variant,
    },
}

impl Case {
    pub(super) fn id(&self) -> &str {
        &self.id
    }

    pub(super) fn catalog(&self) -> (&'static str, &'static str, usize, usize, usize, u64) {
        let peak = |elements: usize| elements as u64 * 8;
        match self.kind {
            Kind::RepeatedSolve {
                order,
                rhs,
                reuse,
                positive_definite,
            } => {
                let routine = if positive_definite { "posv" } else { "gesv" };
                (
                    routine,
                    "f64",
                    order,
                    order,
                    rhs,
                    peak(6 * order * order + 4 * order * rhs * reuse),
                )
            }
            Kind::Regression {
                m,
                n,
                rhs,
                rank_deficient,
            } => {
                let routine = if rank_deficient { "gelsy" } else { "gels" };
                (
                    routine,
                    "f64",
                    m,
                    n,
                    rhs,
                    peak(6 * m * n + 4 * m.max(n) * rhs),
                )
            }
            Kind::RegressionAnchor(anchor) => {
                let (m, n) = match anchor {
                    linear::Anchor::Longley => (16, 7),
                    linear::Anchor::Wampler1 => (21, 6),
                };
                ("gels", "f64", m, n, 1, peak(6 * m * n))
            }
            Kind::Pca {
                rows,
                cols,
                use_svd,
            } => {
                let routine = if use_svd {
                    "thin-svd"
                } else {
                    "covariance-eigen"
                };
                (
                    routine,
                    "f64",
                    rows,
                    cols,
                    cols,
                    peak(8 * rows * cols + 8 * cols * cols),
                )
            }
            Kind::Inference { rows, width, reuse } => (
                "gemm",
                "f32",
                rows,
                width,
                width,
                4 * (4 * width * width + 2 * rows * width * reuse) as u64,
            ),
            Kind::PreparedSolve {
                kind,
                order,
                rhs,
                reuse,
            } => {
                let (routine, factor) = match kind {
                    reuse::Solve::Lu => ("getrs", order * order),
                    reuse::Solve::Cholesky => ("potrs", order * order),
                    reuse::Solve::Banded => ("gbtrs", order * reuse::BAND_FACTOR_WIDTH),
                };
                (
                    routine,
                    "f64",
                    order,
                    order,
                    rhs,
                    peak(6 * factor + 4 * order * rhs * reuse),
                )
            }
            Kind::FixedProduct {
                shape: (m, n, k),
                fixed,
                reuse,
                ..
            } => {
                let rotating = match fixed {
                    reuse::Fixed::Left => n * k,
                    reuse::Fixed::Right => m * k,
                };
                (
                    "gemm",
                    "f32",
                    m,
                    n,
                    k,
                    4 * (4 * (m * k + n * k) + reuse * (m * n + rotating)) as u64,
                )
            }
            #[cfg(feature = "ndarray")]
            Kind::NdarrayGemm {
                shape: (m, n, k), ..
            } => ("gemm", "f64", m, n, k, peak(8 * (m * n + m * k + k * n))),
        }
    }
}

pub(super) fn inventory(tier: usize) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut push = |id, kind| cases.push(Case { id, kind });
    for level in 0..=tier {
        #[cfg(feature = "ndarray")]
        {
            let shape @ (m, n, k) = [(96, 112, 64), (512, 448, 384), (1024, 896, 768)][level];
            for variant in ndarray_workflow::Variant::ALL {
                push(
                    format!("workflow-ndarray-dgemm-{m}x{n}x{k}-{}", variant.name()),
                    Kind::NdarrayGemm { shape, variant },
                );
            }
        }
        let (order, rhs) = [(128, 1), (512, 8), (2048, 32)][level];
        let reuse_counts: &[usize] = if level == 0 { &[1, 4] } else { &[1, 8, 32] };
        for kind in reuse::Solve::ALL {
            for &reuse in reuse_counts {
                push(
                    format!(
                        "workflow-prepared-{}-{order}-rhs{rhs}-reuse{reuse}",
                        kind.name()
                    ),
                    Kind::PreparedSolve {
                        kind,
                        order,
                        rhs,
                        reuse,
                    },
                );
            }
        }
        for (shape @ (m, n, k), fixed) in [
            (
                [(96, 192, 160), (256, 512, 384), (1024, 768, 512)][level],
                reuse::Fixed::Left,
            ),
            (
                [(16, 512, 512), (64, 2048, 1024), (128, 4096, 2048)][level],
                reuse::Fixed::Right,
            ),
        ] {
            for &reuse in reuse_counts {
                for ready in [false, true] {
                    let scope = if ready {
                        "reuse-only"
                    } else {
                        "prepare-included"
                    };
                    push(
                        format!(
                            "workflow-reuse-sgemm-{m}x{n}x{k}-{}-reuse{reuse}-{scope}",
                            fixed.name()
                        ),
                        Kind::FixedProduct {
                            shape,
                            fixed,
                            reuse,
                            ready,
                        },
                    );
                }
            }
        }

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
        Kind::PreparedSolve {
            kind,
            order,
            rhs,
            reuse,
        } => reuse::prepared_solve(runner, case, lapacke, kind, order, rhs, reuse),
        Kind::FixedProduct {
            shape,
            fixed,
            reuse,
            ready,
        } => reuse::fixed_product(runner, case, shape, reuse, fixed, ready),
        #[cfg(feature = "ndarray")]
        Kind::NdarrayGemm { shape, variant } => ndarray_workflow::run(runner, case, shape, variant),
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
    measure_state(
        runner,
        case,
        work,
        unit,
        &mut (),
        |_| {},
        |ctx, mode, _| call(ctx, mode).map(|(result, route)| (result, route, 0.)),
        |_, result| validate(result),
    );
}

fn measure_state<T, U>(
    runner: &mut Runner,
    case: &Case,
    work: f64,
    unit: &str,
    state: &mut T,
    prepare_validation: impl Fn(&mut T),
    mut call: impl FnMut(&mut Context, Backend, &mut T) -> Result<(U, Route, f64), String>,
    validate: impl Fn(&T, &U) -> Result<(), String>,
) {
    let mut valid = vec![true; runner.options.backends.len()];
    let mut preparations = [0.; 4];
    for (index, &mode) in runner.options.backends.iter().enumerate() {
        prepare_validation(state);
        let (error, route) = match call(&mut runner.ctx, mode, state) {
            Ok((result, route, prepare_us)) => {
                preparations[mode as usize] = prepare_us;
                (validate(state, &result).err(), Route::name(route as u8))
            }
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
        preparations,
        state,
        |_, _| {},
        |ctx, mode, state, _| {
            let (result, route, _) = call(ctx, mode, state)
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
