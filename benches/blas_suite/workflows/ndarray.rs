use super::{measure_state, Case, Data, Route, Runner};
use crate::{ffi, Backend};
use blas_rust::ndarray_adapter::{CopyPolicy, NdarrayWorkspace};
use blas_rust::{LinearAlgebraWorkspace, MatrixMut, MatrixRef};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, ShapeBuilder};
use std::hint::black_box;

const PADDING: usize = 7;
const CANARY: f64 = 37.;

#[derive(Clone, Copy)]
enum Layout {
    Row,
    Column,
    Padded,
    Stepped,
}

impl Layout {
    fn storage(self, rows: usize, cols: usize) -> Array2<f64> {
        match self {
            Self::Row => Array2::from_elem((rows, cols), CANARY),
            Self::Column => Array2::from_elem((rows, cols).f(), CANARY),
            Self::Padded => Array2::from_elem((rows, cols + PADDING), CANARY),
            Self::Stepped => Array2::from_elem((rows, 2 * cols), CANARY),
        }
    }

    fn view(self, data: &Array2<f64>, cols: usize) -> ArrayView2<'_, f64> {
        match self {
            Self::Padded => data.slice(s![.., ..cols]),
            Self::Stepped => data.slice(s![.., ..;2]),
            _ => data.view(),
        }
    }

    fn view_mut(self, data: &mut Array2<f64>, cols: usize) -> ArrayViewMut2<'_, f64> {
        match self {
            Self::Padded => data.slice_mut(s![.., ..cols]),
            Self::Stepped => data.slice_mut(s![.., ..;2]),
            _ => data.view_mut(),
        }
    }

    fn row_stride(self, cols: usize) -> usize {
        match self {
            Self::Padded => cols + PADDING,
            Self::Stepped => 2 * cols,
            _ => cols,
        }
    }

    fn leading_dimension(self, rows: usize, cols: usize) -> i32 {
        match self {
            Self::Column => rows as i32,
            _ => self.row_stride(cols) as i32,
        }
    }

    fn copy_policy(self) -> CopyPolicy {
        match self {
            Self::Padded | Self::Stepped => CopyPolicy::Allow,
            _ => CopyPolicy::Reject,
        }
    }

    fn padding_ok(self, data: &Array2<f64>, cols: usize) -> bool {
        match self {
            Self::Padded => data.slice(s![.., cols..]).iter().all(|&v| v == CANARY),
            Self::Stepped => data.slice(s![.., 1..;2]).iter().all(|&v| v == CANARY),
            _ => true,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Variant {
    CoreRow,
    CorePadded,
    RowBorrowed,
    ColumnBorrowed,
    PaddedReused,
    SteppedReused,
    SteppedFresh,
    RowOwned,
}

impl Variant {
    pub(super) const ALL: [Self; 8] = [
        Self::CoreRow,
        Self::CorePadded,
        Self::RowBorrowed,
        Self::ColumnBorrowed,
        Self::PaddedReused,
        Self::SteppedReused,
        Self::SteppedFresh,
        Self::RowOwned,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::CoreRow => "core-row",
            Self::CorePadded => "core-padded",
            Self::RowBorrowed => "row-borrowed",
            Self::ColumnBorrowed => "column-borrowed",
            Self::PaddedReused => "padded-reused",
            Self::SteppedReused => "stepped-reused",
            Self::SteppedFresh => "stepped-fresh",
            Self::RowOwned => "row-owned-output",
        }
    }

    fn layout(self) -> Layout {
        match self {
            Self::ColumnBorrowed => Layout::Column,
            Self::CorePadded | Self::PaddedReused => Layout::Padded,
            Self::SteppedReused | Self::SteppedFresh => Layout::Stepped,
            _ => Layout::Row,
        }
    }
}

struct Fixture {
    a: Array2<f64>,
    b: Array2<f64>,
    out: Array2<f64>,
    // Used for the same stepped-array contract in the CBLAS arm. CBLAS
    // can address row padding but cannot address nonunit inner strides.
    staging: Option<[Array2<f64>; 3]>,
}

fn workspace(mode: Backend, policy: CopyPolicy) -> NdarrayWorkspace<f64> {
    let linear = if mode == Backend::Portable {
        LinearAlgebraWorkspace::portable()
    } else {
        LinearAlgebraWorkspace::new()
    };
    NdarrayWorkspace::with_workspace(linear, policy)
}

fn cblas(
    layout: Layout,
    (m, n, k): (usize, usize, usize),
    a: &Array2<f64>,
    b: &Array2<f64>,
    out: &mut Array2<f64>,
) {
    let order = if matches!(layout, Layout::Column) {
        super::COLUMN_MAJOR
    } else {
        ffi::ROW_MAJOR
    };
    // The full allocated storage is contiguous in the chosen order.
    unsafe {
        ffi::cblas_dgemm(
            order,
            ffi::NO_TRANS,
            ffi::NO_TRANS,
            m as i32,
            n as i32,
            k as i32,
            1.,
            a.as_ptr(),
            layout.leading_dimension(m, k),
            b.as_ptr(),
            layout.leading_dimension(k, n),
            0.,
            out.as_mut_ptr(),
            layout.leading_dimension(m, n),
        );
    }
}

pub(super) fn run(
    runner: &mut Runner,
    case: &Case,
    (m, n, k): (usize, usize, usize),
    variant: Variant,
) {
    let layout = variant.layout();
    let policy = layout.copy_policy();
    // All adapter variants for this shape receive the exact same inputs.
    let mut generator = Data::new(
        runner.options.seed,
        &format!("workflow-ndarray-{m}x{n}x{k}"),
    );
    let a = Array2::from_shape_simple_fn((m, k), || generator.next());
    let b = Array2::from_shape_simple_fn((k, n), || generator.next());
    let checks: Vec<_> = (0..3)
        .map(|_| {
            let probe: Vec<_> = (0..n).map(|_| generator.next()).collect();
            let right: Vec<f64> = b
                .outer_iter()
                .map(|r| r.iter().zip(&probe).map(|(x, y)| x * y).sum())
                .collect();
            let expected: Vec<f64> = a
                .outer_iter()
                .map(|r| r.iter().zip(&right).map(|(x, y)| x * y).sum())
                .collect();
            (probe, expected)
        })
        .collect();

    let mut fixture = Fixture {
        a: layout.storage(m, k),
        b: layout.storage(k, n),
        out: layout.storage(m, n),
        staging: None,
    };
    let staging = || {
        [
            Array2::zeros((m, k)),
            Array2::zeros((k, n)),
            Array2::zeros((m, n)),
        ]
    };
    if matches!(variant, Variant::SteppedReused)
        && runner.options.backends.contains(&Backend::OpenBlas)
    {
        fixture.staging = Some(staging());
    }
    layout.view_mut(&mut fixture.a, k).assign(&a);
    layout.view_mut(&mut fixture.b, n).assign(&b);
    let mut portable = workspace(Backend::Portable, policy);
    let mut native = workspace(Backend::Native, policy);
    measure_state(
        runner,
        case,
        2. * m as f64 * n as f64 * k as f64,
        "GFLOP/s",
        &mut fixture,
        |fixture| {
            fixture.out.fill(CANARY);
            layout.view_mut(&mut fixture.out, n).fill(f64::NAN);
            if let Some([_, _, out]) = fixture.staging.as_mut() {
                out.fill(f64::NAN);
            }
        },
        |ctx, mode, fixture| {
            let Fixture {
                a,
                b,
                out,
                staging: reused_staging,
            } = fixture;
            let a = black_box(a);
            let b = black_box(b);
            if matches!(variant, Variant::RowOwned) {
                // Allocate a caller-visible result on each arm and retain the
                // kernel's actual route through the in-place API.
                *out = Array2::zeros((m, n));
            }
            let route = if mode == Backend::OpenBlas {
                let mut fresh_staging;
                let staging_for_call = if matches!(variant, Variant::SteppedFresh) {
                    fresh_staging = staging();
                    Some(&mut fresh_staging)
                } else {
                    reused_staging.as_mut()
                };
                if let Some([a_stage, b_stage, out_stage]) = staging_for_call {
                    a_stage.assign(&layout.view(a, k));
                    b_stage.assign(&layout.view(b, n));
                    cblas(Layout::Row, (m, n, k), a_stage, b_stage, out_stage);
                    layout.view_mut(out, n).assign(out_stage);
                } else {
                    cblas(layout, (m, n, k), a, b, out);
                }
                Route::OpenBlas
            } else if matches!(variant, Variant::CoreRow | Variant::CorePadded) {
                let cpu = match mode {
                    Backend::Portable => &mut ctx.portable,
                    _ => &mut ctx.native,
                };
                let a = MatrixRef::with_stride(a.as_slice().unwrap(), m, k, layout.row_stride(k))
                    .unwrap();
                let b = MatrixRef::with_stride(b.as_slice().unwrap(), k, n, layout.row_stride(n))
                    .unwrap();
                let c =
                    MatrixMut::with_stride(out.as_slice_mut().unwrap(), m, n, layout.row_stride(n))
                        .unwrap();
                Route::cpu(cpu.mul_mat_into(a, b, c).map_err(|e| e.to_string())?)
            } else {
                let mut fresh;
                let array = if matches!(variant, Variant::SteppedFresh) {
                    fresh = workspace(mode, policy);
                    &mut fresh
                } else if mode == Backend::Portable {
                    &mut portable
                } else {
                    &mut native
                };
                Route::cpu(
                    array
                        .mul_mat_into(
                            layout.view(a, k),
                            layout.view(b, n),
                            layout.view_mut(out, n),
                        )
                        .map_err(|e| e.to_string())?,
                )
            };
            black_box(out);
            Ok(((), route, 0.))
        },
        |fixture, _| {
            if !layout.padding_ok(&fixture.out, n) {
                return Err("output padding changed".into());
            }
            for (probe, expected) in &checks {
                for (row, (values, &expected)) in layout
                    .view(&fixture.out, n)
                    .outer_iter()
                    .zip(expected)
                    .enumerate()
                {
                    let got: f64 = values.iter().zip(probe).map(|(x, y)| x * y).sum();
                    if !got.is_finite() || (got - expected).abs() > 2e-10 * (1. + expected.abs()) {
                        return Err(format!(
                            "row {row} projection is {got:e}, expected {expected:e}"
                        ));
                    }
                }
            }
            Ok(())
        },
    );
}
