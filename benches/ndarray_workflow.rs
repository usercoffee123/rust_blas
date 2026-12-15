//! End-to-end latency through the borrowed ndarray adapter. Fixture generation
//! is outside timing. Each measured solve includes its allocations and layout
//! conversion, and repeated solves reuse the factor within the timed workflow.

use blas_rust::ndarray_adapter::{CopyPolicy, NdarrayWorkspace};
use blas_rust::{GemmOptions, LinearAlgebraWorkspace, MatrixMut, MatrixRef, Transpose, Triangle};
use ndarray::{s, Array2, ShapeBuilder};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[cfg(feature = "openblas-bench")]
#[path = "ndarray_workflow/compare.rs"]
mod compare;

fn main() {
    #[cfg(feature = "openblas-bench")]
    if std::env::args().any(|argument| argument == "--compare") {
        compare::run();
        return;
    }

    println!("case,calls,median_us_per_call");
    gemm();
    linear_solves();
    decompositions();
}

fn gemm() {
    let (m, k, n) = (96, 64, 112);
    let a = dense(m, k);
    let b = dense(k, n);
    let mut out = Array2::zeros((m, n));
    let mut core = LinearAlgebraWorkspace::new();
    let a_slice = a.as_slice().expect("row-major A");
    let b_slice = b.as_slice().expect("row-major B");
    let output_slice = out.as_slice_mut().expect("row-major output");
    measure("gemm_row_major_core_control", || {
        black_box(
            core.mul_mat_into_with(
                MatrixRef::new(black_box(a_slice), m, k).unwrap(),
                MatrixRef::new(black_box(b_slice), k, n).unwrap(),
                MatrixMut::new(&mut *output_slice, m, n).unwrap(),
                GemmOptions::default(),
            )
            .unwrap(),
        );
        black_box(&*output_slice);
    });

    let mut workspace = NdarrayWorkspace::new();
    measure("gemm_row_major_borrowed", || {
        black_box(
            workspace
                .mul_mat_into(black_box(a.view()), black_box(b.view()), out.view_mut())
                .unwrap(),
        );
        black_box(out.view());
    });

    let b_column_major = Array2::from_shape_fn((k, n).f(), |index| b[index]);
    let mut out_column_major = Array2::zeros((m, n).f());
    measure("gemm_column_major_borrowed", || {
        black_box(
            workspace
                .mul_mat_into(
                    black_box(a.view()),
                    black_box(b_column_major.view()),
                    out_column_major.view_mut(),
                )
                .unwrap(),
        );
        black_box(out_column_major.view());
    });

    let mut a_backing = Array2::zeros((m, 2 * k));
    a_backing.slice_mut(s![.., ..;2]).assign(&a);
    let mut out_backing = Array2::zeros((m, 2 * n));
    let mut strided_gemm = |workspace: &mut NdarrayWorkspace<f64>| {
        black_box(
            workspace
                .mul_mat_into(
                    black_box(a_backing.slice(s![.., ..;2])),
                    black_box(b.view()),
                    out_backing.slice_mut(s![.., ..;2]),
                )
                .unwrap(),
        );
        black_box(out_backing.view());
    };
    let mut workspace = workspace.with_copy_policy(CopyPolicy::Allow);
    measure("gemm_strided_reused_workspace", || {
        strided_gemm(&mut workspace);
    });
    measure("gemm_strided_fresh_workspace", || {
        strided_gemm(&mut NdarrayWorkspace::new().with_copy_policy(CopyPolicy::Allow));
    });
}

fn linear_solves() {
    let order = 64;
    let mut a = dense(order, order);
    for i in 0..order {
        a[(i, i)] += order as f64;
    }
    let rhs = dense(order, 8);
    let a_column_major = Array2::from_shape_fn((order, order).f(), |index| a[index]);
    let mut workspace = NdarrayWorkspace::new().with_copy_policy(CopyPolicy::Allow);
    let mut solve = |matrix: &Array2<f64>| {
        let mut a = black_box(matrix).clone();
        let mut b = black_box(&rhs).clone();
        let mut pivots = vec![0; order];
        workspace
            .gesv(a.view_mut(), &mut pivots, b.view_mut())
            .unwrap();
        black_box(b);
    };
    measure("gesv_row_major_with_allocations", || solve(&a));
    measure("gesv_column_major_with_allocations", || {
        solve(&a_column_major)
    });

    measure("lu_factor_and_solve_four_batches", || {
        let mut factor = black_box(&a).clone();
        let mut pivots = vec![0; order];
        workspace.getrf(factor.view_mut(), &mut pivots).unwrap();
        for _ in 0..4 {
            let mut b = black_box(&rhs).clone();
            workspace
                .getrs(Transpose::None, factor.view(), &pivots, b.view_mut())
                .unwrap();
            black_box(b);
        }
    });

    let seed = dense(order, order);
    let mut spd = seed.dot(&seed.t());
    for i in 0..order {
        spd[(i, i)] += 1.;
    }
    measure("cholesky_factor_and_solve_four_batches", || {
        let mut factor = black_box(&spd).clone();
        workspace.potrf(Triangle::Lower, factor.view_mut()).unwrap();
        for _ in 0..4 {
            let mut b = black_box(&rhs).clone();
            workspace
                .potrs(Triangle::Lower, factor.view(), b.view_mut())
                .unwrap();
            black_box(b);
        }
    });
}

fn decompositions() {
    let (m, n) = (96, 32);
    let mut a = dense(m, n);
    for i in 0..n {
        a[(i, i)] += 4.;
    }
    let rhs = dense(m, 4);
    let mut workspace = NdarrayWorkspace::new().with_copy_policy(CopyPolicy::Allow);
    measure("gels_with_allocations", || {
        let mut a = black_box(&a).clone();
        let mut b = black_box(&rhs).clone();
        workspace
            .gels(Transpose::None, a.view_mut(), b.view_mut())
            .unwrap();
        black_box(b);
    });

    let a_columns = Array2::from_shape_fn((m, n).f(), |index| a[index]);
    measure("gesvd_column_major_with_allocations", || {
        let mut singular = vec![0.; n];
        let mut u = Array2::zeros((m, n).f());
        let mut vh = Array2::zeros((n, n));
        workspace
            .gesvd(
                black_box(a_columns.view()),
                &mut singular,
                Some(u.view_mut()),
                Some(vh.view_mut()),
            )
            .unwrap();
        black_box((singular, u, vh));
    });
}

fn dense(rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| {
        ((i * 17 + j * 31 + i * j * 7) % 101) as f64 / 100. - 0.5
    })
}

fn measure(name: &str, mut operation: impl FnMut()) {
    const SAMPLE_BUDGET: Duration = Duration::from_millis(40);
    operation();
    let mut times = [0.0_f64; 5];
    let mut calls = 0;
    for sample in &mut times {
        let start = Instant::now();
        let mut count = 0;
        while count < 3 || start.elapsed() < SAMPLE_BUDGET {
            operation();
            count += 1;
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / f64::from(count);
        calls += count;
    }
    times.sort_by(f64::total_cmp);
    println!("{name},{calls},{:.3}", times[times.len() / 2]);
}
