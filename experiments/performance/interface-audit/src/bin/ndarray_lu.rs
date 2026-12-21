use blas_rust::ndarray_adapter::{CopyPolicy, NdarrayWorkspace};
use blas_rust::Transpose;
use ndarray::{Array2, ShapeBuilder};
use std::hint::black_box;
use std::time::Instant;

fn measure(calls: usize, operation: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..calls {
        operation();
    }
    start.elapsed().as_secs_f64() * 1e6 / calls as f64
}

fn case(n: usize, rhs_columns: usize) {
    let a = Array2::from_shape_fn((n, n), |(i, j)| {
        let value = ((i * 17 + j * 31 + i * j * 7) % 101) as f64 / 100. - 0.5;
        let diagonal = if i == j { n as f64 } else { 0. };
        value + diagonal
    });
    let expected = Array2::from_shape_fn((n, rhs_columns), |(i, j)| {
        ((i * rhs_columns + j) % 31) as f64 / 30.
    });
    let rhs = a.dot(&expected);

    let mut workspace = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let mut pivots = vec![0; n];
    let mut row = a;
    workspace.getrf(row.view_mut(), &mut pivots).unwrap();
    let column = Array2::from_shape_fn((n, n).f(), |index| row[index]);

    let mut row_output = rhs.clone();
    let mut column_output = rhs.clone();
    let mut row_work = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let mut column_work = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let mut row_solve = || {
        row_output.assign(black_box(&rhs));
        row_work
            .getrs(Transpose::None, row.view(), &pivots, row_output.view_mut())
            .unwrap();
        black_box(row_output.view());
    };
    let mut column_solve = || {
        column_output.assign(black_box(&rhs));
        column_work
            .getrs(
                Transpose::None,
                column.view(),
                &pivots,
                column_output.view_mut(),
            )
            .unwrap();
        black_box(column_output.view());
    };

    row_solve();
    column_solve();
    let mut batch = 1;
    while measure(batch, &mut row_solve) * (batch as f64) < 15_000. {
        batch *= 2;
    }
    let mut row_us = Vec::new();
    let mut column_us = Vec::new();
    let mut ratios = Vec::new();
    for sample in 0..7 {
        let (r, c) = if sample % 2 == 0 {
            (
                measure(batch, &mut row_solve),
                measure(batch, &mut column_solve),
            )
        } else {
            let c = measure(batch, &mut column_solve);
            (measure(batch, &mut row_solve), c)
        };
        row_us.push(r);
        column_us.push(c);
        ratios.push(c / r);
    }
    assert_eq!(row_output, column_output);
    assert!(row_output
        .iter()
        .zip(expected.iter())
        .all(|(a, b)| (a - b).abs() < 1e-11));
    row_us.sort_by(f64::total_cmp);
    column_us.sort_by(f64::total_cmp);
    ratios.sort_by(f64::total_cmp);
    println!(
        "{n},{rhs_columns},{batch},{:.3},{:.3},{:.4}",
        row_us[3], column_us[3], ratios[3]
    );
}

fn main() {
    println!(
        "order,rhs_columns,calls_per_sample,row_factor_us,column_factor_us,paired_column_over_row"
    );
    for n in [64, 192, 512] {
        for rhs_columns in [1, 8] {
            case(n, rhs_columns);
        }
    }
}
