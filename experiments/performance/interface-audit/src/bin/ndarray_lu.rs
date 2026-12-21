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
    let column_input = Array2::from_shape_fn((n, n).f(), |index| a[index]);
    let prepared = workspace.lu_factor(column_input.view()).unwrap();
    let mut pivots = vec![0; n];
    let mut row = a.clone();
    workspace.getrf(row.view_mut(), &mut pivots).unwrap();
    let column = Array2::from_shape_fn((n, n).f(), |index| row[index]);

    let mut row_output = rhs.clone();
    let mut column_output = rhs.clone();
    let mut prepared_output = rhs.clone();
    let mut row_work = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let mut column_work = NdarrayWorkspace::portable().with_copy_policy(CopyPolicy::Allow);
    let mut prepared_work = NdarrayWorkspace::portable();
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
    let mut prepared_solve = || {
        prepared_output.assign(black_box(&rhs));
        prepared_work
            .solve_factored_in_place(&prepared, prepared_output.view_mut())
            .unwrap();
        black_box(prepared_output.view());
    };

    row_solve();
    column_solve();
    prepared_solve();
    let mut batch = 1;
    while measure(batch, &mut row_solve) * (batch as f64) < 15_000. {
        batch *= 2;
    }
    let mut solve: [&mut dyn FnMut(); 3] = [&mut row_solve, &mut column_solve, &mut prepared_solve];
    let mut times = [[0.; 7]; 3];
    let mut prep = [[0.; 7]; 2];
    let mut layout_copy = [0.; 7];
    let mut row_storage = vec![0.; n * n];
    let prep_batch = (65_536 / (n * n)).max(1);
    for sample in 0..7 {
        for offset in 0..3 {
            let case = (sample + offset) % 3;
            times[case][sample] = measure(batch, &mut solve[case]);
        }
        for case in [sample % 2, 1 - sample % 2] {
            let input = if case == 0 {
                a.view()
            } else {
                column_input.view()
            };
            prep[case][sample] = measure(prep_batch, &mut || {
                black_box(workspace.lu_factor(black_box(input)).unwrap());
            });
        }
        layout_copy[sample] = measure(batch, &mut || {
            for (dest, &source) in row_storage.iter_mut().zip(black_box(column.view()).iter()) {
                *dest = source;
            }
            black_box(&row_storage);
        });
    }
    assert_eq!(row_output, column_output);
    assert_eq!(row_output, prepared_output);
    assert!(row_output
        .iter()
        .zip(expected.iter())
        .all(|(a, b)| (a - b).abs() < 1e-11));
    let [row_us, column_us, prepared_us] = times.map(median);
    let [row_prep_us, column_prep_us] = prep.map(median);
    let copy_us = median(layout_copy);
    let prepared_over_column = median(std::array::from_fn(|i| times[2][i] / times[1][i]));
    println!("{n},{rhs_columns},{batch},{row_us:.3},{column_us:.3},{prepared_us:.3},{row_prep_us:.3},{column_prep_us:.3},{copy_us:.3},{prepared_over_column:.4}");
}

fn median(mut samples: [f64; 7]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[3]
}

fn main() {
    println!("order,rhs_columns,calls_per_sample,row_factor_us,column_factor_us,prepared_factor_us,row_prep_us,column_prep_us,column_to_row_copy_us,paired_prepared_over_column");
    for n in [64, 192, 512] {
        for rhs_columns in [1, 8] {
            case(n, rhs_columns);
        }
    }
}
