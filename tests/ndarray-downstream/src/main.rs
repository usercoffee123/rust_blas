//! Exercises the public ndarray API as an independent Rust consumer.

use blas_rust::ndarray_adapter::{CopyPolicy, NdarrayWorkspace};
use blas_rust::{Transpose, Triangle};
use ndarray::{array, s, Array2, ArrayView2, ShapeBuilder};
use std::error::Error;

type Result = std::result::Result<(), Box<dyn Error>>;

fn main() -> Result {
    let a = array![[2.0_f64, 1.], [1., 3.]];
    let mut b = array![4., 7.];
    let x = blas_rust::ndarray_adapter::solve_vec(a.view(), b.view())?;
    assert_eq!(x, array![1., 2.]);
    let mut work = NdarrayWorkspace::portable();
    let lu = work.lu_factor(a.view())?;
    work.solve_factored_vec_in_place(&lu, b.view_mut())?;
    assert_eq!(b, x);
    borrowed_gemm()?;
    let mut workspace = NdarrayWorkspace::new().with_copy_policy(CopyPolicy::Allow);
    dense_solves(&mut workspace)?;
    least_squares_and_qr(&mut workspace)?;
    thin_svd(&mut workspace)?;
    #[cfg(feature = "native")]
    accelerated_gemm(&mut workspace)?;
    Ok(())
}

fn borrowed_gemm() -> Result {
    let a = array![[1., 2., 3.], [4., 5., 6.]];
    let b_columns = array![[7., 9., 11.], [8., 10., 12.]];
    let expected = array![[58., 64.], [139., 154.]];
    let mut direct = NdarrayWorkspace::portable();
    let mut c = Array2::zeros((2, 2).f());
    direct.mul_mat_into(a.view(), b_columns.t(), c.view_mut())?;
    assert_close(c.view(), expected.view());

    // The selected subviews skip cells in their backing allocations.
    let mut padded = Array2::from_elem((2, 7), -10.);
    padded.slice_mut(s![.., 1..7;2]).assign(&a);
    let mut backing = Array2::from_elem((2, 5), -20.);
    let mut explicit_copy = NdarrayWorkspace::new().with_copy_policy(CopyPolicy::Allow);
    explicit_copy.mul_mat_into(
        padded.slice(s![.., 1..7;2]),
        b_columns.t(),
        backing.slice_mut(s![.., 1..5;2]),
    )?;
    assert_close(backing.slice(s![.., 1..5;2]), expected.view());
    for col in [0, 2, 4] {
        assert!(backing.column(col).iter().all(|&value| value == -20.));
    }
    Ok(())
}

fn dense_solves(workspace: &mut NdarrayWorkspace<f64>) -> Result {
    let a = array![[0., 2., 1.], [1., 1., 0.], [2., 0., 3.]];
    let x = array![[1., -2.], [3., 0.5], [-4., 2.]];
    let expected_rhs = a.dot(&x);
    let mut rhs = Array2::zeros(expected_rhs.raw_dim().f());
    rhs.assign(&expected_rhs);
    let mut factors = a.clone();
    let mut pivots = [0; 3];
    workspace.gesv(factors.view_mut(), &mut pivots, rhs.view_mut())?;
    assert_ne!(pivots[0], 0);
    assert_close(rhs.view(), x.view());

    let column_major = Array2::from_shape_fn(a.raw_dim().f(), |index| a[index]);
    let lu = workspace.lu_factor(column_major.view())?;
    let spd = array![[6., 1., 2.], [1., 5., 0.], [2., 0., 4.]];
    let mut cholesky = Array2::zeros(spd.raw_dim().f());
    cholesky.assign(&spd);
    workspace.potrf(Triangle::Lower, cholesky.view_mut())?;
    for scale in [0.5, -3.] {
        let expected = &x * scale;
        let mut rhs = a.dot(&expected);
        workspace.solve_factored_in_place(&lu, rhs.view_mut())?;
        assert_close(rhs.view(), expected.view());

        let mut rhs = spd.dot(&expected);
        workspace.potrs(Triangle::Lower, cholesky.view(), rhs.view_mut())?;
        assert_close(rhs.view(), expected.view());
    }
    Ok(())
}

fn least_squares_and_qr(workspace: &mut NdarrayWorkspace<f64>) -> Result {
    let a = array![[1., 0.], [0., 1.], [1., 1.], [2., -1.]];
    let mut qr = a.clone();
    let mut tau = [0.; 2];
    workspace.geqrf(qr.view_mut(), &mut tau)?;
    let r = array![[qr[[0, 0]], qr[[0, 1]]], [0., qr[[1, 1]]]];

    workspace.form_q(qr.view_mut(), &tau)?;
    assert_close(qr.dot(&r).view(), a.view());

    let expected = array![[2., -1.], [3., 2.]];
    let mut rhs = a.dot(&expected);
    let mut factors = a.clone();
    workspace.gels(Transpose::None, factors.view_mut(), rhs.view_mut())?;
    assert_close(rhs.slice(s![..2, ..]), expected.view());

    let mut rhs = a.dot(&expected);
    let mut singular = [0.; 2];
    let rank = workspace.gelss(a.view(), rhs.view_mut(), &mut singular, 1e-12)?;
    assert_eq!(rank, 2);
    assert_close(rhs.slice(s![..2, ..]), expected.view());
    Ok(())
}

fn thin_svd(workspace: &mut NdarrayWorkspace<f64>) -> Result {
    let a_columns = array![[3., 1., 0.], [1., 3., 0.]];
    let mut singular = [0.; 2];
    let mut u = Array2::zeros((3, 2).f());
    let mut vh = Array2::zeros((2, 2));
    workspace.gesvd(
        a_columns.t(),
        &mut singular,
        Some(u.view_mut()),
        Some(vh.view_mut()),
    )?;
    assert!((singular[0] - 4.).abs() < 1e-10);
    assert!((singular[1] - 2.).abs() < 1e-10);
    for (mut column, sigma) in u.columns_mut().into_iter().zip(singular) {
        column *= sigma;
    }
    assert_close(u.dot(&vh).view(), a_columns.t());
    Ok(())
}

#[cfg(feature = "native")]
fn accelerated_gemm(workspace: &mut NdarrayWorkspace<f64>) -> Result {
    use blas_rust::{sme::Sme, GemmBackend};

    let input = Array2::from_elem((128, 128), 1.);
    let mut output = Array2::zeros(input.raw_dim());
    let route = workspace.mul_mat_into(input.view(), input.view(), output.view_mut())?;
    assert!(output.iter().all(|&entry| entry == 128.));
    if Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        assert_eq!(route, GemmBackend::Sme);
    }
    Ok(())
}

fn assert_close(actual: ArrayView2<'_, f64>, expected: ArrayView2<'_, f64>) {
    assert_eq!(actual.dim(), expected.dim());
    for ((i, j), &value) in actual.indexed_iter() {
        let reference = expected[[i, j]];
        assert!(
            (value - reference).abs() <= 1e-10 * reference.abs().max(1.),
            "entry ({i}, {j}): expected {reference}, got {value}",
        );
    }
}
