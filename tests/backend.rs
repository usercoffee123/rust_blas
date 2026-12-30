use std::{
    cell::Cell,
    rc::Rc,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use blas_rust::{
    backend::{GemmCall, GemvCall, KernelBackend},
    GemmBackend, GemmOptions, GemmWorkspace, GemvBackend, GemvOptions, LinearAlgebraWorkspace,
    MatrixMut, MatrixRef, OperationError, Transpose,
};

struct HostKernel(Arc<AtomicUsize>);

impl KernelBackend for HostKernel {
    fn name(&self) -> &'static str {
        "host test kernel"
    }

    fn gemm_f64(&mut self, call: GemmCall<'_, f64>) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        let options = call.options();
        let (m, n, k) = call.dimensions();
        let (a, b, c) = call.into_views();
        assert_eq!(c.shape(), (m, n));
        assert_eq!(
            k,
            if options.op_a == Transpose::None {
                a.cols()
            } else {
                a.rows()
            }
        );
        a.mul_mat_into_with(b, c, options).unwrap();
        true
    }
}

#[test]
fn installed_backend_receives_checked_views_and_preserves_fallbacks() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut workspace = GemmWorkspace::portable().with_backend(HostKernel(calls.clone()));
    let a = MatrixRef::with_stride(&[1., 2., 99., 3., 4.], 2, 2, 3).unwrap();
    let b = MatrixRef::new(&[2., 0., 0., 2.], 2, 2).unwrap();
    let mut out = [10., 20., 99., 30., 40., 99.];
    assert_eq!(
        workspace
            .mul_mat_into_with(
                a,
                b,
                MatrixMut::with_stride(&mut out, 2, 2, 3).unwrap(),
                GemmOptions {
                    op_a: Transpose::Transpose,
                    alpha: 0.5,
                    beta: 0.5,
                    ..Default::default()
                },
            )
            .unwrap(),
        GemmBackend::Custom("host test kernel")
    );
    assert_eq!(out, [6., 13., 99., 17., 24., 99.]);

    assert_eq!(
        workspace.mul_mat_into(a, MatrixRef::new(&[1.], 1, 1).unwrap(), &mut out),
        Err(OperationError::InnerDimension {
            a_cols: 2,
            b_rows: 1
        })
    );
    assert_eq!(out, [6., 13., 99., 17., 24., 99.]);

    let a = MatrixRef::new(&[] as &[f64], 2, 0).unwrap();
    let b = MatrixRef::new(&[] as &[f64], 0, 2).unwrap();
    assert_eq!(
        workspace.mul_mat_into(a, b, &mut out).unwrap(),
        GemmBackend::Portable
    );
    assert_eq!(out[..4], [0.; 4]);
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let a = MatrixRef::new(&[3_f32], 1, 1).unwrap();
    let mut result = [0.];
    assert_eq!(
        workspace.mul_mat_into(a, a, &mut result).unwrap(),
        GemmBackend::Portable
    );
    assert_eq!(result, [9.]);
}

#[cfg(feature = "sme2-gemm")]
#[test]
fn upper_triangular_solve_preserves_installed_backend_priority() {
    use blas_rust::{Diagonal, Side, Triangle};

    if !blas_rust_sme::Sme::detect().is_some_and(|sme| sme.supports_f64_gemm()) {
        return;
    }
    let (m, rhs_cols) = (129, 65);
    let mut a = vec![0.; m * m];
    for (i, row) in a.chunks_exact_mut(m).enumerate() {
        row[i] = 2.;
    }
    let mut rhs = vec![2.; m * rhs_cols];
    let calls = Arc::new(AtomicUsize::new(0));
    let mut workspace = GemmWorkspace::new().with_backend(HostKernel(calls.clone()));
    assert!(workspace
        .trsm(
            1.,
            MatrixRef::new(&a, m, m).unwrap(),
            Transpose::None,
            Side::Left,
            Triangle::Upper,
            Diagonal::NonUnit,
            MatrixMut::new(&mut rhs, m, rhs_cols).unwrap(),
        )
        .unwrap());
    assert!(calls.load(Ordering::Relaxed) > 0);
    assert!(rhs.iter().all(|&entry| entry == 1.));
}

struct LocalKernel(Rc<Cell<usize>>);

impl KernelBackend for LocalKernel {
    fn name(&self) -> &'static str {
        "local test kernel"
    }

    fn gemv_f32(&mut self, call: GemvCall<'_, f32>) -> bool {
        self.0.set(self.0.get() + 1);
        let options = call.options();
        let (a, x, y) = call.into_views();
        a.mul_vec_into_with(x, y, options).unwrap();
        true
    }
}

#[test]
fn borrowed_backend_can_keep_thread_affine_state() {
    let calls = Rc::new(Cell::new(0));
    let mut backend = LocalKernel(calls.clone());
    let mut workspace = GemmWorkspace::portable();
    let a = MatrixRef::with_stride(&[1_f32, 2., 3., 99., 4., 5., 6.], 2, 3, 4).unwrap();
    let mut y = [1., 2., 3.];
    let options = GemvOptions {
        op: Transpose::Transpose,
        alpha: 2.,
        beta: -1.,
    };
    assert_eq!(
        workspace.mul_vec_into_using(&mut backend, a, &[3.], &mut y, options),
        Err(OperationError::VectorLength {
            operand: "x",
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(y, [1., 2., 3.]);
    assert_eq!(
        workspace
            .mul_vec_into_using(&mut backend, a, &[3., 4.], &mut y, options)
            .unwrap(),
        GemvBackend::Custom("local test kernel")
    );
    assert_eq!(y, [37., 50., 63.]);
    assert_eq!(calls.get(), 1);

    let b = MatrixRef::column(&[1., 1., 1.]);
    let mut out = [10., 20.];
    assert_eq!(
        workspace
            .mul_mat_into_using(
                &mut backend,
                a,
                b,
                &mut out,
                GemmOptions {
                    alpha: 2.,
                    beta: 3.,
                    ..Default::default()
                },
            )
            .unwrap(),
        GemmBackend::Portable
    );
    assert_eq!(out, [42., 90.]);
}

#[test]
fn lapack_updates_use_the_installed_gemm_backend() {
    let calls = Arc::new(AtomicUsize::new(0));
    let cpu = GemmWorkspace::portable().with_backend(HostKernel(calls.clone()));
    let mut workspace = LinearAlgebraWorkspace::with_gemm_workspace(cpu);
    let n = 193;
    let mut a = vec![0.; n * n];
    for i in 0..n {
        a[i * n + i] = 2.;
    }
    let mut pivots = vec![usize::MAX; n];
    workspace
        .getrf(MatrixMut::new(&mut a, n, n).unwrap(), &mut pivots)
        .unwrap();
    assert!(pivots.into_iter().eq(0..n));
    assert!((0..n).all(|i| a[i * n + i] == 2.));
    assert!(calls.load(Ordering::Relaxed) > 0);
}
