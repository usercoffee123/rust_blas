#![cfg(all(feature = "x86", target_arch = "x86_64"))]

use blas_rust::{
    backend::x86::{Cpu, PackedRhs, X86},
    Complex32, Complex64, GemmBackend, GemmOptions, GemmWorkspace, GemvBackend, GemvOptions,
    MatrixMut, MatrixRef, Transpose,
};
use Transpose::{ConjugateTranspose, None as N, Transpose as T};

fn cpus() -> impl Iterator<Item = Cpu> {
    [Cpu::avx2(), Cpu::avx512()].into_iter().flatten()
}

macro_rules! products {
    ($name:ident, $ty:ty, $value:expr) => {
        #[test]
        fn $name() {
            let value: fn(usize) -> $ty = $value;
            let (m, max_n, k) = (7, 145, 259);
            let input: Vec<_> = (0..(k + 3) * (max_n + 3)).map(value).collect();
            let mut ws = GemmWorkspace::portable();
            for cpu in cpus() {
                let mut kernel = X86::new(cpu);
                // Exercise both sides of the half-tile cutoff and a
                // partial second depth panel with ordinary and packed B.
                let lanes = cpu.bytes() / size_of::<$ty>();
                for (op_a, op_b, n) in [
                    (N, N, 133),
                    (N, N, 128 + lanes),
                    (N, N, 129 + lanes),
                    (T, N, 133),
                    (N, T, 133),
                    (ConjugateTranspose, ConjugateTranspose, 133),
                    (ConjugateTranspose, ConjugateTranspose, 129),
                ] {
                    let (ar, ac) = if op_a == N { (m, k) } else { (k, m) };
                    let (br, bc) = if op_b == N { (k, n) } else { (n, k) };
                    let a = MatrixRef::with_stride(&input, ar, ac, ac + 1).unwrap();
                    let b = MatrixRef::with_stride(&input, br, bc, bc + 2).unwrap();
                    let mut prepared = PackedRhs::<$ty>::new(cpu, b, op_b).unwrap();
                    let mut expected = vec![value(4); (m - 1) * (n + 3) + n];
                    let mut actual = expected.clone();
                    let mut reused = actual.clone();
                    for beta in [<$ty as blas_rust::MatrixScalar>::zero(), value(7)] {
                        let opts = GemmOptions {
                            alpha: value(3),
                            beta,
                            op_a,
                            op_b,
                        };
                        a.mul_mat_into_with(
                            b,
                            MatrixMut::with_stride(&mut expected, m, n, n + 3).unwrap(),
                            opts,
                        )
                        .unwrap();
                        let route = GemmBackend::Custom(cpu.name());
                        assert_eq!(
                            ws.mul_mat_into_using(
                                &mut kernel,
                                a,
                                b,
                                MatrixMut::with_stride(&mut actual, m, n, n + 3).unwrap(),
                                opts
                            )
                            .unwrap(),
                            route
                        );
                        assert_eq!(
                            ws.mul_mat_into_using(
                                &mut prepared,
                                a,
                                b,
                                MatrixMut::with_stride(&mut reused, m, n, n + 3).unwrap(),
                                opts
                            )
                            .unwrap(),
                            route
                        );
                        assert_eq!(actual, expected);
                        assert_eq!(reused, expected);
                    }
                }
            }
        }
    };
}
products!(single, f32, |i| (i % 7) as f32 - 3.5);
products!(double, f64, |i| (i % 7) as f64 - 3.5);
products!(complex_single, Complex32, |i| Complex32::new(
    (i % 7) as f32 - 3.,
    (i % 5) as f32 - 2.
));
products!(complex_double, Complex64, |i| Complex64::new(
    (i % 7) as f64 - 3.,
    (i % 5) as f64 - 2.
));

#[test]
fn automatic_dispatch_and_fallback() {
    let a = MatrixRef::new(&[1f32; 64], 8, 8).unwrap();
    let b = MatrixRef::new(&[2f32; 64], 8, 8).unwrap();
    let mut c = [f32::NAN; 64];
    let route = GemmWorkspace::new().mul_mat_into(a, b, &mut c).unwrap();
    assert_eq!(
        route,
        Cpu::detect().map_or(GemmBackend::Portable, |cpu| GemmBackend::Custom(cpu.name()))
    );
    assert_eq!(c, [16.; 64]);
    for cpu in cpus() {
        let mut ws = GemmWorkspace::portable();
        let mut packed = PackedRhs::<f32>::new(cpu, b, N).unwrap();
        let opts = GemmOptions {
            beta: 1.,
            ..Default::default()
        };
        c.fill(1.);
        assert_eq!(
            ws.mul_mat_into_using(&mut packed, a, a, &mut c, opts)
                .unwrap(),
            GemmBackend::Portable
        );
        assert_eq!(c, [9.; 64]);
        assert!(ws
            .mul_mat_into_using(&mut packed, a, b, &mut c[..63], opts)
            .is_err());
        assert_eq!(c, [9.; 64]);
        let zero = GemmOptions {
            alpha: 0.,
            ..Default::default()
        };
        assert_eq!(
            ws.mul_mat_into_using(&mut packed, a, b, &mut c, zero)
                .unwrap(),
            GemmBackend::Portable
        );
        assert_eq!(c, [0.; 64]);
    }
}

macro_rules! vectors {
    ($name:ident,$ty:ty) => {
        #[test]
        fn $name() {
            let input: Vec<$ty> = (0..13 * 84).map(|i| (i % 5) as $ty - 2.).collect();
            for cpu in cpus() {
                let mut ws = GemmWorkspace::portable().with_backend(X86::new(cpu));
                for cols in 16..=81 {
                    let a = MatrixRef::with_stride(&input, 13, cols, 84).unwrap();
                    for op in [N, T, ConjugateTranspose] {
                        let (m, n) = if op == N { (13, cols) } else { (cols, 13) };
                        let x = &input[..n];
                        let mut y = vec![<$ty>::NAN; m];
                        let mut expected = y.clone();
                        for beta in [0., -0.5] {
                            let opts = GemvOptions {
                                op,
                                alpha: 1.5,
                                beta,
                            };
                            a.mul_vec_into_with(x, &mut expected, opts).unwrap();
                            assert_eq!(
                                ws.mul_vec_into_with(a, x, &mut y, opts).unwrap(),
                                GemvBackend::Custom(cpu.name())
                            );
                            assert_eq!(y, expected);
                        }
                    }
                }
            }
        }
    };
}
vectors!(vectors_f32, f32);
vectors!(vectors_f64, f64);

#[test]
fn complex_vector_products_preserve_conjugation_and_scaling() {
    let input: Vec<_> = (0..13 * 21)
        .map(|i| Complex64::new((i % 3) as f64 - 1., (i % 7) as f64 - 3.))
        .collect();
    let a = MatrixRef::with_stride(&input, 13, 19, 21).unwrap();
    for cpu in cpus() {
        let mut ws = GemmWorkspace::portable().with_backend(X86::new(cpu));
        for op in [N, T, ConjugateTranspose] {
            let (m, n) = if op == N { (13, 19) } else { (19, 13) };
            let mut y = vec![Complex64::new(f64::NAN, f64::NAN); m];
            let mut expected = y.clone();
            for beta in [Complex64::default(), Complex64::new(0.5, -1.)] {
                let opts = GemvOptions {
                    op,
                    alpha: Complex64::new(1.5, 2.),
                    beta,
                };
                a.mul_vec_into_with(&input[..n], &mut expected, opts)
                    .unwrap();
                assert_eq!(
                    ws.mul_vec_into_with(a, &input[..n], &mut y, opts).unwrap(),
                    GemvBackend::Custom(cpu.name())
                );
                assert_eq!(y, expected);
            }
        }
    }
}

#[test]
fn level_one_handles_unaligned_slices_and_tails() {
    use blas_rust::{Vector, VectorMut};
    let data: Vec<f32> = (0..100).map(|i| (i % 9) as f32 - 4.).collect();
    for n in 0..96 {
        let x = &data[1..1 + n];
        let mut y = [3f32; 100];
        y[2..2 + n].scale(0.5);
        y[2..2 + n].add_scaled(-2., x).unwrap();
        assert_eq!(
            x.dot(&y[2..2 + n]).unwrap(),
            x.iter().map(|v| v * (1.5 - 2. * v)).sum::<f32>()
        );
        assert!(y[..2].iter().chain(&y[2 + n..]).all(|&v| v == 3.));
    }
}

#[test]
fn direct_products_handle_unaligned_rows_and_fallback_sizes() {
    for cpu in cpus() {
        let mut ws = GemmWorkspace::portable().with_backend(X86::new(cpu));
        for (m, n, k) in [
            (16, 16, 19),
            (32, 64, 23),
            (15, 17, 129),
            (1, 40, 33),
            (40, 1, 33),
            (128, 128, 128),
        ] {
            let a: Vec<_> = (0..=m * k).map(|p| (p % 11) as f32 - 5.).collect();
            let b: Vec<_> = (0..=n * k).map(|p| (p % 7) as f32 - 2.).collect();
            let mut out = vec![f32::NAN; m * n + 2];
            ws.mul_mat_into(
                MatrixRef::new(&a[1..], m, k).unwrap(),
                MatrixRef::new(&b[1..], k, n).unwrap(),
                &mut out[1..=m * n],
            )
            .unwrap();
            assert!(out[0].is_nan() && out[m * n + 1].is_nan());
            for i in 0..m {
                for j in 0..n {
                    let expected: f32 = (0..k).map(|p| a[1 + i * k + p] * b[1 + p * n + j]).sum();
                    assert_eq!(out[1 + i * n + j], expected);
                }
            }
        }
    }
}

#[test]
fn blocked_adjoint_triangular_operations_ignore_unused_entries() {
    use blas_rust::{Diagonal, Side, Triangle};
    let (n, cols) = (149, 37);
    let mut a = vec![Complex64::new(f64::NAN, 0.); n * n];
    for i in 1..n {
        for j in 0..i {
            a[i * n + j] = Complex64::new((j % 3) as f64 / 256., (i % 5) as f64 / 256.);
        }
    }
    let a = MatrixRef::new(&a, n, n).unwrap();
    let rhs: Vec<_> = (0..n * cols)
        .map(|p| Complex64::new((p % 7) as f64, (p % 11) as f64))
        .collect();
    let mut output = rhs.clone();
    let mut ws = GemmWorkspace::new();
    let one = Complex64::new(1., 0.);
    let accelerated = ws
        .trmm(
            one,
            a,
            ConjugateTranspose,
            Side::Left,
            Triangle::Lower,
            Diagonal::Unit,
            MatrixMut::new(&mut output, n, cols).unwrap(),
        )
        .unwrap();
    assert_eq!(accelerated, Cpu::detect().is_some());
    let mut expected = rhs.clone();
    GemmWorkspace::portable()
        .trmm(
            one,
            a,
            ConjugateTranspose,
            Side::Left,
            Triangle::Lower,
            Diagonal::Unit,
            MatrixMut::new(&mut expected, n, cols).unwrap(),
        )
        .unwrap();
    assert_eq!(output, expected);
    ws.trsm(
        one,
        a,
        ConjugateTranspose,
        Side::Left,
        Triangle::Lower,
        Diagonal::Unit,
        MatrixMut::new(&mut output, n, cols).unwrap(),
    )
    .unwrap();
    assert_eq!(output, rhs);
}
