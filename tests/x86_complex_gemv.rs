#![cfg(all(feature = "x86", target_arch = "x86_64"))]

use blas_rust::{
    backend::x86::{Cpu, X86},
    Complex32, Complex64, GemmWorkspace, GemvBackend, GemvOptions, MatrixRef, Transpose,
};

macro_rules! check_rows {
    ($name:ident, $ty:ty, $real:ty) => {
        #[test]
        fn $name() {
            let value = <$ty>::new;
            let nan = value(<$real>::NAN, <$real>::NAN);
            for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
                let lanes = cpu.bytes() / size_of::<$ty>();
                let mut ws = GemmWorkspace::portable().with_backend(X86::new(cpu));
                for (m, n) in [
                    (4, lanes),
                    (5, lanes + 1),
                    (6, 2 * lanes - 1),
                    (11, 513),
                    (7, 1025),
                ] {
                    let stride = n + 3;
                    let mut data = vec![nan; 1 + (m - 1) * stride + n];
                    for i in 0..m {
                        for j in 0..n {
                            data[1 + i * stride + j] = value(
                                ((3 * i + j) % 7) as $real - 3.,
                                ((i + 2 * j) % 13) as $real - 6.,
                            );
                        }
                    }
                    let a = MatrixRef::with_stride(&data[1..], m, n, stride).unwrap();
                    for op in [
                        Transpose::None,
                        Transpose::Transpose,
                        Transpose::ConjugateTranspose,
                    ] {
                        let (inputs, outputs) = if op == Transpose::None {
                            (n, m)
                        } else {
                            (m, n)
                        };
                        let x: Vec<_> = (0..inputs)
                            .map(|i| value((i % 11) as $real - 2., 1.5))
                            .collect();
                        let mut y = vec![nan; outputs];
                        let mut expected = y.clone();
                        for beta in [value(0., 0.), value(1., -0.5)] {
                            let options = GemvOptions {
                                op,
                                alpha: value(-1., 0.25),
                                beta,
                            };
                            a.mul_vec_into_with(&x, &mut expected, options).unwrap();
                            assert_eq!(
                                ws.mul_vec_into_with(a, &x, &mut y, options).unwrap(),
                                GemvBackend::Custom(cpu.name())
                            );
                            assert_eq!(y, expected, "{m}x{n} {op:?}");
                        }
                    }
                }
            }
        }
    };
}

check_rows!(complex_rows_single, Complex32, f32);
check_rows!(complex_rows_double, Complex64, f64);

#[test]
fn cancelling_terms_do_not_overflow_across_transposed_rows() {
    for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
        let mut ws = GemmWorkspace::portable().with_backend(X86::new(cpu));
        let large = f64::MAX / 2.;
        let x = [1., -1., 1., -1.].map(|s| Complex64::new(1., s));
        let data: Vec<_> = x
            .iter()
            .flat_map(|v| [Complex64::new(large, v.im * large); 8])
            .collect();
        let a = MatrixRef::new(&data, 4, 8).unwrap();
        let mut y = [Complex64::new(0., 0.); 8];
        let options = GemvOptions {
            op: Transpose::Transpose,
            ..Default::default()
        };
        ws.mul_vec_into_with(a, &x, &mut y, options).unwrap();
        assert_eq!(y, [Complex64::new(0., 0.); 8]);
    }
}
