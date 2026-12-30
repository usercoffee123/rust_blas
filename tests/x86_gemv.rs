#![cfg(all(feature = "x86", target_arch = "x86_64"))]

use blas_rust::{
    backend::x86::{Cpu, X86},
    GemmWorkspace, GemvBackend, GemvOptions, MatrixRef, Transpose,
};

macro_rules! gemv_cases {
    ($name:ident, $ty:ty) => {
        #[test]
        fn $name() {
            for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
                let lanes = cpu.bytes() / size_of::<$ty>();
                let mut ws = GemmWorkspace::portable().with_backend(X86::new(cpu));
                for (m, n) in [
                    (1, lanes),
                    (3, lanes + 1),
                    (4, 2 * lanes - 1),
                    (5, 2 * lanes),
                    (6, 2 * lanes + 1),
                    (7, 3 * lanes + 1),
                    (32, 127),
                    (37, 513),
                    // Above 4 MiB for FP64, including a partial vector.
                    (513, 1025),
                ] {
                    let stride = n + 3;
                    // Unaligned start and no padding after the last row.
                    let mut data = vec![<$ty>::NAN; 1 + (m - 1) * stride + n];
                    for i in 0..m {
                        for j in 0..n {
                            data[1 + i * stride + j] = ((i + 13 * j) % 17) as $ty - 8.;
                        }
                    }
                    let a = MatrixRef::with_stride(&data[1..], m, n, stride).unwrap();
                    for op in [Transpose::None, Transpose::Transpose] {
                        let (inputs, outputs) = if op == Transpose::None {
                            (n, m)
                        } else {
                            (m, n)
                        };
                        let x: Vec<_> = (0..inputs).map(|i| (i % 7) as $ty - 3.5).collect();
                        let mut y = vec![<$ty>::NAN; outputs];
                        let mut expected = y.clone();
                        for beta in [0., 1., -0.5] {
                            let options = GemvOptions {
                                op,
                                alpha: -1.5,
                                beta,
                            };
                            a.mul_vec_into_with(&x, &mut expected, options).unwrap();
                            assert_eq!(
                                ws.mul_vec_into_with(a, &x, &mut y, options).unwrap(),
                                GemvBackend::Custom(cpu.name())
                            );
                            assert_eq!(y, expected, "{m}x{n} {op:?} beta={beta}");
                        }
                    }
                }
            }
        }
    };
}

gemv_cases!(gemv_row_and_column_tails_f32, f32);
gemv_cases!(gemv_row_and_column_tails_f64, f64);
