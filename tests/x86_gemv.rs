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

#[test]
fn symmetric_strips_cover_all_unaligned_tails_on_both_cpu_paths() {
    use blas_rust_x86::SymmetricRows;
    for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
        // Vary the starting offset on long strips with a common,
        // cache-line-aligned stride to exercise masked prefixes and tails.
        for (n, stride, offset) in (0..=65)
            .map(|n| (n, n, 1))
            .chain((0..16).flat_map(|offset| (256..272).map(move |n| (n, 272, offset))))
        {
            let input: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 2.).collect();
            let weights = [0.25, -0.5, 1., -2.];
            let matrix: Vec<_> = (0..4 * stride + offset)
                .map(|i| (i % 17) as f64 - 5.)
                .collect();
            let rows =
                std::array::from_fn(|i| &matrix[offset + i * stride..offset + i * stride + n]);
            let mut expected = vec![3.; n + 2];
            let mut sums = [0.; 4];
            for i in 0..4 {
                for j in 0..n {
                    sums[i] += rows[i][j] * input[j];
                    expected[j + 1] += rows[i][j] * weights[i];
                }
            }
            let mut output = vec![3.; n + 2];
            let result = f64::symmetric_rows(cpu, rows, weights, &input, &mut output[1..1 + n]);
            assert_eq!(sums, result);
            assert_eq!(expected, output);
            let matrix32: Vec<f32> = matrix.iter().map(|&v| v as f32).collect();
            let rows32 =
                std::array::from_fn(|i| &matrix32[offset + i * stride..offset + i * stride + n]);
            let input32: Vec<f32> = input.iter().map(|&v| v as f32).collect();
            let mut output32 = vec![3.; n + 2];
            let result32 = f32::symmetric_rows(
                cpu,
                rows32,
                weights.map(|w| w as f32),
                &input32,
                &mut output32[1..1 + n],
            );
            assert_eq!(sums, result32.map(f64::from));
            assert!(expected
                .iter()
                .zip(output32)
                .all(|(&want, got)| want == f64::from(got)));
        }
    }
}
