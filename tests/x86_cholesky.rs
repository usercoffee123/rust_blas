#![cfg(all(feature = "x86", target_arch = "x86_64"))]

use blas_rust::{lapack, MatrixMut, MatrixRef, Triangle};
use blas_rust_x86::Cpu;

#[test]
fn lower_cholesky_streams_padded_factor_with_partial_panels() {
    check_solve::<8>();
    check_solve::<16>();
    check_solve::<32>();
    check_solve::<64>();
    check_solve::<128>();
}

fn check_solve<const N: usize>() {
    for n in 64..68 {
        let stride = n + 3;
        let mut l = vec![f64::NAN; (n - 1) * stride + n];
        let x: Vec<[f64; N]> = (0..n)
            .map(|i| std::array::from_fn(|j| ((13 * i + 7 * j) % 17) as f64 / 8. - 1.))
            .collect();
        let mut y = vec![[0.; N]; n];
        let mut b = vec![[0.; N]; n];
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j {
                    2. + i as f64 / 16.
                } else {
                    ((37 * i + j) % 19) as f64 / 128. - 0.07
                };
                l[i * stride + j] = v;
                for k in 0..N {
                    y[j][k] += v * x[i][k];
                }
            }
        }
        for i in 0..n {
            for j in 0..=i {
                for k in 0..N {
                    b[i][k] += l[i * stride + j] * y[j][k];
                }
            }
        }
        let check = |rhs: &[[f64; N]]| {
            for (actual, expected) in rhs.as_flattened().iter().zip(x.as_flattened()) {
                assert!((actual - expected).abs() < 1e-12);
            }
        };
        for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
            let mut rhs = b.clone();
            blas_rust_x86::solve::lower_cholesky(cpu, &l, stride, &mut rhs);
            check(&rhs);
        }
        lapack::potrs(
            Triangle::Lower,
            MatrixRef::with_stride(&l, n, n, stride).unwrap(),
            MatrixMut::new(b.as_flattened_mut(), n, N).unwrap(),
        )
        .unwrap();
        check(&b);
    }
}
