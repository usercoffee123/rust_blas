#![cfg(all(feature = "x86", target_arch = "x86_64"))]

use blas_rust::{lapack, MatrixMut, MatrixRef, Transpose};
use blas_rust_x86::Cpu;

#[test]
fn pivoted_lu_solves_with_padded_factor_and_partial_tiles() {
    for n in 256..260 {
        check::<1>(n);
        check::<32>(n);
    }
}

fn check<const N: usize>(n: usize) {
    let stride = n + 3;
    let mut lu = vec![f64::NAN; (n - 1) * stride + n];
    let x: Vec<[f64; N]> = (0..n)
        .map(|i| std::array::from_fn(|j| ((13 * i + 7 * j) % 17) as f64 / 8. - 1.))
        .collect();
    let mut y = vec![[0.; N]; n];
    let mut b = vec![[0.; N]; n];
    // Form B = L (U X), with a nonunit diagonal in U.
    for i in 0..n {
        for j in 0..n {
            let v = if i == j {
                2. + i as f64 / 16.
            } else {
                ((37 * i + j) % 19) as f64 / 1024. - 0.009
            };
            lu[i * stride + j] = v;
            if j >= i {
                for k in 0..N {
                    y[i][k] += v * x[j][k];
                }
            }
        }
        b[i] = y[i];
        for j in 0..i {
            for k in 0..N {
                b[i][k] += lu[i * stride + j] * y[j][k];
            }
        }
    }
    let check = |rhs: &[[f64; N]]| {
        for (actual, expected) in rhs.as_flattened().iter().zip(x.as_flattened()) {
            assert!((actual - expected).abs() < 1e-12);
        }
    };
    if N == 32 {
        for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
            let mut rhs = b.clone();
            blas_rust_x86::solve::lu_panel(
                cpu,
                &lu,
                stride,
                rhs.as_flattened_mut().as_chunks_mut::<32>().0,
            );
            check(&rhs);
        }
    }
    let pivots = vec![n - 1; n];
    for (i, &pivot) in pivots.iter().enumerate().rev() {
        b.swap(i, pivot);
    }
    lapack::getrs(
        Transpose::None,
        MatrixRef::with_stride(&lu, n, n, stride).unwrap(),
        &pivots,
        MatrixMut::new(b.as_flattened_mut(), n, N).unwrap(),
    )
    .unwrap();
    check(&b);
}
