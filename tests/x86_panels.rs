#![cfg(all(feature = "x86", target_arch = "x86_64"))]

use blas_rust_x86::{solve::lower_panel, Cpu};

#[test]
fn lower_panel_solves_padded_factors_on_each_available_backend() {
    for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
        for n in [1, 3, 4, 31, 64, 127, 128] {
            let stride = n + 5;
            let mut l = vec![f64::NAN; (n - 1) * stride + n];
            let mut rhs = vec![[0.; 32]; n];
            let x = |i: usize, j: usize| ((23 * i + 5 * j) % 33) as f64 / 16. - 1.;
            for i in 0..n {
                for j in 0..=i {
                    let a = if i == j {
                        2.
                    } else {
                        ((17 * i + 7 * j) % 53) as f64 / 256. - 0.1
                    };
                    l[i * stride + j] = a;
                    for (col, v) in rhs[i].iter_mut().enumerate() {
                        *v += a * x(j, col);
                    }
                }
            }
            lower_panel(cpu, &l, stride, &mut rhs);
            for (i, row) in rhs.iter().enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    assert!((v - x(i, j)).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn unit_lower_panel_ignores_stored_upper_and_diagonal() {
    for cpu in [Cpu::avx2(), Cpu::avx512()].into_iter().flatten() {
        let n = 131;
        let mut l = vec![f64::NAN; n * n];
        let mut rhs = vec![[0.; 32]; n];
        let x = |i: usize, j: usize| ((i * 11 + j * 7) % 29) as f64 / 8. - 1.;
        for i in 0..n {
            for j in 0..i {
                l[i * n + j] = ((3 * i + 13 * j) % 17) as f64 / 256. - 0.03;
            }
            for (j, v) in rhs[i].iter_mut().enumerate() {
                *v = x(i, j) + (0..i).map(|p| l[i * n + p] * x(p, j)).sum::<f64>();
            }
        }
        blas_rust_x86::solve::unit_lower_panel(cpu, &l, n, &mut rhs);
        for (i, row) in rhs.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert!((v - x(i, j)).abs() < 1e-12);
            }
        }
    }
}
