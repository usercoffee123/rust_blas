//! Packed row-major complex QR timings with an optional LAPACK oracle.

use blas_rust::{
    lapack::{
        complex_qr::{gels, gelsy, geqp3, geqrf, ungqr, unmqr, LapackComplex},
        LapackReal,
    },
    Complex32, Complex64, MatrixMut, MatrixRef, Side, Transpose,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

#[cfg(feature = "reference-lapack")]
#[path = "../tests/support/reference_complex_qr.rs"]
mod reference;

#[cfg(feature = "reference-lapack")]
trait BenchScalar: LapackComplex + reference::ReferenceComplexQr {}
#[cfg(feature = "reference-lapack")]
impl<T: LapackComplex + reference::ReferenceComplexQr> BenchScalar for T {}
#[cfg(not(feature = "reference-lapack"))]
trait BenchScalar: LapackComplex {}
#[cfg(not(feature = "reference-lapack"))]
impl<T: LapackComplex> BenchScalar for T {}

#[derive(Clone, Copy)]
enum Routine {
    Qr,
    Form,
    Apply,
    Solve,
    Pivot,
    Rank,
}

#[derive(Clone)]
struct Buffers<T> {
    a: Vec<T>,
    tau: Vec<T>,
    b: Vec<T>,
    pivots: Vec<usize>,
}

fn scalar<T: LapackComplex>(re: f64, im: f64) -> T {
    T::from_parts(T::Real::from_f64(re), T::Real::from_f64(im))
}

fn measure(mut reset_and_run: impl FnMut() -> Duration) -> f64 {
    let mut samples = [0.; 5];
    for sample in &mut samples {
        let mut elapsed = Duration::ZERO;
        let mut count = 0;
        while elapsed < Duration::from_millis(6) {
            elapsed += reset_and_run();
            count += 1;
        }
        *sample = elapsed.as_secs_f64() * 1e6 / f64::from(count);
    }
    samples.sort_by(f64::total_cmp);
    samples[2]
}

fn matrix<T>(a: &mut [T], m: usize, n: usize) -> MatrixMut<'_, T> {
    MatrixMut::new(a, m, n).unwrap()
}

#[cfg(feature = "reference-lapack")]
fn column_major<T: Copy>(a: &[T], m: usize, n: usize) -> Vec<T> {
    (0..m * n).map(|i| a[i % m * n + i / m]).collect()
}

fn bench<T: BenchScalar>(routine: Routine, label: &str, m: usize, n: usize, nrhs: usize) {
    let k = m.min(n);
    let rank = (k / 2).max(1);
    let dims_b = if matches!(routine, Routine::Apply) {
        (m, nrhs)
    } else {
        (m.max(n), nrhs)
    };
    let (bm, bn) = dims_b;
    let a = (0..m * n)
        .map(|i| {
            let (row, col) = (i / n, i % n);
            let base = if matches!(routine, Routine::Rank) {
                col % rank
            } else {
                col
            };
            let diag = if row == base { 5. } else { 0. };
            scalar::<T>(
                diag + ((row * 13 + base * 17 + row * base * 3) % 31) as f64 / 53. - 0.25,
                ((row * 17 + base * 19 + row * base * 3) % 29) as f64 / 43. - 0.3,
            )
        })
        .collect();
    let mut seed = Buffers {
        a,
        tau: vec![T::zero(); k],
        b: (0..bm * bn)
            .map(|i| scalar(i as f64 % 13. / 41., i as f64 % 29. / 59.))
            .collect(),
        pivots: vec![0; n],
    };
    if matches!(routine, Routine::Form | Routine::Apply) {
        geqrf(matrix(&mut seed.a, m, n), &mut seed.tau).unwrap();
    }
    let cols = if matches!(routine, Routine::Form) {
        seed.a = seed
            .a
            .chunks_exact(n)
            .flat_map(|row| row[..k].iter().copied())
            .collect();
        k
    } else {
        n
    };
    let cutoff = T::Real::from_f64(1e-4);
    let run = |buf: &mut Buffers<T>| {
        match routine {
            Routine::Qr => geqrf(matrix(&mut buf.a, m, n), &mut buf.tau),
            Routine::Form => ungqr(matrix(&mut buf.a, m, cols), &buf.tau),
            Routine::Apply => unmqr(
                Side::Left,
                Transpose::ConjugateTranspose,
                MatrixRef::new(&buf.a, m, n).unwrap(),
                &buf.tau,
                matrix(&mut buf.b, bm, bn),
            ),
            Routine::Solve => gels(
                Transpose::None,
                matrix(&mut buf.a, m, n),
                matrix(&mut buf.b, bm, bn),
            ),
            Routine::Pivot => geqp3(matrix(&mut buf.a, m, n), &mut buf.tau, &mut buf.pivots),
            Routine::Rank => gelsy(
                matrix(&mut buf.a, m, n),
                matrix(&mut buf.b, bm, bn),
                &mut buf.pivots,
                cutoff,
            )
            .map(|actual| assert_eq!(actual, rank)),
        }
        .unwrap()
    };

    let name = match routine {
        Routine::Qr => "geqrf",
        Routine::Form => "ungqr",
        Routine::Apply => "unmqr",
        Routine::Solve => "gels",
        Routine::Pivot => "geqp3",
        Routine::Rank => "gelsy",
    };
    let mut checked = seed.clone();
    run(&mut checked);
    assert!(checked
        .a
        .iter()
        .chain(&checked.b)
        .all(|x| x.real().is_finite() && x.imaginary().is_finite()));

    #[cfg(feature = "reference-lapack")]
    let reference_us = {
        use reference::{Call, Routine as Ref};
        let original_a = column_major(&seed.a, m, cols);
        let original_b = column_major(&seed.b, bm, bn);
        let mut buf = reference::Buffers {
            a: original_a.clone(),
            tau: seed.tau.clone(),
            b: original_b.clone(),
            pivots: vec![0; n],
            work: vec![T::zero(); 128 * m.max(n).max(nrhs) + 8192],
            real_work: vec![T::Real::from_f64(0.); 2 * n],
        };
        let (reference, rows, columns, depth) = match routine {
            Routine::Qr => (Ref::Factor, m, n, k),
            Routine::Form => (Ref::Form, m, cols, k),
            Routine::Apply => (
                Ref::Apply {
                    right: false,
                    adjoint: true,
                },
                m,
                nrhs,
                k,
            ),
            Routine::Solve => (Ref::Solve { adjoint: false }, m, n, nrhs),
            Routine::Pivot => (Ref::Pivot, m, n, k),
            Routine::Rank => (Ref::Rank, m, n, nrhs),
        };
        let reference_run = |buf: &mut reference::Buffers<T>| {
            let (info, got_rank) = T::reference_qr(
                Call {
                    routine: reference,
                    m: rows,
                    n: columns,
                    k: depth,
                },
                cutoff,
                buf,
            );
            assert_eq!(info, 0);
            if matches!(routine, Routine::Rank) {
                assert_eq!(got_rank, rank);
            }
        };
        reference_run(&mut buf);
        let rows_checked = match routine {
            Routine::Apply => m,
            Routine::Solve | Routine::Rank => n,
            _ => 0,
        };
        for i in 0..rows_checked {
            for j in 0..bn {
                let x = checked.b[i * bn + j];
                let y = buf.b[j * bm + i];
                assert!((x - y).euclidean_magnitude() <= 0.004 * (1. + y.euclidean_magnitude()));
            }
        }
        measure(|| {
            buf.a.copy_from_slice(&original_a);
            buf.b.copy_from_slice(&original_b);
            buf.tau.copy_from_slice(&seed.tau);
            let start = Instant::now();
            reference_run(black_box(&mut buf));
            let elapsed = start.elapsed();
            black_box(&buf);
            elapsed
        })
    };
    let mut buffers = seed.clone();
    let rust_us = measure(|| {
        buffers.a.copy_from_slice(&seed.a);
        buffers.b.copy_from_slice(&seed.b);
        buffers.tau.copy_from_slice(&seed.tau);
        let start = Instant::now();
        run(black_box(&mut buffers));
        let elapsed = start.elapsed();
        black_box(&buffers);
        elapsed
    });
    print!("{label},{name},{m},{n},{nrhs},{rust_us:.4}");
    #[cfg(feature = "reference-lapack")]
    print!(",{reference_us:.4}");
    println!();
}

fn main() {
    let quick = std::env::args().any(|arg| arg == "--quick");
    let shapes: &[_] = if quick {
        &[(24, 16), (16, 24)]
    } else {
        &[(128, 64), (64, 128), (256, 256)]
    };
    print!("precision,routine,m,n,nrhs,rust_us");
    #[cfg(feature = "reference-lapack")]
    print!(",reference_us");
    println!();
    for &(m, n) in shapes {
        for routine in [
            Routine::Qr,
            Routine::Form,
            Routine::Apply,
            Routine::Solve,
            Routine::Pivot,
            Routine::Rank,
        ] {
            let widths: &[_] = if matches!(routine, Routine::Apply | Routine::Solve | Routine::Rank)
            {
                &[1, 8]
            } else {
                &[0]
            };
            for &nrhs in widths {
                bench::<Complex32>(routine, "c32", m, n, nrhs);
                bench::<Complex64>(routine, "c64", m, n, nrhs);
            }
        }
    }
}
