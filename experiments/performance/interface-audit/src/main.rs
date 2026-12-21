use blas_rust::{linalg, LinearAlgebraWorkspace, MatrixMut, MatrixRef, Transpose};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

struct CountingAllocator;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// Count Rust heap calls in this single-threaded benchmark process.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        System.realloc(pointer, layout, size)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

struct WorkspaceLu {
    matrix: linalg::Matrix<f64>,
    pivots: Vec<usize>,
}

impl WorkspaceLu {
    fn factor(work: &mut LinearAlgebraWorkspace, data: Vec<f64>, order: usize) -> Self {
        let mut matrix = linalg::Matrix::from_vec(data, order, order).unwrap();
        let mut pivots = vec![0; order];
        work.getrf(matrix.as_mut(), &mut pivots).unwrap();
        Self { matrix, pivots }
    }

    #[inline]
    fn solve_in_place(
        &self,
        work: &mut LinearAlgebraWorkspace,
        rhs: MatrixMut<'_, f64>,
    ) -> Result<(), blas_rust::lapack::LapackError> {
        work.getrs(Transpose::None, self.matrix.as_ref(), &self.pivots, rhs)
    }
}

fn check_close(x: &[f64], y: &[f64]) {
    assert_eq!(x.len(), y.len());
    assert!(x.iter().zip(y).all(|(x, y)| (x - y).abs() <= 1e-11));
}

fn measure(calls: usize, operation: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..calls {
        operation();
    }
    start.elapsed().as_nanos() as f64 / calls as f64
}

fn allocations(operation: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.load(Relaxed);
    operation();
    ALLOCATIONS.load(Relaxed) - before
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn case(n: usize, columns: usize) {
    let mut a = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let value = ((i * 17 + j * 31 + i * j * 7) % 101) as f64 / 100. - 0.5;
            let diagonal = if i == j { n as f64 } else { 0. };
            a.push(value + diagonal);
        }
    }
    for col in 0..n {
        a.swap(col, n + col);
    }
    let view = MatrixRef::new(&a, n, n).unwrap();
    let x: Vec<_> = (0..n * columns).map(|i| (i % 31) as f64 / 30.).collect();
    let x_view = MatrixRef::new(&x, n, columns).unwrap();
    let rhs = view.mul_mat(x_view).unwrap();
    let rhs_view = MatrixRef::new(&rhs, n, columns).unwrap();
    let owned = linalg::lu_factor(view).unwrap();
    let mut direct_work = LinearAlgebraWorkspace::portable();
    let mut wrapped_work = LinearAlgebraWorkspace::portable();
    let mut public_work = LinearAlgebraWorkspace::portable();
    let factor = WorkspaceLu::factor(&mut wrapped_work, a.clone(), n);
    let public_factor = public_work.lu_factor(view).unwrap();
    assert_ne!(factor.pivots[0], 0);
    let mut direct_out = rhs.clone();
    let mut wrapped_out = rhs.clone();
    let mut public_out = rhs.clone();

    let run_direct = |out: &mut [f64], work: &mut LinearAlgebraWorkspace| {
        out.copy_from_slice(black_box(&rhs));
        work.getrs(
            Transpose::None,
            factor.matrix.as_ref(),
            &factor.pivots,
            MatrixMut::new(black_box(&mut *out), n, columns).unwrap(),
        )
        .unwrap();
        black_box(out);
    };
    let run_wrapped = |out: &mut [f64], work: &mut LinearAlgebraWorkspace| {
        out.copy_from_slice(black_box(&rhs));
        factor
            .solve_in_place(
                work,
                MatrixMut::new(black_box(&mut *out), n, columns).unwrap(),
            )
            .unwrap();
        black_box(out);
    };
    let run_public = |out: &mut [f64], work: &mut LinearAlgebraWorkspace| {
        out.copy_from_slice(black_box(&rhs));
        work.solve_factored_in_place(
            &public_factor,
            MatrixMut::new(black_box(&mut *out), n, columns).unwrap(),
        )
        .unwrap();
        black_box(out);
    };
    run_direct(&mut direct_out, &mut direct_work);
    run_wrapped(&mut wrapped_out, &mut wrapped_work);
    run_public(&mut public_out, &mut public_work);
    check_close(&direct_out, &x);
    assert_eq!(direct_out, wrapped_out);
    assert_eq!(direct_out, public_out);
    let solution = owned.solve(rhs_view).unwrap();
    check_close(solution.as_slice(), &x);
    let mut direct = || run_direct(&mut direct_out, &mut direct_work);
    let mut wrapped = || run_wrapped(&mut wrapped_out, &mut wrapped_work);
    let mut public = || run_public(&mut public_out, &mut public_work);
    let allocation_counts = [
        allocations(&mut direct),
        allocations(&mut wrapped),
        allocations(&mut public),
        allocations(|| {
            black_box(owned.solve(rhs_view).unwrap());
        }),
    ];
    let mut batch = 1;
    while measure(batch, &mut direct) < Duration::from_millis(12).as_nanos() as f64 / batch as f64 {
        batch *= 2;
    }

    let mut calls: [&mut dyn FnMut(); 3] = [&mut direct, &mut wrapped, &mut public];
    let mut samples = [[0.; 9]; 3];
    let mut prep_samples = [[0.; 9]; 2];
    let mut wrapper_prep = LinearAlgebraWorkspace::portable();
    let mut public_prep = LinearAlgebraWorkspace::portable();
    let prep_batch = (65_536 / (n * n)).clamp(1, 128);
    for round in 0..9 {
        for offset in 0..3 {
            let case = (round + offset) % 3;
            samples[case][round] = measure(batch, &mut calls[case]);
        }
        for case in [round % 2, 1 - round % 2] {
            prep_samples[case][round] = if case == 0 {
                measure(prep_batch, &mut || {
                    black_box(WorkspaceLu::factor(
                        &mut wrapper_prep,
                        black_box(&a).clone(),
                        n,
                    ));
                })
            } else {
                measure(prep_batch, &mut || {
                    black_box(public_prep.lu_factor(black_box(view)).unwrap());
                })
            };
        }
    }
    let [direct_allocs, wrapped_allocs, public_allocs, owned_allocs] = allocation_counts;
    let [direct, wrapped, public] = samples;
    let [direct_ns, wrapped_ns, public_ns] = samples.map(|mut times| median(&mut times));
    let wrapper_ratio = median(&mut std::array::from_fn::<_, 9, _>(|i| {
        wrapped[i] / direct[i]
    }));
    let public_ratio = median(&mut std::array::from_fn::<_, 9, _>(|i| {
        public[i] / direct[i]
    }));
    let [wrapper_prep_ns, public_prep_ns] = prep_samples.map(|mut times| median(&mut times));
    println!("{n},{columns},{batch},{direct_ns:.3},{wrapped_ns:.3},{public_ns:.3},{wrapper_ratio:.6},{public_ratio:.6},{wrapper_prep_ns:.3},{public_prep_ns:.3},{direct_allocs},{wrapped_allocs},{public_allocs},{owned_allocs}");
}

fn main() {
    println!("order,rhs_columns,calls_per_sample,direct_ns,wrapped_ns,public_ns,median_paired_wrapper_over_direct,median_paired_public_over_direct,wrapper_prep_ns,public_prep_ns,direct_allocs,wrapper_allocs,public_allocs,owned_lu_solve_allocs");
    for n in [16, 128, 512] {
        for columns in [1, 8] {
            case(n, columns);
        }
    }
}
