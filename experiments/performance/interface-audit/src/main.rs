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
    let factor = WorkspaceLu::factor(&mut wrapped_work, a.clone(), n);
    assert_ne!(factor.pivots[0], 0);
    let mut direct_out = rhs.clone();
    let mut wrapped_out = rhs.clone();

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
    run_direct(&mut direct_out, &mut direct_work);
    run_wrapped(&mut wrapped_out, &mut wrapped_work);
    check_close(&direct_out, &x);
    assert_eq!(direct_out, wrapped_out);
    let solution = owned.solve(rhs_view).unwrap();
    check_close(solution.as_slice(), &x);
    let mut direct = || run_direct(&mut direct_out, &mut direct_work);
    let mut wrapped = || run_wrapped(&mut wrapped_out, &mut wrapped_work);
    let allocation_counts = [
        allocations(&mut direct),
        allocations(&mut wrapped),
        allocations(|| {
            black_box(owned.solve(rhs_view).unwrap());
        }),
    ];
    let mut batch = 1;
    while measure(batch, &mut direct) < Duration::from_millis(12).as_nanos() as f64 / batch as f64 {
        batch *= 2;
    }

    let mut ratios: Vec<f64> = Vec::new();
    let mut direct_samples = Vec::new();
    let mut wrapped_samples = Vec::new();
    for i in 0..9 {
        let (direct_ns, wrapped_ns) = if i % 2 == 0 {
            (measure(batch, &mut direct), measure(batch, &mut wrapped))
        } else {
            let wrapped_ns = measure(batch, &mut wrapped);
            (measure(batch, &mut direct), wrapped_ns)
        };
        ratios.push(wrapped_ns / direct_ns);
        direct_samples.push(direct_ns);
        wrapped_samples.push(wrapped_ns);
    }
    let [direct_allocs, wrapped_allocs, owned_allocs] = allocation_counts;
    let direct_ns = median(&mut direct_samples);
    let wrapped_ns = median(&mut wrapped_samples);
    let ratio = median(&mut ratios);
    println!("{n},{columns},{batch},{direct_ns:.3},{wrapped_ns:.3},{ratio:.6},{direct_allocs},{wrapped_allocs},{owned_allocs}");
}

fn main() {
    println!("order,rhs_columns,calls_per_sample,direct_ns,wrapped_ns,median_paired_wrapper_over_direct,direct_allocs,wrapper_allocs,owned_lu_solve_allocs");
    for n in [16, 128, 512] {
        for columns in [1, 8] {
            case(n, columns);
        }
    }
}
