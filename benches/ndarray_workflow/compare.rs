use blas_rust::ndarray_adapter::{CopyPolicy, NdarrayWorkspace};
use blas_rust::{Transpose, Triangle};
use ndarray::{s, Array2, ShapeBuilder};
use std::ffi::{c_char, CStr};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[path = "../blas_compare/lapacke.rs"]
mod lapacke;

mod ffi {
    use std::ffi::c_char;

    #[link(name = "openblas")]
    extern "C" {
        pub(super) fn openblas_get_config() -> *const c_char;
        pub(super) fn openblas_get_corename() -> *const c_char;
        pub(super) fn openblas_set_num_threads(threads: i32);
        pub(super) fn openblas_get_num_threads() -> i32;
        pub(super) fn cblas_dgemm(
            layout: i32,
            op_a: i32,
            op_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f64,
            a: *const f64,
            lda: i32,
            b: *const f64,
            ldb: i32,
            beta: f64,
            c: *mut f64,
            ldc: i32,
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Routine {
    Gemm,
    Lu,
    Cholesky,
    QrLeastSquares,
    ThinSvd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Full,
    Factor,
    Solve,
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    Row,
    Column,
}

impl Layout {
    fn order(self) -> i32 {
        match self {
            Self::Row => 101,
            Self::Column => lapacke::COL,
        }
    }

    fn leading(self, a: &Array2<f64>) -> i32 {
        let (rows, columns) = dimensions(a);
        match self {
            Self::Row => columns,
            Self::Column => rows,
        }
    }

    fn copy(self, a: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Row => Array2::from_shape_fn(a.dim(), |index| a[index]),
            Self::Column => Array2::from_shape_fn(a.dim().f(), |index| a[index]),
        }
    }

    fn zeros(self, rows: usize, columns: usize) -> Array2<f64> {
        match self {
            Self::Row => Array2::zeros((rows, columns)),
            Self::Column => Array2::zeros((rows, columns).f()),
        }
    }
}

struct Case {
    routine: Routine,
    layout: Layout,
    a: Array2<f64>,
    right: Vec<Array2<f64>>,
}

impl Case {
    fn new(routine: Routine, layout: Layout, size: usize) -> Self {
        let (mut a, right) = match routine {
            Routine::Gemm => (
                super::dense(size, size + 16),
                vec![super::dense(size + 16, size / 2)],
            ),
            Routine::Lu | Routine::Cholesky => {
                let seed = super::dense(size, size);
                let mut a = if routine == Routine::Cholesky {
                    seed.dot(&seed.t())
                } else {
                    seed
                };
                for i in 0..size {
                    a[(i, i)] += size as f64;
                }
                let right = (1..=4)
                    .map(|batch| a.dot(&(super::dense(size, 8) * batch as f64)))
                    .collect();
                (a, right)
            }
            Routine::QrLeastSquares | Routine::ThinSvd => (super::dense(3 * size, size), vec![]),
        };
        let right = match routine {
            Routine::QrLeastSquares | Routine::ThinSvd => {
                for i in 0..size {
                    a[(i, i)] += 4. + i as f64 / size as f64;
                }
                if routine == Routine::QrLeastSquares {
                    vec![a.dot(&super::dense(size, 4))]
                } else {
                    right
                }
            }
            _ => right,
        };
        Self {
            routine,
            layout,
            a: layout.copy(&a),
            right: right.iter().map(|b| layout.copy(b)).collect(),
        }
    }

    fn prepare(&self, backend: &Backend) -> Job {
        let (m, n) = self.a.dim();
        let gemm = self.routine == Routine::Gemm;
        let svd = self.routine == Routine::ThinSvd;
        let lu = self.routine == Routine::Lu;
        let overwrite_a = !gemm && (!svd || matches!(backend, Backend::OpenBlas(_)));
        Job {
            a: overwrite_a.then(|| self.a.clone()),
            right: if gemm { vec![] } else { self.right.clone() },
            out: if gemm {
                self.layout.zeros(m, self.right[0].ncols())
            } else if svd {
                self.layout.zeros(m, n)
            } else {
                Array2::default((0, 0))
            },
            vh: if svd {
                self.layout.zeros(n, n)
            } else {
                Array2::default((0, 0))
            },
            singular: if svd { vec![0.; n] } else { vec![] },
            rust_pivots: if lu && matches!(backend, Backend::Rust(_)) {
                vec![0; n]
            } else {
                vec![]
            },
            blas_pivots: if lu && matches!(backend, Backend::OpenBlas(_)) {
                vec![0; n]
            } else {
                vec![]
            },
            superb: if svd && matches!(backend, Backend::OpenBlas(_)) {
                vec![0.; n - 1]
            } else {
                vec![]
            },
        }
    }

    fn check(&self, job: &Job) -> f64 {
        match self.routine {
            Routine::Gemm => relative_error(&job.out, &self.a.dot(&self.right[0])),
            Routine::Lu | Routine::Cholesky | Routine::QrLeastSquares => job
                .right
                .iter()
                .zip(&self.right)
                .map(|(x, b)| relative_error(&self.a.dot(&x.slice(s![..self.a.ncols(), ..])), b))
                .fold(0., f64::max),
            Routine::ThinSvd => {
                assert!(job.singular.iter().all(|s| s.is_finite() && *s >= 0.));
                assert!(job.singular.windows(2).all(|pair| pair[0] >= pair[1]));
                let mut scaled = job.out.clone();
                for (mut column, &sigma) in scaled.columns_mut().into_iter().zip(&job.singular) {
                    column *= sigma;
                }
                let identity = Array2::eye(self.a.ncols());
                relative_error(&scaled.dot(&job.vh), &self.a)
                    .max(relative_error(&job.out.t().dot(&job.out), &identity))
                    .max(relative_error(&job.vh.dot(&job.vh.t()), &identity))
            }
        }
    }
}

struct Job {
    a: Option<Array2<f64>>,
    right: Vec<Array2<f64>>,
    out: Array2<f64>,
    vh: Array2<f64>,
    singular: Vec<f64>,
    rust_pivots: Vec<usize>,
    blas_pivots: Vec<i32>,
    superb: Vec<f64>,
}

enum Backend<'a> {
    Rust(Box<NdarrayWorkspace<f64>>),
    OpenBlas(&'a OpenBlas<'a>),
}

impl Backend<'_> {
    fn compute(&mut self, case: &Case, job: &mut Job, stage: Stage) {
        match self {
            Self::Rust(work) => rust(work, case, job, stage),
            Self::OpenBlas(lib) => openblas(lib, case, job, stage),
        }
    }
}

fn rust(work: &mut NdarrayWorkspace<f64>, case: &Case, job: &mut Job, stage: Stage) {
    match case.routine {
        Routine::Gemm => {
            work.mul_mat_into(case.a.view(), case.right[0].view(), job.out.view_mut())
                .unwrap();
        }
        Routine::Lu => {
            let a = job.a.as_mut().unwrap();
            if stage != Stage::Solve {
                work.getrf(a.view_mut(), &mut job.rust_pivots).unwrap();
            }
            if stage != Stage::Factor {
                for b in &mut job.right {
                    work.getrs(Transpose::None, a.view(), &job.rust_pivots, b.view_mut())
                        .unwrap();
                }
            }
        }
        Routine::Cholesky => {
            let a = job.a.as_mut().unwrap();
            if stage != Stage::Solve {
                work.potrf(Triangle::Lower, a.view_mut()).unwrap();
            }
            if stage != Stage::Factor {
                for b in &mut job.right {
                    work.potrs(Triangle::Lower, a.view(), b.view_mut()).unwrap();
                }
            }
        }
        Routine::QrLeastSquares => {
            work.gels(
                Transpose::None,
                job.a.as_mut().unwrap().view_mut(),
                job.right[0].view_mut(),
            )
            .unwrap();
        }
        Routine::ThinSvd => {
            work.gesvd(
                case.a.view(),
                &mut job.singular,
                Some(job.out.view_mut()),
                Some(job.vh.view_mut()),
            )
            .unwrap();
        }
    }
}

fn dimensions(a: &Array2<f64>) -> (i32, i32) {
    (a.nrows().try_into().unwrap(), a.ncols().try_into().unwrap())
}

fn check_info(info: i32) {
    assert_eq!(info, 0, "OpenBLAS LAPACKE info");
}

struct OpenBlas<'a> {
    _library: &'a lapacke::Lapacke,
    dgetrf: unsafe extern "C" fn(i32, i32, i32, *mut f64, i32, *mut i32) -> i32,
    dgetrs: unsafe extern "C" fn(
        i32,
        c_char,
        i32,
        i32,
        *const f64,
        i32,
        *const i32,
        *mut f64,
        i32,
    ) -> i32,
    dpotrf: unsafe extern "C" fn(i32, c_char, i32, *mut f64, i32) -> i32,
    dpotrs: unsafe extern "C" fn(i32, c_char, i32, i32, *const f64, i32, *mut f64, i32) -> i32,
    gels: unsafe extern "C" fn(i32, c_char, i32, i32, i32, *mut f64, i32, *mut f64, i32) -> i32,
    gesvd: unsafe extern "C" fn(
        i32,
        c_char,
        c_char,
        i32,
        i32,
        *mut f64,
        i32,
        *mut f64,
        *mut f64,
        i32,
        *mut f64,
        i32,
        *mut f64,
    ) -> i32,
}

impl<'a> OpenBlas<'a> {
    fn new(lib: &'a lapacke::Lapacke) -> Self {
        Self {
            _library: lib,
            dgetrf: lib.dgetrf(),
            dgetrs: lib.dgetrs(),
            dpotrf: lib.dpotrf(),
            dpotrs: lib.dpotrs(),
            gels: lapacke::lapacke_fn!(
                lib,
                c"LAPACKE_dgels",
                i32,
                c_char,
                i32,
                i32,
                i32,
                *mut f64,
                i32,
                *mut f64,
                i32
            ),
            gesvd: lapacke::lapacke_fn!(
                lib,
                c"LAPACKE_dgesvd",
                i32,
                c_char,
                c_char,
                i32,
                i32,
                *mut f64,
                i32,
                *mut f64,
                *mut f64,
                i32,
                *mut f64,
                i32,
                *mut f64
            ),
        }
    }
}

fn openblas(lib: &OpenBlas<'_>, case: &Case, job: &mut Job, stage: Stage) {
    let layout = case.layout;
    let order = layout.order();
    let (m, n) = dimensions(&case.a);
    let lda = layout.leading(&case.a);
    let a = job.a.as_mut();
    // SAFETY: All matrices here are owned dense arrays in the case's common
    // layout. Dimensions and leading dimensions match the buffers. Each job
    // owns its mutable arrays, pivots, and SVD workspace independently.
    unsafe {
        match case.routine {
            Routine::Gemm => {
                let b = &case.right[0];
                ffi::cblas_dgemm(
                    order,
                    111,
                    111,
                    m,
                    dimensions(b).1,
                    n,
                    1.,
                    case.a.as_ptr(),
                    lda,
                    b.as_ptr(),
                    layout.leading(b),
                    0.,
                    job.out.as_mut_ptr(),
                    layout.leading(&job.out),
                );
            }
            Routine::Lu => {
                let a = a.unwrap();
                if stage != Stage::Solve {
                    check_info((lib.dgetrf)(
                        order,
                        m,
                        n,
                        a.as_mut_ptr(),
                        lda,
                        job.blas_pivots.as_mut_ptr(),
                    ));
                }
                if stage != Stage::Factor {
                    for b in &mut job.right {
                        check_info((lib.dgetrs)(
                            order,
                            b'N' as c_char,
                            n,
                            dimensions(b).1,
                            a.as_ptr(),
                            lda,
                            job.blas_pivots.as_ptr(),
                            b.as_mut_ptr(),
                            layout.leading(b),
                        ));
                    }
                }
            }
            Routine::Cholesky => {
                let a = a.unwrap();
                if stage != Stage::Solve {
                    check_info((lib.dpotrf)(order, b'L' as c_char, n, a.as_mut_ptr(), lda));
                }
                if stage != Stage::Factor {
                    for b in &mut job.right {
                        check_info((lib.dpotrs)(
                            order,
                            b'L' as c_char,
                            n,
                            dimensions(b).1,
                            a.as_ptr(),
                            lda,
                            b.as_mut_ptr(),
                            layout.leading(b),
                        ));
                    }
                }
            }
            Routine::QrLeastSquares => {
                let b = &mut job.right[0];
                check_info((lib.gels)(
                    order,
                    b'N' as c_char,
                    m,
                    n,
                    dimensions(b).1,
                    a.unwrap().as_mut_ptr(),
                    lda,
                    b.as_mut_ptr(),
                    layout.leading(b),
                ));
            }
            Routine::ThinSvd => {
                check_info((lib.gesvd)(
                    order,
                    b'S' as c_char,
                    b'S' as c_char,
                    m,
                    n,
                    a.unwrap().as_mut_ptr(),
                    lda,
                    job.singular.as_mut_ptr(),
                    job.out.as_mut_ptr(),
                    layout.leading(&job.out),
                    job.vh.as_mut_ptr(),
                    layout.leading(&job.vh),
                    job.superb.as_mut_ptr(),
                ));
            }
        }
    }
}

fn relative_error(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    let mut residual = 0.;
    let mut scale = 0.;
    for (a, b) in a.iter().zip(b.iter()) {
        assert!(a.is_finite() && b.is_finite());
        residual += (a - b).powi(2);
        scale += b.powi(2);
    }
    (residual / scale.max(f64::MIN_POSITIVE)).sqrt()
}

#[derive(Clone, Copy, Debug)]
enum Timing {
    Prepared,
    Workflow,
}

fn sample(case: &Case, backend: &mut Backend<'_>, mode: Timing, stage: Stage) -> f64 {
    const BATCH: usize = 8;
    const BUDGET: Duration = Duration::from_millis(15);
    let mut duration = Duration::ZERO;
    let mut count = 0;
    while duration < BUDGET {
        match mode {
            Timing::Prepared => {
                let mut jobs: [Job; BATCH] = std::array::from_fn(|_| case.prepare(backend));
                if stage == Stage::Solve {
                    for job in &mut jobs {
                        backend.compute(case, job, Stage::Factor);
                    }
                }
                let start = Instant::now();
                for job in &mut jobs {
                    backend.compute(case, job, stage);
                    black_box(job);
                }
                duration += start.elapsed();
            }
            Timing::Workflow => {
                let start = Instant::now();
                for _ in 0..BATCH {
                    let mut job = case.prepare(backend);
                    backend.compute(case, &mut job, stage);
                    black_box(job);
                }
                duration += start.elapsed();
            }
        }
        count += BATCH;
    }
    duration.as_secs_f64() * 1e6 / count as f64
}

pub(super) fn run() {
    const ROUNDS: usize = 5;
    // SAFETY: OpenBLAS returns immutable, library-owned C strings and accepts
    // a positive thread count. This benchmark owns the process.
    unsafe {
        let config = CStr::from_ptr(ffi::openblas_get_config()).to_string_lossy();
        assert!(
            !config.contains("USE64BITINT"),
            "comparison requires LP64 OpenBLAS"
        );
        ffi::openblas_set_num_threads(1);
        assert_eq!(ffi::openblas_get_num_threads(), 1);
        eprintln!(
            "OpenBLAS config={config}, core={}, image={}, threads=1",
            CStr::from_ptr(ffi::openblas_get_corename()).to_string_lossy(),
            lapacke::openblas_image().display()
        );
    }
    let library = lapacke::Lapacke::open();
    let openblas = OpenBlas::new(&library);
    let stages = std::env::args().any(|argument| argument == "--stages");
    let rust_label = if std::env::args().any(|argument| argument == "--portable") {
        "portable"
    } else {
        "preferred-cpu"
    };
    eprintln!(
        "Rust policy={rust_label}, threads=1, {}-{}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("routine,layout,m,n,timing,rust_policy,rust_us,rust_min_us,rust_max_us,openblas_us,openblas_min_us,openblas_max_us,rust_over_openblas,rust_residual,openblas_residual");
    for routine in [
        Routine::Gemm,
        Routine::Lu,
        Routine::Cholesky,
        Routine::QrLeastSquares,
        Routine::ThinSvd,
    ] {
        if stages && !matches!(routine, Routine::Lu | Routine::Cholesky) {
            continue;
        }
        let sizes = match routine {
            Routine::QrLeastSquares | Routine::ThinSvd => [32, 64],
            _ => [64, 192],
        };
        for size in sizes {
            for layout in [Layout::Row, Layout::Column] {
                let case = Case::new(routine, layout, size);
                let workspace = if rust_label == "portable" {
                    NdarrayWorkspace::portable()
                } else {
                    NdarrayWorkspace::new()
                };
                let mut backends = [
                    Backend::Rust(Box::new(workspace.with_copy_policy(CopyPolicy::Allow))),
                    Backend::OpenBlas(&openblas),
                ];
                let residuals = std::array::from_fn::<_, 2, _>(|index| {
                    let backend = &mut backends[index];
                    let mut job = case.prepare(backend);
                    backend.compute(&case, &mut job, Stage::Full);
                    let residual = case.check(&job);
                    assert!(
                        residual < 1e-9,
                        "{routine:?} {layout:?} size {size} backend {index} residual {residual}"
                    );
                    residual
                });
                let (m, n) = case.a.dim();
                let measurements = if stages {
                    [
                        (Timing::Prepared, Stage::Factor),
                        (Timing::Prepared, Stage::Solve),
                    ]
                } else {
                    [
                        (Timing::Prepared, Stage::Full),
                        (Timing::Workflow, Stage::Full),
                    ]
                };
                for (mode, stage) in measurements {
                    let mut times = [[0.; ROUNDS]; 2];
                    for round in 0..ROUNDS {
                        for index in [round % 2, 1 - round % 2] {
                            times[index][round] = sample(&case, &mut backends[index], mode, stage);
                        }
                    }
                    let mut ratios =
                        std::array::from_fn::<_, ROUNDS, _>(|i| times[0][i] / times[1][i]);
                    ratios.sort_by(f64::total_cmp);
                    for series in &mut times {
                        series.sort_by(f64::total_cmp);
                    }
                    let [rust, blas] = times;
                    let mid = ROUNDS / 2;
                    let timing = if stages {
                        format!("{stage:?}")
                    } else {
                        format!("{mode:?}")
                    };
                    println!("{routine:?},{layout:?},{m},{n},{timing},{rust_label},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3e},{:.3e}",
                        rust[mid], rust[0], rust[ROUNDS-1], blas[mid], blas[0], blas[ROUNDS-1], ratios[mid], residuals[0], residuals[1]);
                }
            }
        }
    }
}
