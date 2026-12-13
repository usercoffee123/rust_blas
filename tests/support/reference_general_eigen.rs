use blas_rust::Complex64 as C;

extern "C" {
    fn rust_ref_zspectrum(
        task: i32,
        n: i32,
        a: *mut C,
        b: *mut C,
        alpha: *mut C,
        beta: *mut C,
        left: *mut C,
        right: *mut C,
        work: *mut C,
        lwork: i32,
        rwork: *mut f64,
    ) -> i32;
}

/// Column-major buffers and workspace for the Fortran reference adapter.
pub struct ReferenceSpectrum {
    n: i32,
    a: Vec<C>,
    b: Vec<C>,
    alpha: Vec<C>,
    beta: Vec<C>,
    left: Vec<C>,
    right: Vec<C>,
    work: Vec<C>,
    rwork: Vec<f64>,
}

impl ReferenceSpectrum {
    pub fn new(n: usize) -> Self {
        assert!(n > 0);
        let zero = C::new(0., 0.);
        Self {
            n: i32::try_from(n).unwrap(),
            a: vec![zero; n * n],
            b: vec![zero; n * n],
            alpha: vec![zero; n],
            beta: vec![C::new(1., 0.); n],
            left: vec![zero; n * n],
            right: vec![zero; n * n],
            work: vec![zero; 128 * n],
            rwork: vec![0.; 8 * n],
        }
    }

    pub fn reset(&mut self, a: &[C], b: Option<&[C]>) {
        self.a.copy_from_slice(a);
        if let Some(b) = b {
            self.b.copy_from_slice(b);
        }
    }

    pub fn spectrum(&self) -> (&[C], &[C]) {
        (&self.alpha, &self.beta)
    }

    // Tasks 0–5 select GEEV values, GGEV values, GEEV with vectors,
    // GGEV with vectors, GEES, and GGES, respectively.
    pub fn run(&mut self, task: i32) {
        let info = unsafe {
            rust_ref_zspectrum(
                task,
                self.n,
                self.a.as_mut_ptr(),
                self.b.as_mut_ptr(),
                self.alpha.as_mut_ptr(),
                self.beta.as_mut_ptr(),
                self.left.as_mut_ptr(),
                self.right.as_mut_ptr(),
                self.work.as_mut_ptr(),
                i32::try_from(self.work.len()).unwrap(),
                self.rwork.as_mut_ptr(),
            )
        };
        assert_eq!(info, 0, "Reference LAPACK task {task}");
    }
}
