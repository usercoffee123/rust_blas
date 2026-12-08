//! End-to-end, host-slice FP32 GEMM comparison. Run separately from other
//! benchmarks. Metal timings include staging, submission, waiting, and readback.

#[cfg(feature = "openblas-bench")]
#[path = "support/level3_ffi.rs"]
mod ffi;

use blas_rust::{
    GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, MetalGemmBackend,
    MetalWorkspace, Transpose,
};
use blas_rust_metal::{Gemm, Metal};
use std::{hint::black_box, time::Instant};

#[derive(Clone, Copy)]
struct Case {
    m: usize,
    n: usize,
    k: usize,
    ta: bool,
    tb: bool,
    pad: usize,
    alpha: f32,
    beta: f32,
}

impl Case {
    fn dense(m: usize, n: usize, k: usize) -> Self {
        Self {
            m,
            n,
            k,
            ta: false,
            tb: false,
            pad: 0,
            alpha: 1.,
            beta: 0.,
        }
    }

    fn rotations(self) -> [Self; 3] {
        let Self { m, n, k, .. } = self;
        [
            self,
            Self {
                m: k,
                n: m,
                k: n,
                ..self
            },
            Self {
                m: n,
                n: k,
                k: m,
                ..self
            },
        ]
    }
}

struct Inputs {
    case: Case,
    a: Vec<f32>,
    b: Vec<f32>,
    seed: Vec<f32>,
    ar: usize,
    ac: usize,
    br: usize,
    bc: usize,
}

impl Inputs {
    fn new(case: Case) -> Self {
        let Case {
            m,
            n,
            k,
            ta,
            tb,
            pad,
            ..
        } = case;
        let (ar, ac) = if ta { (k, m) } else { (m, k) };
        let (br, bc) = if tb { (n, k) } else { (k, n) };
        // Repeatable, signed nonintegers rather than exactly summable examples.
        let mut state = 0x8246_3801u32;
        let mut matrix = |rows: usize, cols: usize| {
            (0..rows * (cols + pad))
                .map(|i| {
                    if i % (cols + pad) >= cols {
                        return -53.;
                    }
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state >> 8) as f32 * (2. / 16_777_216.) - 1.
                })
                .collect()
        };
        Self {
            case,
            a: matrix(ar, ac),
            b: matrix(br, bc),
            seed: matrix(m, n),
            ar,
            ac,
            br,
            bc,
        }
    }

    fn lda(&self) -> usize {
        self.ac + self.case.pad
    }

    fn ldb(&self) -> usize {
        self.bc + self.case.pad
    }

    fn ldc(&self) -> usize {
        self.case.n + self.case.pad
    }

    fn a_view(&self) -> MatrixRef<'_, f32> {
        MatrixRef::with_stride(black_box(&self.a), self.ar, self.ac, self.lda()).unwrap()
    }

    fn b_view(&self) -> MatrixRef<'_, f32> {
        MatrixRef::with_stride(black_box(&self.b), self.br, self.bc, self.ldb()).unwrap()
    }

    fn c_view<'a>(&self, c: &'a mut [f32]) -> MatrixMut<'a, f32> {
        MatrixMut::with_stride(black_box(c), self.case.m, self.case.n, self.ldc()).unwrap()
    }

    fn options(&self) -> GemmOptions<f32> {
        let Case {
            ta,
            tb,
            alpha,
            beta,
            ..
        } = self.case;
        let transpose = |t| {
            if t {
                Transpose::Transpose
            } else {
                Transpose::None
            }
        };
        GemmOptions {
            alpha,
            beta,
            op_a: transpose(ta),
            op_b: transpose(tb),
        }
    }

    fn raw_gemm(&self, metal: &mut Metal, c: &mut [f32]) -> bool {
        let Case {
            m,
            n,
            k,
            ta,
            tb,
            alpha,
            beta,
            ..
        } = self.case;
        metal.try_gemm(
            Gemm {
                m,
                n,
                k,
                lda: self.lda(),
                ldb: self.ldb(),
                ldc: self.ldc(),
                transpose_a: ta,
                transpose_b: tb,
                alpha,
                beta,
            },
            black_box(&self.a),
            black_box(&self.b),
            black_box(c),
        )
    }

    #[cfg(feature = "openblas-bench")]
    fn openblas(&self, c: &mut [f32]) {
        let Case {
            m,
            n,
            k,
            ta,
            tb,
            alpha,
            beta,
            ..
        } = self.case;
        let transpose = |t| if t { ffi::TRANS } else { ffi::NO_TRANS };
        // SAFETY: All dimensions in this fixed benchmark matrix fit i32.
        // The backing lengths and row strides follow the stated orientations.
        unsafe {
            ffi::cblas_sgemm(
                ffi::ROW_MAJOR,
                transpose(ta),
                transpose(tb),
                m as i32,
                n as i32,
                k as i32,
                alpha,
                black_box(self.a.as_ptr()),
                self.lda() as i32,
                black_box(self.b.as_ptr()),
                self.ldb() as i32,
                beta,
                black_box(c.as_mut_ptr()),
                self.ldc() as i32,
            );
        }
    }

    fn reference(&self) -> Vec<f32> {
        let mut c = self.seed.clone();
        #[cfg(feature = "openblas-bench")]
        self.openblas(&mut c);
        #[cfg(not(feature = "openblas-bench"))]
        self.a_view()
            .mul_mat_into_with(self.b_view(), self.c_view(&mut c), self.options())
            .unwrap();
        c
    }

    fn verify(&self, actual: &[f32], expected: &[f32], name: &str) -> f32 {
        let mut max_error = 0.0_f32;
        for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
            if i % self.ldc() >= self.case.n {
                assert_eq!(x, self.seed[i], "{name} wrote padding at {i}");
            } else {
                let err = (x - y).abs();
                max_error = max_error.max(err);
                let m = self.case.m;
                let n = self.case.n;
                let k = self.case.k;
                assert!(
                    err <= 5e-4 * (1. + y.abs()),
                    "{name} {m}x{n}x{k} at {i}: {x} != {y} (abs error {err})"
                );
            }
        }
        max_error
    }
}

#[derive(Clone, Copy)]
enum Backend {
    Portable,
    #[cfg(feature = "sme")]
    Sme,
    #[cfg(feature = "openblas-bench")]
    OpenBlas,
    MetalRaw,
    MetalPolicy,
}

impl Backend {
    fn label(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            #[cfg(feature = "sme")]
            Self::Sme => "prefer-sme",
            #[cfg(feature = "openblas-bench")]
            Self::OpenBlas => "openblas",
            Self::MetalRaw => "metal-raw",
            Self::MetalPolicy => "metal-policy",
        }
    }
}

fn cpu_label(backend: GemmBackend) -> &'static str {
    match backend {
        GemmBackend::Portable => "portable",
        GemmBackend::Sme => "sme",
    }
}

struct Workspaces {
    portable: GemmWorkspace,
    #[cfg(feature = "sme")]
    sme: GemmWorkspace,
    raw: Option<Metal>,
    policy: MetalWorkspace,
}

impl Workspaces {
    fn run(&mut self, backend: Backend, input: &Inputs, c: &mut [f32]) -> &'static str {
        match backend {
            Backend::Portable => cpu_label(
                self.portable
                    .mul_mat_into_with(
                        input.a_view(),
                        input.b_view(),
                        input.c_view(c),
                        input.options(),
                    )
                    .unwrap(),
            ),
            #[cfg(feature = "sme")]
            Backend::Sme => cpu_label(
                self.sme
                    .mul_mat_into_with(
                        input.a_view(),
                        input.b_view(),
                        input.c_view(c),
                        input.options(),
                    )
                    .unwrap(),
            ),
            #[cfg(feature = "openblas-bench")]
            Backend::OpenBlas => {
                input.openblas(c);
                "openblas"
            }
            Backend::MetalRaw => {
                if self.raw.as_mut().is_some_and(|raw| input.raw_gemm(raw, c)) {
                    "metal"
                } else {
                    "unavailable"
                }
            }
            Backend::MetalPolicy => match self
                .policy
                .mul_mat_into_with(
                    input.a_view(),
                    input.b_view(),
                    input.c_view(c),
                    input.options(),
                )
                .unwrap()
            {
                MetalGemmBackend::Metal => "metal",
                MetalGemmBackend::Cpu(cpu) => cpu_label(cpu),
            },
        }
    }
}

fn compare(
    workspaces: &mut Workspaces,
    backend: Backend,
    input: &Inputs,
    expected: &[f32],
    threads: usize,
    require_metal: bool,
) {
    let Case {
        m,
        n,
        k,
        ta,
        tb,
        pad,
        alpha,
        beta,
    } = input.case;
    let name = backend.label();
    let threads = match backend {
        Backend::MetalRaw => 0,
        Backend::MetalPolicy => 1,
        _ => threads,
    };
    let mut c = input.seed.clone();
    let start = Instant::now();
    let actual = workspaces.run(backend, input, &mut c);
    let first_us = start.elapsed().as_secs_f64() * 1e6;
    let prefix = format!("{m},{n},{k},{ta},{tb},{pad},{alpha},{beta},{name},{actual},{threads}");
    if actual == "unavailable" {
        assert_eq!(c, input.seed, "failed Metal execution changed C");
        assert!(!require_metal, "Metal declined {m}x{n}x{k} ({ta},{tb})");
        println!("{prefix},,,,");
        return;
    }
    let max_error = input.verify(&c, expected, name);
    // Warm cached resources, then choose a bounded sample duration from the
    // warm call cost. Workspaces persist across all calls and shapes.
    let warm_start = Instant::now();
    for _ in 0..2 {
        assert_eq!(workspaces.run(backend, input, &mut c), actual);
    }
    let warm = (warm_start.elapsed().as_secs_f64() / 2.).max(1e-9);
    let iterations = (0.012 / warm).clamp(1., 250.) as usize;
    let mut samples = [0.; 5];
    let samples = &mut samples[..if warm > 0.08 { 3 } else { 5 }];
    for sample in samples.iter_mut() {
        let start = Instant::now();
        for _ in 0..iterations {
            assert_eq!(black_box(workspaces.run(backend, input, &mut c)), actual);
        }
        *sample = start.elapsed().as_secs_f64() / iterations as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    let elapsed = samples[samples.len() / 2];
    let gflops = 2. * m as f64 * n as f64 * k as f64 / elapsed / 1e9;
    println!(
        "{prefix},{first_us:.3},{:.3},{gflops:.2},{max_error:.6}",
        elapsed * 1e6
    );
}

fn tuning_cases() -> Vec<Case> {
    let mut cases: Vec<_> = [320, 384, 448, 512, 1280, 1408, 1536, 1664]
        .into_iter()
        .map(|d| Case::dense(d, d, d))
        .collect();

    // Keep the output orientation visible. Identical work at 256×4096 and
    // 4096×256 need not have the same CPU or GPU cost.
    cases.extend([
        Case::dense(192, 4096, 1024),
        Case::dense(256, 2048, 1024),
        Case::dense(256, 3072, 1024),
        Case::dense(256, 4096, 768),
        Case::dense(256, 4096, 1024),
        Case::dense(4096, 256, 1024),
        Case::dense(256, 4096, 2048),
        Case::dense(384, 4096, 1024),
        Case::dense(512, 4096, 1024),
        Case::dense(257, 4097, 1025),
        Case::dense(256, 6144, 1024),
        Case::dense(256, 8192, 1024),
        Case::dense(256, 4096, 3072),
        Case::dense(768, 4096, 1024),
        Case::dense(512, 4096, 4096),
    ]);

    // Exercise portable-only dispatch below the original work cutoff.
    for (m, n, k, ta, tb, pad) in [
        (384, 384, 384, true, false, 0),
        (384, 384, 384, false, true, 0),
        (384, 384, 384, false, false, 7),
        (384, 384, 384, true, true, 7),
        (512, 384, 384, false, false, 7),
        (384, 512, 384, false, false, 7),
        (384, 384, 512, false, false, 7),
    ] {
        cases.push(Case {
            ta,
            tb,
            pad,
            ..Case::dense(m, n, k)
        });
    }
    cases
}

fn skinny_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (short, long) in [
        (32, 1024),
        (32, 2048),
        (32, 4096),
        (64, 512),
        (64, 1024),
        (64, 2048),
        (64, 4096),
        (128, 512),
        (128, 1024),
        (128, 2048),
        (256, 512),
        (256, 1024),
    ] {
        cases.extend(Case::dense(short, long, long).rotations());
    }
    // Pad rotations around the crossover so the automatic policy must
    // compare with portable Rust rather than the contiguous SME kernel.
    for (short, long, ta, tb) in [
        (64, 2048, false, false),
        (128, 1024, true, false),
        (256, 512, false, true),
        (256, 1024, true, true),
    ] {
        cases.extend(
            Case {
                ta,
                tb,
                pad: 7,
                alpha: 0.75,
                beta: 0.5,
                ..Case::dense(short, long, long)
            }
            .rotations(),
        );
    }
    // The work floor must also hold for unequal long axes and two narrow axes.
    for (short, middle, long) in [(31, 2048, 2048), (32, 32, 65_536), (32, 256, 8192)] {
        cases.extend(
            Case {
                pad: 3,
                ..Case::dense(short, middle, long)
            }
            .rotations(),
        );
    }
    cases
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut reverse, mut require_metal, mut full_portable, mut extended) =
        (false, false, false, false);
    let mut tuning = false;
    let mut skinny = false;
    let mut threads = 1usize;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--reverse" => reverse = true,
            "--require-metal" => require_metal = true,
            "--full-portable" => full_portable = true,
            "--extended" => extended = true,
            "--tuning" => tuning = true,
            "--skinny" => skinny = true,
            "--threads" => {
                threads = args
                    .next()
                    .expect("missing CPU thread count")
                    .parse()
                    .expect("invalid thread count");
                assert!(
                    threads > 0 && i32::try_from(threads).is_ok(),
                    "thread count outside 1..=i32::MAX"
                );
            }
            "--help" => {
                eprintln!("metal_gemm [--reverse] [--require-metal] [--full-portable] [--extended] [--tuning | --skinny] [--threads N]");
                return;
            }
            _ => panic!("unknown option {arg}"),
        }
    }

    assert!(
        !(tuning && skinny),
        "--tuning and --skinny select different suites"
    );
    if !cfg!(feature = "threading") {
        assert_eq!(
            threads, 1,
            "--threads N needs the threading feature when N > 1"
        );
    }
    #[cfg(feature = "openblas-bench")]
    unsafe {
        ffi::openblas_set_num_threads(threads as i32);
        let config = std::ffi::CStr::from_ptr(ffi::openblas_get_config());
        eprintln!("{}", config.to_string_lossy());
    }
    let setup = Instant::now();
    let raw = Metal::detect();
    eprintln!(
        "raw_metal_available={}, setup_us={:.3}",
        raw.is_some(),
        setup.elapsed().as_secs_f64() * 1e6
    );
    let setup = Instant::now();
    let policy = MetalWorkspace::new();
    eprintln!(
        "policy_metal_available={}, setup_us={:.3}",
        policy.is_available(),
        setup.elapsed().as_secs_f64() * 1e6
    );
    if require_metal {
        assert!(
            raw.is_some() && policy.is_available(),
            "Metal is unavailable (check hardware and sandbox)"
        );
    }
    let mut workspaces = Workspaces {
        portable: GemmWorkspace::portable(),
        #[cfg(feature = "sme")]
        sme: GemmWorkspace::prefer_sme(),
        raw,
        policy,
    };
    #[cfg(feature = "threading")]
    {
        let limit = std::num::NonZeroUsize::new(threads).unwrap();
        workspaces.portable.set_num_threads(limit).unwrap();
        #[cfg(feature = "sme")]
        workspaces.sme.set_num_threads(limit).unwrap();
    }
    let mut cases = if tuning {
        tuning_cases()
    } else if skinny {
        skinny_cases()
    } else {
        let mut cases: Vec<_> = [
            32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
        ]
        .into_iter()
        .map(|n| Case::dense(n, n, n))
        .collect();
        cases.extend([
            Case::dense(4096, 256, 1024),
            Case::dense(256, 4096, 1024),
            Case::dense(64, 4096, 4096),
            Case::dense(4096, 64, 4096),
            Case::dense(1024, 4096, 1024),
            Case::dense(4096, 1024, 1024),
            Case::dense(1536, 3072, 2048),
        ]);
        cases
    };
    if extended {
        cases.extend([Case::dense(8192, 128, 128), Case::dense(128, 8192, 128)]);
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            cases.push(Case {
                ta,
                tb,
                pad: 7,
                alpha: 0.75,
                beta: 0.5,
                ..Case::dense(513, 769, 521)
            });
        }
        // Compare dimension rotations for padded, portable-only inputs.
        for (m, n, k) in [(912, 384, 384), (384, 912, 384), (384, 384, 912)] {
            cases.push(Case {
                pad: 7,
                alpha: 0.75,
                beta: 0.5,
                ..Case::dense(m, n, k)
            });
        }
    }
    let mut order = [
        Backend::Portable,
        #[cfg(feature = "sme")]
        Backend::Sme,
        #[cfg(feature = "openblas-bench")]
        Backend::OpenBlas,
        Backend::MetalRaw,
        Backend::MetalPolicy,
    ];
    if reverse {
        cases.reverse();
        order.reverse();
    }
    println!("m,n,k,transpose_a,transpose_b,pad,alpha,beta,requested,actual,cpu_threads,first_us,median_us,gflops,max_abs_error");
    for case in cases {
        let input = Inputs::new(case);
        let expected = input.reference();
        for backend in order {
            if !full_portable
                && matches!(backend, Backend::Portable)
                && case.m * case.n * case.k > 2048usize.pow(3)
            {
                continue;
            }
            compare(
                &mut workspaces,
                backend,
                &input,
                &expected,
                threads,
                require_metal,
            );
        }
    }
}
