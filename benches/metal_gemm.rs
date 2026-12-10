//! End-to-end, host-slice FP32 GEMM comparison. Run separately from other
//! benchmarks. Metal timings include staging, submission, waiting, and readback.
//! `operand_bytes` counts one logical A/B/C set, and `host_span_bytes` includes
//! its row padding. Neither counts workspace allocations or benchmark copies.
//! `metal_copy_bytes` is the per-call staging payload, not a cache counter.
//! For prepared RHS, `prepare_us` measures allocation and the one-time B copy.
//!
//! Run `cargo bench --bench metal_gemm --features metal,sme -- --help`
//! for focused shapes, sample controls, and the host cache pressure probe.

#[cfg(feature = "openblas-bench")]
#[path = "support/level3_ffi.rs"]
mod ffi;

use blas_rust::{
    GemmBackend, GemmOptions, GemmWorkspace, MatrixMut, MatrixRef, MetalGemmBackend,
    MetalWorkspace, Transpose,
};
use blas_rust_metal::{Gemm, Metal, PreparedRhs};
use std::{fmt::Debug, hint::black_box, mem::size_of, str::FromStr, time::Instant};

const MIB: usize = 1024 * 1024;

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

    fn layout(self, name: &str) -> Self {
        let (ta, tb, pad, alpha, beta) = match name {
            "nn" => (false, false, 0, 1., 0.),
            "nt" => (false, true, 0, 1., 0.),
            "tn" => (true, false, 0, 1., 0.),
            "tt" => (true, true, 0, 1., 0.),
            "padded" => (false, false, 7, 1., 0.),
            "mixed" => (true, true, 7, 0.75, 0.5),
            "accumulate" => (false, false, 0, 0.75, 0.5),
            _ => panic!("unknown layout {name}"),
        };
        Self {
            ta,
            tb,
            pad,
            alpha,
            beta,
            ..self
        }
    }

    fn parse(arg: &str) -> Self {
        let (dims, layout) = arg.split_once(':').unwrap_or((arg, "nn"));
        let mut axes = dims.split('x');
        let [m, n, k] = std::array::from_fn(|_| {
            axes.next()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&dim| dim > 0 && i32::try_from(dim).is_ok())
                .unwrap_or_else(|| panic!("expected positive MxNxK[:layout], got {arg}"))
        });
        assert!(
            axes.next().is_none(),
            "expected exactly three axes, got {arg}"
        );
        Case::dense(m, n, k).layout(layout)
    }

    fn flops(self) -> f64 {
        2. * self.m as f64 * self.n as f64 * self.k as f64
    }

    fn work(self) -> usize {
        self.m.saturating_mul(self.n).saturating_mul(self.k)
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

    fn footprint(&self) -> (usize, usize, usize) {
        let Case { m, n, k, beta, .. } = self.case;
        let operand_bytes = size_of::<f32>() * (m * k + k * n + m * n);
        let host_span_bytes = size_of::<f32>() * (self.a.len() + self.b.len() + self.seed.len());
        // Logical payload only: A and B upload, C readback, and optionally
        // C upload. Excludes buffer padding, C clearing and GPU accesses.
        let metal_copy_bytes = operand_bytes + usize::from(beta != 0.) * m * n * size_of::<f32>();
        (operand_bytes, host_span_bytes, metal_copy_bytes)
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

    fn raw_params(&self) -> Gemm {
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
        }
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
    MetalPrepared,
    MetalPolicy,
}

impl Backend {
    const ALL: &'static [Self] = &[
        Self::Portable,
        #[cfg(feature = "sme")]
        Self::Sme,
        #[cfg(feature = "openblas-bench")]
        Self::OpenBlas,
        Self::MetalRaw,
        Self::MetalPolicy,
        Self::MetalPrepared,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            #[cfg(feature = "sme")]
            Self::Sme => "prefer-sme",
            #[cfg(feature = "openblas-bench")]
            Self::OpenBlas => "openblas",
            Self::MetalRaw => "metal-raw",
            Self::MetalPrepared => "metal-prepared",
            Self::MetalPolicy => "metal-policy",
        }
    }

    fn order(requested: &[String], include_prepared: bool) -> Vec<Self> {
        for label in requested {
            assert!(
                Self::ALL.iter().any(|backend| backend.label() == label),
                "backend {label} unavailable in this build"
            );
        }
        Self::ALL
            .iter()
            .copied()
            .filter(|backend| {
                if requested.is_empty() {
                    include_prepared || !matches!(backend, Self::MetalPrepared)
                } else {
                    requested.iter().any(|label| label == backend.label())
                }
            })
            .collect()
    }
}

struct Timing {
    samples: Option<usize>,
    sample_seconds: f64,
    evict: Vec<u8>,
}

impl Timing {
    fn precondition(&mut self) {
        // Touch one byte every 64 bytes outside the measured interval. This
        // does not guarantee a cold cache or specifically target GPU caches.
        let scratch = black_box(self.evict.as_mut_slice());
        for byte in scratch.iter_mut().step_by(64) {
            *byte = byte.wrapping_add(1);
        }
        black_box(scratch);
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
    fn new(order: &[Backend], require_metal: bool) -> Self {
        let raw = if order
            .iter()
            .any(|backend| matches!(backend, Backend::MetalRaw | Backend::MetalPrepared))
        {
            let setup = Instant::now();
            let raw = Metal::detect();
            report_metal_setup("raw", setup, raw.is_some(), require_metal);
            raw
        } else {
            None
        };
        let policy = MetalWorkspace::new();
        if order
            .iter()
            .any(|backend| matches!(backend, Backend::MetalPolicy))
        {
            let setup = Instant::now();
            report_metal_setup("policy", setup, policy.is_available(), require_metal);
        }
        Self {
            portable: GemmWorkspace::portable(),
            #[cfg(feature = "sme")]
            sme: GemmWorkspace::prefer_sme(),
            raw,
            policy,
        }
    }

    #[cfg(feature = "threading")]
    fn set_threads(&mut self, threads: usize) {
        let limit = std::num::NonZeroUsize::new(threads).unwrap();
        self.portable.set_num_threads(limit).unwrap();
        #[cfg(feature = "sme")]
        self.sme.set_num_threads(limit).unwrap();
    }

    fn run(
        &mut self,
        backend: Backend,
        input: &Inputs,
        prepared: Option<&PreparedRhs>,
        c: &mut [f32],
    ) -> &'static str {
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
                if self.raw.as_mut().is_some_and(|raw| {
                    raw.try_gemm(
                        input.raw_params(),
                        black_box(&input.a),
                        black_box(&input.b),
                        black_box(c),
                    )
                }) {
                    "metal"
                } else {
                    "unavailable"
                }
            }
            Backend::MetalPrepared => {
                if self.raw.as_mut().zip(prepared).is_some_and(|(raw, rhs)| {
                    raw.try_gemm_prepared(
                        input.raw_params(),
                        black_box(&input.a),
                        black_box(rhs),
                        black_box(c),
                    )
                }) {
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

fn report_metal_setup(path: &str, setup: Instant, available: bool, required: bool) {
    eprintln!(
        "{path}_metal_available={available}, setup_us={:.3}",
        setup.elapsed().as_secs_f64() * 1e6
    );
    assert!(
        !required || available,
        "Metal is unavailable (check hardware and sandbox)"
    );
}

fn compare(
    workspaces: &mut Workspaces,
    backend: Backend,
    input: &Inputs,
    expected: &[f32],
    threads: usize,
    require_metal: bool,
    timing: &mut Timing,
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
        Backend::MetalRaw | Backend::MetalPrepared => 0,
        Backend::MetalPolicy => 1,
        _ => threads,
    };
    let (prepared, prepare_us) = if matches!(backend, Backend::MetalPrepared) {
        let start = Instant::now();
        let rhs = workspaces
            .raw
            .as_ref()
            .and_then(|raw| raw.prepare_rhs(input.br, input.bc, input.ldb(), black_box(&input.b)));
        let us = rhs.as_ref().map(|_| start.elapsed().as_secs_f64() * 1e6);
        (rhs, us)
    } else {
        (None, None)
    };
    let prepared = prepared.as_ref();
    let prepare_us = prepare_us.map(|us| format!("{us:.3}")).unwrap_or_default();
    let mut c = input.seed.clone();
    timing.precondition();
    let start = Instant::now();
    let actual = workspaces.run(backend, input, prepared, &mut c);
    let first_us = start.elapsed().as_secs_f64() * 1e6;
    let prefix = format!("{m},{n},{k},{ta},{tb},{pad},{alpha},{beta},{name},{actual},{threads}");
    let (operand_bytes, host_span_bytes, mut metal_copy_bytes) = input.footprint();
    if matches!(backend, Backend::MetalPrepared) {
        metal_copy_bytes -= k * n * size_of::<f32>();
    }
    let flops_per_operand_byte = input.case.flops() / operand_bytes as f64;
    let evict_bytes = timing.evict.len();
    let footprint = format!("{operand_bytes},{host_span_bytes},{metal_copy_bytes},{flops_per_operand_byte:.3},{evict_bytes},{prepare_us}");
    if actual == "unavailable" {
        assert_eq!(c, input.seed, "failed Metal execution changed C");
        assert!(!require_metal, "Metal declined {m}x{n}x{k} ({ta},{tb})");
        println!("{prefix},,,,,,,,,{footprint}");
        return;
    }
    let max_error = input.verify(&c, expected, name);
    // Warm cached resources, then choose a bounded sample duration from the
    // warm call cost. Workspaces persist across all calls and shapes.
    let warm_start = Instant::now();
    for _ in 0..2 {
        assert_eq!(workspaces.run(backend, input, prepared, &mut c), actual);
    }
    let warm = (warm_start.elapsed().as_secs_f64() / 2.).max(1e-9);
    let iterations = if timing.evict.is_empty() {
        (timing.sample_seconds / warm).clamp(1., 250.) as usize
    } else {
        1
    };
    let count = timing.samples.unwrap_or(if warm > 0.08 { 3 } else { 5 });
    let mut samples = vec![0.; count];
    for sample in &mut samples {
        timing.precondition();
        let start = Instant::now();
        for _ in 0..iterations {
            assert_eq!(
                black_box(workspaces.run(backend, input, prepared, &mut c)),
                actual
            );
        }
        *sample = start.elapsed().as_secs_f64() / iterations as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    let elapsed = (samples[(count - 1) / 2] + samples[count / 2]) / 2.;
    let gflops = input.case.flops() / elapsed / 1e9;
    let (min_us, max_us) = (samples[0] * 1e6, samples[count - 1] * 1e6);
    println!(
        "{prefix},{first_us:.3},{:.3},{gflops:.2},{max_error:.6},{min_us:.3},{max_us:.3},{count},{iterations},{footprint}",
        elapsed * 1e6
    );
}

fn square_cases(sizes: &[usize]) -> Vec<Case> {
    sizes.iter().map(|&d| Case::dense(d, d, d)).collect()
}

fn tuning_cases() -> Vec<Case> {
    let mut cases = square_cases(&[320, 384, 448, 512, 1280, 1408, 1536, 1664]);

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

fn crossover_cases() -> Vec<Case> {
    let mut cases = square_cases(&[
        96, 128, 192, 224, 256, 288, 320, 384, 512, 1024, 1280, 1408, 1536, 1664, 1792, 1920, 2048,
    ]);

    // Identical FLOP/operand-byte counts, different narrow axes and row copy sizes.
    for (short, long) in [(16, 2048), (32, 1024), (64, 2048), (128, 4096)] {
        cases.extend(Case::dense(short, long, long).rotations());
    }
    for (short, middle, long) in [
        (16, 1024, 2048),
        (24, 1024, 2048),
        (31, 2048, 2048),
        (32, 256, 8192),
    ] {
        cases.extend(Case::dense(short, middle, long).rotations());
        cases.extend(
            Case::dense(short, middle, long)
                .layout("padded")
                .rotations(),
        );
    }
    cases.extend([
        Case::dense(256, 3072, 1024),
        Case::dense(256, 4096, 1024),
        Case::dense(4096, 256, 1024),
        Case::dense(256, 4096, 2048),
        Case::dense(64, 4096, 2048),
        Case::dense(128, 4096, 2048),
        Case::dense(3072, 32, 3072),
        Case::dense(4096, 64, 4096),
        Case::dense(4096, 96, 4096),
    ]);

    // Separate transpose, stride padding and beta costs from GEMM work.
    for d in [128, 192, 224, 288, 320] {
        let base = Case::dense(d, d, d);
        cases.extend(["nt", "padded"].map(|l| base.layout(l)));
    }
    for (m, n, k) in [(256, 256, 256), (384, 384, 384), (257, 4097, 1025)] {
        let base = Case::dense(m, n, k);
        if m != n {
            cases.push(base);
        }
        cases.extend(["nt", "tn", "tt", "padded", "accumulate", "mixed"].map(|l| base.layout(l)));
    }
    cases
}

fn regular_cases() -> Vec<Case> {
    let mut cases = square_cases(&[
        32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
    ]);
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
}

fn extend_cases(cases: &mut Vec<Case>) {
    cases.extend([Case::dense(8192, 128, 128), Case::dense(128, 8192, 128)]);
    let mixed = Case::dense(513, 769, 521).layout("mixed");
    cases.extend(
        [(false, false), (false, true), (true, false), (true, true)].map(|(ta, tb)| Case {
            ta,
            tb,
            ..mixed
        }),
    );
    // Compare dimension rotations for padded, portable-only inputs.
    cases.extend(
        Case {
            pad: 7,
            ..Case::dense(912, 384, 384).layout("accumulate")
        }
        .rotations(),
    );
}

#[derive(Default, PartialEq, Eq)]
enum Suite {
    #[default]
    Regular,
    Tuning,
    Skinny,
    Crossover,
}

#[derive(Default)]
struct Options {
    suite: Suite,
    shapes: Vec<Case>,
    requested: Vec<String>,
    reverse: bool,
    require_metal: bool,
    full_portable: bool,
    extended: bool,
    quick: bool,
    samples: Option<usize>,
    sample_ms: Option<f64>,
    evict_mib: usize,
    threads: usize,
}

const HELP: &str = "\
metal_gemm [--tuning | --skinny | --crossover | --shape MxNxK[:layout] ...]
           [--backend LABEL ...] [--require-metal] [--reverse] [--threads N]
           [--full-portable] [--extended] [--quick] [--samples N] [--sample-ms N]
           [--evict-mib N]

Layouts: nn (default), nt, tn, tt, padded, accumulate, mixed.
Backends: portable, prefer-sme (feature sme), openblas (feature openblas-bench),
          metal-raw, metal-policy, metal-prepared (also on by default in --crossover).
--quick uses three samples of about 3 ms each unless overridden.
--sample-ms 0 times exactly one call per sample.
--evict-mib applies host cache pressure before each individually timed call.";

fn number<T: FromStr>(args: &mut impl Iterator<Item = String>, name: &str) -> T
where
    T::Err: Debug,
{
    args.next()
        .unwrap_or_else(|| panic!("missing {name}"))
        .parse()
        .unwrap_or_else(|error| panic!("invalid {name}: {error:?}"))
}

impl Options {
    fn parse() -> Option<Self> {
        let mut options = Self {
            threads: 1,
            ..Self::default()
        };
        let (mut tuning, mut skinny, mut crossover) = (false, false, false);
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--reverse" => options.reverse = true,
                "--require-metal" => options.require_metal = true,
                "--full-portable" => options.full_portable = true,
                "--extended" => options.extended = true,
                "--bench" => {} // Cargo may pass this to a benchmark executable.
                "--tuning" => tuning = true,
                "--skinny" => skinny = true,
                "--crossover" => crossover = true,
                "--quick" => options.quick = true,
                "--shape" => options
                    .shapes
                    .push(Case::parse(&args.next().expect("missing shape"))),
                "--backend" => options
                    .requested
                    .push(args.next().expect("missing backend label")),
                "--samples" => {
                    let count = number(&mut args, "sample count");
                    assert!(count > 0, "the sample count must be positive");
                    options.samples = Some(count);
                }
                "--sample-ms" => {
                    let ms: f64 = number(&mut args, "sample duration");
                    assert!(
                        ms.is_finite() && ms >= 0.,
                        "sample duration must be finite and nonnegative"
                    );
                    options.sample_ms = Some(ms);
                }
                "--evict-mib" => options.evict_mib = number(&mut args, "host pressure size"),
                "--threads" => {
                    options.threads = number(&mut args, "CPU thread count");
                    assert!(
                        options.threads > 0 && i32::try_from(options.threads).is_ok(),
                        "thread count outside 1..=i32::MAX"
                    );
                }
                "--help" => {
                    eprintln!("{HELP}");
                    return None;
                }
                _ => panic!("unknown option {arg}"),
            }
        }

        assert!(
            [tuning, skinny, crossover, !options.shapes.is_empty()]
                .into_iter()
                .filter(|&selected| selected)
                .count()
                <= 1,
            "--tuning, --skinny, --crossover and --shape are different suite selections"
        );
        assert!(
            !options.extended || options.shapes.is_empty(),
            "--extended and --shape are mutually exclusive"
        );
        if !cfg!(feature = "threading") {
            assert_eq!(
                options.threads, 1,
                "--threads N needs the threading feature when N > 1"
            );
        }
        options.suite = match (tuning, skinny, crossover) {
            (true, _, _) => Suite::Tuning,
            (_, true, _) => Suite::Skinny,
            (_, _, true) => Suite::Crossover,
            _ => Suite::Regular,
        };
        Some(options)
    }

    fn cases(&mut self) -> Vec<Case> {
        if !self.shapes.is_empty() {
            return std::mem::take(&mut self.shapes);
        }
        let mut cases = match self.suite {
            Suite::Regular => regular_cases(),
            Suite::Tuning => tuning_cases(),
            Suite::Skinny => skinny_cases(),
            Suite::Crossover => crossover_cases(),
        };
        if self.extended {
            extend_cases(&mut cases);
        }
        cases
    }

    fn timing(&self) -> Timing {
        Timing {
            samples: self.samples.or(self.quick.then_some(3)),
            sample_seconds: self.sample_ms.unwrap_or(if self.quick { 3. } else { 12. }) / 1000.,
            evict: vec![
                0;
                self.evict_mib
                    .checked_mul(MIB)
                    .expect("host pressure size overflow")
            ],
        }
    }
}

fn main() {
    let Some(mut options) = Options::parse() else {
        return;
    };
    #[cfg(feature = "openblas-bench")]
    unsafe {
        ffi::openblas_set_num_threads(options.threads as i32);
        let config = std::ffi::CStr::from_ptr(ffi::openblas_get_config());
        eprintln!("{}", config.to_string_lossy());
    }
    let mut order = Backend::order(&options.requested, options.suite == Suite::Crossover);
    let mut workspaces = Workspaces::new(&order, options.require_metal);
    #[cfg(feature = "threading")]
    workspaces.set_threads(options.threads);

    let focused = !options.shapes.is_empty() || !options.requested.is_empty();
    let mut cases = options.cases();
    if options.reverse {
        cases.reverse();
        order.reverse();
    }
    let mut timing = options.timing();
    println!("m,n,k,transpose_a,transpose_b,pad,alpha,beta,requested,actual,cpu_threads,first_us,median_us,gflops,max_abs_error,min_us,max_us,samples,calls_per_sample,operand_bytes,host_span_bytes,metal_copy_bytes,flops_per_operand_byte,host_evict_bytes,prepare_us");
    for case in cases {
        let input = Inputs::new(case);
        let expected = input.reference();
        for &backend in &order {
            if !options.full_portable
                && !focused
                && matches!(backend, Backend::Portable)
                && case.work() > 2048usize.pow(3)
            {
                continue;
            }
            compare(
                &mut workspaces,
                backend,
                &input,
                &expected,
                options.threads,
                options.require_metal,
                &mut timing,
            );
        }
    }
}
