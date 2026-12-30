//! Workloads published in Intel's oneMKL 2026.2 GEMM and LAPACK charts,
//! plus Intel's worked SGEMM timing example.

pub(super) const LOCAL_LIMIT: usize = 8000;
const GEMM_ORDERS: [usize; 9] = [2000, 4000, 6000, 8000, 10000, 20000, 30000, 40000, 50000];
const LAPACK_ORDERS: [usize; 16] = [
    2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 22000, 24000, 26000, 28000,
    30000, 40000,
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Routine {
    Sgemm,
    Dgemm,
    Getrf,
    Potrf,
    Geqrf,
}

impl Routine {
    pub(super) fn is_gemm(self) -> bool {
        matches!(self, Self::Sgemm | Self::Dgemm)
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Sgemm => "sgemm",
            Self::Dgemm => "dgemm",
            Self::Getrf => "dgetrf",
            Self::Potrf => "dpotrf",
            Self::Geqrf => "dgeqrf",
        }
    }
}

pub(super) struct Case {
    pub id: String,
    pub routine: Routine,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub leading_dimension: usize,
    pub intel_example: bool,
}

impl Case {
    fn square(routine: Routine, order: usize) -> Self {
        let name = routine.name();
        let id = match routine {
            Routine::Sgemm | Routine::Dgemm => format!("L3-{name}-{order}x{order}x{order}-nn"),
            _ => {
                let fixture = match routine {
                    Routine::Getrf => "-pivot",
                    Routine::Potrf => "-cond2",
                    _ => "",
                };
                format!("LAPACK-{name}-{order}x{order}{fixture}")
            }
        };
        Self {
            id,
            routine,
            m: order,
            n: order,
            k: order,
            leading_dimension: if !routine.is_gemm() && order == 16000 {
                16008
            } else {
                order
            },
            intel_example: false,
        }
    }

    pub(super) fn level(&self) -> &'static str {
        if self.routine.is_gemm() {
            "3"
        } else {
            "LAPACK"
        }
    }

    pub(super) fn flops(&self) -> f64 {
        let n = self.n as f64;
        match self.routine {
            Routine::Sgemm | Routine::Dgemm => 2. * self.m as f64 * n * self.k as f64,
            Routine::Getrf => 2. * n.powi(3) / 3.,
            Routine::Potrf => n.powi(3) / 3.,
            Routine::Geqrf => 4. * n.powi(3) / 3.,
        }
    }

    pub(super) fn timing(&self) -> &'static str {
        if self.intel_example {
            "intel-100"
        } else {
            "routine"
        }
    }
}

pub(super) fn inventory(all_sizes: bool) -> Vec<Case> {
    let mut cases = Vec::new();
    for routine in [
        Routine::Sgemm,
        Routine::Dgemm,
        Routine::Getrf,
        Routine::Potrf,
        Routine::Geqrf,
    ] {
        let sizes: &[usize] = if routine.is_gemm() {
            &GEMM_ORDERS
        } else {
            &LAPACK_ORDERS
        };
        cases.extend(
            sizes
                .iter()
                .copied()
                .filter(|&order| all_sizes || order <= LOCAL_LIMIT)
                .map(|order| Case::square(routine, order)),
        );
    }
    cases.push(Case {
        id: "L3-sgemm-2048x2048x4096-nn-beta1-reset".into(),
        routine: Routine::Sgemm,
        m: 2048,
        n: 2048,
        k: 4096,
        leading_dimension: 2048,
        intel_example: true,
    });
    cases
}

pub(super) fn write_catalog(cases: &[Case]) -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "case\tlevel\troutine\tprecision\tm\tn\tk\tpad\tinc\ttransposes\tprotocol\tpeak_bytes"
    )?;
    for case in cases {
        let (m, n, k) = (case.m as u64, case.n as u64, case.k as u64);
        let fp32 = case.routine == Routine::Sgemm;
        let (precision, scalar_bytes) = if fp32 { ("f32", 4) } else { ("f64", 8) };
        let (pad, peak) = if case.routine.is_gemm() {
            // Inputs, validation outputs, and an allowance for packing or GPU staging.
            (0, scalar_bytes * (2 * m * k + 2 * k * n + 3 * m * n))
        } else {
            let ld = case.leading_dimension as u64;
            // Both source layouts, the mutable factors, and factorization scratch.
            (ld - n, scalar_bytes * (3 * n * ld + n * n + 1024 * n))
        };
        writeln!(
            out,
            "{}\t{}\t{}\t{precision}\t{m}\t{n}\t{k}\t{pad}\t1\t{}\t{}\t{}",
            case.id,
            case.level(),
            &case.routine.name()[1..],
            if case.routine.is_gemm() { "nn" } else { "" },
            case.timing(),
            peak + (32 << 20)
        )?;
    }
    Ok(())
}
