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
