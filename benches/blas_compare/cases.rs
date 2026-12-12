use blas_rust::Transpose::{self, ConjugateTranspose as H, None as N, Transpose as T};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    S,
    D,
    C,
    Z,
}
impl Precision {
    fn prefix(self) -> char {
        match self {
            Self::S => 's',
            Self::D => 'd',
            Self::C => 'c',
            Self::Z => 'z',
        }
    }
    fn bytes(self) -> f64 {
        match self {
            Self::S => 4.,
            Self::D | Self::C => 8.,
            Self::Z => 16.,
        }
    }
    fn fma(self) -> f64 {
        if matches!(self, Self::C | Self::Z) {
            8.
        } else {
            2.
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Axpy,
    Dot,
    Norm,
    Copy,
    Gemv,
    Symv,
    Gbmv,
    Trsv,
    Gemm,
    Syrk,
    Herk,
    Symm,
    Trmm,
    Trsm,
}
use Op::*;

pub fn letter(op: Transpose) -> char {
    match op {
        N => 'n',
        T => 't',
        H => 'h',
    }
}

pub struct Case {
    pub op: Op,
    pub precision: Precision,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub ta: Transpose,
    pub tb: Transpose,
    pub pad: usize,
    pub blocks: usize,
    pub inc: isize,
    pub scaled: bool,
    pub prepared: bool,
    pub work: f64,
    pub unit: &'static str,
    id: String,
}

impl Case {
    fn new(op: Op, precision: Precision, m: usize, n: usize, k: usize) -> Self {
        Self {
            op,
            precision,
            m,
            n,
            k,
            ta: N,
            tb: N,
            pad: 0,
            blocks: 1,
            inc: 1,
            scaled: false,
            prepared: false,
            work: 0.,
            unit: "GFLOP/s",
            id: String::new(),
        }
    }
    pub fn level(&self) -> u8 {
        match self.op {
            Axpy | Dot | Norm | Copy => 1,
            Gemv | Symv | Gbmv | Trsv => 2,
            _ => 3,
        }
    }
    pub fn id(&self) -> &str {
        &self.id
    }

    fn finish(mut self) -> Self {
        let routine = match self.op {
            Axpy => "axpy",
            Dot => "dot",
            Norm => "nrm2",
            Copy => "copy",
            Gemv => "gemv",
            Symv => "symv",
            Gbmv => "gbmv",
            Trsv => "trsv",
            Gemm => "gemm",
            Syrk => "syrk",
            Herk => "herk",
            Symm => "symm",
            Trmm => "trmm",
            Trsm => "trsm",
        };
        let mut id = format!("L{}-{}{routine}", self.level(), self.precision.prefix());
        let (m, n, k) = (self.m as f64, self.n as f64, self.k as f64);
        self.work = match self.op {
            Axpy | Dot | Copy | Norm => {
                self.unit = "effective_GB/s";
                let elements = match self.op {
                    Axpy => 3. * m + 2. * ((m - 1.) * self.inc.unsigned_abs() as f64 + 1.),
                    Norm => m,
                    _ => 2. * m,
                };
                elements * self.precision.bytes()
            }
            Gemv | Symv => self.precision.fma() * m * n,
            Gbmv => 2. * (m * (2. * k + 1.) - k * (k + 1.)),
            Trsv => m * m,
            Gemm => self.precision.fma() * m * n * k,
            Syrk | Herk => self.precision.fma() * m * (m + 1.) * k / 2.,
            Symm => 2. * m * m * n,
            Trmm | Trsm => m * m * n,
        };
        let size = match self.level() {
            1 => format!("-{}-inc{}", self.m, self.inc),
            2 => match self.op {
                Gemv => format!("-{}x{}-{}", self.m, self.n, letter(self.ta)),
                Gbmv => format!("-{}-bw{}", self.m, self.k),
                _ => format!("-{}", self.m),
            },
            _ => match self.op {
                Gemm => format!(
                    "-{}x{}x{}-{}{}",
                    self.m,
                    self.n,
                    self.k,
                    letter(self.ta),
                    letter(self.tb)
                ),
                Syrk | Herk => format!("-{}x{}", self.m, self.k),
                _ => format!("-{}x{}", self.m, self.n),
            },
        };
        id.push_str(&size);
        if self.pad > 0 {
            id.push_str(&format!("-pad{}", self.pad));
        }
        if self.blocks > 1 {
            id.push_str(&format!("-rotate{}", self.blocks));
        }
        if self.scaled {
            id.push_str("-scaled");
        }
        if self.prepared {
            id.push_str("-reuse-b");
        }
        if matches!(self.op, Axpy | Trsv | Trmm | Trsm) {
            id.push_str("-reset");
        }
        self.id = id;
        self
    }
}

pub fn inventory(tier: usize) -> Vec<Case> {
    use Precision::*;
    let mut list = Vec::new();
    let mut push = |case: Case| list.push(case.finish());
    for p in [S, D] {
        for len in [32, 256, 4096, 65_536, 1 << 20] {
            for op in [Axpy, Dot, Norm] {
                push(Case::new(op, p, len, 0, 0));
            }
        }
        for (m, n) in [
            (32, 32),
            (128, 128),
            (512, 512),
            (1024, 1024),
            (2048, 128),
            (128, 2048),
        ] {
            for ta in [N, T] {
                push(Case {
                    ta,
                    ..Case::new(Gemv, p, m, n, 0)
                });
            }
        }
    }
    for n in [128, 512, 1024] {
        for op in [Symv, Trsv] {
            push(Case::new(op, D, n, n, 0));
        }
    }
    for p in [S, D, C, Z] {
        for n in [32, 128, 512] {
            push(Case::new(Gemm, p, n, n, n));
        }
    }
    for n in [1024, 2048] {
        for p in [S, D] {
            push(Case::new(Gemm, p, n, n, n));
        }
    }
    for (m, n, k) in [
        (2048, 16, 2048),
        (128, 4096, 2048),
        (2048, 2048, 64),
        (2048, 64, 2048),
        (64, 2048, 2048),
    ] {
        push(Case::new(Gemm, S, m, n, k));
    }
    push(Case {
        ta: T,
        tb: T,
        ..Case::new(Gemm, S, 512, 512, 512)
    });
    for n in [128, 512] {
        push(Case::new(Syrk, D, n, n, n));
        push(Case::new(Herk, Z, n, n, n));
        for rhs in [8, 64] {
            push(Case::new(Trsm, D, n, rhs, 0));
        }
    }

    if tier >= 1 {
        for p in [S, D] {
            for (len, inc) in [
                (256, 2),
                (4096, 16),
                (65_536, 2),
                (1 << 20, 1),
                (1 << 23, 1),
            ] {
                for op in [Axpy, Dot, Copy, Norm] {
                    if len != (1 << 20) || op == Copy {
                        push(Case {
                            inc,
                            ..Case::new(op, p, len, 0, 0)
                        });
                    }
                }
            }
            for ta in [N, T] {
                push(Case {
                    ta,
                    pad: 7,
                    scaled: true,
                    ..Case::new(Gemv, p, 1025, 1027, 0)
                });
            }
        }
        for p in [C, Z] {
            for ta in [N, H] {
                push(Case {
                    ta,
                    ..Case::new(Gemv, p, 512, 512, 0)
                });
            }
            push(Case::new(Gemm, p, 1024, 1024, 1024));
            push(Case {
                tb: H,
                pad: 7,
                scaled: true,
                ..Case::new(Gemm, p, 513, 509, 517)
            });
        }
        for ta in [N, T] {
            push(Case {
                ta,
                blocks: 8,
                ..Case::new(Gemv, D, 1024, 1024, 0)
            });
        }
        for bw in [8, 32, 128] {
            push(Case::new(Gbmv, D, 1024, 1024, bw));
        }
        for n in [256, 1536, 1792] {
            push(Case::new(Gemm, S, n, n, n));
        }
        for p in [S, D] {
            for n in [511, 513] {
                push(Case {
                    ta: T,
                    tb: T,
                    ..Case::new(Gemm, p, n, n, n)
                });
            }
            push(Case {
                ta: T,
                pad: 7,
                scaled: true,
                ..Case::new(Gemm, p, 513, 509, 517)
            });
        }
        for m in [64, 128] {
            if m == 64 {
                push(Case::new(Gemm, S, m, 4096, 2048));
            }
            push(Case {
                blocks: 4,
                prepared: true,
                ..Case::new(Gemm, S, m, 4096, 2048)
            });
        }
        for n in [256, 768] {
            push(Case::new(Symm, D, n, n, 0));
            for op in [Trmm, Trsm] {
                push(Case {
                    pad: 7,
                    ..Case::new(op, D, n, 256, 0)
                });
            }
        }
    }
    if tier >= 2 {
        for p in [S, D] {
            for len in [4099, 65_539] {
                for op in [Axpy, Dot, Copy] {
                    push(Case {
                        inc: -2,
                        ..Case::new(op, p, len, 0, 0)
                    });
                }
            }
            push(Case::new(Gemm, p, 4096, 4096, 4096));
            for ta in [N, T] {
                push(Case {
                    ta,
                    ..Case::new(Gemv, p, 4096, 4096, 0)
                });
            }
        }
        for ta in [N, T] {
            push(Case {
                ta,
                ..Case::new(Gemv, D, 2048, 2048, 0)
            });
            push(Case {
                ta,
                blocks: 4,
                ..Case::new(Gemv, D, 2048, 2048, 0)
            });
        }
        for p in [C, Z] {
            push(Case {
                ta: H,
                tb: T,
                ..Case::new(Gemm, p, 1536, 1024, 1024)
            });
        }
        for (m, n, k) in [
            (3072, 32, 3072),
            (256, 4096, 2048),
            (4096, 1024, 2048),
            (1024, 4096, 2048),
        ] {
            push(Case::new(Gemm, S, m, n, k));
        }
        for n in [1024, 1536] {
            push(Case::new(Syrk, D, n, n, 128));
            push(Case::new(Herk, Z, n, n, 128));
            for rhs in [16, 256, 1024] {
                for op in [Trsm, Trmm] {
                    push(Case::new(op, D, n, rhs, 0));
                }
            }
        }
    }
    list
}
