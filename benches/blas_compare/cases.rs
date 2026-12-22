use std::collections::HashSet;

use blas_rust::Transpose::{self, ConjugateTranspose as H, None as N, Transpose as T};
use blas_rust::{Diagonal, Triangle};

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
    Dotu,
    Norm,
    Asum,
    Copy,
    Swap,
    Scal,
    Iamax,
    Rot,
    Gemv,
    Symv,
    Hemv,
    Sbmv,
    Hbmv,
    Spmv,
    Hpmv,
    Gbmv,
    Ger,
    Gerc,
    Trmv,
    Trsv,
    Tbmv,
    Tbsv,
    Tpmv,
    Tpsv,
    Gemm,
    Syrk,
    Syr2k,
    Herk,
    Her2k,
    Symm,
    Hemm,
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
    pub triangle: Triangle,
    pub diagonal: Diagonal,
    pub pad: usize,
    pub blocks: usize,
    pub inc: isize,
    pub scaled: bool,
    pub accumulate: bool,
    pub batch: usize,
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
            triangle: Triangle::Upper,
            diagonal: Diagonal::NonUnit,
            pad: 0,
            blocks: 1,
            inc: 1,
            scaled: false,
            accumulate: false,
            batch: 0,
            prepared: false,
            work: 0.,
            unit: "GFLOP/s",
            id: String::new(),
        }
    }
    pub fn level(&self) -> u8 {
        match self.op {
            Axpy | Dot | Dotu | Norm | Asum | Copy | Swap | Scal | Iamax | Rot => 1,
            Gemv | Symv | Hemv | Sbmv | Hbmv | Spmv | Hpmv | Gbmv | Ger | Gerc | Trmv | Trsv
            | Tbmv | Tbsv | Tpmv | Tpsv => 2,
            _ => 3,
        }
    }
    pub fn id(&self) -> &str {
        &self.id
    }

    fn finish(mut self) -> Self {
        let routine = match self.op {
            Axpy => "axpy",
            Dot if matches!(self.precision, Precision::C | Precision::Z) => "dotc",
            Dot => "dot",
            Dotu => "dotu",
            Norm => "nrm2",
            Asum => "asum",
            Copy => "copy",
            Swap => "swap",
            Scal => "scal",
            Iamax => "amax",
            Rot => "rot",
            Gemv => "gemv",
            Symv => "symv",
            Hemv => "hemv",
            Sbmv => "sbmv",
            Hbmv => "hbmv",
            Spmv => "spmv",
            Hpmv => "hpmv",
            Gbmv => "gbmv",
            Ger => "ger",
            Gerc => "gerc",
            Trmv => "trmv",
            Trsv => "trsv",
            Tbmv => "tbmv",
            Tbsv => "tbsv",
            Tpmv => "tpmv",
            Tpsv => "tpsv",
            Gemm => "gemm",
            Syrk => "syrk",
            Syr2k => "syr2k",
            Herk => "herk",
            Her2k => "her2k",
            Symm => "symm",
            Hemm => "hemm",
            Trmm => "trmm",
            Trsm => "trsm",
        };
        let prefix = self.precision.prefix();
        let name = match (self.op, self.precision) {
            (Norm, Precision::C) => "scnrm2".to_owned(),
            (Norm, Precision::Z) => "dznrm2".to_owned(),
            (Asum, Precision::C) => "scasum".to_owned(),
            (Asum, Precision::Z) => "dzasum".to_owned(),
            (Rot, Precision::C) => "csrot".to_owned(),
            (Rot, Precision::Z) => "zdrot".to_owned(),
            (Iamax, _) => format!("i{prefix}{routine}"),
            _ => format!("{prefix}{routine}"),
        };
        let mut id = format!("L{}-{name}", self.level());
        let (m, n, k) = (self.m as f64, self.n as f64, self.k as f64);
        self.work = match self.op {
            Axpy | Dot | Dotu | Copy | Norm | Asum | Swap | Scal | Iamax | Rot => {
                self.unit = "logical_GB/s";
                let elements = match self.op {
                    Axpy => 3. * m,
                    Norm | Asum | Iamax => m,
                    Rot | Swap => 4. * m,
                    _ => 2. * m,
                };
                elements * self.precision.bytes()
            }
            Gemv | Symv | Hemv | Sbmv | Hbmv | Spmv | Hpmv | Gbmv | Ger | Gerc | Trmv | Trsv
            | Tbmv | Tbsv | Tpmv | Tpsv => {
                self.unit = "logical_GB/s";
                let elements = match self.op {
                    Gemv => {
                        let y = if self.ta == N { m } else { n };
                        m * n + m + n + if self.scaled { y } else { 0. }
                    }
                    Symv | Hemv | Spmv | Hpmv => m * (m + 1.) / 2. + 2. * m,
                    Gbmv => {
                        let count: usize = (0..self.m)
                            .map(|i| {
                                (i + self.k + 1)
                                    .min(self.n)
                                    .saturating_sub(i.saturating_sub(self.k))
                            })
                            .sum();
                        count as f64 + m + n
                    }
                    Ger | Gerc => 2. * m * n + m + n,
                    Sbmv | Hbmv | Tbmv | Tbsv => m * (k + 1.) - k * (k + 1.) / 2. + 2. * m,
                    _ => m * (m + 1.) / 2. + 2. * m,
                };
                elements * self.precision.bytes()
            }
            Gemm if self.batch > 0 => {
                self.unit = "problems/s";
                self.batch as f64
            }
            Gemm => self.precision.fma() * m * n * k,
            Syrk | Herk => self.precision.fma() * m * (m + 1.) * k / 2.,
            Syr2k | Her2k => self.precision.fma() * m * (m + 1.) * k,
            Symm | Hemm => self.precision.fma() * m * m * n,
            Trmm | Trsm => m * m * n,
        };
        let size = match self.level() {
            1 => format!("-{}-inc{}", self.m, self.inc),
            2 => match self.op {
                Gemv => format!("-{}x{}-{}", self.m, self.n, letter(self.ta)),
                Ger | Gerc => format!("-{}x{}", self.m, self.n),
                Gbmv if self.m != self.n => format!("-{}x{}-bw{}", self.m, self.n, self.k),
                Gbmv | Sbmv | Hbmv | Tbmv | Tbsv => format!("-{}-bw{}", self.m, self.k),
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
                Syrk | Syr2k | Herk | Her2k => format!("-{}x{}", self.m, self.k),
                _ => format!("-{}x{}", self.m, self.n),
            },
        };
        id.push_str(&size);
        if self.op == Gemv && self.inc != 1 {
            id.push_str(&format!("-inc{}", self.inc));
        }
        if matches!(self.op, Gbmv | Trmv | Trsv | Tbmv | Tbsv | Tpmv | Tpsv) && self.ta != N {
            id.push('-');
            id.push(letter(self.ta));
        }
        if self.triangle == Triangle::Lower {
            id.push_str("-lower");
        }
        if self.diagonal == Diagonal::Unit {
            id.push_str("-unit");
        }
        if self.pad > 0 {
            id.push_str(&format!("-pad{}", self.pad));
        }
        if self.blocks > 1 {
            id.push_str(&format!("-rotate{}", self.blocks));
        }
        if self.scaled {
            id.push_str("-scaled");
        }
        if self.accumulate {
            id.push_str("-beta1");
        }
        if self.batch > 0 {
            id.push_str(&format!("-batch{}", self.batch));
        }
        if self.prepared {
            id.push_str("-reuse-b");
        }
        if matches!(
            self.op,
            Axpy | Scal
                | Rot
                | Swap
                | Ger
                | Gerc
                | Trmv
                | Trsv
                | Tbmv
                | Tbsv
                | Tpmv
                | Tpsv
                | Trmm
                | Trsm
        ) || self.accumulate
        {
            id.push_str("-reset");
        }
        self.id = id;
        self
    }
}

pub fn inventory(tier: usize) -> Vec<Case> {
    use Precision::*;
    let mut list = Vec::new();
    let mut ids = HashSet::new();
    let mut push = |case: Case| {
        let case = case.finish();
        if ids.insert(case.id.clone()) {
            list.push(case);
        }
    };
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
    presentation_cases(tier, push);
    list
}

fn presentation_cases(tier: usize, mut push: impl FnMut(Case)) {
    use Precision::*;

    for n in [64, 256, 1024][..tier + 1].iter().copied() {
        for triangle in [Triangle::Upper, Triangle::Lower] {
            for (op, precision, bandwidth) in
                [(Spmv, D, 0), (Hpmv, Z, 0), (Sbmv, D, 8), (Hbmv, Z, 8)]
            {
                push(Case {
                    triangle,
                    ..Case::new(op, precision, n, n, bandwidth)
                });
            }
            for (op, bandwidth) in [(Tpmv, 0), (Tpsv, 0), (Tbmv, 8), (Tbsv, 8)] {
                push(Case {
                    triangle,
                    ta: if triangle == Triangle::Lower { T } else { N },
                    diagonal: if triangle == Triangle::Lower {
                        Diagonal::Unit
                    } else {
                        Diagonal::NonUnit
                    },
                    ..Case::new(op, D, n, n, bandwidth)
                });
            }
        }
    }

    // Exact OpenBLAS CI size anchors and the low-latency and complex controls.
    for p in [S, D, C, Z] {
        for n in [32, 4096] {
            for op in [Asum, Swap] {
                push(Case::new(op, p, n, 0, 0));
            }
            if matches!(p, C | Z) {
                push(Case::new(Dotu, p, n, 0, 0));
            }
        }
        for n in [100, 1000] {
            push(Case::new(Axpy, p, n, 0, 0));
            push(Case::new(Gemv, p, n, n, 0));
            push(Case::new(Gbmv, p, n, n, 1));
            push(Case::new(Gemm, p, n, n, n));
            push(Case::new(Syrk, p, n, n, n));
        }
        for n in [8, 32, 4096] {
            for op in [Axpy, Dot, Norm] {
                push(Case::new(op, p, n, 0, 0));
            }
        }
        for op in [Copy, Scal, Iamax, Rot] {
            push(Case::new(op, p, 4096, 0, 0));
        }
        for n in [16, 64, 256] {
            push(Case::new(Gemm, p, n, n, n));
        }
    }
    for n in [100, 1000] {
        push(Case::new(Herk, Z, n, n, n));
    }
    for p in [S, D] {
        push(Case::new(Gemv, p, 64, 64, 0));
    }
    push(Case::new(Ger, D, 256, 256, 0));
    push(Case::new(Gerc, Z, 256, 256, 0));
    push(Case::new(Hemv, Z, 256, 256, 0));
    push(Case::new(Trmv, D, 256, 256, 0));
    push(Case::new(Tbsv, D, 256, 256, 8));
    push(Case::new(Syr2k, D, 256, 256, 64));
    push(Case::new(Her2k, Z, 256, 256, 64));
    push(Case::new(Hemm, Z, 256, 256, 0));
    for batch in [1, 32] {
        push(Case {
            batch,
            ..Case::new(Gemm, D, 32, 32, 32)
        });
    }

    if tier >= 1 {
        for p in [S, D, C, Z] {
            for (n, inc) in [(256, 2), (4096, 4)] {
                for op in [Axpy, Dot, Norm, Asum, Copy, Swap, Scal, Iamax, Rot] {
                    push(Case {
                        inc,
                        ..Case::new(op, p, n, 0, 0)
                    });
                }
                if matches!(p, C | Z) {
                    push(Case {
                        inc,
                        ..Case::new(Dotu, p, n, 0, 0)
                    });
                }
            }
            for (m, n, ta, inc) in [
                (257, 253, N, 2),
                (1025, 513, if matches!(p, C | Z) { H } else { T }, -2),
            ] {
                push(Case {
                    ta,
                    inc,
                    pad: 3,
                    scaled: true,
                    ..Case::new(Gemv, p, m, n, 0)
                });
            }
            for bw in [8, 32, 128] {
                push(Case::new(Gbmv, p, 1024, 1024, bw));
            }
            push(Case {
                ta: if matches!(p, C | Z) { H } else { T },
                pad: 3,
                ..Case::new(Gbmv, p, 511, 257, 8)
            });
            for (ta, tb) in [(N, T), (T, N), (T, T)] {
                push(Case {
                    ta,
                    tb,
                    ..Case::new(Gemm, p, 512, 512, 512)
                });
            }
        }
        for p in [C, Z] {
            push(Case {
                ta: T,
                ..Case::new(Gemv, p, 512, 512, 0)
            });
            for (m, n) in [(2048, 128), (128, 2048)] {
                push(Case {
                    ta: H,
                    ..Case::new(Gemv, p, m, n, 0)
                });
            }
        }
        for p in [S, D] {
            for n in [127, 128, 129, 511, 512, 513] {
                push(Case::new(Gemm, p, n, n, n));
            }
            push(Case {
                pad: 1,
                accumulate: true,
                ..Case::new(Gemm, p, 513, 513, 513)
            });
            for batch in [1, 32] {
                for n in [16, 32, 64] {
                    push(Case {
                        batch,
                        ..Case::new(Gemm, p, n, n, n)
                    });
                }
            }
        }
        for k in [1, 16, 64] {
            for (m, n, k) in [(512, 512, k), (512, k, 512), (k, 512, 512)] {
                push(Case::new(Gemm, S, m, n, k));
            }
        }
        for n in [256, 1024] {
            for rhs in [1, 8, 32, 128] {
                for op in [Trmm, Trsm] {
                    push(Case::new(op, D, n, rhs, 0));
                }
            }
        }
        for n in [1 << 14, 1 << 17, 1 << 21] {
            for blocks in [1, 4] {
                push(Case {
                    blocks,
                    ..Case::new(Axpy, D, n, 0, 0)
                });
                push(Case {
                    blocks,
                    ..Case::new(Norm, D, n, 0, 0)
                });
            }
        }
        push(Case {
            blocks: 8,
            ..Case::new(Gemv, S, 1024, 1024, 0)
        });
        push(Case::new(Trmv, D, 1024, 1024, 0));
        push(Case::new(Tbsv, D, 1024, 1024, 32));
        for (op, bandwidth) in [(Trmv, 0), (Trsv, 0), (Tbsv, 32)] {
            push(Case {
                ta: T,
                ..Case::new(op, D, 1024, 1024, bandwidth)
            });
        }
    }

    if tier >= 2 {
        for p in [S, D, C, Z] {
            for op in [Axpy, Dot, Copy, Swap] {
                push(Case {
                    inc: -1,
                    ..Case::new(op, p, 4096, 0, 0)
                });
            }
            if matches!(p, C | Z) {
                push(Case {
                    inc: -1,
                    ..Case::new(Dotu, p, 4096, 0, 0)
                });
            }
            for op in [Axpy, Dot, Norm, Asum, Copy, Swap] {
                push(Case::new(op, p, 1 << 22, 0, 0));
            }
            if matches!(p, C | Z) {
                push(Case::new(Dotu, p, 1 << 22, 0, 0));
            }
        }
        for n in [63, 64, 65, 95, 96, 97] {
            push(Case::new(Gemv, S, 64, n, 0));
        }
        for n in [63, 64, 65, 511, 512, 513] {
            for ta in [N, T] {
                push(Case {
                    ta,
                    ..Case::new(Trsv, D, n, n, 0)
                });
            }
        }
        for n in [1664, 1792, 1920] {
            push(Case::new(Gemm, S, n, n, n));
        }
        for m in [63, 64, 65, 127, 128, 129] {
            for prepared in [false, true] {
                push(Case {
                    blocks: 4,
                    prepared,
                    ..Case::new(Gemm, S, m, 4096, 2048)
                });
            }
        }
        for p in [S, D] {
            for n in [16, 32, 64] {
                push(Case {
                    batch: 256,
                    ..Case::new(Gemm, p, n, n, n)
                });
            }
            for blocks in [1, 2] {
                push(Case {
                    blocks,
                    ..Case::new(Norm, p, 1 << 24, 0, 0)
                });
            }
        }
        for k in [1, 16, 64] {
            for (m, n, k) in [(2048, 2048, k), (2048, k, 2048), (k, 2048, 2048)] {
                for p in [S, D] {
                    push(Case::new(Gemm, p, m, n, k));
                }
            }
        }
        for p in [C, Z] {
            push(Case::new(Gemm, p, 2048, 2048, 2048));
        }
        push(Case {
            blocks: 4,
            ..Case::new(Gemv, D, 4096, 4096, 0)
        });
        push(Case::new(Hemv, Z, 2048, 2048, 0));
        push(Case::new(Syr2k, D, 1024, 1024, 64));
        push(Case::new(Her2k, Z, 1024, 1024, 64));
        push(Case::new(Hemm, Z, 1024, 32, 0));
    }
}
