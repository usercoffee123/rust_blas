use super::fixture_data::{column_major, Data};
use super::{Backend, Route, Runner, Workload};
use blas_rust::{lapack, Complex32, Complex64, MatrixMut, MatrixScalar, Transpose, Triangle};
use std::ffi::c_char;
use std::hint::black_box;
use std::io::Write;

use super::cases::Precision;
use super::lapacke::{lapacke_fn, Lapacke, COL};

const LOWER: c_char = b'L' as c_char;
const NORMAL: c_char = b'N' as c_char;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Routine {
    Gesv,
    Sgesv,
    Cgesv,
    Zgesv,
    Posv,
    Dposv,
    Zposv,
    Cposv,
    Getrf,
    Getrs,
    Potrf,
    Potrs,
    Geqrf,
    Geqp3,
    Orgqr,
    Ormqr,
    Gels,
    Cgels,
    Zgels,
    Gelsy,
    Gelss,
    Gtsv,
    Gttrf,
    Gttrs,
    Gbsv,
    Gbtrf,
    Gbtrs,
    Sysv,
    Sytrf,
    Sytrs,
    Hesv,
    Hetrf,
    Hetrs,
    Gecon,
    Gerfs,
    Syev,
    Syevd,
    Heev,
    Gesvd,
    Gesdd,
    Geev,
    Ggev,
    Gees,
    Gges,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fixture {
    Standard,
    Pivot,
    Cond2,
    Cond1e3,
    Cond1e6,
    Noisy,
    Cutoff,
    Clustered,
    Infinite,
}

impl Fixture {
    fn label(self) -> &'static str {
        match self {
            Self::Standard => "",
            Self::Pivot => "-pivot",
            Self::Cond2 => "-cond2",
            Self::Cond1e3 => "-cond1e3",
            Self::Cond1e6 => "-cond1e6",
            Self::Noisy => "-noisy",
            Self::Cutoff => "-rank-cutoff",
            Self::Clustered => "-clustered",
            Self::Infinite => "-infinite",
        }
    }

    fn condition(self) -> Option<f64> {
        match self {
            Self::Cond2 => Some(2.),
            Self::Cond1e3 => Some(1e3),
            Self::Cond1e6 => Some(1e6),
            _ => None,
        }
    }
}

pub(super) struct Case {
    pub id: String,
    precision: Precision,
    routine: Routine,
    m: usize,
    n: usize,
    rhs: usize,
    vectors: bool,
    full: bool,
    fixture: Fixture,
    bandwidth: (usize, usize),
    op: Transpose,
}

impl Case {
    pub(super) fn catalog(&self) -> (&'static str, &'static str, usize, usize, usize, u64) {
        use Routine::*;
        let routine = match self.routine {
            Gesv | Sgesv | Cgesv | Zgesv => "gesv",
            Posv | Dposv | Cposv | Zposv => "posv",
            Getrf => "getrf",
            Getrs => "getrs",
            Potrf => "potrf",
            Potrs => "potrs",
            Geqrf => "geqrf",
            Geqp3 => "geqp3",
            Orgqr if matches!(self.precision, Precision::C | Precision::Z) => "ungqr",
            Orgqr => "orgqr",
            Ormqr if matches!(self.precision, Precision::C | Precision::Z) => "unmqr",
            Ormqr => "ormqr",
            Gels | Cgels | Zgels => "gels",
            Gelsy => "gelsy",
            Gelss => "gelss",
            Gtsv => "gtsv",
            Gttrf => "gttrf",
            Gttrs => "gttrs",
            Gbsv => "gbsv",
            Gbtrf => "gbtrf",
            Gbtrs => "gbtrs",
            Sysv => "sysv",
            Sytrf => "sytrf",
            Sytrs => "sytrs",
            Hesv => "hesv",
            Hetrf => "hetrf",
            Hetrs => "hetrs",
            Gecon => "gecon",
            Gerfs => "gerfs",
            Syev | Syevd => "syev",
            Heev => "heev",
            Gesvd | Gesdd => "gesvd",
            Geev => "geev",
            Ggev => "ggev",
            Gees => "gees",
            Gges => "gges",
        };
        let (m, n, rhs) = (self.m as u64, self.n as u64, self.rhs as u64);
        let (kl, ku) = (self.bandwidth.0 as u64, self.bandwidth.1 as u64);
        let matrix = match self.routine {
            Gtsv | Gttrf | Gttrs => 4 * n,
            Gbsv | Gbtrf | Gbtrs => n * (2 * kl + ku + 1),
            _ => m * n,
        };
        let vectors = if self.vectors && matches!(self.routine, Gesvd | Gesdd) {
            if self.full {
                m * m + n * n
            } else {
                (m + n) * m.min(n)
            }
        } else {
            0
        };
        // Count row/column representations, factors, outputs, validation,
        // and workspace. Only expanded band storage is materialized for GB.
        let peak =
            (12 * matrix + 8 * m.max(n) * rhs + 4 * vectors) * self.precision.bytes() + (8 << 20);
        (
            routine,
            self.precision.name(),
            self.m,
            self.n,
            self.rhs,
            peak,
        )
    }

    pub(super) fn transposes(&self) -> String {
        if self.routine == Routine::Ormqr {
            super::cases::letter(self.op).to_string()
        } else {
            String::new()
        }
    }
}

fn precision(name: &str) -> Precision {
    match name.as_bytes()[0] {
        b's' => Precision::S,
        b'd' => Precision::D,
        b'c' => Precision::C,
        b'z' => Precision::Z,
        _ => unreachable!("invalid precision in {name}"),
    }
}

pub(super) fn inventory(tier: usize) -> Vec<Case> {
    use Routine::*;
    let mut cases = Vec::new();
    for scale in 0..=tier {
        let dense = [64, 256, 512][scale];
        let spectral = [32, 64, 128][scale];
        let banded = [256, 1024, 4096][scale];
        let rhs = [1, 4, 8][scale];
        let mut push = |routine, name: &str, m, n, rhs, vectors| {
            let suffix = if matches!(routine, Gecon) {
                String::new()
            } else if rhs != 0 {
                format!("-{rhs}rhs-reset")
            } else if vectors {
                "-vectors-reset".to_owned()
            } else {
                "-values-reset".to_owned()
            };
            cases.push(Case {
                id: format!("LAPACK-{name}-{m}x{n}{suffix}"),
                precision: precision(name),
                routine,
                m,
                n,
                rhs,
                vectors,
                full: false,
                fixture: Fixture::Standard,
                bandwidth: (5, 3),
                op: Transpose::None,
            });
        };
        push(Gesv, "dgesv", dense, dense, rhs, false);
        push(Posv, "sposv", dense, dense, rhs, false);
        push(Gels, "dgels", dense * 2, dense, rhs, false);
        push(Cgels, "cgels", dense, dense, rhs, false);
        push(Zgels, "zgels", dense, dense, rhs, false);
        push(Gelsy, "dgelsy-rank-deficient", dense, dense * 2, rhs, false);
        push(
            Gelss,
            "dgelss-rank-deficient",
            spectral * 2,
            spectral,
            rhs,
            false,
        );
        push(Gtsv, "dgtsv", banded, banded, rhs, false);
        push(Gbsv, "dgbsv-kl5-ku3", banded, banded, rhs, false);
        push(Sysv, "dsysv", dense, dense, rhs, false);
        push(Gecon, "dgecon-reused-lu", dense, dense, 0, false);
        push(Gerfs, "dgerfs-reused-lu", dense, dense, rhs, false);
        push(Syev, "dsyev", spectral, spectral, 0, true);
        push(Heev, "zheev", spectral, spectral, 0, true);
        push(Gesvd, "dgesvd", spectral * 2, spectral, 0, false);
        push(Gesvd, "dgesvd", spectral, spectral * 2, 0, true);
        push(Geev, "zgeev", spectral, spectral, 0, false);
        push(Ggev, "zggev", spectral, spectral, 0, false);
        push(Gees, "zgees", spectral, spectral, 0, true);
        push(Gges, "zgges", spectral, spectral, 0, true);
    }
    extend_inventory(&mut cases, tier);
    extend_qr_inventory(&mut cases, tier);
    extend_indefinite_inventory(&mut cases, tier);
    extend_spectral_inventory(&mut cases, tier);
    extend_dense_inventory(&mut cases);
    extend_structured_inventory(&mut cases);
    cases
}

fn extend_dense_inventory(cases: &mut Vec<Case>) {
    use Precision::{C, D, S, Z};
    use Routine::*;
    let mut push = |precision, routine, name, m, n, rhs, vectors, fixture, suffix: &str| {
        cases.push(Case {
            id: format!("LAPACK-{name}-{m}x{n}{suffix}"),
            precision,
            routine,
            m,
            n,
            rhs,
            vectors,
            full: false,
            fixture,
            bandwidth: (0, 0),
            op: Transpose::None,
        });
    };
    let order = 24;
    for (precision, prefix) in [(S, 's'), (C, 'c'), (Z, 'z')] {
        for (routine, name, rhs, fixture, suffix) in [
            (Getrf, "getrf", 0, Fixture::Pivot, "-pivot"),
            (Getrs, "getrs", 3, Fixture::Pivot, "-pivot-3rhs-prepared"),
            (Potrf, "potrf", 0, Fixture::Standard, ""),
            (Potrs, "potrs", 3, Fixture::Standard, "-3rhs-prepared"),
            (Sysv, "sysv", 3, Fixture::Pivot, "-2x2pivot-3rhs"),
        ] {
            push(
                precision,
                routine,
                format!("{prefix}{name}"),
                order,
                order,
                rhs,
                false,
                fixture,
                suffix,
            );
        }
        push(
            precision,
            Gelsy,
            format!("{prefix}gelsy"),
            16,
            24,
            3,
            false,
            Fixture::Standard,
            "-rank-deficient-3rhs",
        );
        push(
            precision,
            Gelss,
            format!("{prefix}gelss"),
            24,
            16,
            3,
            false,
            Fixture::Standard,
            "-rank-deficient-3rhs",
        );
    }
    push(
        S,
        Gels,
        "sgels".into(),
        24,
        16,
        3,
        false,
        Fixture::Standard,
        "-3rhs",
    );
    push(
        C,
        Hesv,
        "chesv".into(),
        order,
        order,
        3,
        false,
        Fixture::Pivot,
        "-2x2pivot-3rhs",
    );
    for (precision, prefix, promoted) in [(S, 's', true), (D, 'd', true), (C, 'c', false)] {
        for (routine, name, vectors) in [
            (Geev, "geev", false),
            (Geev, "geev", true),
            (Ggev, "ggev", false),
            (Ggev, "ggev", true),
            (Gees, "gees", true),
            (Gges, "gges", true),
        ] {
            let output = if promoted { "-complex-output" } else { "" };
            let job = if vectors { "-vectors" } else { "-values" };
            push(
                precision,
                routine,
                format!("{prefix}{name}"),
                16,
                16,
                0,
                vectors,
                Fixture::Standard,
                &format!("{output}{job}"),
            );
        }
    }
}

fn extend_structured_inventory(cases: &mut Vec<Case>) {
    use Precision::{C, S, Z};
    use Routine::*;
    let n = 33;
    for (precision, prefix) in [(S, 's'), (C, 'c'), (Z, 'z')] {
        for (routine, name, rhs, fixture, bandwidth, suffix) in [
            (Gttrf, "gttrf", 0, Fixture::Pivot, (0, 0), "-pivot"),
            (
                Gttrs,
                "gttrs",
                2,
                Fixture::Pivot,
                (0, 0),
                "-pivot-2rhs-prepared",
            ),
            (Gtsv, "gtsv", 2, Fixture::Pivot, (0, 0), "-pivot-2rhs"),
            (Gbtrf, "gbtrf", 0, Fixture::Pivot, (3, 2), "-kl3-ku2-pivot"),
            (
                Gbtrs,
                "gbtrs",
                2,
                Fixture::Pivot,
                (3, 2),
                "-kl3-ku2-pivot-2rhs-prepared",
            ),
            (
                Gbsv,
                "gbsv",
                2,
                Fixture::Pivot,
                (3, 2),
                "-kl3-ku2-pivot-2rhs",
            ),
            (Gecon, "gecon", 0, Fixture::Standard, (0, 0), "-prepared"),
            (
                Gerfs,
                "gerfs",
                2,
                Fixture::Standard,
                (0, 0),
                "-2rhs-prepared",
            ),
        ] {
            cases.push(Case {
                id: format!("LAPACK-{prefix}{name}-{n}x{n}{suffix}"),
                precision,
                routine,
                m: n,
                n,
                rhs,
                vectors: false,
                full: false,
                fixture,
                bandwidth,
                op: Transpose::None,
            });
        }
    }
}

fn extend_spectral_inventory(cases: &mut Vec<Case>, tier: usize) {
    use Precision::{C, D, S, Z};
    for (m, n) in [(24, 16), (48, 96), (192, 96)][..=tier].iter().copied() {
        let mut push = |precision, name: &str, routine, m, n, vectors, full, fixture| {
            let job = if full {
                "full-vectors"
            } else if vectors {
                "vectors"
            } else {
                "values"
            };
            cases.push(Case {
                id: format!("LAPACK-{name}-{m}x{n}{}-{job}", Fixture::label(fixture)),
                precision,
                routine,
                m,
                n,
                rhs: 0,
                vectors,
                full,
                fixture,
                bandwidth: (0, 0),
                op: Transpose::None,
            });
        };
        for (precision, name) in [(S, "sgesvd"), (D, "dgesvd"), (C, "cgesvd"), (Z, "zgesvd")] {
            for vectors in [false, true] {
                push(
                    precision,
                    name,
                    Routine::Gesvd,
                    m,
                    n,
                    vectors,
                    false,
                    Fixture::Cond2,
                );
            }
            if m < n {
                push(
                    precision,
                    name,
                    Routine::Gesvd,
                    m,
                    n,
                    true,
                    true,
                    Fixture::Cond2,
                );
            }
        }
        for (precision, name, routine) in [(S, "ssyev", Routine::Syev), (C, "cheev", Routine::Heev)]
        {
            let order = m.min(n);
            for vectors in [false, true] {
                push(
                    precision,
                    name,
                    routine,
                    order,
                    order,
                    vectors,
                    false,
                    Fixture::Clustered,
                );
            }
        }
    }
}

fn extend_indefinite_inventory(cases: &mut Vec<Case>, tier: usize) {
    use Precision::{C, D, S, Z};
    use Routine::{Hetrf, Hetrs, Sytrf, Sytrs};
    for (n, rhs) in [(32, 4), (128, 8), (512, 16)][..=tier].iter().copied() {
        for (precision, name, routine, columns) in [
            (S, "ssytrf", Sytrf, 0),
            (S, "ssytrs", Sytrs, rhs),
            (D, "dsytrf", Sytrf, 0),
            (D, "dsytrs", Sytrs, rhs),
            (C, "csytrf", Sytrf, 0),
            (C, "csytrs", Sytrs, rhs),
            (Z, "zsytrf", Sytrf, 0),
            (Z, "zsytrs", Sytrs, rhs),
            (C, "chetrf", Hetrf, 0),
            (C, "chetrs", Hetrs, rhs),
            (Z, "zhetrf", Hetrf, 0),
            (Z, "zhetrs", Hetrs, rhs),
        ] {
            let suffix = if columns == 0 {
                String::new()
            } else {
                format!("-{columns}rhs")
            };
            cases.push(Case {
                id: format!("LAPACK-{name}-{n}x{n}-2x2pivot{suffix}"),
                precision,
                routine,
                m: n,
                n,
                rhs: columns,
                vectors: false,
                full: false,
                fixture: Fixture::Pivot,
                bandwidth: (0, 0),
                op: Transpose::None,
            });
        }
    }
}

fn extend_qr_inventory(cases: &mut Vec<Case>, tier: usize) {
    use Precision::{C, D, S, Z};
    use Routine::{Geqp3, Geqrf, Orgqr, Ormqr};
    for (m, n, rhs) in [(32, 16, 4), (128, 64, 8), (384, 128, 16)][..=tier]
        .iter()
        .copied()
    {
        for (precision, prefix, form, apply) in [
            (S, 's', "orgqr", "ormqr"),
            (D, 'd', "orgqr", "ormqr"),
            (C, 'c', "ungqr", "unmqr"),
            (Z, 'z', "ungqr", "unmqr"),
        ] {
            let mut push = |routine, name, rhs, suffix: &str, op| {
                cases.push(Case {
                    id: format!("LAPACK-{prefix}{name}-{m}x{n}{suffix}"),
                    precision,
                    routine,
                    m,
                    n,
                    rhs,
                    vectors: false,
                    full: false,
                    fixture: Fixture::Standard,
                    bandwidth: (0, 0),
                    op,
                });
            };
            if precision != D {
                push(Geqrf, "geqrf", 0, "", Transpose::None);
                push(Geqp3, "geqp3", 0, "", Transpose::None);
            }
            push(Orgqr, form, 0, "", Transpose::None);
            let op = if matches!(precision, S | D) {
                Transpose::Transpose
            } else {
                Transpose::ConjugateTranspose
            };
            let suffix = format!("-{rhs}rhs-{}", super::cases::letter(op));
            push(Ormqr, apply, rhs, &suffix, op);
        }
    }
}

fn extend_inventory(cases: &mut Vec<Case>, tier: usize) {
    use Fixture::*;
    use Routine::*;
    let mut push = |routine, name: &str, m, n, rhs, job, fixture: Fixture, bandwidth| {
        let suffix = if rhs > 0 {
            format!("-{rhs}rhs")
        } else {
            match job {
                'v' => "-vectors".into(),
                'f' => "-full-vectors".into(),
                'n' => "-values".into(),
                _ => String::new(),
            }
        };
        cases.push(Case {
            id: format!("LAPACK-{name}-{m}x{n}{}{suffix}", fixture.label()),
            precision: precision(name),
            routine,
            m,
            n,
            rhs,
            vectors: matches!(job, 'v' | 'f'),
            full: job == 'f',
            fixture,
            bandwidth,
            op: Transpose::None,
        });
    };
    let no_band = (0, 0);
    for (n, rhs) in [(16, 1), (128, 8), (512, 32)][..tier + 1].iter().copied() {
        for (routine, name, fixture) in [
            (Cgesv, "cgesv", Pivot),
            (Zgesv, "zgesv", Pivot),
            (Cposv, "cposv", Cond2),
            (Zposv, "zposv", Cond2),
        ] {
            push(routine, name, n, n, rhs, '-', fixture, no_band);
        }
    }
    if tier >= 1 {
        for n in [127, 129, 255, 256, 257] {
            push(Potrf, "dpotrf", n, n, 0, '-', Cond2, no_band);
        }
    }
    for n in [32, 128, 512, 1024, 2048][..[2, 4, 5][tier]]
        .iter()
        .copied()
    {
        for (routine, name, fixture) in [(Getrf, "dgetrf", Pivot), (Potrf, "dpotrf", Cond2)] {
            push(routine, name, n, n, 0, '-', fixture, no_band);
        }
        for (routine, name, fixture) in [
            (Gesv, "dgesv", Pivot),
            (Dposv, "dposv", Cond2),
            (Getrs, "dgetrs", Pivot),
            (Potrs, "dpotrs", Cond2),
        ] {
            push(routine, name, n, n, 1, '-', fixture, no_band);
        }
    }
    for n in [100, 1000][..[1, 2, 2][tier]].iter().copied() {
        push(Gesv, "dgesv", n, n, 1, '-', Standard, no_band);
        push(Sgesv, "sgesv", n, n, 1, '-', Standard, no_band);
    }
    for fixture in [Cond2, Cond1e3][..[1, 2, 2][tier]].iter().copied() {
        for (routine, name) in [
            (Gesv, "dgesv"),
            (Sgesv, "sgesv"),
            (Dposv, "dposv"),
            (Posv, "sposv"),
        ] {
            if routine == Dposv && fixture == Cond2 {
                // The LU/Cholesky order sweep already contains this anchor.
                continue;
            }
            push(routine, name, 128, 128, 1, '-', fixture, no_band);
        }
    }
    for n in [128, 1024][..[1, 1, 2][tier]].iter().copied() {
        for rhs in [8, 32, 128][..[1, 2, 3][tier]].iter().copied() {
            for (routine, name, fixture) in [
                (Gesv, "dgesv", Pivot),
                (Dposv, "dposv", Cond2),
                (Getrs, "dgetrs", Pivot),
                (Potrs, "dpotrs", Cond2),
            ] {
                push(routine, name, n, n, rhs, '-', fixture, no_band);
            }
        }
    }
    if tier > 0 {
        for fixture in [Cond1e3, Cond1e6][..tier].iter().copied() {
            for (routine, name) in [(Gesv, "dgesv"), (Dposv, "dposv"), (Zposv, "zposv")] {
                push(routine, name, 128, 128, 8, '-', fixture, no_band);
            }
        }
    }
    for (m, n) in [(256, 256), (1024, 256), (1024, 1024), (4096, 256)][..[1, 2, 4][tier]]
        .iter()
        .copied()
    {
        for (routine, name) in [(Geqrf, "dgeqrf"), (Geqp3, "dgeqp3")] {
            push(routine, name, m, n, 0, '-', Standard, no_band);
        }
        push(Ormqr, "dormqr", m, n, 8, '-', Standard, no_band);
    }
    if tier > 0 {
        for rhs in [1, 8, 32][..[0, 2, 3][tier]].iter().copied() {
            push(Gels, "dgels", 1024, 256, rhs, '-', Noisy, no_band);
            push(Gels, "dgels", 256, 1024, rhs, '-', Standard, no_band);
            push(Gelsy, "dgelsy", 256, 512, rhs, '-', Cutoff, no_band);
            push(Gelss, "dgelss", 512, 256, rhs, '-', Cutoff, no_band);
        }
        for rhs in [1, 32] {
            push(Ormqr, "dormqr", 1024, 256, rhs, '-', Standard, no_band);
        }
    }
    for n in [32, 128, 256, 512][..[1, 2, 4][tier]].iter().copied() {
        for job in ['n', 'v'] {
            push(Gesvd, "dgesvd", n, n, 0, job, Clustered, no_band);
            push(Syev, "dsyev", n, n, 0, job, Clustered, no_band);
            push(Heev, "zheev", n, n, 0, job, Clustered, no_band);
            push(Geev, "zgeev", n, n, 0, job, Standard, no_band);
            push(Ggev, "zggev", n, n, 0, job, Standard, no_band);
        }
    }
    if tier > 0 {
        for (m, n) in [(256, 64), (64, 256), (1024, 128), (128, 1024)][..tier * 2]
            .iter()
            .copied()
        {
            for job in ['n', 'v'] {
                push(Gesvd, "dgesvd", m, n, 0, job, Clustered, no_band);
            }
        }
        push(Gesvd, "dgesvd", 64, 32, 0, 'f', Clustered, no_band);
        for (routine, name) in [(Ggev, "zggev"), (Gges, "zgges")] {
            push(routine, name, 128, 128, 0, 'v', Infinite, no_band);
        }
    }
    if tier > 1 {
        for n in [128, 512] {
            for job in ['n', 'v'] {
                push(Syevd, "dsyev-vs-dsyevd", n, n, 0, job, Clustered, no_band);
                push(Gesdd, "dgesvd-vs-dgesdd", n, n, 0, job, Clustered, no_band);
            }
        }
    }
    for n in [256, 1024, 4096][..=tier].iter().copied() {
        push(Gttrf, "dgttrf", n, n, 0, '-', Pivot, no_band);
        for rhs in [1, 8][..[1, 2, 2][tier]].iter().copied() {
            push(Gttrs, "dgttrs", n, n, rhs, '-', Pivot, no_band);
            push(Gtsv, "dgtsv", n, n, rhs, '-', Pivot, no_band);
        }
        for (bandwidth, suffix) in [((1, 1), "kl1-ku1"), ((8, 5), "kl8-ku5")][..[1, 2, 2][tier]]
            .iter()
            .copied()
        {
            push(
                Gbtrf,
                &format!("dgbtrf-{suffix}"),
                n,
                n,
                0,
                '-',
                Standard,
                bandwidth,
            );
            push(
                Gbtrs,
                &format!("dgbtrs-{suffix}"),
                n,
                n,
                8,
                '-',
                Standard,
                bandwidth,
            );
            push(
                Gbsv,
                &format!("dgbsv-{suffix}"),
                n,
                n,
                1,
                '-',
                Standard,
                bandwidth,
            );
            if n == 1024 {
                push(
                    Gbsv,
                    &format!("dgbsv-{suffix}"),
                    n,
                    n,
                    8,
                    '-',
                    Standard,
                    bandwidth,
                );
                push(
                    Gbtrs,
                    &format!("dgbtrs-{suffix}"),
                    n,
                    n,
                    1,
                    '-',
                    Standard,
                    bandwidth,
                );
            }
        }
    }
    if tier > 0 {
        for (routine, name, rhs) in [
            (Gbsv, "dgbsv-kl8-ku5", 8),
            (Gbtrf, "dgbtrf-kl8-ku5", 0),
            (Gbtrs, "dgbtrs-kl8-ku5", 8),
        ] {
            push(routine, name, 1024, 1024, rhs, '-', Pivot, (8, 5));
        }
    }
    for n in [64, 256, 512][..=tier].iter().copied() {
        push(Hesv, "zhesv", n, n, 8, '-', Standard, no_band);
    }
    if tier == 2 {
        // Cover single-precision Cholesky panel and tail boundaries,
        // along with narrow and wide solves on prepared factors.
        for n in [
            127, 129, 191, 255, 256, 257, 384, 511, 512, 513, 768, 1024, 1536,
        ] {
            push(Potrf, "spotrf", n, n, 0, '-', Cond2, no_band);
        }
        for n in [128, 512] {
            for rhs in [1, 3, 4, 8, 16, 32, 64, 128] {
                push(Potrs, "spotrs", n, n, rhs, '-', Cond2, no_band);
            }
        }
        for (n, rhs) in [(128, 4), (256, 8), (512, 32), (1024, 8)] {
            push(Posv, "sposv", n, n, rhs, '-', Cond2, no_band);
        }
    }
}

impl Data {
    fn for_case(runner: &Runner, case: &Case) -> Self {
        use Routine::*;
        let family = match case.routine {
            Gesv | Sgesv | Cgesv | Zgesv | Getrf | Getrs => "lu",
            Posv | Dposv | Cposv | Zposv | Potrf | Potrs => "chol",
            Gels | Cgels | Zgels | Geqrf | Geqp3 | Orgqr | Ormqr => "qr",
            Gelsy | Gelss => "rank",
            Gtsv | Gttrf | Gttrs => "tridiagonal",
            Gbsv | Gbtrf | Gbtrs => "banded",
            Sysv | Sytrf | Sytrs | Hesv | Hetrf | Hetrs => "indefinite",
            Gecon | Gerfs => "expert",
            Syev | Syevd | Heev => "hermitian",
            Gesvd | Gesdd => "svd",
            Geev | Gees => "nonsymmetric",
            Ggev | Gges => "generalized",
        };
        let (kl, ku) = case.bandwidth;
        let key = format!(
            "{family}-{}x{}-{kl}x{ku}{}",
            case.m,
            case.n,
            case.fixture.label()
        );
        Self::new(runner.options.seed, &key)
    }

    fn make<T: Value>(&mut self) -> T {
        T::from_parts(self.next(), self.next())
    }
}

trait Value: MatrixScalar {
    fn from_parts(re: f64, im: f64) -> Self;
    fn complex(self) -> Complex64;
}

impl Value for f32 {
    fn from_parts(re: f64, _: f64) -> Self {
        re as f32
    }
    fn complex(self) -> Complex64 {
        Complex64::new(f64::from(self), 0.)
    }
}

impl Value for f64 {
    fn from_parts(re: f64, _: f64) -> Self {
        re
    }
    fn complex(self) -> Complex64 {
        Complex64::new(self, 0.)
    }
}

impl Value for Complex64 {
    fn from_parts(re: f64, im: f64) -> Self {
        Self::new(re, im)
    }
    fn complex(self) -> Complex64 {
        self
    }
}

impl Value for Complex32 {
    fn from_parts(re: f64, im: f64) -> Self {
        Self::new(re as f32, im as f32)
    }

    fn complex(self) -> Complex64 {
        Complex64::new(f64::from(self.re), f64::from(self.im))
    }
}

struct Buffers<T> {
    row: Vec<T>,
    col: Vec<T>,
    work: Vec<T>,
}

impl<T: Copy> Buffers<T> {
    fn new(row: Vec<T>, rows: usize, cols: usize) -> Self {
        let col = column_major(&row, rows, cols);
        Self {
            work: row.clone(),
            row,
            col,
        }
    }

    fn reset(&mut self, mode: Backend) {
        let source = if mode == Backend::OpenBlas {
            &self.col
        } else {
            &self.row
        };
        self.work.copy_from_slice(source);
    }
}

#[derive(Debug)]
enum Failure {
    Rust(lapack::LapackError),
    Vendor(i32),
    Rank(usize),
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rust(error) => write!(f, "{error}"),
            Self::Vendor(info) => write!(f, "LAPACKE info {info}"),
            Self::Rank(rank) => write!(f, "effective rank {rank}"),
        }
    }
}

impl From<lapack::LapackError> for Failure {
    fn from(error: lapack::LapackError) -> Self {
        Self::Rust(error)
    }
}

fn info(status: i32) -> Result<(), Failure> {
    if status == 0 {
        Ok(())
    } else {
        Err(Failure::Vendor(status))
    }
}

fn queried_workspace<T: Value>(query: impl FnOnce(&mut T) -> Result<(), Failure>) -> Vec<T> {
    let mut capacity = T::zero();
    query(&mut capacity).expect("LAPACKE workspace query");
    let count = capacity.complex().re.ceil();
    assert!(
        (1. ..=f64::from(i32::MAX)).contains(&count),
        "invalid LAPACKE workspace size {count}"
    );
    vec![T::zero(); count as usize]
}

fn check_rank(actual: usize, expected: usize) -> Result<(), Failure> {
    if actual == expected {
        Ok(())
    } else {
        Err(Failure::Rank(actual))
    }
}

#[path = "lapack_cases/expert.rs"]
mod expert;
#[path = "lapack_cases/factors.rs"]
mod factors;
#[path = "lapack_cases/fixtures.rs"]
mod fixtures;
#[path = "lapack_cases/indefinite.rs"]
mod indefinite;
#[path = "lapack_cases/qr_kernels.rs"]
mod qr_kernels;
#[path = "lapack_cases/rank.rs"]
mod rank;
#[path = "lapack_cases/spectral.rs"]
mod spectral;
#[path = "lapack_cases/structured.rs"]
mod structured;
#[path = "lapack_cases/typed_spectral.rs"]
mod typed_spectral;

fn close(a: Complex64, b: Complex64, tol: f64) -> bool {
    let difference = a - b;
    let error = difference.re.hypot(difference.im);
    let scale = b.re.hypot(b.im);
    error.is_finite() && scale.is_finite() && error <= tol * (1. + scale)
}

#[derive(Clone, Copy)]
enum Comparison {
    Ordered,
    Unordered,
    Projective,
}

fn magnitude(value: Complex64) -> f64 {
    value.re.hypot(value.im)
}

fn normalized_pair(pair: &[Complex64]) -> Option<[Complex64; 2]> {
    let components = [pair[0].re, pair[0].im, pair[1].re, pair[1].im];
    let scale = components
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if scale == 0. || !components.iter().all(|value| value.is_finite()) {
        return None;
    }
    let [ar, ai, br, bi] = components.map(|value| value / scale);
    let norm = ar.hypot(ai).hypot(br.hypot(bi));
    Some([
        Complex64::new(ar / norm, ai / norm),
        Complex64::new(br / norm, bi / norm),
    ])
}

fn measure<T>(
    runner: &mut Runner,
    case: &Case,
    mut state: T,
    mut prepare: impl FnMut(Backend, &mut T),
    mut call: impl FnMut(Backend, &mut T) -> Result<(), Failure>,
    output: impl Fn(Backend, &T) -> Vec<Complex64>,
    expected: Option<&[Complex64]>,
    comparison: Comparison,
    tolerance: f64,
) {
    let mut execute = |mode: Backend, state: &mut T| {
        if mode == Backend::OpenBlas {
            (call(mode, state), Route::Lapacke)
        } else {
            let (result, sme) =
                lapack::benchmark::with_qr_backend(mode == Backend::Portable, || call(mode, state));
            (
                result,
                if sme {
                    Route::LapackSme
                } else {
                    Route::Portable
                },
            )
        }
    };

    let mismatch = |actual: &[Complex64],
                    expected: &[Complex64]|
     -> Option<(usize, Complex64, Complex64)> {
        if actual.len() != expected.len() {
            return Some((
                actual.len().min(expected.len()),
                Complex64::new(actual.len() as f64, 0.),
                Complex64::new(expected.len() as f64, 0.),
            ));
        }
        if matches!(comparison, Comparison::Projective) {
            assert_eq!(
                expected.len() % 2,
                0,
                "homogeneous eigenvalues have two components"
            );
            let mut remaining: Vec<_> = expected.chunks_exact(2).map(normalized_pair).collect();
            for (index, pair) in actual.chunks_exact(2).enumerate() {
                let Some(unit_pair) = normalized_pair(pair) else {
                    return Some((index, pair[0], expected[2 * index]));
                };
                let best = remaining
                    .iter()
                    .enumerate()
                    .filter_map(|(i, other)| {
                        other.map(|[a, b]| (i, magnitude(unit_pair[0] * b - unit_pair[1] * a)))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((best, _)) = best.filter(|&(_, error)| error <= tolerance) {
                    remaining.swap_remove(best);
                } else {
                    return Some((index, pair[0], expected[2 * index]));
                }
            }
            None
        } else if matches!(comparison, Comparison::Unordered) {
            let mut remaining = expected.to_vec();
            for (index, &value) in actual.iter().enumerate() {
                let best = remaining
                    .iter()
                    .position(|&other| close(value, other, tolerance));
                if let Some(best) = best {
                    remaining.swap_remove(best);
                } else {
                    return Some((index, value, expected[index]));
                }
            }
            None
        } else {
            actual
                .iter()
                .zip(expected)
                .enumerate()
                .find_map(|(index, (&a, &b))| (!close(a, b, tolerance)).then_some((index, a, b)))
        }
    };
    let format_mismatch = |(index, got, wanted)| format!("{index}\t{got:?}\t{wanted:?}");
    prepare(Backend::OpenBlas, &mut state);
    let (reference, baseline_invalid) = match execute(Backend::OpenBlas, &mut state).0 {
        Err(error) => (Vec::new(), Some(format!("\t{error}\tsuccess"))),
        Ok(()) => {
            let values = output(Backend::OpenBlas, &state);
            let invalid = if values
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
            {
                Some("\tnonfinite result\tsuccess".into())
            } else {
                expected
                    .and_then(|wanted| mismatch(&values, wanted))
                    .map(format_mismatch)
            };
            (values, invalid)
        }
    };
    let mut valid = vec![true; runner.options.backends.len()];
    for (index, &mode) in runner.options.backends.iter().enumerate() {
        let (invalid, route) = if mode == Backend::OpenBlas {
            (baseline_invalid.clone(), Route::Lapacke)
        } else if baseline_invalid.is_some() && expected.is_none() {
            (
                Some("\tOpenBLAS reference failed\tsuccess".into()),
                Route::Portable,
            )
        } else {
            prepare(mode, &mut state);
            let (result, route) = execute(mode, &mut state);
            let invalid = match result {
                Ok(()) => mismatch(&output(mode, &state), expected.unwrap_or(&reference))
                    .map(format_mismatch),
                Err(error) => Some(format!("\t{error}\tsuccess")),
            };
            (invalid, route)
        };
        if let Some(details) = invalid {
            valid[index] = false;
            runner.invalid += 1;
            writeln!(
                runner.validation,
                "{}\t{}\t{}\t0\t{details}",
                case.id,
                mode.name(),
                Route::name(route as u8)
            )
            .unwrap();
        }
    }
    runner.measure_with_prepare(
        Workload {
            id: &case.id,
            level: "LAPACK",
            work: 0.,
            unit: "",
        },
        &valid,
        0.,
        &mut state,
        |state, mode, _| prepare(mode, state),
        |_, mode, state, _| {
            let (result, route) = execute(mode, black_box(state));
            result.unwrap_or_else(|error| panic!("{}: {error}", case.id));
            route
        },
    );
}

struct Solve<T> {
    a: Buffers<T>,
    b: Buffers<T>,
}

fn solve<T: Value>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    a: Buffers<T>,
    mut row_product: impl FnMut(usize, usize, &[T]) -> T,
    x: Option<Vec<T>>,
    tolerance: f64,
    mut run: impl FnMut(Backend, &mut [T], &mut [T]) -> Result<(), Failure>,
) {
    let Case { m, n, rhs, .. } = *case;
    let x = x.unwrap_or_else(|| (0..n * rhs).map(|_| data.make()).collect());
    let mut b = vec![T::zero(); m.max(n) * rhs];
    let mut column = vec![T::zero(); n];
    for j in 0..rhs {
        for (i, value) in column.iter_mut().enumerate() {
            *value = x[i * rhs + j];
        }
        for i in 0..m {
            b[i * rhs + j] = row_product(i, j, &column);
        }
    }
    let expected = x.into_iter().map(Value::complex).collect::<Vec<_>>();
    let state = Solve {
        a,
        b: Buffers::new(b, m.max(n), rhs),
    };
    measure(
        runner,
        case,
        state,
        |mode, state| {
            state.a.reset(mode);
            state.b.reset(mode);
        },
        |mode, state| run(mode, &mut state.a.work, &mut state.b.work),
        |mode, state| {
            (0..n * rhs)
                .map(|p| {
                    let index = if mode == Backend::OpenBlas {
                        (p % rhs) * m.max(n) + p / rhs
                    } else {
                        p
                    };
                    state.b.work[index].complex()
                })
                .collect()
        },
        Some(&expected),
        Comparison::Ordered,
        tolerance,
    );
}

fn dense<T: Value>(case: &Case, data: &mut Data) -> Vec<T> {
    let Case {
        m,
        n,
        routine,
        fixture,
        ..
    } = *case;
    let k = m.min(n);
    if fixture.condition().is_some() || fixture == Fixture::Cutoff {
        let mut a = vec![T::zero(); m * n];
        fixtures::diagonal(&mut a, m, n, |i| {
            if fixture == Fixture::Cutoff && i >= k - 2 {
                if i == k - 1 {
                    1e-9 / 16.
                } else {
                    1e-9 * 16.
                }
            } else {
                fixtures::condition_value(i, k, fixture.condition().unwrap_or(1e3))
            }
        });
        let left = fixtures::Rotations::new(m, data);
        left.rows(&mut a, n);
        if matches!(
            routine,
            Routine::Posv
                | Routine::Dposv
                | Routine::Cposv
                | Routine::Zposv
                | Routine::Potrf
                | Routine::Potrs
        ) {
            left.columns(&mut a, n);
        } else {
            fixtures::Rotations::new(n, data).columns(&mut a, n);
        }
        return a;
    }
    let scale = T::from_parts(1. / (m.max(n) as f64).sqrt(), 0.);
    let mut a: Vec<_> = (0..m * n)
        .map(|p| {
            let (i, j) = (p / n, p % n);
            let off = data.make::<T>() * scale;
            if i == j {
                off + T::from_parts(2., 0.)
            } else {
                off
            }
        })
        .collect();
    match routine {
        Routine::Gelsy => a.copy_within(..n, (m - 1) * n),
        Routine::Gelss => {
            for row in a.chunks_exact_mut(n) {
                row[n - 1] = row[0];
            }
        }
        _ => {}
    }
    if fixture == Fixture::Pivot {
        for j in 0..n {
            a.swap(j, (m - 1) * n + j);
        }
    }
    a
}

fn matrix<T>(a: &mut [T], m: usize, n: usize) -> MatrixMut<'_, T> {
    MatrixMut::new(a, m, n).unwrap()
}

fn dot<T: MatrixScalar>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |sum, (&a, &b)| sum + a * b)
}

fn dense_solve<T: Value>(
    runner: &mut Runner,
    case: &Case,
    data: &mut Data,
    mut a: Vec<T>,
    tolerance: f64,
    run: impl FnMut(Backend, &mut [T], &mut [T]) -> Result<(), Failure>,
) {
    let Case {
        m,
        n,
        rhs,
        routine,
        fixture,
        ..
    } = *case;
    if matches!(routine, Routine::Posv | Routine::Sysv | Routine::Hesv)
        && fixture.condition().is_none()
        && fixture != Fixture::Pivot
    {
        for i in 0..n {
            for j in 0..i {
                a[i * n + j] = a[j * n + i].conj();
            }
            let sign = if matches!(routine, Routine::Sysv | Routine::Hesv) && i % 2 == 0 {
                -1.
            } else {
                1.
            };
            a[i * n + i] = T::from_parts(sign * (n as f64).sqrt(), 0.);
        }
        if matches!(routine, Routine::Sysv | Routine::Hesv) {
            a[0] = T::zero();
            a[n * n - 1] = T::zero();
            a[n - 1] = T::from_parts(2., 0.);
            a[(n - 1) * n] = a[n - 1];
        }
    }
    let noise = (fixture == Fixture::Noisy).then(|| {
        assert!(m > n);
        fixtures::diagonal(&mut a, m, n, |i| fixtures::condition_value(i, n, 2.));
        let left = fixtures::Rotations::new(m, data);
        left.rows(&mut a, n);
        fixtures::Rotations::new(n, data).columns(&mut a, n);
        let mut noise = vec![T::zero(); m * rhs];
        for j in 0..rhs {
            noise[(n + j % (m - n)) * rhs + j] = T::from_parts(0.125, 0.);
        }
        left.rows(&mut noise, rhs);
        noise
    });
    let x = (m < n || matches!(routine, Routine::Gelss | Routine::Gelsy)).then(|| {
        // AᴴY lies in the row space of A, so it is the minimum-norm
        // solution to A X = A (AᴴY), including for deficient rank.
        let y: Vec<T> = (0..m * rhs).map(|_| data.make()).collect();
        (0..n * rhs)
            .map(|p| {
                let (i, j) = (p / rhs, p % rhs);
                (0..m).fold(T::zero(), |sum, k| {
                    sum + a[k * n + i].conj() * y[k * rhs + j]
                })
            })
            .collect()
    });
    let owned = Buffers::new(a.clone(), m, n);
    solve(
        runner,
        case,
        data,
        owned,
        |i, j, x| {
            dot(&a[i * n..(i + 1) * n], x) + noise.as_ref().map_or(T::zero(), |v| v[i * rhs + j])
        },
        x,
        tolerance,
        run,
    );
}

pub(super) fn run(runner: &mut Runner, case: &Case, lib: &Lapacke) {
    let Case {
        m, n, rhs, routine, ..
    } = *case;
    let (mi, ni, ri, ldb) = (m as i32, n as i32, rhs as i32, m.max(n) as i32);
    let mut data = Data::for_case(runner, case);
    let mut pivots = vec![0; n];
    let mut vendor_pivots = vec![0; n];
    use Routine::*;
    match routine {
        Gesv | Sgesv | Cgesv | Zgesv => {
            macro_rules! gesv {
                ($ty:ty, $symbol:literal, $tolerance:expr) => {{
                    let vendor = lapacke_fn!(
                        lib,
                        $symbol,
                        i32,
                        i32,
                        i32,
                        *mut $ty,
                        i32,
                        *mut i32,
                        *mut $ty,
                        i32
                    );
                    let a = dense(case, &mut data);
                    dense_solve(runner, case, &mut data, a, $tolerance, |mode, a, b| {
                        if mode == Backend::OpenBlas {
                            info(unsafe {
                                vendor(
                                    COL,
                                    ni,
                                    ri,
                                    a.as_mut_ptr(),
                                    ni,
                                    vendor_pivots.as_mut_ptr(),
                                    b.as_mut_ptr(),
                                    ldb,
                                )
                            })
                        } else {
                            Ok(lapack::gesv(
                                matrix(a, n, n),
                                &mut pivots,
                                matrix(b, n, rhs),
                            )?)
                        }
                    });
                }};
            }
            match routine {
                Gesv => gesv!(f64, c"LAPACKE_dgesv", 1e-8),
                Sgesv => gesv!(f32, c"LAPACKE_sgesv", 2e-4),
                Cgesv => gesv!(Complex32, c"LAPACKE_cgesv", 2e-4),
                Zgesv => gesv!(Complex64, c"LAPACKE_zgesv", 1e-8),
                _ => unreachable!(),
            }
        }
        Posv | Dposv | Cposv | Zposv => {
            macro_rules! posv {
                ($ty:ty, $symbol:literal, $tolerance:expr) => {{
                    let vendor = lapacke_fn!(
                        lib,
                        $symbol,
                        i32,
                        c_char,
                        i32,
                        i32,
                        *mut $ty,
                        i32,
                        *mut $ty,
                        i32
                    );
                    let a = dense(case, &mut data);
                    dense_solve(runner, case, &mut data, a, $tolerance, |mode, a, b| {
                        if mode == Backend::OpenBlas {
                            info(unsafe {
                                vendor(COL, LOWER, ni, ri, a.as_mut_ptr(), ni, b.as_mut_ptr(), ldb)
                            })
                        } else {
                            Ok(lapack::posv(
                                Triangle::Lower,
                                matrix(a, n, n),
                                matrix(b, n, rhs),
                            )?)
                        }
                    });
                }};
            }
            match routine {
                Posv => posv!(f32, c"LAPACKE_sposv", 2e-4),
                Dposv => posv!(f64, c"LAPACKE_dposv", 1e-8),
                Cposv => posv!(Complex32, c"LAPACKE_cposv", 2e-4),
                Zposv => posv!(Complex64, c"LAPACKE_zposv", 1e-8),
                _ => unreachable!(),
            }
        }
        Gels | Cgels | Zgels => {
            macro_rules! gels {
                ($ty:ty, $name:literal, $rust:path, $tolerance:expr) => {{
                    let vendor = lapacke_fn!(
                        lib,
                        $name,
                        i32,
                        c_char,
                        i32,
                        i32,
                        i32,
                        *mut $ty,
                        i32,
                        *mut $ty,
                        i32
                    );
                    let a = dense(case, &mut data);
                    dense_solve(runner, case, &mut data, a, $tolerance, |mode, a, b| {
                        if mode == Backend::OpenBlas {
                            info(unsafe {
                                vendor(
                                    COL,
                                    NORMAL,
                                    mi,
                                    ni,
                                    ri,
                                    a.as_mut_ptr(),
                                    mi,
                                    b.as_mut_ptr(),
                                    ldb,
                                )
                            })
                        } else {
                            Ok($rust(
                                Transpose::None,
                                matrix(a, m, n),
                                matrix(b, m.max(n), rhs),
                            )?)
                        }
                    });
                }};
            }
            match case.precision {
                Precision::S => gels!(f32, c"LAPACKE_sgels", lapack::gels, 5e-5),
                Precision::D => gels!(f64, c"LAPACKE_dgels", lapack::gels, 1e-9),
                Precision::C => gels!(Complex32, c"LAPACKE_cgels", lapack::complex_qr::gels, 5e-5),
                Precision::Z => gels!(Complex64, c"LAPACKE_zgels", lapack::complex_qr::gels, 1e-9),
            }
        }
        Gelsy | Gelss => rank::run(runner, case, lib, &mut data),
        Sysv | Hesv => {
            macro_rules! indefinite {
                ($ty:ty, $symbol:literal, $rust:path, $tolerance:expr) => {{
                    let vendor = lapacke_fn!(
                        lib,
                        $symbol,
                        i32,
                        c_char,
                        i32,
                        i32,
                        *mut $ty,
                        i32,
                        *mut i32,
                        *mut $ty,
                        i32
                    );
                    let mut pivots = vec![lapack::SymmetricPivot::default(); n];
                    let a = if case.fixture == Fixture::Pivot {
                        indefinite::matrix_fixture(n, &mut data, routine == Hesv)
                    } else {
                        dense(case, &mut data)
                    };
                    dense_solve(runner, case, &mut data, a, $tolerance, |mode, a, b| {
                        if mode == Backend::OpenBlas {
                            info(unsafe {
                                vendor(
                                    COL,
                                    LOWER,
                                    ni,
                                    ri,
                                    a.as_mut_ptr(),
                                    ni,
                                    vendor_pivots.as_mut_ptr(),
                                    b.as_mut_ptr(),
                                    ldb,
                                )
                            })
                        } else {
                            Ok($rust(
                                Triangle::Lower,
                                matrix(a, n, n),
                                &mut pivots,
                                matrix(b, n, rhs),
                            )?)
                        }
                    });
                }};
            }
            match (routine, case.precision) {
                (Sysv, Precision::S) => indefinite!(f32, c"LAPACKE_ssysv", lapack::sysv, 2e-4),
                (Sysv, Precision::D) => indefinite!(f64, c"LAPACKE_dsysv", lapack::sysv, 1e-9),
                (Sysv, Precision::C) => {
                    indefinite!(Complex32, c"LAPACKE_csysv", lapack::sysv, 2e-4)
                }
                (Sysv, Precision::Z) => {
                    indefinite!(Complex64, c"LAPACKE_zsysv", lapack::sysv, 1e-9)
                }
                (Hesv, Precision::C) => {
                    indefinite!(Complex32, c"LAPACKE_chesv", lapack::hesv, 2e-4)
                }
                (Hesv, Precision::Z) => {
                    indefinite!(Complex64, c"LAPACKE_zhesv", lapack::hesv, 1e-9)
                }
                _ => unreachable!(),
            }
        }
        Orgqr => qr_kernels::run(runner, case, lib, &mut data),
        Geqrf | Geqp3 | Ormqr if case.precision != Precision::D || case.op != Transpose::None => {
            qr_kernels::run(runner, case, lib, &mut data)
        }
        Getrf | Getrs | Potrf | Potrs | Geqrf | Geqp3 | Ormqr => {
            factors::run(runner, case, lib, &mut data)
        }
        Sytrf | Sytrs | Hetrf | Hetrs => indefinite::run(runner, case, lib, &mut data),
        Gtsv | Gttrf | Gttrs | Gbsv | Gbtrf | Gbtrs => {
            structured::run(runner, case, lib, &mut data)
        }
        Gecon | Gerfs => expert::run(runner, case, lib, &mut data),
        Gesvd if case.fixture == Fixture::Cond2 => {
            typed_spectral::svd(runner, case, lib, &mut data)
        }
        Syev if case.precision == Precision::S => {
            typed_spectral::eigen(runner, case, lib, &mut data)
        }
        Heev if case.precision == Precision::C => {
            typed_spectral::eigen(runner, case, lib, &mut data)
        }
        Syev | Syevd | Heev | Gesvd | Gesdd | Geev | Ggev | Gees | Gges => {
            spectral::run(runner, case, lib, &mut data)
        }
    }
}
