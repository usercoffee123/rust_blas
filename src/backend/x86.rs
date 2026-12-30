//! Runtime-selected AVX2/FMA and AVX-512 kernels for x86-64.
use super::{GemmCall, GemvCall, KernelBackend};
use crate::{
    level3::{combine, read},
    Complex32, Complex64, MatrixRef, MatrixScalar, Transpose,
};
pub use blas_rust_x86::Cpu;
use blas_rust_x86::Real;

pub(crate) use blas_rust_x86::MR;
const KC: usize = 256;
const STRIP: usize = 4;

#[derive(Default)]
struct Scratch<R> {
    left: Vec<[R; MR]>,
    right: Vec<R>,
}

/// Reuses packed panel storage across calls.
pub struct X86 {
    cpu: Cpu,
    single: Scratch<f32>,
    double: Scratch<f64>,
}

pub(crate) fn detect() -> Option<Cpu> {
    #[cfg(feature = "openblas-bench")]
    {
        static CPU: std::sync::OnceLock<Option<Cpu>> = std::sync::OnceLock::new();
        *CPU.get_or_init(|| match std::env::var("BLAS_COMPARE_X86").as_deref() {
            Ok("avx2") => Cpu::avx2(),
            _ => Cpu::detect(),
        })
    }
    #[cfg(not(feature = "openblas-bench"))]
    Cpu::detect()
}

pub(crate) fn vector_cpu<T>(x: &[T]) -> Option<Cpu> {
    detect().filter(|cpu| size_of_val(x) >= cpu.bytes())
}

pub(crate) fn mirrored_cpu() -> Option<Cpu> {
    #[cfg(feature = "openblas-bench")]
    if crate::lapack::benchmark::force_portable() {
        return None;
    }
    let cpu = detect()?;
    #[cfg(feature = "openblas-bench")]
    crate::lapack::benchmark::record(crate::GemmBackend::Custom(cpu.name()));
    Some(cpu)
}

// Use each stored strip for A x and its conjugate transpose. The
// caller handles the diagonal tile, including real-only diagonals.
pub(crate) fn hermitian_rows<T: Pack + bytemuck::Pod>(
    rows: [&[T]; 4],
    weights: [T; 4],
    x: &[T],
    y: &mut [T],
) -> Option<[T; 4]>
where
    T::Real: Real + bytemuck::Pod + blas_rust_x86::complex_rows::ComplexRows,
{
    use blas_rust_x86::complex_rows::ComplexRows;
    let cpu = mirrored_cpu()?;
    let rows = rows.map(bytemuck::cast_slice);
    let dots = T::Real::dot_rows(cpu, rows, bytemuck::cast_slice(x));
    T::Real::add_rows(
        cpu,
        rows,
        weights.map(T::parts),
        bytemuck::cast_slice_mut(y),
        true,
    );
    Some(dots.map(|z| T::unpack(&z)))
}

impl X86 {
    #[cfg(feature = "threading")]
    pub(crate) fn worker(&self) -> Self {
        Self::new(self.cpu)
    }

    /// Select a supported instruction set explicitly, e.g. `Cpu::avx2()?`.
    pub fn new(cpu: Cpu) -> Self {
        Self {
            cpu,
            single: Scratch::default(),
            double: Scratch::default(),
        }
    }
}

// A complex product uses two real FMAs per output component. Pack B as
// [br, bi] and [-bi, br] so the same microkernel handles all four types.
pub(crate) trait Pack: MatrixScalar {
    const PARTS: usize;
    fn parts(self) -> [Self::Real; 2];
    fn unpack(row: &[Self::Real]) -> Self;
    fn copy_rhs(_: &[Self], _: &mut [Self::Real]) -> bool {
        false
    }
}

macro_rules! components {
    ($r:ty, $c:ty) => {
        impl Pack for $r {
            const PARTS: usize = 1;
            fn parts(self) -> [Self; 2] {
                [self, 0.]
            }
            fn copy_rhs(src: &[Self], dst: &mut [Self]) -> bool {
                dst.copy_from_slice(src);
                true
            }
            fn unpack(row: &[Self]) -> Self {
                row[0]
            }
        }
        impl Pack for $c {
            const PARTS: usize = 2;
            fn parts(self) -> [$r; 2] {
                [self.re, self.im]
            }
            fn unpack(row: &[$r]) -> Self {
                Self::new(row[0], row[1])
            }
        }
    };
}
components!(f32, Complex32);
components!(f64, Complex64);

fn width<T: Pack>(cpu: Cpu) -> usize {
    2 * cpu.bytes() / size_of::<T>()
}

fn pack_rhs<T: Pack>(
    b: MatrixRef<'_, T>,
    op: Transpose,
    p: usize,
    col: usize,
    nr: usize,
    dst: &mut [T::Real],
) {
    let n = b.op_shape(op).1;
    let lanes = nr * T::PARTS;
    let active = nr.min(n - col);
    if active < nr {
        dst.fill(T::Real::zero());
    }
    if op != Transpose::None && T::PARTS == 1 {
        let depth = dst.len() / lanes;
        for j in 0..active {
            let src = &b.row(col + j)[p..p + depth];
            for (row, &value) in dst.chunks_exact_mut(lanes).zip(src) {
                row[j] = value.real();
            }
        }
        return;
    }
    for (q, row) in dst.chunks_exact_mut(lanes * T::PARTS).enumerate() {
        if op == Transpose::None
            && T::PARTS == 1
            && T::copy_rhs(&b.row(p + q)[col..col + active], &mut row[..active])
        {
            continue;
        }
        for j in 0..active {
            let [re, im] = read(&b, op, p + q, col + j).parts();
            let i = j * T::PARTS;
            row[i] = re;
            if T::PARTS == 2 {
                row[i + 1] = im;
                row[lanes + i] = -im;
                row[lanes + i + 1] = re;
            }
        }
    }
}

fn gemm<T: Pack>(
    cpu: Cpu,
    scratch: &mut Scratch<T::Real>,
    mut call: GemmCall<'_, T>,
    packed: Option<&[T::Real]>,
) -> bool
where
    T::Real: Real,
{
    let (m, n, k) = call.dimensions();
    let opts = call.options;
    let nr = width::<T>(cpu);
    let zero = T::Real::zero();
    let mut tile = [[zero; 32]; MR];
    let stride = nr * T::PARTS.pow(2);
    // Reuse a single depth panel across all output columns. Reserve before writing so
    // allocation failure can safely decline the call.
    let panels = m.div_ceil(MR);
    let Some(left_len) = panels.checked_mul(k.min(KC) * T::PARTS) else {
        return false;
    };
    if scratch
        .left
        .try_reserve(left_len.saturating_sub(scratch.left.len()))
        .is_err()
    {
        return false;
    }
    if packed.is_none() {
        let right_len = n.div_ceil(nr).min(STRIP) * stride * k.min(KC);
        if scratch
            .right
            .try_reserve(right_len.saturating_sub(scratch.right.len()))
            .is_err()
        {
            return false;
        }
    }
    scratch.left.resize(left_len, [zero; MR]);
    for p in (0..k).step_by(KC) {
        let depth = (k - p).min(KC);
        let len = depth * stride;
        let panel_len = depth * T::PARTS;
        let left = &mut scratch.left[..panels * panel_len];
        for (u, panel) in left.chunks_exact_mut(panel_len).enumerate() {
            let row = u * MR;
            let rows = MR.min(m - row);
            if opts.op_a == Transpose::None && T::PARTS == 1 && rows == MR {
                // Pack a complete micro-panel in one pass over its destination.
                let src: [_; MR] = std::array::from_fn(|i| &call.a.row(row + i)[p..p + depth]);
                for (q, dst) in panel.iter_mut().enumerate() {
                    *dst = std::array::from_fn(|i| src[i][q].parts()[0]);
                }
            } else if opts.op_a == Transpose::None {
                for i in 0..rows {
                    let src = &call.a.row(row + i)[p..p + depth];
                    for (dst, &a) in panel.chunks_exact_mut(T::PARTS).zip(src) {
                        let parts = a.parts();
                        dst[0][i] = parts[0];
                        if T::PARTS == 2 {
                            dst[1][i] = parts[1];
                        }
                    }
                }
            } else {
                for (q, group) in panel.chunks_exact_mut(T::PARTS).enumerate() {
                    for i in 0..rows {
                        let parts = read(&call.a, opts.op_a, row + i, p + q).parts();
                        for (dst, part) in group.iter_mut().zip(parts) {
                            dst[i] = part;
                        }
                    }
                }
            }
        }
        let beta = if p == 0 { opts.beta } else { T::one() };
        for col in (0..n).step_by(STRIP * nr) {
            let count = STRIP.min((n - col).div_ceil(nr));
            if packed.is_none() {
                scratch.right.resize(count * len, zero);
                for (j, panel) in scratch.right.chunks_exact_mut(len).enumerate() {
                    pack_rhs(call.b, opts.op_b, p, col + j * nr, nr, panel);
                }
            }
            for (u, panel) in left.chunks_exact(panel_len).enumerate() {
                let row = u * MR;
                let rows = MR.min(m - row);
                for j in 0..count {
                    let start = col + j * nr;
                    let rhs = if let Some(data) = packed {
                        let offset = (start / nr * k + p) * stride;
                        &data[offset..offset + len]
                    } else {
                        &scratch.right[j * len..(j + 1) * len]
                    };
                    if n - start <= nr / 2 {
                        T::Real::half_tile(cpu, panel, rhs, &mut tile);
                    } else {
                        T::Real::tile(cpu, panel, rhs, &mut tile);
                    }
                    for (i, values) in tile[..rows].iter().enumerate() {
                        let dst = &mut call.out.row_mut(row + i)[start..n.min(start + nr)];
                        for (c, v) in dst.iter_mut().zip(values.chunks_exact(T::PARTS)) {
                            combine(opts.alpha * T::unpack(v), c, beta);
                        }
                    }
                }
            }
        }
    }
    true
}

fn gemv<T: MatrixScalar + Real>(cpu: Cpu, call: GemvCall<'_, T>) -> bool {
    let opts = call.options;
    if call.a.cols() < cpu.bytes() / size_of::<T>() {
        return false;
    }
    let (a, x, y) = call.into_views();
    T::gemv(
        cpu,
        a.backing_slice(),
        a.row_stride(),
        x,
        y,
        [opts.alpha, opts.beta],
        opts.op != Transpose::None,
    );
    true
}

// Keep matrix reads contiguous in both orientations. Complex values have
// checked C layout, so the real kernels can borrow their interleaved lanes.
fn complex_gemv<T: Pack + bytemuck::Pod>(cpu: Cpu, call: GemvCall<'_, T>) -> bool
where
    T::Real: Real + bytemuck::Pod + blas_rust_x86::complex_rows::ComplexRows,
{
    use blas_rust_x86::complex_rows::ComplexRows;
    let opts = call.options;
    if call.a.cols() < cpu.bytes() / size_of::<T>() {
        return false;
    }
    let (a, x, y) = call.into_views();
    if opts.op != Transpose::None {
        if opts.beta == T::zero() {
            y.fill(T::zero());
        } else if opts.beta != T::one() {
            for out in y.iter_mut() {
                *out = opts.beta * *out;
            }
        }
        let dst = bytemuck::cast_slice_mut(y);
        let conjugate = opts.op == Transpose::ConjugateTranspose;
        // On AVX2, eight coefficient vectors leave few registers for
        // pipelining. Group rows only for wider outputs on that path.
        let grouped = if cpu.bytes() == 64 || size_of_val(dst) >= 8192 {
            x.len() / 4 * 4
        } else {
            0
        };
        let (groups, tail) = x.split_at(grouped);
        for (i, group) in groups.as_chunks::<4>().0.iter().enumerate() {
            let rows = std::array::from_fn(|j| bytemuck::cast_slice(a.row(4 * i + j)));
            let weights = group.map(|v| (opts.alpha * v).parts());
            T::Real::add_rows(cpu, rows, weights, dst, conjugate);
        }
        for (i, &v) in (grouped..).zip(tail) {
            T::Real::complex_update(
                cpu,
                (opts.alpha * v).parts(),
                bytemuck::cast_slice(a.row(i)),
                dst,
                conjugate,
            );
        }
        return true;
    }
    let input = bytemuck::cast_slice(x);
    let (groups, tail) = y.as_chunks_mut::<4>();
    for (i, group) in groups.iter_mut().enumerate() {
        let rows = std::array::from_fn(|j| bytemuck::cast_slice(a.row(4 * i + j)));
        let dots = T::Real::dot_rows(cpu, rows, input);
        for (dst, dot) in group.iter_mut().zip(dots) {
            combine(opts.alpha * T::unpack(&dot), dst, opts.beta);
        }
    }
    for (i, dst) in (4 * groups.len()..).zip(tail) {
        let row = bytemuck::cast_slice(a.row(i));
        let value = T::unpack(&T::Real::complex_dot(cpu, row, input, false));
        combine(opts.alpha * value, dst, opts.beta);
    }
    true
}

pub(crate) fn eligible(m: usize, n: usize, k: usize) -> bool {
    m >= 4 && n >= 8 && k >= 8
}

fn direct<T: MatrixScalar + Real>(cpu: Cpu, call: &mut GemmCall<'_, T>) -> bool {
    let (m, n, k) = call.dimensions();
    if call.options != crate::GemmOptions::default() {
        return false;
    }
    if m == 1 || n == 1 {
        let (a, x, op) = if m == 1 {
            (call.b, Some(call.a.row(0)), Transpose::Transpose)
        } else {
            (call.a, call.b.contiguous_data(), Transpose::None)
        };
        if let (Some(x), Some(y)) = (x, call.out.contiguous_data_mut()) {
            return gemv(
                cpu,
                GemvCall {
                    a,
                    x,
                    y,
                    options: crate::GemvOptions {
                        op,
                        ..Default::default()
                    },
                },
            );
        }
    }
    if m.max(n).max(k) > 128 {
        return false;
    }
    match (
        call.a.contiguous_data(),
        call.b.contiguous_data(),
        call.out.contiguous_data_mut(),
    ) {
        (Some(a), Some(b), Some(c)) => T::small(cpu, [m, n, k], a, b, c),
        _ => false,
    }
}

macro_rules! product {
    ($method:ident, $t:ty, $scratch:ident $(, $direct:ident)?) => {
        fn $method(&mut self, call: GemmCall<'_, $t>) -> bool {
            $(
                let mut call = call;
                if $direct(self.cpu, &mut call) { return true; }
            )?
            let (m, n, k) = call.dimensions();
            eligible(m, n, k) && gemm(self.cpu, &mut self.$scratch, call, None)
        }
    };
}
impl KernelBackend for X86 {
    fn name(&self) -> &'static str {
        self.cpu.name()
    }
    product!(gemm_f32, f32, single, direct);
    product!(gemm_f64, f64, double, direct);
    product!(gemm_c32, Complex32, single);
    product!(gemm_c64, Complex64, double);
    fn gemv_c32(&mut self, call: GemvCall<'_, Complex32>) -> bool {
        complex_gemv(self.cpu, call)
    }
    fn gemv_c64(&mut self, call: GemvCall<'_, Complex64>) -> bool {
        complex_gemv(self.cpu, call)
    }
    fn gemv_f32(&mut self, call: GemvCall<'_, f32>) -> bool {
        gemv(self.cpu, call)
    }
    fn gemv_f64(&mut self, call: GemvCall<'_, f64>) -> bool {
        gemv(self.cpu, call)
    }
}

/// Packed immutable right operand for repeated calls to
/// [GemmWorkspace::mul_mat_into_using](crate::GemmWorkspace::mul_mat_into_using).
/// A different right view or operation is declined before writing output.
pub struct PackedRhs<'a, T: MatrixScalar> {
    cpu: Cpu,
    b: MatrixRef<'a, T>,
    op: Transpose,
    data: Vec<T::Real>,
    scratch: Scratch<T::Real>,
}

macro_rules! prepared {
    ($method:ident, $t:ty) => {
        impl<'a> PackedRhs<'a, $t> {
            /// Packs the effective right operand, returning None on allocation failure.
            pub fn new(cpu: Cpu, b: MatrixRef<'a, $t>, op: Transpose) -> Option<Self> {
                let (k, n) = b.op_shape(op);
                let nr = width::<$t>(cpu);
                let stride = nr * <$t as Pack>::PARTS.pow(2);
                let len = k.checked_mul(stride)?;
                let mut data = Vec::new();
                data.try_reserve_exact(n.div_ceil(nr).checked_mul(len)?)
                    .ok()?;
                data.resize(n.div_ceil(nr) * len, 0.);
                if len != 0 {
                    for (j, panel) in data.chunks_exact_mut(len).enumerate() {
                        pack_rhs(b, op, 0, j * nr, nr, panel);
                    }
                }
                Some(Self {
                    cpu,
                    b,
                    op,
                    data,
                    scratch: Scratch::default(),
                })
            }
        }
        impl KernelBackend for PackedRhs<'_, $t> {
            fn name(&self) -> &'static str {
                self.cpu.name()
            }
            fn $method(&mut self, call: GemmCall<'_, $t>) -> bool {
                self.op == call.options.op_b
                    && self.b.shape() == call.b.shape()
                    && self.b.row_stride() == call.b.row_stride()
                    && self.b.backing_slice().as_ptr() == call.b.backing_slice().as_ptr()
                    && gemm(self.cpu, &mut self.scratch, call, Some(&self.data))
            }
        }
    };
}
prepared!(gemm_f32, f32);
prepared!(gemm_f64, f64);
prepared!(gemm_c32, Complex32);
prepared!(gemm_c64, Complex64);
