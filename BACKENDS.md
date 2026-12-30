# Adding a BLAS backend

The public matrix and vector views describe host memory. `src/backend` holds
portable kernels and the built-in x86, SME, Metal and CUDA adapters. `src/workspace`
validates requests, manages CPU worker pools, and supplies fallback execution.
Blocked BLAS and LAPACK use the same workspace for their matrix products.

## Connect a provider

1. Keep detection, target-feature code, FFI, and reusable scratch in a backend
   crate. For example, an x86 CPU crate can detect AVX2 before selecting its
   kernels. A CUDA crate can own device discovery, transfers, and a stream.
2. Implement [KernelBackend](src/backend.rs) for an adapter that owns that
   state. Implement the GEMM and GEMV methods the provider supports.
   Check coefficients, strides, transpose options, and shape thresholds in
   the adapter. The call exposes the effective dimensions, stored views, and
   multipliers. Each view exposes the row stride and backing slice for FFI.
3. Install a thread-safe adapter with
   `GemmWorkspace::new().with_backend(adapter)`. Use
   `GemmWorkspace::portable().with_backend(adapter)` to select a portable CPU
   fallback. For a thread-affine device context, keep the adapter locally and
   borrow it with `mul_mat_into_using` or `mul_vec_into_using`.
4. For LAPACK, pass the configured workspace to
   `LinearAlgebraWorkspace::with_gemm_workspace`. `NdarrayWorkspace::with_workspace`
   accepts that linear algebra workspace as well.

An application can depend on a provider crate and register it directly. To
bundle a provider in this workspace, put its low-level driver in `backends/`
as an optional Cargo dependency and keep the adapter in `src/backend/`. The
driver can then build independently of the BLAS crate.

The provider receives the complete operation on the calling thread before CPU
fallback sharding. It owns its internal CPU threading policy. The workspace
pool applies to CPU fallback. Reuse the adapter to retain packing or staging
buffers across calls. Standalone Level 1 operations use their own SIMD dispatch.

## Kernel contract

- A successful call writes the logical output synchronously and preserves
  padding. GPU adapters return success after their result is visible in host
  storage.
- A declined call leaves the destination intact, including the initial output
  values needed for `beta` in the fallback. Stage device output before
  committing it if execution or copying can fail partway.
- Zero `beta` means overwrite. Check conjugate transpose on complex operands.
  Empty products and zero `alpha` use the host path.
- Shape validation runs before provider execution. Size-specific routing,
  transfers, packing, and capability checks belong to the provider.

Existing SME features keep their automatic CPU selection rules. Metal keeps its
explicit workspace and prepared RHS buffers, and its GEMM adapter uses the same
checked call as a third-party GPU backend. The built-in workspace reports keep
their existing names. A registered backend returns `GemmBackend::Custom` or
`GemvBackend::Custom` with its label.

Use [the backend integration tests](tests/backend.rs) as an example. Test at
least a supported case, a declined case, transposed or padded storage, and an
invalid shape. Test device-unavailable behavior on a host without your
accelerator. Measure transfers and warm versus first-use latency when setting
GPU crossovers.

## x86-64

Enable `x86` to let `GemmWorkspace::new()` detect AVX-512F, then AVX2 with
FMA. Other CPUs use the portable implementation. The feature has no effect
on other architectures. The workspace reports `Custom("avx512")` or
`Custom("avx2")` when a native kernel completes the operation. Use
`GemmWorkspace::portable()` for portable matrix kernels. Slice dot products,
scaled addition, and real scaling select their kernels independently.

The [adapter](src/backend/x86.rs) handles real and complex FP32 and FP64.
It packs six rows and two vectors per tile. The same [FMA kernels](backends/x86)
work on complex products by packing the right operand as pairs of real
components and their signed permutations. Packing handles transpose and
conjugation. Partial tiles write only active output entries. Ordinary packed
GEMM starts at four rows, eight columns and eight inner elements. Each
worker reuses up to 256 columns of the left operand across output strips.
Small contiguous real products can skip packing. Single rows and columns
can use GEMV. Fused operations and reduction order can affect rounding.

Symmetric and Hermitian matrix-vector products share a four-row
kernel layout for dense and packed storage. Real AVX2 and AVX-512
kernels use each loaded coefficient for both the row dot product
and the reflected update. Short real strips below 256 bytes use
portable SIMD. Complex Hermitian products at order 64 and above
use the complex row kernels for the off-diagonal strips. The
diagonal contribution always ignores its imaginary part.

To select one instruction set, pass a detected token to `X86::new`.
For a repeated right operand, borrow a `PackedRhs` instead. Reuse it with
the same matrix view and right transpose option. Mismatches follow the
workspace fallback policy.

```rust
use blas_rust::{backend::x86::{Cpu, PackedRhs, X86}, GemmWorkspace, MatrixRef, Transpose};

if let Some(cpu) = Cpu::avx2() {
    let a = MatrixRef::new(&[1_f32; 64], 8, 8).unwrap();
    let b = MatrixRef::new(&[2_f32; 64], 8, 8).unwrap();
    let mut c = [0_f32; 64];
    let mut ws = GemmWorkspace::portable().with_backend(X86::new(cpu));
    ws.mul_mat_into(a, b, &mut c).unwrap();
    let mut rhs = PackedRhs::<f32>::new(cpu, b, Transpose::None).unwrap();
    ws.mul_mat_into_using(&mut rhs, a, b, &mut c, Default::default()).unwrap();
    assert_eq!(c, [16.; 64]);
}
```

With `threading`, the built-in x86 workspace shares the CPU row scheduler
and uses independent packing buffers per worker. On Linux with multiple
usable NUMA nodes, new pool threads fill one node at a time within the
caller's CPU affinity. Placement is best effort. Registered and borrowed
kernels run on the calling thread. Use `cargo test --features x86,threading
--test x86 --test threaded_gemm` to check the available paths.

## NVIDIA CUDA

[The workspace](src/backend/cuda.rs) offers a checked call to a borrowed
kernel before invoking its configured CPU fallback. It estimates transfer
volume from the logical matrix shapes, omits the B upload for prepared
operands and omits the C upload for zero beta. A cold workspace requires
more work to trigger automatic initialization. These are dispatch heuristics,
so measure representative shapes on the target device.

### Rust CUDA kernel

The `cuda-rust` feature selects a [Rust SGEMM kernel](backends/cuda/kernels/sgemm.rs)
with `CudaWorkspace::rust()`. The [Rust kernel launcher](backends/cuda/src/rust_kernel.rs)
loads the embedded PTX through the driver's module API. The `cudarc/nvrtc` feature exposes the PTX container
used by that API. The code never invokes NVRTC. Building with only `cuda-rust`
leaves `cudarc/cublas` disabled.

For ordinary B, a 32 × 4 thread block covers 32 × 128 output elements.
Each thread computes an 8 × 4 register tile using FP32 fused multiply-adds.
For large products A·Bᵀ, the Rust backend can first transpose B on the
device and then run the ordinary kernel. The workspace reuses a device
buffer large enough for B. It repacks the current values on each call,
including calls with prepared weights. If allocation fails or packing
is unsuitable, a 16 × 8 block computes 32 × 64 elements of Cᵀ in 4 × 4
tiles, swapping the operands so each thread reads B contiguously along K.
Both products write C directly in row-major order. Threads at partial tiles clamp unused input coordinates and
skip invalid stores. Zero beta skips the original C. The Rust and cuBLAS
paths share host staging, synchronization, prepared weights and CPU fallback.
When both features are enabled, `CudaWorkspace::new()` keeps using cuBLAS.

The checked-in PTX lets consumers build with stable Rust. To edit the kernel,
install nightly with the NVPTX target and regenerate the PTX. The initial
compiler was Rust 1.103.0-nightly, commit `86e1353db`, dated 2026-12-29.
Set `RUST_PTX_TOOLCHAIN` to choose another installed nightly. Commit changes
to the Rust source and generated PTX together.

```sh
rustup toolchain install nightly --profile minimal --target nvptx64-nvidia-cuda
backends/cuda/kernels/build-ptx.sh
BLAS_REQUIRE_CUDA=1 cargo test --locked --release --features cuda-rust --test cuda
CUDA_VISIBLE_DEVICES=-1 cargo test --locked --release --features cuda-rust --test cuda
```

### cuBLAS kernel

[The staging module](backends/cuda/src/staging.rs) packs logical rows into reusable
pinned buffers. The [cuBLAS adapter](backends/cuda/src/cublas.rs) owns the
handle and presents these buffers as column-major transposes.
To compute the transpose of the requested product it takes B before A,
swaps their operation flags, and uses dimensions N, M, K. Device leading
dimensions are the stored column counts. The host output changes only
after successful synchronization. A synchronization error disables the
workspace's GPU path. Create a fresh workspace after device recovery.

Prepared operands own an immutable device allocation and retain the
originating stream. Another workspace uses the CPU host view. The default
compute mode is `CUBLAS_COMPUTE_32F_PEDANTIC`. TF32 requires an explicit
opt-in and is excluded from the standard FP32 benchmark comparison.
