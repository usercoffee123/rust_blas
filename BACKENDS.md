# Adding a BLAS backend

The public matrix and vector views describe host memory. `src/backend` holds
portable kernels and the built-in SME, Metal and CUDA adapters. `src/workspace`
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
buffers across calls. Standalone Level 1 operations use the portable SIMD
kernels.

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


## NVIDIA CUDA

[The workspace](src/backend/cuda.rs) offers a checked call to a borrowed
kernel before invoking its configured CPU fallback. It estimates transfer
volume from the logical matrix shapes, omits the B upload for prepared
operands and omits the C upload for zero beta. A cold workspace requires
more work to trigger automatic initialization. These are dispatch heuristics,
so measure representative shapes on the target device.

[The driver](backends/cuda/src/lib.rs) packs logical rows into reusable
pinned buffers. cuBLAS sees column-major transposes of those buffers.
To compute the transpose of the requested product it takes B before A,
swaps their operation flags, and uses dimensions N, M, K. Device leading
dimensions are the stored column counts. The host output changes only
after successful synchronization. A synchronization error disables the
workspace's GPU path. Create a fresh workspace after device recovery.

Prepared operands own an immutable device allocation and retain the
originating stream. Another workspace uses the CPU host view. The default
compute mode is `CUBLAS_COMPUTE_32F_PEDANTIC`. TF32 requires an explicit
opt-in and is excluded from the standard FP32 benchmark comparison.
