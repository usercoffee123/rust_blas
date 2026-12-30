//! The comparison tables have one GPU column. The planner builds the
//! platform's selected provider and keeps its name in the worker output.
#[cfg(all(
    feature = "cuda",
    any(not(feature = "metal"), not(target_os = "macos"))
))]
pub use blas_rust::{
    CudaGemmBackend::{Cpu, Cuda as Accelerated},
    CudaWorkspace as Workspace,
};
#[cfg(all(feature = "metal", any(not(feature = "cuda"), target_os = "macos")))]
pub use blas_rust::{
    MetalGemmBackend::{Cpu, Metal as Accelerated},
    MetalWorkspace as Workspace,
};
pub const CUDA: bool = cfg!(all(
    feature = "cuda",
    any(not(feature = "metal"), not(target_os = "macos"))
));
pub const NAME: &str = if CUDA { "cuda" } else { "metal" };
pub const ROUTE: &str = if CUDA { "cuda" } else { "gpu" };
