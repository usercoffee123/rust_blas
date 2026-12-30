#[cfg(all(feature = "x86", target_arch = "x86_64"))]
pub(crate) fn cpu() -> Option<blas_rust::backend::x86::Cpu> {
    use blas_rust::backend::x86::Cpu;
    match std::env::var("BLAS_COMPARE_X86").as_deref() {
        Ok("avx2") => Cpu::avx2(),
        _ => Cpu::detect(),
    }
}

pub(super) fn x86_name() -> &'static str {
    #[cfg(all(feature = "x86", target_arch = "x86_64"))]
    {
        cpu().map_or("unavailable", |cpu| cpu.name())
    }
    #[cfg(not(all(feature = "x86", target_arch = "x86_64")))]
    "unavailable"
}
