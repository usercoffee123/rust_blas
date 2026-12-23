use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernel.c");
    println!("cargo:rerun-if-changed=gemm_f32_narrow.c");
    println!("cargo:rerun-if-changed=gemv.c");
    println!("cargo:rerun-if-changed=gemv_f32.c");
    println!("cargo:rerun-if-changed=gemv_dot_panel.h");
    println!("cargo:rerun-if-changed=gemm_f64.c");
    println!("cargo:rerun-if-changed=factor_f64.c");
    println!("cargo:rerun-if-changed=gemm_complex.c");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    if env::var("TARGET").as_deref() != Ok("aarch64-apple-darwin") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cc = env::var_os("CC").unwrap_or_else(|| "clang".into());
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let compile = |file: &str, name: &str, march: &str| {
        let object = out.join(name);
        let status = Command::new(&cc)
            .args([
                "-mmacosx-version-min=11.0",
                "-O3",
                "-Wall",
                "-Wextra",
                march,
                "-c",
                file,
                "-o",
            ])
            .arg(&object)
            .status()
            .expect("start Clang for Arm SME");
        assert!(status.success(), "failed to compile {file} with {march}");
        object
    };
    let mut objects = vec![
        compile("kernel.c", "sme.o", "-march=armv8.5-a+sme"),
        compile(
            "gemm_f32_narrow.c",
            "gemm_f32_narrow.o",
            "-march=armv8.5-a+sme2",
        ),
    ];
    if env::var_os("CARGO_FEATURE_SME2_GEMV").is_some() {
        objects.push(compile(
            "gemv.c",
            "gemv.o",
            "-march=armv8.5-a+sme2+sme-f64f64",
        ));
        objects.push(compile("gemv_f32.c", "gemv_f32.o", "-march=armv8.5-a+sme2"));
    }
    if env::var_os("CARGO_FEATURE_SME2_GEMM").is_some() {
        objects.push(compile(
            "gemm_f64.c",
            "gemm_f64.o",
            "-march=armv8.5-a+sme2+sme-f64f64",
        ));
        objects.push(compile(
            "factor_f64.c",
            "factor_f64.o",
            "-march=armv8.5-a+sme2+sme-f64f64",
        ));
        objects.push(compile(
            "gemm_complex.c",
            "gemm_complex.o",
            "-march=armv8.5-a+sme2+sme-f64f64",
        ));
    }
    assert!(Command::new(ar)
        .arg("crs")
        .arg(out.join("libblas_rust_sme_native.a"))
        .args(objects)
        .status()
        .expect("start archiver")
        .success());
    let runtime = Command::new(cc)
        .arg("-print-libgcc-file-name")
        .output()
        .expect("locate Clang's SME runtime");
    assert!(runtime.status.success());
    let runtime = PathBuf::from(std::str::from_utf8(&runtime.stdout).unwrap().trim());
    assert!(
        runtime.is_file(),
        "Clang runtime not found: {}",
        runtime.display()
    );
    let name = runtime.file_name().unwrap().to_str().unwrap();
    let name = name
        .strip_prefix("lib")
        .and_then(|s| s.strip_suffix(".a"))
        .expect("expected a static Clang runtime");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        runtime.parent().unwrap().display()
    );
    println!("cargo:rustc-link-lib=static=blas_rust_sme_native");
    println!("cargo:rustc-link-lib=static={name}");
}
