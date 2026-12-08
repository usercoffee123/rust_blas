use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=gemm.m");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=SDKROOT");
    if env::var("TARGET").as_deref() != Ok("aarch64-apple-darwin") {
        return;
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = out.join("gemm.o");
    let archive = out.join("libblas_rust_metal_native.a");
    let cc = env::var_os("CC").unwrap_or_else(|| "clang".into());
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let sdk = env::var_os("SDKROOT").unwrap_or_else(|| {
        let output = Command::new("xcrun")
            .args(["--sdk", "macosx", "--show-sdk-path"])
            .output()
            .expect("locate macOS SDK for Metal");
        assert!(output.status.success(), "macOS SDK not found for Metal");
        String::from_utf8(output.stdout)
            .expect("macOS SDK path is not valid UTF-8")
            .trim()
            .into()
    });
    assert!(Command::new(cc)
        .args([
            "-target",
            "arm64-apple-macos11.0",
            "-O3",
            "-fobjc-arc",
            "-fobjc-arc-exceptions",
            "-Wall",
            "-Wextra",
            "-isysroot",
        ])
        .arg(sdk)
        .args(["-c", "gemm.m", "-o"])
        .arg(&object)
        .status()
        .expect("start Clang for Metal")
        .success());
    assert!(Command::new(ar)
        .arg("crs")
        .arg(archive)
        .arg(object)
        .status()
        .expect("start archiver for Metal")
        .success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=blas_rust_metal_native");
    for framework in ["Foundation", "Metal", "MetalPerformanceShaders"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
