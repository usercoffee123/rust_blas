use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernel.c");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    if env::var("TARGET").as_deref() != Ok("aarch64-apple-darwin") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let cc = env::var_os("CC").unwrap_or_else(|| "clang".into());
    let ar = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let object = out.join("sme.o");
    let status = Command::new(&cc)
        .args([
            "-mmacosx-version-min=11.0",
            "-O3",
            "-Wall",
            "-Wextra",
            "-march=armv8.5-a+sme",
            "-c",
            "kernel.c",
            "-o",
        ])
        .arg(&object)
        .status()
        .expect("start Clang for SME");
    assert!(
        status.success(),
        "the sme feature requires Clang with Arm SME ACLE support"
    );
    assert!(Command::new(ar)
        .arg("crs")
        .arg(out.join("libblas_rust_sme_native.a"))
        .arg(object)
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
