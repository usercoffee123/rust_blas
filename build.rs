use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(command: &mut Command, label: &str) {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to start {label}: {error}"));
    if !output.status.success() {
        panic!(
            "{label} failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn source_files(directory: &Path, extensions: &[&str]) -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir(directory)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", directory.display()))
        .map(|entry| entry.expect("read source directory entry").path())
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extensions.contains(&extension))
        })
        .collect();
    files.sort();
    files
}

fn archive(ar: &str, archive: &Path, objects: &[PathBuf]) {
    let mut command = Command::new(ar);
    command.arg("crs").arg(archive).args(objects);
    run(&mut command, "archiving reference objects");
}

fn build_reference_lapack(root: &Path, vendor: &Path, out: &Path, fc: &str) {
    let object_dir = out.join("lapack");
    fs::create_dir_all(&object_dir).expect("create Reference-LAPACK object directory");

    // The LU, Cholesky, QR and least-squares routines and their dependencies.
    let mut sources: Vec<_> = [
        "sgetrf", "dgetrf", "sgetrf2", "dgetrf2", "sgetrs", "dgetrs", "sgesv", "dgesv", "spotrf",
        "dpotrf", "spotrf2", "dpotrf2", "spotrs", "dpotrs", "sposv", "dposv", "slaswp", "dlaswp",
        "ilaenv", "ieeeck", "iparmq", "sisnan", "disnan", "slaisnan", "dlaisnan",
    ]
    .into_iter()
    .map(|name| vendor.join("SRC").join(format!("{name}.f")))
    .collect();
    sources.extend([
        vendor.join("INSTALL/slamch.f"),
        vendor.join("INSTALL/dlamch.f"),
        vendor.join("INSTALL/sroundup_lwork.f"),
        vendor.join("INSTALL/droundup_lwork.f"),
    ]);
    let src = vendor.join("SRC");
    for precision in ['c', 'z'] {
        sources.extend(
            [
                "getrf", "getrf2", "getrs", "gesv", "laswp", "potrf", "potrf2", "potrs", "posv",
            ]
            .into_iter()
            .map(|routine| src.join(format!("{precision}{routine}.f"))),
        );
    }
    // These Fortran modules must be compiled before the scaled norms.
    let mut orthogonal_sources: Vec<_> = ["la_constants.f90", "la_xisnan.F90"]
        .into_iter()
        .map(|name| src.join(name))
        .collect();
    for precision in ['s', 'd'] {
        for routine in [
            "gelq2",
            "gelqf",
            "gels",
            "geqr2",
            "geqrf",
            "lacpy",
            "lange",
            "lapy2",
            "larf1f",
            "larfb",
            "larfg",
            "larft",
            "larft_lvl2",
            "lascl",
            "laset",
            "org2r",
            "orgqr",
            "orm2r",
            "orml2",
            "ormlq",
            "ormqr",
            "trtrs",
        ] {
            orthogonal_sources.push(src.join(format!("{precision}{routine}.f")));
        }
        for routine in [
            "gelsy", "geqp3", "laic1", "laqp2", "laqps", "larz", "larzb", "larzt", "latrz",
            "ormr3", "ormrz", "tzrzf",
        ] {
            orthogonal_sources.push(src.join(format!("{precision}{routine}.f")));
        }
        orthogonal_sources.push(src.join(format!("{precision}lassq.f90")));
    }
    orthogonal_sources
        .extend(["iladlc", "iladlr", "ilaslc", "ilaslr"].map(|name| src.join(format!("{name}.f"))));
    sources.extend(orthogonal_sources);
    // This closure is kept separately from the build logic so the reference
    // feature can link the additional drivers without compiling all of LAPACK.
    let manifest = "tests/support/reference_lapack_sources.txt";
    println!("cargo:rerun-if-changed={manifest}");
    for name in include_str!("tests/support/reference_lapack_sources.txt")
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
    {
        let path = vendor.join(name);
        if !sources.contains(&path) {
            sources.push(path);
        }
    }
    let adapters = root.join("tests/support");
    println!("cargo:rerun-if-changed={}", adapters.display());
    sources.extend(source_files(&adapters, &["f90"]));
    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    let mut compile = Command::new(fc);
    compile
        .args(["-O2", "-fPIC", "-c"])
        .args(&sources)
        .current_dir(&object_dir);
    run(
        &mut compile,
        "compiling Reference-LAPACK factorization and solve routines",
    );

    let objects = sources
        .iter()
        .map(|source| {
            object_dir
                .join(source.file_stem().unwrap())
                .with_extension("o")
        })
        .collect::<Vec<_>>();
    archive(
        &env::var("AR").unwrap_or_else(|_| "ar".into()),
        &out.join("libreferencelapack.a"),
        &objects,
    );
    // Static LAPACK depends on static BLAS, which is linked below.
    println!("cargo:rustc-link-lib=static=referencelapack");
}

fn build_reference() {
    for variable in ["FC", "CC", "AR"] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let vendor = root.join("vendor/reference-lapack");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("reference-blas");
    let include = out.join("include");
    let fortran_dir = out.join("fortran");
    let cblas_dir = out.join("cblas");
    let cblas_fortran_dir = out.join("cblas-fortran");
    for directory in [&include, &fortran_dir, &cblas_dir, &cblas_fortran_dir] {
        fs::create_dir_all(directory)
            .unwrap_or_else(|error| panic!("cannot create {}: {error}", directory.display()));
    }

    let cblas = vendor.join("CBLAS");
    for (source, target, replacement) in [
        (
            cblas.join("include/cblas.h.in"),
            include.join("cblas.h"),
            Some(("@FORTRAN_STRLEN_TYPE@", "size_t")),
        ),
        (
            cblas.join("include/cblas_f77.h.in"),
            include.join("cblas_f77.h"),
            Some(("@FORTRAN_STRLEN_TYPE@", "size_t")),
        ),
    ] {
        let contents = fs::read_to_string(&source)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", source.display()));
        let (key, value) = replacement.unwrap();
        fs::write(target, contents.replace(key, value))
            .unwrap_or_else(|error| panic!("cannot generate CBLAS header: {error}"));
        println!("cargo:rerun-if-changed={}", source.display());
    }
    let mangling_source = cblas.join("include/cblas_mangling_with_flags.h.in");
    fs::copy(&mangling_source, include.join("cblas_mangling.h"))
        .unwrap_or_else(|error| panic!("cannot copy CBLAS mangling header: {error}"));
    println!("cargo:rerun-if-changed={}", mangling_source.display());

    let blas_sources = vendor.join("BLAS/SRC");
    let fortran_sources = source_files(&blas_sources, &["f", "f90"]);
    for source in &fortran_sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    let fc = env::var("FC").unwrap_or_else(|_| "gfortran".into());
    let mut compile_fortran = Command::new(&fc);
    compile_fortran
        .args(["-O2", "-fPIC", "-c"])
        .args(&fortran_sources)
        .current_dir(&fortran_dir);
    run(&mut compile_fortran, "compiling Reference-LAPACK BLAS");
    let fortran_objects = fortran_sources
        .iter()
        .map(|source| {
            fortran_dir
                .join(source.file_stem().unwrap())
                .with_extension("o")
        })
        .collect::<Vec<_>>();
    let reference_blas = out.join("libreferenceblas.a");
    archive(
        &env::var("AR").unwrap_or_else(|_| "ar".into()),
        &reference_blas,
        &fortran_objects,
    );

    let cblas_sources = source_files(&cblas.join("src"), &["c"]);
    let cblas_fortran_sources = source_files(&cblas.join("src"), &["f", "f90"]);
    for source in cblas_sources.iter().chain(&cblas_fortran_sources) {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    let cc = env::var("CC").unwrap_or_else(|_| "clang".into());
    let mut compile_cblas = Command::new(&cc);
    compile_cblas
        .args(["-O2", "-fPIC", "-c"])
        .arg(format!("-I{}", include.display()))
        .arg(format!("-I{}", cblas.join("include").display()))
        .args(&cblas_sources)
        .current_dir(&cblas_dir);
    run(
        &mut compile_cblas,
        "compiling Reference-LAPACK CBLAS wrappers",
    );
    let mut cblas_objects = cblas_sources
        .iter()
        .map(|source| {
            cblas_dir
                .join(source.file_stem().unwrap())
                .with_extension("o")
        })
        .collect::<Vec<_>>();
    let mut compile_cblas_fortran = Command::new(&fc);
    compile_cblas_fortran
        .args(["-O2", "-fPIC", "-c"])
        .args(&cblas_fortran_sources)
        .current_dir(&cblas_fortran_dir);
    run(
        &mut compile_cblas_fortran,
        "compiling Reference-LAPACK CBLAS Fortran wrappers",
    );
    cblas_objects.extend(cblas_fortran_sources.iter().map(|source| {
        cblas_fortran_dir
            .join(source.file_stem().unwrap())
            .with_extension("o")
    }));
    let reference_cblas = out.join("libreferencecblas.a");
    archive(
        &env::var("AR").unwrap_or_else(|_| "ar".into()),
        &reference_cblas,
        &cblas_objects,
    );

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=referencecblas");
    if env::var_os("CARGO_FEATURE_REFERENCE_LAPACK").is_some() {
        build_reference_lapack(&root, &vendor, &out, &fc);
    }
    println!("cargo:rustc-link-lib=static=referenceblas");
    if let Ok(output) = Command::new(&fc)
        .arg(
            if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
                "-print-file-name=libgfortran.dylib"
            } else {
                "-print-file-name=libgfortran.so"
            },
        )
        .output()
    {
        if output.status.success() {
            let path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
            if path.exists() {
                if let Some(directory) = path.parent() {
                    println!("cargo:rustc-link-search=native={}", directory.display());
                }
            }
        }
    }
    println!("cargo:rustc-link-lib=dylib=gfortran");
}

fn main() {
    if env::var_os("CARGO_FEATURE_REFERENCE_BLAS").is_some() {
        build_reference();
    }
}
