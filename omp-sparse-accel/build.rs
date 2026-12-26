//! Native sparse/dense linear-algebra backends shared across `omp-core` and `wbm`:
//! * macOS: Apple Accelerate (`native/accel.c`, sparse Cholesky/LDLᵀ/LU/QR + BLAS-3/LAPACK), always;
//! * x86_64 Linux / Windows with Intel oneMKL (`MKLROOT` set, unless `OMP_NO_MKL`):
//!   dynamic `mkl_rt` (Pardiso real SPD/indefinite/unsymmetric + complex symmetric mtype 6, BLAS-3, LAPACK).
//!
//! When neither native backend is available, callers transparently fall back to pure-Rust `faer`.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(omp_sparse_accelerate)");
    println!("cargo::rustc-check-cfg=cfg(omp_sparse_mkl)");
    println!("cargo:rerun-if-changed=native/accel.c");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=OMP_NO_MKL");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rerun-if-env-changed=OMP_SPARSE_NO_MKL");
    println!("cargo:rerun-if-env-changed=WBM_NO_MKL");
    for old in ["OMP_SPARSE_NO_MKL", "WBM_NO_MKL"] {
        if env::var_os(old).is_some() {
            println!("cargo:warning={old} is an old name and its value is ignored; use OMP_NO_MKL");
        }
    }

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if os == "macos" {
        let mut build = cc::Build::new();
        build.file("native/accel.c").flag("-O2");
        let compiler = build.get_compiler();
        build.compile("omp_sparse_accel_native");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        // Apple Accelerate's SparseFactor headers emit __builtin_available(...) checks that reference
        // ___isPlatformVersionAtLeast when MACOSX_DEPLOYMENT_TARGET is below the SDK version. Because
        // rustc links with -nodefaultlibs, explicitly link clang's runtime archive on macOS.
        if let Ok(out) = std::process::Command::new(compiler.path()).arg("--print-resource-dir").output()
            && out.status.success()
        {
            let dir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib/darwin");
            if dir.join("libclang_rt.osx.a").is_file() {
                println!("cargo:rustc-link-search=native={}", dir.display());
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
        println!("cargo:rustc-cfg=omp_sparse_accelerate");
    }

    let mkl_disabled = env::var_os("OMP_NO_MKL").is_some();
    // The pure-Rust faer backend is the designed fallback, but on x86_64 Linux / Windows a missing
    // MKLROOT is the usual reason for landing on it, so say so once (macOS uses Accelerate by design).
    if arch == "x86_64" && (os == "linux" || os == "windows") && !mkl_disabled && env::var_os("MKLROOT").is_none() {
        println!(
            "cargo:warning=omp-sparse-accel: MKLROOT is not set, so the pure-Rust faer sparse/dense backend is \
             built (slower direct solves on large models); to use Intel oneMKL Pardiso, install oneMKL, set \
             MKLROOT to its root (for example by sourcing setvars) and rebuild; set OMP_NO_MKL=1 to \
             silence this message"
        );
    }
    if arch == "x86_64"
        && !mkl_disabled
        && let Ok(root) = env::var("MKLROOT")
    {
        let root = PathBuf::from(root);
        let dirs = [root.join("lib/intel64"), root.join("lib"), root.join("lib/x64")];
        let lib = if os == "windows" { "mkl_rt.lib" } else { "libmkl_rt.so" };
        if let Some(d) = dirs.iter().find(|d| d.join(lib).exists() || d.join("libmkl_rt.so.2").exists()) {
            println!("cargo:rustc-link-search=native={}", d.display());
            println!("cargo:rustc-link-lib=dylib=mkl_rt");
            println!("cargo:rustc-cfg=omp_sparse_mkl");
        } else {
            println!(
                "cargo:warning=MKLROOT is set but mkl_rt was not found: MKL Pardiso disabled in omp-sparse-accel"
            );
        }
    }
}
