//! Native sparse solvers of the hybrid FE–WB method:
//! * macOS: Apple Accelerate (sparse LDLᵀ, `native/accel.c`), always;
//! * x86_64 Linux / Windows with Intel oneMKL (`MKLROOT` set, unless `WBM_NO_MKL`): MKL Pardiso
//!   (complex symmetric), linked dynamically through the single dynamic library `mkl_rt`.
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(wbm_accelerate)");
    println!("cargo::rustc-check-cfg=cfg(wbm_mkl)");
    println!("cargo:rerun-if-changed=native/accel.c");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=WBM_NO_MKL");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if os == "macos" {
        cc::Build::new().file("native/accel.c").flag("-O2").compile("wbm_accel");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-cfg=wbm_accelerate");
    }
    if arch == "x86_64" && env::var("WBM_NO_MKL").is_err() {
        if let Ok(root) = env::var("MKLROOT") {
            let root = PathBuf::from(root);
            let dirs = [root.join("lib/intel64"), root.join("lib"), root.join("lib/x64")];
            let lib = if os == "windows" { "mkl_rt.lib" } else { "libmkl_rt.so" };
            if let Some(d) = dirs.iter().find(|d| d.join(lib).exists() || d.join("libmkl_rt.so.2").exists()) {
                println!("cargo:rustc-link-search=native={}", d.display());
                println!("cargo:rustc-link-lib=dylib=mkl_rt");
                println!("cargo:rustc-cfg=wbm_mkl");
            } else {
                println!("cargo:warning=MKLROOT is set but mkl_rt was not found: MKL Pardiso disabled for the FE–WB solver");
            }
        }
    }
}
