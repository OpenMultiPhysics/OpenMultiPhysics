//! Run-time search paths of the `omp-fmu` shared library.
//!
//! The library links the C bridge of `omp` (`libomp_chrono`, `libomp_cantera`) and through it Chrono. `omp`'s build
//! script reports where they are (`cargo:bridge_dir`, `cargo:chrono_lib_dir`, `cargo:mkl_rt_dll`, available here as
//! `DEP_OMP_BRIDGE_*` because `omp` declares `links = "omp_bridge"`), and only the executables of the `omp` package get
//! an rpath from it, so this build script adds the same directories for this library, plus `$ORIGIN` / `@loader_path`
//! for an exported FMU (`binaries/<platform>/` holds the library together with the shared libraries it needs, see
//! `FmuOptions::bundle`). `OMP_BRIDGE_DIR` / `OMP_CHRONO_DIR` override the reported directories.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=OMP_BRIDGE_DIR");
    println!("cargo:rerun-if-env-changed=OMP_CHRONO_DIR");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=WBM_NO_MKL");
    println!("cargo:rerun-if-env-changed=OMP_NO_MKL");
    println!("cargo:rerun-if-env-changed=OMP_SPARSE_NO_MKL");
    for old in ["OMP_SPARSE_NO_MKL", "WBM_NO_MKL"] {
        if env::var_os(old).is_some() {
            println!("cargo:warning={old} is an old name and its value is ignored; use OMP_NO_MKL");
        }
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "windows" {
        // An importer loads the library from `binaries/win64/` with the default DLL search order, which does not contain
        // the folder of the library, so the DLLs next to it (Chrono, the bridges, MKL ...) would not be found. Every
        // non-system DLL the library imports is therefore delay-loaded, and `src/winload.rs` puts the folder of the
        // library on PATH when the library is loaded, which is before the first call into a delay-loaded DLL.
        let mut dlls = vec!["omp_chrono.dll".to_string(), "omp_cantera.dll".to_string()];
        let mkl_dll = env::var("DEP_OMP_BRIDGE_MKL_RT_DLL").ok().filter(|s| !s.is_empty()).or_else(fallback_mkl_rt_dll);
        dlls.extend(mkl_dll);
        for d in &dlls {
            println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:{d}");
        }
        println!("cargo:rustc-link-arg-cdylib=delayimp.lib");
        return;
    }
    let rel = if os == "macos" { "@loader_path" } else { "$ORIGIN" };
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rel}");
    if os == "macos" {
        // room in the Mach-O header for scripts/package.sh to rewrite the rpaths with install_name_tool
        println!("cargo:rustc-link-arg-cdylib=-Wl,-headerpad_max_install_names");
    }
    let mut dirs: Vec<PathBuf> = vec![];
    for key in ["OMP_BRIDGE_DIR", "DEP_OMP_BRIDGE_BRIDGE_DIR", "DEP_OMP_BRIDGE_CHRONO_LIB_DIR"] {
        if let Ok(d) = env::var(key)
            && !d.is_empty()
        {
            dirs.push(PathBuf::from(d));
        }
    }
    if let Ok(d) = env::var("OMP_CHRONO_DIR")
        && !d.is_empty()
    {
        dirs.push(PathBuf::from(d).join("lib"));
    }
    for d in dirs {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", d.display());
    }
}

/// The switch that builds without oneMKL: `OMP_NO_MKL` (the old names `OMP_SPARSE_NO_MKL` and `WBM_NO_MKL` are ignored
/// with a build warning; they still trigger a rebuild when they change).
fn no_mkl() -> bool {
    env::var_os("OMP_NO_MKL").is_some()
}

/// Fallback when `DEP_OMP_BRIDGE_MKL_RT_DLL` is unset: look for `mkl_rt*.dll` under `MKLROOT`.
fn fallback_mkl_rt_dll() -> Option<String> {
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") || no_mkl() {
        return None;
    }
    let root = PathBuf::from(env::var("MKLROOT").ok()?);
    for d in ["bin", "bin/intel64", "redist/intel64"] {
        if let Ok(rd) = std::fs::read_dir(root.join(d)) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                if n.starts_with("mkl_rt") && n.ends_with(".dll") {
                    return Some(n);
                }
            }
        }
    }
    None
}
