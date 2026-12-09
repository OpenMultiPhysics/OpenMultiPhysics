//! Run-time search paths of the `omp-fmu` shared library.
//!
//! The library links the C bridge of `omp` (`libomp_chrono`, `libomp_cantera`) and through it Chrono. `omp`'s build
//! script reports where they are (`cargo:bridge_dir`, `cargo:chrono_lib_dir`, available here as `DEP_OMP_BRIDGE_*`
//! because `omp` declares `links = "omp_bridge"`), and only the executables of the `omp` package get an rpath from it, so
//! this build script adds the same directories for this library, plus `$ORIGIN` / `@loader_path` for an exported FMU
//! (`binaries/<platform>/` holds the library together with the shared libraries it needs, see `FmuOptions::bundle`).
//! `OMP_BRIDGE_DIR` / `OMP_CHRONO_DIR` override the reported directories.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=OMP_BRIDGE_DIR");
    println!("cargo:rerun-if-env-changed=OMP_CHRONO_DIR");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=WBM_NO_MKL");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "windows" {
        // An importer loads the library from `binaries/win64/` with the default DLL search order, which does not contain
        // the folder of the library, so the DLLs next to it (Chrono, the bridges, MKL ...) would not be found. Every
        // non-system DLL the library imports is therefore delay-loaded, and `src/winload.rs` puts the folder of the
        // library on PATH when the library is loaded, which is before the first call into a delay-loaded DLL.
        let mut dlls = vec!["omp_chrono.dll".to_string(), "omp_cantera.dll".to_string()];
        dlls.extend(mkl_rt_dll());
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

/// File name of the MKL runtime DLL the `wbm` crate links through `mkl_rt.lib` (`mkl_rt.2.dll`; the number changes with
/// the MKL release), read from the import library, else found by scanning the MKL `bin` folders. `None` when wbm is
/// built without MKL (same conditions as `omp/build.rs`, which has the same function for the executables).
fn mkl_rt_dll() -> Option<String> {
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") || env::var("WBM_NO_MKL").is_ok() {
        return None;
    }
    let root = PathBuf::from(env::var("MKLROOT").ok()?);
    let lib = [root.join("lib/intel64"), root.join("lib"), root.join("lib/x64")].into_iter().map(|d| d.join("mkl_rt.lib")).find(|f| f.exists())?;
    if let Ok(bytes) = std::fs::read(&lib) {
        let lower: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
        let mut i = 0;
        while let Some(p) = lower[i..].windows(6).position(|w| w == b"mkl_rt") {
            let start = i + p;
            let mut end = start;
            while end < lower.len() && (lower[end].is_ascii_alphanumeric() || matches!(lower[end], b'.' | b'_' | b'-')) {
                end += 1;
            }
            let name = String::from_utf8_lossy(&lower[start..end]).to_string();
            if name.ends_with(".dll") {
                return Some(name);
            }
            i = end.max(start + 6);
        }
    }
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
    panic!("MKL import library {} found, but the name of its DLL (mkl_rt*.dll) could not be determined", lib.display());
}
