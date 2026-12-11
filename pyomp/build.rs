//! Link settings of the `pyomp._native` extension module.
//!
//! * macOS: the Python symbols are resolved when the interpreter loads the module (`maturin` does this too; a plain
//!   `cargo build -p pyomp` needs it).
//! * Linux / macOS: the module links the C bridge of `omp` (`libomp_chrono`, `libomp_cantera`) and through it Chrono.
//!   `omp`'s build script reports where they are (`DEP_OMP_BRIDGE_*`, `omp` declares `links = "omp_bridge"`); they become
//!   rpaths so a development build runs in place. A wheel keeps these libraries in `pyomp/libs/` next to the module
//!   (`$ORIGIN/libs`, `@loader_path/libs`), see `pyomp/README.md`; `scripts/repair_pyomp_wheel.py` puts them there and
//!   removes the build tree rpaths, so the wheel cannot run on libraries it does not carry. `OMP_BRIDGE_DIR` / `OMP_CHRONO_DIR` override the directories.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=OMP_BRIDGE_DIR");
    println!("cargo:rerun-if-env-changed=OMP_CHRONO_DIR");
    println!("cargo:rerun-if-changed=build.rs");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-undefined,dynamic_lookup");
        // room in the Mach-O header for scripts/repair_pyomp_wheel.py to replace the build tree rpaths
        println!("cargo:rustc-link-arg=-Wl,-headerpad_max_install_names");
        // Link Apple Clang's compiler-rt so ___isPlatformVersionAtLeast (emitted by @available checks in
        // Metal/AppKit dependencies) is resolved in the cdylib rather than left undefined under dynamic_lookup.
        if let Ok(out) = std::process::Command::new("clang").arg("--print-resource-dir").output()
            && out.status.success()
        {
            let dir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib/darwin");
            if dir.join("libclang_rt.osx.a").is_file() {
                println!("cargo:rustc-link-search=native={}", dir.display());
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
    }
    if os == "windows" {
        // the interpreter finds the DLLs through os.add_dll_directory (pyomp/__init__.py)
        return;
    }
    let rel = if os == "macos" { "@loader_path" } else { "$ORIGIN" };
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rel}/libs");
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
