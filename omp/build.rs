//! Configures rpaths, Windows `/DELAYLOAD` directives, and the Windows `.ico` resource for `omp` binaries.
//!
//! The C++ Chrono/Cantera bridge itself is compiled by `omp-core/build.rs` (`links = "omp_bridge"`) and
//! exposes its directories via `DEP_OMP_BRIDGE_*`.

use std::env;
use std::path::{Path, PathBuf};

const LIB_SUBDIRS: [&str; 6] = ["omp", "chrono", "cantera", "mkl", "occt", "runtime"];

#[cfg(windows)]
fn embed_icon(manifest: &Path, out_dir: &Path, version: &str) {
    let ico = manifest.parent().expect("workspace root").join("assets/omp.ico");
    println!("cargo:rerun-if-changed=../assets/omp.ico");
    let ico = ico.display().to_string().replace('\\', "/");
    let ver = version;
    let mut nums: Vec<String> =
        ver.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
    nums.resize(4, "0".to_string());
    let v = nums[..4].join(",");
    let rc = format!(
        "1 ICON \"{ico}\"\n\
         1 VERSIONINFO\nFILEVERSION {v}\nPRODUCTVERSION {v}\nBEGIN\n BLOCK \"StringFileInfo\"\n BEGIN\n  BLOCK \"040904b0\"\n  BEGIN\n   \
         VALUE \"FileDescription\", \"OpenMultiPhysics\"\n   VALUE \"ProductName\", \"OpenMultiPhysics\"\n   VALUE \"FileVersion\", \"{ver}\"\n   VALUE \"ProductVersion\", \"{ver}\"\n  END\n END\n \
         BLOCK \"VarFileInfo\"\n BEGIN\n  VALUE \"Translation\", 0x0409, 1200\n END\nEND\n"
    );
    let rc_path = out_dir.join("omp.rc");
    std::fs::write(&rc_path, rc).expect("write omp.rc");
    if let Err(e) = embed_resource::compile_for(&rc_path, &["omp", "omp-cli"], embed_resource::NONE).manifest_required()
    {
        panic!(
            "embedding the application icon failed: {e} (rc.exe from the MSVC / Windows SDK environment is required)"
        );
    }
}

#[cfg(not(windows))]
fn embed_icon(_manifest: &Path, _out_dir: &Path, _version: &str) {}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    let bridge_dir = env::var("DEP_OMP_BRIDGE_BRIDGE_DIR").unwrap_or_default();
    let chrono_lib_dir = env::var("DEP_OMP_BRIDGE_CHRONO_LIB_DIR").unwrap_or_default();
    let cantera_lib_dir = env::var("DEP_OMP_BRIDGE_CANTERA_LIB_DIR").unwrap_or_default();
    let version =
        env::var("DEP_OMP_BRIDGE_VERSION").unwrap_or_else(|_| env::var("CARGO_PKG_VERSION").unwrap_or_default());

    if target_os != "windows" {
        let rel = if target_os == "macos" { "@executable_path" } else { "$ORIGIN" };
        for sub in LIB_SUBDIRS {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{rel}/lib/{sub}");
        }
        if target_os == "macos" {
            println!("cargo:rustc-link-arg-bins=-Wl,-headerpad_max_install_names");
        }
        for dir in [&bridge_dir, &chrono_lib_dir] {
            if !dir.is_empty() {
                println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
            }
        }
        if target_os == "linux" && !cantera_lib_dir.is_empty() {
            println!("cargo:rustc-link-arg=-Wl,-rpath-link,{cantera_lib_dir}");
        }
    } else {
        let mut dlls = vec!["omp_chrono.dll".to_string(), "omp_cantera.dll".to_string()];
        if let Ok(mkl) = env::var("DEP_OMP_BRIDGE_MKL_RT_DLL")
            && !mkl.is_empty()
        {
            dlls.push(mkl);
        }
        for d in &dlls {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{d}");
        }
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
        // MSVC defaults to a 1 MiB main-thread stack (vs. 8 MiB on macOS/Linux), which overflows
        // during GUI startup when constructing OmpApp + SolidCraft's embedded editor state.
        println!("cargo:rustc-link-arg-bins=/STACK:16777216");
        if env::var_os("CARGO_FEATURE_GUI").is_some() {
            embed_icon(&manifest, &out_dir, &version);
        }
    }
}
