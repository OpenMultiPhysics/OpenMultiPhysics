//! Builds the C++ bridge (`bridge/`) against a Project Chrono build tree with CMake and
//! links it into the Rust crate.
//!
//! Chrono location: `OMP_CHRONO_DIR` (a Chrono build or install directory that contains
//! `cmake/ChronoConfig.cmake` or `lib/cmake/Chrono/ChronoConfig.cmake`), defaulting to
//! `<workspace>/build/chrono`, which `scripts/build_chrono.sh` produces.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_config(dir: &Path) -> Option<PathBuf> {
    ["cmake", "lib/cmake/Chrono", "lib/cmake/chrono", "share/chrono/cmake"]
        .iter()
        .map(|s| dir.join(s))
        .find(|p| p.join("ChronoConfig.cmake").exists())
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.parent().unwrap().to_path_buf();
    println!("cargo:rerun-if-env-changed=OMP_CHRONO_DIR");
    println!("cargo:rerun-if-env-changed=OMP_OCC_DIR");
    println!("cargo:rerun-if-env-changed=OMP_CANTERA_DIR");
    for f in ["bridge/omp_cantera.cpp", "../cantera/data/gri30.yaml", "../cantera/data/h2o2.yaml", "bridge/omp_chrono.cpp", "bridge/omp_vehicle.cpp", "bridge/omp_cad.cpp", "bridge/omp_peri.cpp", "bridge/omp_accel.cpp", "bridge/omp_internal.h", "bridge/omp_chrono.h", "bridge/CMakeLists.txt"] {
        println!("cargo:rerun-if-changed={f}");
    }
    let chrono_dir = env::var("OMP_CHRONO_DIR").map(PathBuf::from).unwrap_or_else(|_| root.join("build/chrono"));
    let Some(cfg) = find_config(&chrono_dir) else {
        panic!(
            "\n\nProject Chrono was not found in {}.\nBuild it first with `scripts/build_chrono.sh` (Chrono::Core + Chrono::Modal),\nor point OMP_CHRONO_DIR at an existing Chrono build/install directory.\n\n",
            chrono_dir.display()
        );
    };
    // Ensure include directories referenced by exported Chrono targets exist so CMake imported target validation never fails
    for d in [
        "include/chrono",
        "include/chrono_modal",
        "include/chrono_vehicle",
        "include/chrono_models/vehicle",
        "include/chrono_peridynamics",
        "include/chrono_pardisomkl",
        "include/chrono_multicore",
    ] {
        let _ = std::fs::create_dir_all(chrono_dir.join(d));
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let out = out_dir.join("bridge");

    // Cantera (optional): install prefix from OMP_CANTERA_DIR or build/cantera, which holds either the prebuilt
    // conda-forge package (scripts/fetch_cantera.sh; Windows: headers and libs below Library/) or a from-source
    // build (scripts/build_cantera.sh). bridge/CMakeLists.txt resolves the Library/ layout itself.
    let has_cantera = |d: &PathBuf| d.join("include/cantera").is_dir() || d.join("Library/include/cantera").is_dir();
    let cantera_dir = env::var("OMP_CANTERA_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| Some(root.join("build/cantera")).filter(|d| has_cantera(d)));
    // mechanism files: the prefix's data directory, else the cantera submodule's
    let cantera_data = cantera_dir
        .iter()
        .flat_map(|d| [d.join("share/cantera/data"), d.join("../share/cantera/data")])
        .chain(std::iter::once(root.join("cantera/data")))
        .find(|p| p.is_dir());
    println!(
        "cargo:rustc-env=OMP_CANTERA_DATA_DIR={}",
        cantera_data.as_ref().map(|p| p.display().to_string()).unwrap_or_default()
    );
    // mechanisms embedded into the binary (empty when neither the prefix nor the submodule has them)
    for name in ["gri30.yaml", "h2o2.yaml"] {
        let dst = out_dir.join(name);
        let src = cantera_data.iter().map(|d| d.join(name)).chain(std::iter::once(root.join("cantera/data").join(name))).find(|p| p.is_file());
        if let Some(src) = &src {
            println!("cargo:rerun-if-changed={}", src.display());
        }
        if src.is_none() || std::fs::copy(src.as_ref().unwrap(), &dst).is_err() {
            let _ = std::fs::write(&dst, "");
        }
    }
    let mut conf = Command::new("cmake");
    conf.arg("-S").arg(manifest.join("bridge")).arg("-B").arg(&out);
    conf.arg(format!("-DChrono_DIR={}", cfg.display()));
    conf.arg(format!("-DCMAKE_PREFIX_PATH={}", chrono_dir.display()));
    conf.arg("-DCMAKE_BUILD_TYPE=Release");
    if let Ok(tc) = env::var("CMAKE_TOOLCHAIN_FILE") {
        conf.arg(format!("-DCMAKE_TOOLCHAIN_FILE={tc}"));
    }
    if let Some(d) = &cantera_dir {
        conf.arg(format!("-DOMP_CANTERA_DIR={}", d.display()));
    }
    // optional OpenCASCADE (CAD import): OMP_OCC_DIR=<occt>/lib/cmake/opencascade
    if let Ok(d) = env::var("OMP_OCC_DIR") {
        conf.arg(format!("-DOpenCASCADE_DIR={d}"));
    }
    // Chrono built with OpenMP (Chrono::Multicore): its CMake config looks for OpenMP again. Apple
    // clang has no bundled OpenMP runtime, so point CMake at Homebrew's libomp.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let libomp = env::var("OMP_LIBOMP_DIR").map(PathBuf::from).ok().or_else(|| {
            let out = Command::new("brew").args(["--prefix", "libomp"]).output().ok()?;
            Some(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim().to_string()))
        });
        if let Some(d) = libomp.filter(|d| d.join("lib/libomp.dylib").exists()) {
            let inc = d.join("include");
            conf.arg(format!("-DOpenMP_ROOT={}", d.display()));
            conf.arg(format!("-DOpenMP_CXX_FLAGS=-Xclang -fopenmp -I{}", inc.display()));
            conf.arg("-DOpenMP_CXX_LIB_NAMES=omp");
            conf.arg(format!("-DOpenMP_omp_LIBRARY={}", d.join("lib/libomp.dylib").display()));
        }
    }
    println!("cargo:rerun-if-env-changed=OMP_LIBOMP_DIR");
    let spectra_cmake = chrono_dir.join("share/spectra/cmake");
    if spectra_cmake.exists() {
        conf.arg(format!("-Dspectra_DIR={}", spectra_cmake.display()));
    }
    let spectra_include = chrono_dir.join("include");
    if spectra_include.join("Spectra").exists() {
        conf.arg(format!("-Dspectra_INCLUDE_DIR={}", spectra_include.display()));
    }
    if Command::new("ninja").arg("--version").output().is_ok() && !out.join("CMakeCache.txt").exists() {
        conf.arg("-G").arg("Ninja");
    }
    let st = conf.status().expect("failed to run cmake (is it installed?)");
    assert!(st.success(), "configuring the Chrono bridge failed");
    let st = Command::new("cmake").arg("--build").arg(&out).arg("--config").arg("Release").status().expect("cmake --build");
    assert!(st.success(), "building the Chrono bridge failed");

    let data_dir = if chrono_dir.join("data").is_dir() {
        chrono_dir.join("data")
    } else if chrono_dir.join("share/chrono/data").is_dir() {
        chrono_dir.join("share/chrono/data")
    } else {
        root.join("chrono/data")
    };
    println!("cargo:rustc-env=OMP_CHRONO_DATA={}", data_dir.display());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", out.join("Release").display());
    println!("cargo:rustc-link-lib=dylib=omp_chrono");
    println!("cargo:rustc-link-lib=dylib=omp_cantera");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        // relative rpaths so a portable package (binary + lib/ next to it) runs from anywhere
        let rel = if target_os == "macos" { "@executable_path" } else { "$ORIGIN" };
        println!("cargo:rustc-link-arg=-Wl,-rpath,{rel}/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{rel}");
        for dir in [out.clone(), chrono_dir.join("lib")] {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
        // prebuilt Cantera (conda-forge): omp_cantera needs its newer libstdc++ and shared dependencies when the
        // executable is linked (their symbols are only resolved at link time through the library search path)
        if target_os == "linux" {
            if let Some(d) = cantera_dir.as_ref().filter(|d| d.join("conda-meta").is_dir()) {
                println!("cargo:rustc-link-arg=-Wl,-rpath-link,{}", d.join("lib").display());
            }
        }
    }
}
