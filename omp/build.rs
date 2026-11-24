//! Builds the C++ bridge (`bridge/`) against a Project Chrono build tree with CMake and
//! links it into the Rust crate.
//!
//! Chrono location: `OMP_CHRONO_DIR` (a Chrono build or install directory that contains
//! `cmake/ChronoConfig.cmake` or `lib/cmake/Chrono/ChronoConfig.cmake`), defaulting to
//! `<workspace>/build/chrono`, which `scripts/build_chrono.sh` produces.
//!
//! Optional Cantera: `OMP_CANTERA_DIR` (see below). `OMP_REQUIRE_CANTERA=1` (set by CI for the release packages) turns a
//! missing or non-linking Cantera into a build error instead of a stub `omp_cantera` library.
//!
//! Portable packages (`scripts/package.sh`) keep their shared libraries below `lib/<group>/`, so the executables get
//! one relative rpath per group (Linux, macOS). Windows has no rpath: the executables delay-load the non-system DLLs
//! they import directly (`/DELAYLOAD`) and `omp::platform::init()` puts `lib/<group>` on `PATH` before the first call.
//! The Windows executables also carry the application icon (`assets/omp.ico`) as a resource.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Library groups below `lib/` of a package (keep in sync with `omp/src/platform.rs` and `scripts/package.sh`).
const LIB_SUBDIRS: [&str; 6] = ["omp", "chrono", "cantera", "mkl", "occt", "runtime"];

fn env_flag(name: &str) -> bool {
    env::var(name).is_ok_and(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "off" | "no"))
}

/// File name of the MKL runtime DLL the `wbm` crate links through `mkl_rt.lib` (conda-forge: `mkl_rt.2.dll`, oneAPI:
/// `mkl_rt.2.dll` ...; the number changes with the MKL release). Same conditions as `wbm/build.rs`; `None` when wbm
/// is built without MKL. Read from the import library itself, else found by scanning the MKL `bin` folders.
fn mkl_rt_dll() -> Option<String> {
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") || env::var("WBM_NO_MKL").is_ok() {
        return None;
    }
    let root = PathBuf::from(env::var("MKLROOT").ok()?);
    let lib = [root.join("lib/intel64"), root.join("lib"), root.join("lib/x64")].into_iter().map(|d| d.join("mkl_rt.lib")).find(|f| f.exists())?;
    // the import library holds the DLL name as an ASCII string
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

/// Windows: embeds `assets/omp.ico` (taskbar, Explorer, Alt-Tab) and version information into `omp.exe`.
#[cfg(windows)]
fn embed_icon(manifest: &Path, out_dir: &Path) {
    let ico = manifest.join("assets/omp.ico");
    println!("cargo:rerun-if-changed=assets/omp.ico");
    // the icon path is absolute: rc.exe does not resolve it against the script's folder
    let ico = ico.display().to_string().replace('\\', "/");
    let ver = env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let mut nums: Vec<String> = ver.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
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
    // only omp.exe: the console tools keep a plain executable
    if let Err(e) = embed_resource::compile_for(&rc_path, &["omp"], embed_resource::NONE).manifest_required() {
        panic!("embedding the application icon failed: {e} (rc.exe from the MSVC / Windows SDK environment is required)");
    }
}

#[cfg(not(windows))]
fn embed_icon(_manifest: &Path, _out_dir: &Path) {}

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
    println!("cargo:rerun-if-env-changed=OMP_REQUIRE_CANTERA");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=WBM_NO_MKL");
    let require_cantera = env_flag("OMP_REQUIRE_CANTERA");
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
    // The build script must run again when Cantera appears, changes or vanishes: the path is usually the same
    // (build/cantera) while a restored build cache still holds the stub library from a run without it.
    if let Some(d) = &cantera_dir {
        for f in ["conda-meta", "include/cantera/base/ct_defs.h", "Library/include/cantera/base/ct_defs.h", "lib", "Library/lib"] {
            if d.join(f).exists() {
                println!("cargo:rerun-if-changed={}", d.join(f).display());
            }
        }
    }
    if require_cantera && cantera_dir.is_none() {
        panic!("\n\nOMP_REQUIRE_CANTERA is set, but no Cantera was found (OMP_CANTERA_DIR / build/cantera: run scripts/fetch_cantera.sh).\n\n");
    }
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
    // always passed (empty without Cantera): a value cached in CMakeCache.txt by an earlier run must not survive
    conf.arg(format!("-DOMP_CANTERA_DIR={}", cantera_dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default()));
    conf.arg(format!("-DOMP_REQUIRE_CANTERA={}", if require_cantera { "ON" } else { "OFF" }));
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

    // Is Cantera really linked into omp_cantera? (CMake clears OMP_CANTERA_LIB when its link check fails)
    let cache = std::fs::read_to_string(out.join("CMakeCache.txt")).unwrap_or_default();
    let ct_lib = cache.lines().find_map(|l| l.strip_prefix("OMP_CANTERA_LIB:")).and_then(|l| l.split_once('=')).map(|(_, v)| v.trim().to_string());
    let ct_linked = ct_lib.as_ref().is_some_and(|v| !v.is_empty() && !v.ends_with("NOTFOUND"));
    if ct_linked {
        // nothing to report (scripts/package.sh and `omp-cli info --require-cantera` check the result again)
    } else if require_cantera {
        panic!("\n\nOMP_REQUIRE_CANTERA is set, but omp_cantera was built WITHOUT Cantera (stub library); see the CMake output above.\n\n");
    } else {
        println!("cargo:warning=omp_cantera: built WITHOUT Cantera (stub library): gas dynamics / chemistry use the built-in model only");
    }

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
        // relative rpaths so a portable package (binary + lib/<group>/ next to it) runs from anywhere
        // (scripts/package.sh rewrites them for the macOS app bundle, whose executable sits three levels deeper)
        let rel = if target_os == "macos" { "@executable_path" } else { "$ORIGIN" };
        for sub in LIB_SUBDIRS {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{rel}/lib/{sub}");
        }
        if target_os == "macos" {
            // room in the Mach-O header for scripts/package.sh to rewrite the rpaths with install_name_tool
            println!("cargo:rustc-link-arg-bins=-Wl,-headerpad_max_install_names");
        }
        for dir in [out.clone(), chrono_dir.join("lib")] {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
        // prebuilt Cantera (conda-forge): omp_cantera needs its newer libstdc++ and shared dependencies when the
        // executable is linked (their symbols are only resolved at link time through the library search path)
        if target_os == "linux"
            && let Some(d) = cantera_dir.as_ref().filter(|d| d.join("conda-meta").is_dir()) {
                println!("cargo:rustc-link-arg=-Wl,-rpath-link,{}", d.join("lib").display());
            }
    }
    if target_os == "windows" {
        // Windows resolves import-time DLLs only in the executable's folder, the system folders and PATH, but a
        // package keeps its DLLs in lib/<group>/. Every non-system DLL the executables import directly is therefore
        // delay-loaded; omp::platform::init() (first statement of main) puts lib/<group> on PATH and loads them.
        let mut dlls = vec!["omp_chrono.dll".to_string(), "omp_cantera.dll".to_string()];
        dlls.extend(mkl_rt_dll()); // the MKL runtime the wbm crate links (mkl_rt)
        for d in &dlls {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{d}");
        }
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
        println!("cargo:rustc-env=OMP_DELAYLOAD_DLLS={}", dlls.join(";"));
        embed_icon(&manifest, &out_dir);
    }
}
