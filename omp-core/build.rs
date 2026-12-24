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
//! The Windows executables also carry the application icon (`../assets/omp.ico`) as a resource.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn env_flag(name: &str) -> bool {
    env::var(name).is_ok_and(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "off" | "no"))
}

/// The switch that builds without oneMKL: `OMP_NO_MKL` (the old names `OMP_SPARSE_NO_MKL` and `WBM_NO_MKL` are ignored
/// with a build warning; they still trigger a rebuild when they change).
fn no_mkl() -> bool {
    env::var_os("OMP_NO_MKL").is_some()
}

/// File name of the MKL runtime DLL the `wbm` crate links through `mkl_rt.lib` (conda-forge: `mkl_rt.2.dll`, oneAPI:
/// `mkl_rt.2.dll` ...; the number changes with the MKL release). Same conditions as `wbm/build.rs`; `None` when wbm
/// is built without MKL. Read from the import library itself, else found by scanning the MKL `bin` folders.
fn mkl_rt_dll() -> Option<String> {
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") || no_mkl() {
        return None;
    }
    let root = PathBuf::from(env::var("MKLROOT").ok()?);
    let lib = [root.join("lib/intel64"), root.join("lib"), root.join("lib/x64")]
        .into_iter()
        .map(|d| d.join("mkl_rt.lib"))
        .find(|f| f.exists())?;
    // the import library holds the DLL name as an ASCII string
    if let Ok(bytes) = std::fs::read(&lib) {
        let lower: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
        let mut i = 0;
        while let Some(p) = lower[i..].windows(6).position(|w| w == b"mkl_rt") {
            let start = i + p;
            let mut end = start;
            while end < lower.len() && (lower[end].is_ascii_alphanumeric() || matches!(lower[end], b'.' | b'_' | b'-'))
            {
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

fn find_config(dir: &Path) -> Option<PathBuf> {
    ["cmake", "lib/cmake/Chrono", "lib/cmake/chrono", "share/chrono/cmake"]
        .iter()
        .map(|s| dir.join(s))
        .find(|p| p.join("ChronoConfig.cmake").exists())
}

/// Value of a `#define NAME value` line of a header (`None` when the file or the line is missing).
fn header_define(file: &Path, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    text.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        if it.next() != Some("#define") || it.next() != Some(name) {
            return None;
        }
        it.next().map(str::to_string)
    })
}

/// Resolved version of a crate from the workspace `Cargo.lock` (exact `X.Y.Z`).
fn lockfile_version(root: &Path, pkg: &str) -> Option<String> {
    let path = root.join("Cargo.lock");
    let text = std::fs::read_to_string(path).ok()?;
    let target = format!("name = \"{pkg}\"");
    let mut in_pkg = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line == "[[package]]" {
            in_pkg = false;
        } else if line == target {
            in_pkg = true;
        } else if in_pkg && let Some(rest) = line.strip_prefix("version = \"") {
            return rest.strip_suffix('"').filter(|v| !v.is_empty()).map(str::to_string);
        }
    }
    None
}

/// `[package].version` from a workspace crate manifest relative to the repository root.
fn crate_pkg_version(root: &Path, rel_manifest: &str) -> Option<String> {
    let path = root.join(rel_manifest);
    println!("cargo:rerun-if-changed=../{rel_manifest}");
    let text = std::fs::read_to_string(path).ok()?;
    let mut section = String::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line.to_string();
            continue;
        }
        if section == "[package]"
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == "version"
        {
            let q = v.split('"').nth(1)?;
            let ver = q.trim();
            return (!ver.is_empty()).then(|| ver.to_string());
        }
    }
    None
}

/// Versions of `lbm` (`[package].version`) and `cubecl` (`[dependencies].cubecl`) from `lbm/Cargo.toml`.
fn lbm_versions(root: &Path) -> (Option<String>, Option<String>) {
    let path = root.join("lbm/Cargo.toml");
    println!("cargo:rerun-if-changed=../lbm/Cargo.toml");
    let Ok(text) = std::fs::read_to_string(path) else {
        return (None, None);
    };
    let mut section = String::new();
    let mut lbm_ver = None;
    let mut cubecl_ver = None;
    let extract_quoted = |s: &str| -> Option<String> {
        let q = s.split('"').nth(1)?;
        let v = q.trim().trim_start_matches('=');
        (!v.is_empty()).then(|| v.to_string())
    };
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line.to_string();
            continue;
        }
        if section == "[package]"
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == "version"
        {
            lbm_ver = extract_quoted(v);
        } else if section == "[dependencies]"
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == "cubecl"
        {
            if let Some(idx) = v.find("version") {
                cubecl_ver = extract_quoted(&v[idx..]);
            } else if !v.contains("workspace") {
                cubecl_ver = extract_quoted(v);
            }
        }
    }
    (lbm_ver, cubecl_ver)
}

/// Intel oneMKL version from `$MKLROOT/include/mkl_version.h`, when the build links MKL (same conditions as `mkl_rt_dll`).
fn mkl_version() -> Option<String> {
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") || no_mkl() {
        return None;
    }
    let h = PathBuf::from(env::var("MKLROOT").ok()?).join("include/mkl_version.h");
    Some(format!(
        "{}.{}.{}",
        header_define(&h, "__INTEL_MKL__")?,
        header_define(&h, "__INTEL_MKL_MINOR__")?,
        header_define(&h, "__INTEL_MKL_UPDATE__")?
    ))
}

/// OpenCASCADE version from `Standard_Version.hxx` relative to `OMP_OCC_DIR`
/// (handles Windows OCCT `../inc`, vcpkg `../../include/opencascade`, Homebrew `../../../include/opencascade`,
/// and Debian/Ubuntu multiarch `../../../../include/opencascade`).
fn occt_version() -> Option<String> {
    let dir = PathBuf::from(env::var("OMP_OCC_DIR").ok()?);
    let h = [
        dir.join("../inc/Standard_Version.hxx"),
        dir.join("../../include/opencascade/Standard_Version.hxx"),
        dir.join("../../../include/opencascade/Standard_Version.hxx"),
        dir.join("../../../../include/opencascade/Standard_Version.hxx"),
        PathBuf::from("/usr/include/opencascade/Standard_Version.hxx"),
    ]
    .into_iter()
    .find(|p| p.is_file())?;
    Some(format!(
        "{}.{}.{}",
        header_define(&h, "OCC_VERSION_MAJOR")?,
        header_define(&h, "OCC_VERSION_MINOR")?,
        header_define(&h, "OCC_VERSION_MAINTENANCE")?
    ))
}

/// Label of the Chrono source the library is built from: the branch of the `chrono/` submodule (`develop`), or the tag
/// or short commit of a detached checkout. `None` without git. Only the name is kept (no commit), so a new Chrono
/// commit on the same branch does not rebuild the omp crate.
fn chrono_ref(root: &Path) -> Option<String> {
    let dir = root.join("chrono");
    let git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git").arg("-C").arg(&dir).args(args).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string()).filter(|s| !s.is_empty())
    };
    if let Some(p) = git(&["rev-parse", "--git-path", "HEAD"]) {
        let full = dir.join(p);
        if full.exists() {
            println!("cargo:rerun-if-changed={}", full.display());
        }
    }
    match git(&["rev-parse", "--abbrev-ref", "HEAD"])?.as_str() {
        "HEAD" => git(&["describe", "--tags", "--exact-match"]).or_else(|| git(&["rev-parse", "--short", "HEAD"])),
        branch => Some(branch.to_string()),
    }
}

/// Version of the application, shown in the app and the CLI and used for the packages. It follows the git tags:
/// the newest `vX.Y.Z` tag, written `X.Y.Z-rolling` on the `rolling` tag and on every commit that has no version tag
/// of its own (the rolling build), and plain `X.Y.Z` on a version tag. `OMP_VERSION` overrides it; without git the
/// crate version is used. Keep in sync with the version lines of `scripts/package.sh`.
fn omp_version(manifest: &Path, watch_git: bool) -> String {
    println!("cargo:rerun-if-env-changed=OMP_VERSION");
    if let Some(v) =
        env::var("OMP_VERSION").ok().map(|v| v.trim().trim_start_matches('v').to_string()).filter(|v| !v.is_empty())
    {
        return v;
    }
    let git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git").arg("-C").arg(manifest).args(args).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    if watch_git {
        // rebuild when HEAD or the tags move (the file paths differ in a worktree, so ask git).
        // Only watch paths that exist: a missing path like `packed-refs` in a fresh clone causes Cargo to treat the build script as permanently dirty.
        for p in ["HEAD", "packed-refs", "refs/tags"] {
            if let Some(path) = git(&["rev-parse", "--git-path", p]) {
                let full = manifest.join(path);
                if full.exists() {
                    println!("cargo:rerun-if-changed={}", full.display());
                }
            }
        }
    }
    let tags_at_head = |pattern: &str| -> Vec<String> {
        git(&["tag", "--points-at", "HEAD", "--list", pattern, "--sort=-v:refname"])
            .map(|s| s.lines().map(str::to_string).collect())
            .unwrap_or_default()
    };
    let latest = git(&["tag", "--list", "v[0-9]*", "--sort=-v:refname"])
        .and_then(|s| s.lines().next().map(|t| t.trim_start_matches('v').to_string()));
    // a commit on the rolling tag is a rolling build even when it also carries a version tag
    let release_here = if tags_at_head("rolling").is_empty() {
        tags_at_head("v[0-9]*").first().map(|t| t.trim_start_matches('v').to_string())
    } else {
        None
    };
    match (release_here, latest) {
        (Some(v), _) => v,
        (None, Some(latest)) => format!("{latest}-rolling"),
        (None, None) => env::var("CARGO_PKG_VERSION").unwrap_or_default(),
    }
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.parent().unwrap().to_path_buf();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // A build for distribution (the dist profile of the packages and CI, or OMP_PACKAGE=1) must not embed the data folders
    // of this machine as run-time fallbacks: packages find their data next to the executable. Local release builds keep
    // the fallbacks. OUT_DIR is <target>/<profile>/build/<crate>-<hash>/out or <target>/<profile>/build/<crate>/<hash>/out.
    let profile_root =
        out_dir.ancestors().find(|p| p.file_name().is_some_and(|n| n == "build")).and_then(|p| p.parent());
    let profile_dir = profile_root.and_then(|p| p.file_name()).and_then(|n| n.to_str()).filter(|s| !s.is_empty()).map(str::to_string);
    // Share one CMake bridge build tree across omp, omp-fmu, pyomp, and tests: honor OMP_BRIDGE_DIR, else
    // <target>/<profile>/bridge (derived from OUT_DIR).
    println!("cargo:rerun-if-env-changed=OMP_BRIDGE_DIR");
    let out = env::var("OMP_BRIDGE_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| profile_root.map(|p| p.join("bridge")).unwrap_or_else(|| out_dir.join("bridge")));
    let package_build = env_flag("OMP_PACKAGE") || profile_dir.as_deref() == Some("dist");
    // Only watch `.git/*` and `../Cargo.lock` when packaging or running in CI so local commits and unrelated lockfile
    // edits do not force bridge CMake + full `omp` rebuilds.
    let watch_release_meta = package_build || env::var_os("CI").is_some();
    println!("cargo:rerun-if-env-changed=CI");
    let version = omp_version(&manifest, watch_release_meta);
    println!("cargo:rustc-env=OMP_VERSION={version}");
    let build_profile =
        profile_dir.unwrap_or_else(|| env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string()));
    let opt_level = env::var("OPT_LEVEL").unwrap_or_else(|_| "?".to_string());
    println!("cargo:rustc-env=OMP_BUILD_PROFILE={build_profile}");
    println!("cargo:rustc-env=OMP_CORE_OPT_LEVEL={opt_level}");
    println!("cargo:rustc-env=OMP_CHRONO_REF={}", chrono_ref(&root).unwrap_or_default());
    // versions of the other bundled libraries (empty when the build does not use them), see omp::versions
    if watch_release_meta {
        println!("cargo:rerun-if-changed=../Cargo.lock");
    }
    let (lbm_ver, cubecl_ver) = lbm_versions(&root);
    let mpm_ver = crate_pkg_version(&root, "mpm/Cargo.toml");
    let vbd_ver = crate_pkg_version(&root, "vbd/Cargo.toml");
    let gpu_ver = crate_pkg_version(&root, "omp-gpu/Cargo.toml");
    let cubecl_ver = lockfile_version(&root, "cubecl").or(cubecl_ver);
    let wgpu_ver = lockfile_version(&root, "wgpu");
    for (name, v) in [
        ("OMP_LBM_VERSION", lbm_ver),
        ("OMP_MPM_VERSION", mpm_ver),
        ("OMP_VBD_VERSION", vbd_ver),
        ("OMP_GPU_VERSION", gpu_ver),
        ("OMP_CUBECL_VERSION", cubecl_ver),
        ("OMP_WGPU_VERSION", wgpu_ver),
        ("OMP_MKL_VERSION", mkl_version()),
        ("OMP_OCCT_VERSION", occt_version()),
    ] {
        println!("cargo:rustc-env={name}={}", v.unwrap_or_default());
    }
    println!("cargo:rerun-if-env-changed=OMP_CHRONO_DIR");
    println!("cargo:rerun-if-env-changed=OMP_OCC_DIR");
    println!("cargo:rerun-if-env-changed=OMP_CANTERA_DIR");
    println!("cargo:rerun-if-env-changed=OMP_REQUIRE_CANTERA");
    println!("cargo:rerun-if-env-changed=OMP_PACKAGE");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=WBM_NO_MKL");
    println!("cargo:rerun-if-env-changed=OMP_NO_MKL");
    println!("cargo:rerun-if-env-changed=OMP_SPARSE_NO_MKL");
    for old in ["OMP_SPARSE_NO_MKL", "WBM_NO_MKL"] {
        if env::var_os(old).is_some() {
            println!("cargo:warning={old} is an old name and its value is ignored; use OMP_NO_MKL");
        }
    }
    let require_cantera = env_flag("OMP_REQUIRE_CANTERA");
    let bridge_src = root.join("omp/bridge");
    if let Ok(rd) = std::fs::read_dir(&bridge_src) {
        let mut files: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && (p.file_name().is_some_and(|n| n == "CMakeLists.txt")
                        || p.extension().is_some_and(|x| x == "cpp" || x == "h"))
            })
            .collect();
        files.sort();
        for f in files {
            println!("cargo:rerun-if-changed={}", f.display());
        }
    }
    println!("cargo:rerun-if-changed=../omp/bridge");
    for f in ["../cantera/data/gri30.yaml", "../cantera/data/h2o2.yaml"] {
        if manifest.join(f).exists() {
            println!("cargo:rerun-if-changed={f}");
        }
    }
    let chrono_dir = env::var("OMP_CHRONO_DIR").map(PathBuf::from).unwrap_or_else(|_| root.join("build/chrono"));
    let Some(cfg) = find_config(&chrono_dir) else {
        panic!(
            "\n\nProject Chrono was not found in {}.\nBuild it first with `scripts/build_chrono.sh` (Chrono::Core + Chrono::Modal),\nor point OMP_CHRONO_DIR at an existing Chrono build/install directory.\n\n",
            chrono_dir.display()
        );
    };
    // Trigger an incremental bridge rebuild whenever Chrono itself is rebuilt (prevents ABI mismatches / segfaults).
    for marker in [chrono_dir.join("BUILD_NOTE.md"), cfg.join("ChronoConfig.cmake")] {
        if marker.exists() {
            println!("cargo:rerun-if-changed={}", marker.display());
        }
    }
    // Ensure include directories referenced by exported Chrono targets exist so CMake imported target validation never fails
    for d in [
        "include/chrono",
        "include/chrono_modal",
        "include/chrono_vehicle",
        "include/chrono_models/vehicle",
        "include/chrono_peridynamics",
        "include/chrono_pardisomkl",
        "include/chrono_multicore",
        "include/chrono_fsi",
        "include/chrono_sensor",
        "include/chrono_fmi",
    ] {
        let _ = std::fs::create_dir_all(chrono_dir.join(d));
    }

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
        for f in [
            "conda-meta",
            "include/cantera/base/ct_defs.h",
            "Library/include/cantera/base/ct_defs.h",
            "lib",
            "Library/lib",
        ] {
            if d.join(f).exists() {
                println!("cargo:rerun-if-changed={}", d.join(f).display());
            }
        }
    }
    if require_cantera && cantera_dir.is_none() {
        panic!(
            "\n\nOMP_REQUIRE_CANTERA is set, but no Cantera was found (OMP_CANTERA_DIR / build/cantera: run scripts/fetch_cantera.sh).\n\n"
        );
    }
    // mechanism files: the prefix's data directory, else the cantera submodule's
    let cantera_data = cantera_dir
        .iter()
        .flat_map(|d| [d.join("share/cantera/data"), d.join("../share/cantera/data")])
        .chain(std::iter::once(root.join("cantera/data")))
        .find(|p| p.is_dir());
    println!(
        "cargo:rustc-env=OMP_CANTERA_DATA_DIR={}",
        cantera_data.as_ref().filter(|_| !package_build).map(|p| p.display().to_string()).unwrap_or_default()
    );
    // mechanisms embedded into the binary (empty when neither the prefix nor the submodule has them)
    for name in ["gri30.yaml", "h2o2.yaml"] {
        let dst = out_dir.join(name);
        let src = cantera_data
            .iter()
            .map(|d| d.join(name))
            .chain(std::iter::once(root.join("cantera/data").join(name)))
            .find(|p| p.is_file());
        if let Some(src) = &src {
            println!("cargo:rerun-if-changed={}", src.display());
        }
        // written only when the content differs, so a rerun of this script leaves the file (and the crate that
        // includes it) untouched
        let content = src.as_ref().and_then(|s| std::fs::read(s).ok()).unwrap_or_default();
        if std::fs::read(&dst).ok().as_deref() != Some(content.as_slice()) {
            let _ = std::fs::write(&dst, &content);
        }
    }
    let mut conf = Command::new("cmake");
    conf.arg("-S").arg(root.join("omp/bridge")).arg("-B").arg(&out);
    conf.arg(format!("-DChrono_DIR={}", cfg.display()));
    let mut prefix_paths = vec![chrono_dir.display().to_string()];
    if let Ok(existing) = env::var("CMAKE_PREFIX_PATH") {
        for p in env::split_paths(&existing) {
            if !p.as_os_str().is_empty() {
                prefix_paths.push(p.display().to_string());
            }
        }
    }
    // Chrono::FSI-TDPF links HDF5. On Linux and Windows, prebuilt Chrono packages record the build machine's
    // HDF5_DIR in ChronoConfig.cmake; point CMake at the Cantera conda environment's HDF5 (matching ABI) instead.
    // On macOS, Chrono uses Homebrew's hdf5, not the conda environment.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos")
        && env::var("HDF5_DIR").is_err()
        && env::var("HDF5_ROOT").is_err()
    {
        if let Some(d) = &cantera_dir {
            let hdf5_prefix = if d.join("Library").is_dir() { d.join("Library") } else { d.clone() };
            prefix_paths.push(hdf5_prefix.display().to_string());
            let hdf5_cfg =
                [hdf5_prefix.join("cmake"), hdf5_prefix.join("lib/cmake/hdf5"), hdf5_prefix.join("share/cmake/hdf5")]
                    .into_iter()
                    .find(|p| p.join("hdf5-config.cmake").exists() || p.join("HDF5Config.cmake").exists());
            if let Some(cfg_dir) = hdf5_cfg {
                conf.arg(format!("-DHDF5_DIR={}", cfg_dir.display()));
            } else if hdf5_prefix.join("include/H5Cpp.h").exists() {
                conf.arg(format!("-DHDF5_ROOT={}", hdf5_prefix.display()));
                conf.arg("-DHDF5_NO_FIND_PACKAGE_CONFIG_FILE=ON");
            }
        }
    }
    conf.arg(format!("-DCMAKE_PREFIX_PATH={}", prefix_paths.join(";")));
    conf.arg("-DCMAKE_BUILD_TYPE=Release");
    conf.arg("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON");
    if let Ok(tc) = env::var("CMAKE_TOOLCHAIN_FILE") {
        conf.arg(format!("-DCMAKE_TOOLCHAIN_FILE={tc}"));
    }
    // always passed (empty without Cantera): a value cached in CMakeCache.txt by an earlier run must not survive
    conf.arg(format!(
        "-DOMP_CANTERA_DIR={}",
        cantera_dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default()
    ));
    conf.arg(format!("-DOMP_REQUIRE_CANTERA={}", if require_cantera { "ON" } else { "OFF" }));
    if package_build {
        conf.arg("-DOMP_PACKAGE_BUILD=ON"); // no data folders of this machine in the libraries (bridge/CMakeLists.txt)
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
    // Configure only when the build directory is new or the arguments changed: the generated build system already
    // re-runs CMake by itself when bridge/CMakeLists.txt or a package configuration it read (Chrono, Cantera,
    // OpenCASCADE) changes, so `cmake --build` alone is enough otherwise.
    let stamp = out.join("omp_configure_args.txt");
    let args: Vec<String> = conf.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
    let key = args.join("\n");
    let configured =
        out.join("CMakeCache.txt").exists() && std::fs::read_to_string(&stamp).ok().as_deref() == Some(key.as_str());
    if !configured {
        if Command::new("ninja").arg("--version").output().is_ok() && !out.join("CMakeCache.txt").exists() {
            conf.arg("-G").arg("Ninja");
        }
        let _ = std::fs::remove_file(&stamp);
        let st = conf.status().expect("failed to run cmake (is it installed?)");
        assert!(st.success(), "configuring the Chrono bridge failed");
        let _ = std::fs::write(&stamp, &key);
    }
    let st =
        Command::new("cmake").arg("--build").arg(&out).arg("--config").arg("Release").status().expect("cmake --build");
    assert!(st.success(), "building the Chrono bridge failed");

    // Is Cantera really linked into omp_cantera? (CMake clears OMP_CANTERA_LIB when its link check fails)
    let cache = std::fs::read_to_string(out.join("CMakeCache.txt")).unwrap_or_default();
    let ct_lib = cache
        .lines()
        .find_map(|l| l.strip_prefix("OMP_CANTERA_LIB:"))
        .and_then(|l| l.split_once('='))
        .map(|(_, v)| v.trim().to_string());
    let ct_linked = ct_lib.as_ref().is_some_and(|v| !v.is_empty() && !v.ends_with("NOTFOUND"));
    if ct_linked {
        // nothing to report (scripts/package.sh and `omp-cli info --require-cantera` check the result again)
    } else if require_cantera {
        panic!(
            "\n\nOMP_REQUIRE_CANTERA is set, but omp_cantera was built WITHOUT Cantera (stub library); see the CMake output above.\n\n"
        );
    } else {
        println!(
            "cargo:warning=omp_cantera: built WITHOUT Cantera (stub library): gas dynamics / chemistry use the built-in model only"
        );
    }

    let data_dir = if chrono_dir.join("data").is_dir() {
        chrono_dir.join("data")
    } else if chrono_dir.join("share/chrono/data").is_dir() {
        chrono_dir.join("share/chrono/data")
    } else {
        root.join("chrono/data")
    };
    println!(
        "cargo:rustc-env=OMP_CHRONO_DATA={}",
        if package_build { String::new() } else { data_dir.display().to_string() }
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", out.join("Release").display());
    println!("cargo:rustc-link-lib=dylib=omp_chrono");
    println!("cargo:rustc-link-lib=dylib=omp_cantera");
    // dependents (omp-fmu, pyomp) read these as DEP_OMP_BRIDGE_BRIDGE_DIR / DEP_OMP_BRIDGE_CHRONO_LIB_DIR
    println!("cargo:bridge_dir={}", out.display());
    println!("cargo:chrono_lib_dir={}", chrono_dir.join("lib").display());
    println!("cargo:version={version}");
    if let Some(d) = cantera_dir.as_ref().filter(|d| d.join("conda-meta").is_dir()) {
        println!("cargo:cantera_lib_dir={}", d.join("lib").display());
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        // Emitted for omp-core's own unit test harnesses; downstream crates (omp, omp-fmu, pyomp) read
        // DEP_OMP_BRIDGE_* and configure their own binary/cdylib rpaths.
        for dir in [out.clone(), chrono_dir.join("lib")] {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
        // prebuilt Cantera (conda-forge): omp_cantera needs its newer libstdc++ and shared dependencies when a
        // test executable is linked
        if target_os == "linux"
            && let Some(d) = cantera_dir.as_ref().filter(|d| d.join("conda-meta").is_dir())
        {
            println!("cargo:rustc-link-arg=-Wl,-rpath-link,{}", d.join("lib").display());
        }
    }
    if target_os == "windows" {
        let mkl_dll = mkl_rt_dll();
        if let Some(dll) = &mkl_dll {
            // dependents (omp-fmu) read this as DEP_OMP_BRIDGE_MKL_RT_DLL
            println!("cargo:mkl_rt_dll={dll}");
        }
        // Windows resolves import-time DLLs only in the executable's folder, the system folders and PATH, but a
        // package keeps its DLLs in lib/<group>/. Every non-system DLL the executables import directly is therefore
        // delay-loaded; omp::platform::init() (first statement of main) puts lib/<group> on PATH and loads them.
        let mut dlls = vec!["omp_chrono.dll".to_string(), "omp_cantera.dll".to_string()];
        dlls.extend(mkl_dll); // the MKL runtime the wbm crate links (mkl_rt)
        println!("cargo:rustc-env=OMP_DELAYLOAD_DLLS={}", dlls.join(";"));
    }
}
