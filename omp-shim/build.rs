//! Embeds `assets/omp.ico` and `VERSIONINFO` into the Windows GUI launcher shim (`omp-gui-shim.exe`,
//! packaged as `omp.exe`) so Windows Explorer and the Start Menu show the OpenMultiPhysics icon.

#[cfg(windows)]
fn main() {
    use std::path::PathBuf;

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-env-changed=OMP_VERSION");
    let version = std::env::var("OMP_VERSION")
        .ok()
        .map(|v| v.trim().trim_start_matches('v').to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| std::env::var("CARGO_PKG_VERSION").unwrap_or_default());

    let ico = manifest.parent().expect("workspace root").join("assets/omp.ico");
    println!("cargo:rerun-if-changed=../assets/omp.ico");
    let ico = ico.display().to_string().replace('\\', "/");

    let mut nums: Vec<String> =
        version.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
    nums.resize(4, "0".to_string());
    let v = nums[..4].join(",");
    let rc = format!(
        "1 ICON \"{ico}\"\n\
         1 VERSIONINFO\nFILEVERSION {v}\nPRODUCTVERSION {v}\nBEGIN\n BLOCK \"StringFileInfo\"\n BEGIN\n  BLOCK \"040904b0\"\n  BEGIN\n   \
         VALUE \"FileDescription\", \"OpenMultiPhysics\"\n   VALUE \"ProductName\", \"OpenMultiPhysics\"\n   VALUE \"FileVersion\", \"{version}\"\n   VALUE \"ProductVersion\", \"{version}\"\n  END\n END\n \
         BLOCK \"VarFileInfo\"\n BEGIN\n  VALUE \"Translation\", 0x0409, 1200\n END\nEND\n"
    );
    let rc_path = out_dir.join("omp-gui-shim.rc");
    std::fs::write(&rc_path, rc).expect("write omp-gui-shim.rc");
    if let Err(e) = embed_resource::compile_for(&rc_path, &["omp-gui-shim"], embed_resource::NONE).manifest_required() {
        panic!(
            "embedding the application icon into omp-gui-shim failed: {e} (rc.exe from the MSVC / Windows SDK environment is required)"
        );
    }
}

#[cfg(not(windows))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}
