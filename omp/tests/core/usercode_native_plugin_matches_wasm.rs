//! The C-ABI variant: the same function table as a native shared library (`sdk/c/example_pi.c`, compiled here with the
//! system C compiler) gives the same PI controller output as the WebAssembly module `builtin:pi`.
//!
//! Skips when there is no C compiler (`cc`) or on Windows.

use omp::usercode::{Entry, Limits, UserModule};
use std::path::PathBuf;
use std::process::Command;

fn build_plugin() -> Option<PathBuf> {
    if cfg!(windows) {
        return None;
    }
    let sdk = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../omp-core/src/usercode/sdk/c");
    assert!(sdk.join("example_pi.c").exists(), "missing C SDK example at {}", sdk.display());
    let dir = std::env::temp_dir().join(format!("omp_usercode_native_{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let lib = dir.join(if cfg!(target_os = "macos") { "plugin.dylib" } else { "plugin.so" });
    let shared = if cfg!(target_os = "macos") { "-dynamiclib" } else { "-shared" };
    let ok = Command::new("cc")
        .args([shared, "-fPIC", "-O2", "-I"])
        .arg(&sdk)
        .arg("-o")
        .arg(&lib)
        .arg(sdk.join("example_pi.c"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    ok.then_some(lib)
}

#[test]
fn native_pi_plugin_gives_the_wasm_result() {
    let lib = build_plugin();
    if !crate::common::require_or_skip("OMP_REQUIRE_CC", lib.is_some(), "a C compiler (`cc`) that builds the SDK example") {
        return;
    }
    let lib = lib.unwrap();
    let limits = Limits { allow_native: true, ..Limits::default() };
    let native = UserModule::from_native("example_pi", &lib, &limits).unwrap();
    assert!(!native.is_sandboxed());
    assert!(native.supports(Entry::Step) && native.supports(Entry::Init) && !native.supports(Entry::Kpi));
    let wasm = UserModule::load("builtin:pi", &limits).unwrap();
    let params = [40.0, 4.0, 0.0, 500.0];
    native.init(&params).unwrap();
    wasm.init(&params).unwrap();
    let (mut temp_n, mut temp_w) = (293.15, 293.15);
    let (dt, mut worst) = (0.05, 0.0f64);
    for k in 0..4000 {
        let t = k as f64 * dt;
        let un = native.call(Entry::Step, &[t, dt, 313.15, temp_n], 1).unwrap()[0];
        let uw = wasm.call(Entry::Step, &[t, dt, 313.15, temp_w], 1).unwrap()[0];
        worst = worst.max((un - uw).abs());
        temp_n += dt * (un - 10.0 * (temp_n - 293.15)) / 1000.0;
        temp_w += dt * (uw - 10.0 * (temp_w - 293.15)) / 1000.0;
    }
    assert!(worst < 1e-9, "native and WebAssembly outputs differ by {worst} W");
    // a non-zero status of the plugin is reported like a status of a WebAssembly module
    assert!(native.call(Entry::Step, &[0.0], 1).is_err());
    let _ = std::fs::remove_dir_all(lib.parent().unwrap());
}
