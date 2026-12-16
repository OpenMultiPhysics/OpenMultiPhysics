//! The sandbox of WebAssembly user code: no imports (no WASI files, network, clock), a linear-memory limit, a checked
//! ABI, and native plugins off unless allowed.

use omp::usercode::{Entry, Limits, UserCodeError, UserModule};

/// A valid module skeleton with the given extra top-level items and memory declaration.
fn module(memory: &str, extra: &str, version: i32) -> String {
    format!(
        r#"(module
  {extra}
  (memory (export "memory") {memory})
  (func (export "omp_abi_version") (result i32) (i32.const {version}))
  (func (export "omp_alloc") (param i32) (result i32) (i32.const 1024))
  (func (export "omp_step") (param i32 i32 i32 i32) (result i32) (i32.const 0)))"#
    )
}

fn load_msg(src: &str, limits: &Limits) -> String {
    match UserModule::load(src, limits) {
        Err(UserCodeError::Load { msg, .. }) => msg,
        Err(e) => panic!("unexpected error {e:?}"),
        Ok(_) => panic!("the module must be rejected"),
    }
}

#[test]
fn a_clean_module_loads() {
    let m = UserModule::load(&module("1", "", 1), &Limits::default()).unwrap();
    assert!(m.is_sandboxed());
    assert!(m.supports(Entry::Step) && !m.supports(Entry::Kpi));
}

#[test]
fn wasi_and_host_imports_are_rejected() {
    let wasi =
        module("1", r#"(import "wasi_snapshot_preview1" "fd_write" (func (param i32 i32 i32 i32) (result i32)))"#, 1);
    let msg = load_msg(&wasi, &Limits::default());
    assert!(msg.contains("wasi_snapshot_preview1::fd_write") && msg.contains("no host functions"), "{msg}");
    let env = module("1", r#"(import "env" "clock" (func (result f64)))"#, 1);
    assert!(load_msg(&env, &Limits::default()).contains("env::clock"));
}

#[test]
fn memory_above_the_limit_is_rejected() {
    // 1000 pages = 64 MB > 16 MiB default
    let msg = load_msg(&module("1000", "", 1), &Limits::default());
    assert!(msg.contains("memory") || msg.contains("limit"), "{msg}");
    // within a raised limit it loads
    let big = Limits { memory_bytes: 128 << 20, ..Limits::default() };
    assert!(UserModule::load(&module("1000", "", 1), &big).is_ok());
}

#[test]
fn abi_version_and_exports_are_checked() {
    let msg = load_msg(&module("1", "", 2), &Limits::default());
    assert!(msg.contains("ABI version 2") && msg.contains("version 1"), "{msg}");
    let no_alloc =
        r#"(module (memory (export "memory") 1) (func (export "omp_abi_version") (result i32) (i32.const 1)))"#;
    assert!(load_msg(no_alloc, &Limits::default()).contains("omp_alloc"));
    let no_mem = r#"(module (func (export "omp_abi_version") (result i32) (i32.const 1)) (func (export "omp_alloc") (param i32) (result i32) (i32.const 8)))"#;
    assert!(load_msg(no_mem, &Limits::default()).contains("memory"));
    let bad_sig = r#"(module (memory (export "memory") 1)
        (func (export "omp_abi_version") (result i32) (i32.const 1))
        (func (export "omp_alloc") (param i32) (result i32) (i32.const 8))
        (func (export "omp_step") (param i32) (result i32) (i32.const 0)))"#;
    assert!(load_msg(bad_sig, &Limits::default()).contains("omp_step"));
    let garbage = "(module (func (bogus)))";
    assert!(load_msg(garbage, &Limits::default()).contains("invalid WebAssembly module"));
    assert!(UserModule::load("builtin:nothing", &Limits::default()).unwrap_err().to_string().contains("builtin:pi"));
    assert!(UserModule::load("no_such_module_file.wasm", &Limits::default()).is_err());
    assert!(UserModule::load("", &Limits::default()).is_err());
}

#[test]
fn bad_alloc_pointer_is_an_error() {
    // omp_alloc returns an address outside the 64 KiB memory
    let src = r#"(module (memory (export "memory") 1)
        (func (export "omp_abi_version") (result i32) (i32.const 1))
        (func (export "omp_alloc") (param i32) (result i32) (i32.const 70000))
        (func (export "omp_step") (param i32 i32 i32 i32) (result i32) (i32.const 0)))"#;
    let m = UserModule::load(src, &Limits::default()).unwrap();
    let e = m.call(Entry::Step, &[0.0, 0.1], 1).unwrap_err();
    assert!(matches!(e, UserCodeError::Io { .. }), "{e:?}");
    // more doubles than the per-call limit
    let small = Limits { max_io: 8, ..Limits::default() };
    let m = UserModule::load(&module("1", "", 1), &small).unwrap();
    assert!(matches!(m.call(Entry::Step, &[0.0; 20], 1), Err(UserCodeError::Io { .. })));
}

#[test]
fn native_plugins_need_explicit_permission() {
    let off = Limits { allow_native: false, ..Limits::default() };
    let e = UserModule::from_native("plugin", std::path::Path::new("plugin.so"), &off).unwrap_err();
    assert!(matches!(e, UserCodeError::NativeDisabled { .. }), "{e:?}");
    assert!(e.to_string().contains("OMP_ALLOW_NATIVE_USERCODE"));
}
