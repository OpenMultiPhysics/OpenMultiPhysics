//! CPU-fallback and error-path checks for the GPU linear-algebra (`omp::pde::gpu`),
//! rendering (`omp::render::export` / `omp::render::device`), and unified `omp-gpu` helper CLI.
//!
//! Runs cleanly without a hardware GPU adapter:
//! 1. **PDE GPU policy & silent CPU fallback (`omp::pde::gpu` + `omp::pde::linsolve`):**
//!    - Verifies `Device::parse`, `Precision::parse`, `disabled_value`, `min_nnz_from`, `wants_gpu`,
//!      and `resolve_precision` (including the `Err(GpuError::Unsupported(_))` error path when
//!      explicit `Precision::F64` is requested without `SHADER_F64` and automatic `Auto -> F32`
//!      fallback).
//!    - Verifies `omp::pde::gpu::try_solve` returns `None` (triggering CPU fallback) for
//!      `Device::Cpu`, for small matrices under `Device::Auto`, and for complex systems (`C64`)
//!      even under `Device::Gpu`.
//!    - Verifies `LinearSolverConfig::parse` rejects invalid specs/devices cleanly and solves a
//!      1D SPD Poisson system ($A u = b$, closed-form quadratic $u_i = x_i(1 - x_i)$) to exact
//!      machine/tolerance precision under `@cpu`, `@auto`, and `@gpu` (silent CPU fallback when
//!      no GPU adapter is available or system is small).
//! 2. **Render CPU raster fallback & error paths (`omp::render::export` + `omp::render::device`):**
//!    - Verifies `Preset::parse` accepts valid presets and returns `Err` for unknown presets.
//!    - Verifies `select_backend(Preset::Raster)` always succeeds on CPU without any graphics
//!      adapter, and `render_still` with `Preset::Raster` produces deterministic non-blank output
//!      with `sidecar.backend == "cpu_raster"` and `sidecar.adapter.is_none()`.
//!    - Verifies `RenderDeviceError` display messages cover every failure mode cleanly.
//! 3. **`omp-gpu` unified helper CLI error paths (when `omp-gpu` binary is built alongside tests):**
//!    - Verifies invalid `OMP_GPU_MODE`, missing arguments, unknown flags, and `--require-device`
//!      without `--selftest` all exit with status code `2` and actionable stderr diagnostics, while
//!      `--version` and `--help` exit with status code `0`.

use crate::util::{foreground_fraction, preview_source, raster_still};
use omp::pde::gpu::{
    AUTO_MIN_NNZ, Device, GpuError, GpuKrylov, Precision, disabled_value, min_nnz_from,
    resolve_precision, try_solve, wants_gpu,
};
use omp::pde::{C64, CsrMatrix, LinearSolverConfig, SolverOptions, linsolve};
use omp::render::baseline::BG_LIGHT;
use omp::render::device::RenderDeviceError;
use omp::render::export::{CameraSpec, Preset, select_backend};
use std::path::PathBuf;
use std::process::Command;

/// Builds the 1D Dirichlet Poisson SPD tridiagonal matrix $(-u_{i-1} + 2 u_i - u_{i+1}) / h^2 = 2$
/// on $x_i = i h \in (0, 1)$ with exact discrete solution $u_i = x_i (1 - x_i)$.
fn poisson_1d_system(n: usize) -> (CsrMatrix<f64>, Vec<f64>, Vec<f64>) {
    let h = 1.0 / (n + 1) as f64;
    let inv_h2 = 1.0 / (h * h);
    let mut trips = Vec::with_capacity(3 * n);
    let mut b = vec![2.0; n];
    let mut exact = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i + 1) as f64 * h;
        exact.push(x * (1.0 - x));
        trips.push((i, i, 2.0 * inv_h2));
        if i > 0 {
            trips.push((i, i - 1, -inv_h2));
        }
        if i + 1 < n {
            trips.push((i, i + 1, -inv_h2));
        }
    }
    let _ = &mut b;
    let a = CsrMatrix::from_triplets(n, n, &trips).expect("Poisson CSR");
    (a, b, exact)
}

#[test]
fn pde_gpu_policy_cpu_fallback_and_error_paths() {
    omp::init_runtime();

    // 1. Policy parsers and threshold helpers.
    assert_eq!(Device::parse("cpu"), Some(Device::Cpu));
    assert_eq!(Device::parse("GPU"), Some(Device::Gpu));
    assert_eq!(Device::parse(" Auto "), Some(Device::Auto));
    assert_eq!(Device::parse("tpu"), None);

    assert_eq!(Precision::parse("auto"), Some(Precision::Auto));
    assert_eq!(Precision::parse("f32"), Some(Precision::F32));
    assert_eq!(Precision::parse("fp64"), Some(Precision::F64));
    assert_eq!(Precision::parse("bf16"), None);

    assert!(disabled_value(Some("0")));
    assert!(disabled_value(Some("off")));
    assert!(disabled_value(Some("FALSE")));
    assert!(disabled_value(Some("no")));
    assert!(!disabled_value(Some("1")));
    assert!(!disabled_value(Some("true")));
    assert!(!disabled_value(None));

    assert_eq!(min_nnz_from(None), AUTO_MIN_NNZ);
    assert_eq!(min_nnz_from(Some("not_a_number")), AUTO_MIN_NNZ);
    assert_eq!(min_nnz_from(Some("12345")), 12345);

    assert!(!wants_gpu(Device::Cpu, 100_000, 1_000_000, AUTO_MIN_NNZ));
    assert!(!wants_gpu(Device::Gpu, 0, 0, AUTO_MIN_NNZ));
    assert!(wants_gpu(Device::Gpu, 10, 28, AUTO_MIN_NNZ));
    assert!(!wants_gpu(Device::Auto, 100, 298, AUTO_MIN_NNZ));
    assert!(wants_gpu(Device::Auto, 100_000, AUTO_MIN_NNZ, AUTO_MIN_NNZ));

    // Precision resolution: automatic F32 fallback when adapter lacks SHADER_F64, explicit error
    // when F64 is requested without SHADER_F64.
    assert_eq!(resolve_precision(Precision::Auto, true), Ok(Precision::F64));
    assert_eq!(resolve_precision(Precision::Auto, false), Ok(Precision::F32));
    assert_eq!(resolve_precision(Precision::F32, false), Ok(Precision::F32));
    let err_f64 = resolve_precision(Precision::F64, false).expect_err("F64 without SHADER_F64 must fail");
    assert!(matches!(err_f64, GpuError::Unsupported(_)), "expected GpuError::Unsupported, got {err_f64:?}");
    assert!(err_f64.to_string().contains("SHADER_F64"));

    // 2. Direct `try_solve` CPU-fallback return paths (`None`).
    let (a, b, exact) = poisson_1d_system(32);
    let opts = SolverOptions { rtol: 1e-10, atol: 1e-14, max_iter: 500, ..Default::default() };

    let mut x_cpu = vec![0.0; 32];
    assert!(
        try_solve(&a, &b, &mut x_cpu, GpuKrylov::Cg, true, &opts, Device::Cpu).is_none(),
        "Device::Cpu must immediately return None for CPU execution"
    );

    let mut x_auto = vec![0.0; 32];
    assert!(
        try_solve(&a, &b, &mut x_auto, GpuKrylov::Cg, true, &opts, Device::Auto).is_none(),
        "small matrix under Device::Auto must fall back to CPU (return None)"
    );

    // Complex scalar systems always return None from GPU path even under Device::Gpu.
    let a_c = CsrMatrix::<C64>::from_triplets(2, 2, &[(0, 0, C64::new(2.0, 0.0)), (1, 1, C64::new(3.0, 0.0))])
        .expect("complex CSR");
    let b_c = [C64::new(2.0, 0.0), C64::new(6.0, 0.0)];
    let mut x_c = [C64::new(0.0, 0.0); 2];
    assert!(
        try_solve(&a_c, &b_c, &mut x_c, GpuKrylov::Cg, true, &opts, Device::Gpu).is_none(),
        "complex matrix must fall back to CPU (return None)"
    );

    // 3. `LinearSolverConfig::parse` error paths and end-to-end CPU-fallback solve parity.
    assert!(LinearSolverConfig::parse("").is_err());
    assert!(LinearSolverConfig::parse("cg+jacobi@bogus").is_err());
    assert!(LinearSolverConfig::parse("notamethod+jacobi").is_err());
    assert!(LinearSolverConfig::parse("cg+notaprecond").is_err());

    for spec in ["cg+jacobi@cpu", "cg+jacobi@auto", "cg+jacobi@gpu", "bicgstab+jacobi@gpu"] {
        let mut cfg = LinearSolverConfig::parse(spec).unwrap_or_else(|e| panic!("parse '{spec}': {e}"));
        cfg.opts.rtol = 1e-10;
        cfg.opts.max_iter = 1000;
        let mut x = vec![0.0; 32];
        let stats = linsolve::solve(&a, &b, &mut x, &cfg).unwrap_or_else(|e| panic!("solve '{spec}': {e}"));
        assert!(stats.converged, "solver '{spec}' failed to converge: {stats:?}");
        let max_err = x.iter().zip(&exact).map(|(g, e)| (g - e).abs()).fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-8,
            "solver '{spec}' max error vs exact quadratic Poisson solution = {max_err:.3e}"
        );
    }

    // Dimension-mismatch error path in `linsolve::solve`.
    let mut x_bad = vec![0.0; 10];
    assert!(
        linsolve::solve(&a, &b, &mut x_bad, &LinearSolverConfig::direct()).is_err(),
        "mismatched x length must return Err"
    );
}

#[test]
fn render_cpu_raster_fallback_and_error_paths() {
    // Preset parser error path.
    assert_eq!(Preset::parse("raster"), Ok(Preset::Raster));
    assert_eq!(Preset::parse("PT"), Ok(Preset::Pt));
    assert!(Preset::parse("raytrace_nonexistent").is_err());

    // CPU raster backend selection always succeeds with zero GPU requirements.
    let _cpu_backend = select_backend(Preset::Raster).expect("Preset::Raster CPU backend");
    let src = preview_source("fourbar");
    let img = raster_still(&src, 160, 120, CameraSpec::Fit);
    assert_eq!(img.rgba.len(), 160 * 120 * 4);
    assert_eq!(img.sidecar.backend, "cpu_raster");
    assert!(img.sidecar.adapter.is_none(), "CPU raster must not require a GPU adapter");
    let fg = foreground_fraction(&img.rgba, BG_LIGHT.to_array());
    assert!(fg > 0.02 && fg < 0.98, "expected visible CPU-rasterized foreground, got {:.1}%", 100.0 * fg);

    // RenderDeviceError variants format actionable diagnostics.
    for (err, needle) in [
        (RenderDeviceError::NoComputeRenderer, "glow"),
        (RenderDeviceError::NoAdapter("mock".into()), "no graphics adapter"),
        (RenderDeviceError::Unsuitable("mock".into()), "cannot run"),
        (RenderDeviceError::Device("mock".into()), "cannot create"),
    ] {
        let msg = err.to_string();
        assert!(msg.contains(needle), "RenderDeviceError message '{msg}' missing '{needle}'");
    }
}

fn locate_omp_gpu_binary() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "omp-gpu.exe" } else { "omp-gpu" };
    if let Ok(cur) = std::env::current_exe() {
        // Test binaries live in target/<profile>/deps/<bin>; helper binaries live in target/<profile>/.
        if let Some(profile_dir) = cur.parent().and_then(|p| p.parent()) {
            let cand = profile_dir.join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .join("target")
        .join("release")
        .join(exe_name);
    fallback.is_file().then_some(fallback)
}

#[test]
fn omp_gpu_cli_dispatch_and_error_paths() {
    let bin = locate_omp_gpu_binary();
    if !crate::common::require_or_skip("OMP_REQUIRE_GPU_HELPER", bin.is_some(), "the omp-gpu binary in the target directory") {
        return;
    }
    let bin = bin.unwrap();

    // --version and --help succeed cleanly without touching GPU compute kernels.
    for flag in ["--version", "--help"] {
        let out = Command::new(&bin)
            .env_remove("OMP_GPU_MODE")
            .arg(flag)
            .output()
            .expect("spawn omp-gpu");
        assert!(
            out.status.success(),
            "omp-gpu {flag} failed with status {:?}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("omp-gpu"), "omp-gpu {flag} stdout missing banner: {stdout}");
    }

    // No arguments -> usage error (exit code 2).
    let out_empty = Command::new(&bin).env_remove("OMP_GPU_MODE").output().expect("spawn omp-gpu");
    assert_eq!(out_empty.status.code(), Some(2), "empty args should exit 2");

    // Invalid OMP_GPU_MODE -> exit code 2 with diagnostic.
    let out_mode = Command::new(&bin)
        .env("OMP_GPU_MODE", "not_a_solver")
        .arg("--version")
        .output()
        .expect("spawn omp-gpu invalid mode");
    assert_eq!(out_mode.status.code(), Some(2), "invalid OMP_GPU_MODE should exit 2");
    let err_mode = String::from_utf8_lossy(&out_mode.stderr);
    assert!(err_mode.contains("invalid OMP_GPU_MODE"), "unexpected stderr: {err_mode}");

    // Unknown CLI option -> exit code 2 with diagnostic.
    let out_unk = Command::new(&bin)
        .env_remove("OMP_GPU_MODE")
        .arg("--nonexistent-option")
        .output()
        .expect("spawn omp-gpu unknown option");
    assert_eq!(out_unk.status.code(), Some(2), "unknown option should exit 2");
    let err_unk = String::from_utf8_lossy(&out_unk.stderr);
    assert!(err_unk.contains("unknown subcommand or option"), "unexpected stderr: {err_unk}");

    // --require-device without --selftest -> exit code 2 with diagnostic.
    let out_req = Command::new(&bin)
        .env_remove("OMP_GPU_MODE")
        .arg("--require-device")
        .output()
        .expect("spawn omp-gpu require-device");
    assert_eq!(out_req.status.code(), Some(2), "--require-device alone should exit 2");
    let err_req = String::from_utf8_lossy(&out_req.stderr);
    assert!(err_req.contains("must be paired with --selftest"), "unexpected stderr: {err_req}");
}
