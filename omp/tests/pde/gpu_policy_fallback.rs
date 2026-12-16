//! GPU linear algebra policy and graceful fallback (`omp::pde::gpu`). Needs no GPU: the size threshold of
//! `Device::Auto`, the precision resolution (explicit f64 is refused without `SHADER_F64`, `Auto` falls back to f32),
//! the environment overrides, and `try_solve` returning `None` (so the caller uses the CPU) for `Device::Cpu`, systems
//! below the threshold and complex matrices. With an adapter present, a forced `Device::Gpu` solve of a small system
//! must converge; without one it must fall back (`None`) instead of failing.

use omp::pde::gpu::{
    self, AUTO_MIN_NNZ, Device, GpuError, GpuKrylov, Precision, disabled_value, min_nnz_from, resolve_precision,
    wants_gpu,
};
use omp::pde::sparse::{C64, gallery};
use omp::pde::{SolverOptions, sparse::norm2};

#[test]
fn gpu_policy_and_fallback() {
    // device and precision names
    assert_eq!(Device::parse("GPU"), Some(Device::Gpu));
    assert_eq!(Device::parse(" auto "), Some(Device::Auto));
    assert_eq!(Device::parse("cpu"), Some(Device::Cpu));
    assert_eq!(Device::parse("tpu"), None);
    assert_eq!(Device::default(), Device::Cpu);
    assert_eq!(Precision::parse("FP32"), Some(Precision::F32));
    assert_eq!(Precision::parse("double"), Some(Precision::F64));
    assert_eq!(Precision::parse("quad"), None);

    // size threshold: Auto only above it, Gpu whenever there is a system, Cpu never
    assert!(!wants_gpu(Device::Cpu, 1_000_000, 7_000_000, AUTO_MIN_NNZ));
    assert!(!wants_gpu(Device::Auto, 1_000, 5_000, AUTO_MIN_NNZ));
    assert!(wants_gpu(Device::Auto, 1_000_000, 7_000_000, AUTO_MIN_NNZ));
    assert!(wants_gpu(Device::Auto, 10, AUTO_MIN_NNZ, AUTO_MIN_NNZ));
    assert!(wants_gpu(Device::Gpu, 10, 30, AUTO_MIN_NNZ));
    assert!(!wants_gpu(Device::Gpu, 0, 0, AUTO_MIN_NNZ));
    assert_eq!(min_nnz_from(None), AUTO_MIN_NNZ);
    assert_eq!(min_nnz_from(Some(" 123 ")), 123);
    assert_eq!(min_nnz_from(Some("many")), AUTO_MIN_NNZ);
    assert!(
        disabled_value(Some("0")) && disabled_value(Some("Off")) && !disabled_value(Some("1")) && !disabled_value(None)
    );

    // precision: Auto follows the adapter, explicit f64 needs SHADER_F64
    assert_eq!(resolve_precision(Precision::Auto, true), Ok(Precision::F64));
    assert_eq!(resolve_precision(Precision::Auto, false), Ok(Precision::F32));
    assert_eq!(resolve_precision(Precision::F32, true), Ok(Precision::F32));
    assert_eq!(resolve_precision(Precision::F64, true), Ok(Precision::F64));
    assert!(matches!(resolve_precision(Precision::F64, false), Err(GpuError::Unsupported(_))));

    // fallbacks hand the system back to the CPU without touching x
    let a = gallery::poisson_2d::<f64>(20, 20);
    let n = a.nrows();
    let b = vec![1.0; n];
    let opts = SolverOptions { rtol: 1e-8, max_iter: 2000, ..Default::default() };
    let mut x = vec![0.0; n];
    assert!(gpu::try_solve(&a, &b, &mut x, GpuKrylov::Cg, true, &opts, Device::Cpu).is_none());
    assert!(
        gpu::try_solve(&a, &b, &mut x, GpuKrylov::Cg, true, &opts, Device::Auto).is_none(),
        "400 rows are below the Auto threshold"
    );
    assert!(x.iter().all(|v| *v == 0.0), "a declined solve must not modify x");
    let ac = gallery::poisson_2d::<C64>(20, 20);
    let bc = vec![C64::new(1.0, 0.0); n];
    let mut xc = vec![C64::new(0.0, 0.0); n];
    assert!(
        gpu::try_solve(&ac, &bc, &mut xc, GpuKrylov::Cg, true, &opts, Device::Gpu).is_none(),
        "complex systems stay on the CPU"
    );

    // forced GPU: converges with an adapter, falls back without one; never an error
    let forced = gpu::try_solve(&a, &b, &mut x, GpuKrylov::Cg, true, &opts, Device::Gpu);
    match gpu::status() {
        Ok(info) => {
            println!("adapter: {} ({} / {}, f64 = {})", info.name, info.backend, info.device_type, info.has_f64);
            let st = forced.expect("a forced GPU solve of a small SPD system must succeed on an adapter");
            assert!(st.converged, "{:?}", st.reason);
            let mut r = vec![0.0; n];
            a.residual(&b, &x, &mut r);
            assert!(norm2(&r) <= 1.0001 * 1e-8 * norm2(&b), "true residual {:.3e}", norm2(&r));
        }
        Err(e) => {
            println!("no GPU adapter ({e}): fallback path");
            assert!(forced.is_none(), "without an adapter try_solve must return None");
            assert!(!gpu::available());
            assert!(gpu::gpu_info().is_none());
            assert!(gpu::GpuCsr::new(&a, Precision::Auto).is_err());
        }
    }
}
