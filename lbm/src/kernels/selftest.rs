//! Clean-room GPU kernel self-tests (`--selftest`) verifying `f32`, `f16` (`FP16S`),
//! `Atomic<u32>` CAS float reduction, and native `Atomic<f32>::fetch_add` across
//! all enumerated `cuda` and `wgpu` devices.
//!
//! References:
//! - M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting, S. Gekle,
//!   "Accuracy and performance of the lattice Boltzmann method with 64-bit,
//!   32-bit, and customized 16-bit number formats," Phys. Rev. E 106, 015308, 2022
//!   (FP16S `2^15` exponent-scaled shifted representation).
//! - CubeCL (`=0.11.4`) `#[cube]` kernel launch and atomic intrinsics.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use cubecl::prelude::*;
use half::f16;

use crate::flags::CELL_FLUID;
use crate::fp16s::{FP16_RAW_MAX, FP16S_INV_SCALE, FP16S_SCALE, decode_fp16s, encode_fp16s};
use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::runtime::available_runtimes;
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{
    CoreLaunchCfg, compute_max_speed_host, launch_init_equilibrium, launch_max_speed_sq,
    launch_stream_collide, launch_update_fields,
};
use crate::lattice::LatticeKind;

const SELFTEST_ELEMS: usize = 4096;
const WORKGROUP_SIZE: u32 = 256;

#[cube]
fn clamp_fp16s_scaled(scaled: f32) -> f32 {
    let raw_max = comptime!(FP16_RAW_MAX);
    let hi = if scaled > raw_max { raw_max } else { scaled };
    if hi < -raw_max { -raw_max } else { hi }
}

/// Element-wise copy-and-add kernel verifying `f32` and `FP16S` (`f16` scaled by `2^15`)
/// global loads, `f32` arithmetic, and native stores.
#[cube(launch_unchecked)]
pub fn selftest_copy_add<F: Float>(
    input: &[F],
    output: &mut [F],
    add_val: f32,
    #[comptime] fp16s: bool,
) {
    let idx = ABSOLUTE_POS;
    if idx >= input.len() {
        terminate!();
    }

    let scale = comptime!(FP16S_SCALE);
    let inv_scale = comptime!(FP16S_INV_SCALE);

    let val = if comptime!(fp16s) {
        f32::cast_from(input[idx]) * inv_scale
    } else {
        f32::cast_from(input[idx])
    };
    let updated = val + add_val;

    output[idx] = if comptime!(fp16s) {
        F::cast_from(clamp_fp16s_scaled(updated * scale))
    } else {
        F::cast_from(updated)
    };
}

#[cube]
fn atomic_add_f32_cas(target: &[Atomic<u32>], idx: usize, delta: f32) {
    let mut old = target[idx].load();
    loop {
        let new_f = f32::reinterpret(old) + delta;
        let new = u32::reinterpret(new_f);
        let prev = target[idx].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

/// Workgroup shared-memory tree reduction followed by one `Atomic<u32>` CAS float add per cube.
#[cube(launch_unchecked)]
pub fn selftest_atomic_u32_cas(input: &[f32], out_u32: &[Atomic<u32>]) {
    let idx = ABSOLUTE_POS;
    let val = if idx < input.len() {
        input[idx]
    } else {
        0.0_f32
    };

    let mut shared = Shared::<[f32]>::new_slice(256usize);
    let upos = UNIT_POS as usize;
    shared[upos] = val;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            shared[upos] += shared[upos + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        atomic_add_f32_cas(out_u32, 0usize, shared[0usize]);
    }
}

/// Native `Atomic<f32>::fetch_add` verification kernel for capable adapters.
#[cube(launch_unchecked)]
pub fn selftest_atomic_f32_add(input: &[f32], out_f32: &[Atomic<f32>]) {
    let idx = ABSOLUTE_POS;
    if idx < input.len() {
        out_f32[0usize].fetch_add(input[idx]);
    }
}

/// Runs GPU kernel self-tests on every enumerated device.
///
/// When no devices are present:
/// - `require_device == false`: prints a notice to `stderr` and returns `Ok(())`.
/// - `require_device == true`: returns `Err(...)`.
pub fn run_selftest(require_device: bool) -> Result<(), String> {
    let runtimes = available_runtimes();
    let devices = enumerate_devices()?;

    if devices.is_empty() {
        if require_device {
            return Err("no compute device found (--require-device set)".to_string());
        }
        eprintln!(
            "omp-lbm --selftest: no compute device found (runtimes={}); skipping GPU kernel checks.",
            runtimes.join(",")
        );
        return Ok(());
    }

    println!(
        "omp-lbm v{} --selftest: runtimes=[{}], devices={}",
        crate::VERSION,
        runtimes.join(","),
        devices.len()
    );

    for dev in &devices {
        selftest_device(dev)?;
    }

    println!("omp-lbm --selftest: ALL CHECKS PASSED");
    Ok(())
}

fn selftest_device(dev: &DeviceInfo) -> Result<(), String> {
    let client = init_client(dev)?;
    let caps = refine_capabilities(&dev.capabilities, &client);
    println!(
        "Device[{}]: name={:?} runtime={} backend={} mem={}MB cu={} is_gpu={} fp16s_path={} f32_atomic={}",
        dev.id,
        dev.name,
        dev.runtime,
        dev.backend,
        dev.memory_mb,
        dev.compute_units,
        dev.is_gpu as u8,
        caps.fp16s_path(),
        caps.shader_float32_atomic
    );

    check_copy_add_f32(&client, dev)?;
    if caps.shader_f16 {
        check_copy_add_fp16s(&client, dev)?;
    } else {
        println!("  [SKIP] selftest_copy_add<f16> (FP16S): SHADER_F16 unsupported (FP32 fallback active)");
    }

    check_atomic_u32_cas(&client, dev)?;
    if caps.shader_float32_atomic {
        check_atomic_f32_add(&client, dev)?;
    } else {
        println!("  [SKIP] selftest_atomic_f32_add: SHADER_FLOAT32_ATOMIC unsupported (u32 CAS fallback active)");
    }

    // Core LBM stream_collide + update_fields + max_speed_sq checks across D2Q9 / D3Q19 / D3Q27
    check_lbm_core(&client, dev, LatticeKind::D2Q9, 8, 8, 1, false, false)?;
    check_lbm_core(&client, dev, LatticeKind::D2Q9, 8, 8, 1, false, true)?;
    check_lbm_core(&client, dev, LatticeKind::D3Q19, 8, 8, 8, false, false)?;
    check_lbm_core(&client, dev, LatticeKind::D3Q19, 8, 8, 8, false, true)?;
    check_lbm_core(&client, dev, LatticeKind::D3Q27, 8, 8, 8, false, false)?;
    if caps.shader_f16 {
        check_lbm_core(&client, dev, LatticeKind::D2Q9, 8, 8, 1, true, false)?;
        check_lbm_core(&client, dev, LatticeKind::D3Q19, 8, 8, 8, true, true)?;
        check_lbm_core(&client, dev, LatticeKind::D3Q27, 8, 8, 8, true, false)?;
    } else {
        println!("  [SKIP] lbm_core FP16S checks: SHADER_F16 unsupported (FP32 fallback active)");
    }

    Ok(())
}

fn check_copy_add_f32(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let n = SELFTEST_ELEMS;
    let add_val = 0.25_f32;
    let host_in: Vec<f32> = (0..n).map(|i| (i as f32) * 1e-3 - 1.5).collect();

    let in_handle = HostStaging::upload_slice(client, &host_in);
    let out_handle = client.empty(n * std::mem::size_of::<f32>());
    let cube_dim = CubeDim::new_1d(WORKGROUP_SIZE);
    let cube_count = CubeCount::Static((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);

    let t0 = Instant::now();
    let launch_res = catch_unwind(AssertUnwindSafe(|| {
        unsafe {
            selftest_copy_add::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(in_handle, n),
                BufferArg::from_raw_parts(out_handle.clone(), n),
                add_val,
                false,
            );
        }
        HostStaging::sync(client)
    }));
    match launch_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(format!("device {} selftest_copy_add<f32>: {e}", dev.id)),
        Err(_) => return Err(format!("device {} selftest_copy_add<f32> panicked", dev.id)),
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let got: Vec<f32> = HostStaging::read_typed(client, out_handle)?;
    if got.len() != n {
        return Err(format!("device {} f32 length mismatch: {} != {n}", dev.id, got.len()));
    }
    let mut max_err = 0.0_f32;
    for (i, (&x, &y)) in host_in.iter().zip(got.iter()).enumerate() {
        let err = (y - (x + add_val)).abs();
        max_err = max_err.max(err);
        if err > 1e-5 {
            return Err(format!(
                "device {} selftest_copy_add<f32> mismatch at {i}: got={y}, expected={}",
                dev.id,
                x + add_val
            ));
        }
    }
    println!(
        "  [PASS] selftest_copy_add<f32>: n={n}, max_err={max_err:.3e}, time={elapsed_ms:.2} ms"
    );
    Ok(())
}

fn check_copy_add_fp16s(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let n = SELFTEST_ELEMS;
    let add_val = 0.001_f32;
    let host_vals: Vec<f32> = (0..n).map(|i| ((i % 128) as f32 - 64.0) * 1e-4).collect();
    let host_in: Vec<f16> = host_vals.iter().map(|&v| encode_fp16s(v)).collect();

    let in_handle = HostStaging::upload_slice(client, &host_in);
    let out_handle = client.empty(n * std::mem::size_of::<f16>());
    let cube_dim = CubeDim::new_1d(WORKGROUP_SIZE);
    let cube_count = CubeCount::Static((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);

    let t0 = Instant::now();
    let launch_res = catch_unwind(AssertUnwindSafe(|| {
        unsafe {
            selftest_copy_add::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(in_handle, n),
                BufferArg::from_raw_parts(out_handle.clone(), n),
                add_val,
                true,
            );
        }
        HostStaging::sync(client)
    }));
    match launch_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(format!("device {} selftest_copy_add<f16>: {e}", dev.id)),
        Err(_) => return Err(format!("device {} selftest_copy_add<f16> panicked", dev.id)),
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let got_f16: Vec<f16> = HostStaging::read_typed(client, out_handle)?;
    if got_f16.len() != n {
        return Err(format!(
            "device {} fp16s length mismatch: {} != {n}",
            dev.id,
            got_f16.len()
        ));
    }
    let mut max_err = 0.0_f32;
    for (i, (&in_f16, &out_f16)) in host_in.iter().zip(got_f16.iter()).enumerate() {
        let expected = decode_fp16s(in_f16) + add_val;
        let got = decode_fp16s(out_f16);
        let err = (got - expected).abs();
        max_err = max_err.max(err);
        if err > 1e-5 {
            return Err(format!(
                "device {} selftest_copy_add<f16> FP16S mismatch at {i}: got={got}, expected={expected}",
                dev.id
            ));
        }
    }
    println!(
        "  [PASS] selftest_copy_add<f16> (FP16S scale={FP16S_SCALE}): n={n}, max_err={max_err:.3e}, time={elapsed_ms:.2} ms"
    );
    Ok(())
}

fn check_atomic_u32_cas(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let n = SELFTEST_ELEMS;
    let host_in = vec![0.25_f32; n];
    let expected_sum = (n as f32) * 0.25_f32;

    let in_handle = HostStaging::upload_slice(client, &host_in);
    let out_handle = HostStaging::upload_slice(client, &[0.0_f32.to_bits()]);
    let cube_dim = CubeDim::new_1d(WORKGROUP_SIZE);
    let cube_count = CubeCount::Static((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);

    let t0 = Instant::now();
    let launch_res = catch_unwind(AssertUnwindSafe(|| {
        unsafe {
            selftest_atomic_u32_cas::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(in_handle, n),
                BufferArg::from_raw_parts(out_handle.clone(), 1),
            );
        }
        HostStaging::sync(client)
    }));
    match launch_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(format!("device {} selftest_atomic_u32_cas: {e}", dev.id)),
        Err(_) => return Err(format!("device {} selftest_atomic_u32_cas panicked", dev.id)),
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let got_bits: Vec<u32> = HostStaging::read_typed(client, out_handle)?;
    let got_sum = f32::from_bits(got_bits[0]);
    let err = (got_sum - expected_sum).abs();
    if err > 1e-3 {
        return Err(format!(
            "device {} selftest_atomic_u32_cas mismatch: got={got_sum}, expected={expected_sum}",
            dev.id
        ));
    }
    println!(
        "  [PASS] selftest_atomic_u32_cas: sum={got_sum} (expected={expected_sum}), err={err:.3e}, time={elapsed_ms:.2} ms"
    );
    Ok(())
}

fn check_atomic_f32_add(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let n = SELFTEST_ELEMS;
    let host_in = vec![0.25_f32; n];
    let expected_sum = (n as f32) * 0.25_f32;

    let in_handle = HostStaging::upload_slice(client, &host_in);
    let out_handle = HostStaging::upload_slice(client, &[0.0_f32]);
    let cube_dim = CubeDim::new_1d(WORKGROUP_SIZE);
    let cube_count = CubeCount::Static((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);

    let t0 = Instant::now();
    let launch_res = catch_unwind(AssertUnwindSafe(|| {
        unsafe {
            selftest_atomic_f32_add::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(in_handle, n),
                BufferArg::from_raw_parts(out_handle.clone(), 1),
            );
        }
        HostStaging::sync(client)
    }));
    match launch_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(format!("device {} selftest_atomic_f32_add: {e}", dev.id)),
        Err(_) => return Err(format!("device {} selftest_atomic_f32_add panicked", dev.id)),
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let got: Vec<f32> = HostStaging::read_typed(client, out_handle)?;
    let got_sum = got[0];
    let err = (got_sum - expected_sum).abs();
    if err > 1e-3 {
        return Err(format!(
            "device {} selftest_atomic_f32_add mismatch: got={got_sum}, expected={expected_sum}",
            dev.id
        ));
    }
    println!(
        "  [PASS] selftest_atomic_f32_add: sum={got_sum} (expected={expected_sum}), err={err:.3e}, time={elapsed_ms:.2} ms"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_lbm_core(
    client: &Client,
    dev: &DeviceInfo,
    lattice: LatticeKind,
    nx: u32,
    ny: u32,
    nz: u32,
    fp16s: bool,
    les: bool,
) -> Result<(), String> {
    let cfg = CoreLaunchCfg {
        lattice,
        fp16s,
        les,
        nx,
        ny,
        nz,
        tau0: 0.8,
        f_vol: [1.0e-5, 0.0, 0.0],
    };
    let n = cfg.cells();
    let q = cfg.q();
    let n_steps = 8_u64;

    let flags_host = vec![CELL_FLUID; n];
    let rho_host = vec![1.0_f32; n];
    let mut u_host = vec![0.0_f32; 3 * n];
    let two_pi = std::f32::consts::TAU;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let idx = ((z * ny + y) * nx + x) as usize;
                let px = (x as f32 + 0.5) / (nx as f32);
                let py = (y as f32 + 0.5) / (ny as f32);
                let pz = (z as f32 + 0.5) / (nz as f32);
                u_host[idx] = 0.04 * (two_pi * py).sin();
                u_host[n + idx] = 0.02 * (two_pi * px).sin();
                u_host[2 * n + idx] = if nz > 1 { 0.01 * (two_pi * pz).sin() } else { 0.0 };
            }
        }
    }
    let f_field_host = vec![0.0_f32; 3 * n];

    let fi = if fp16s {
        client.empty(q * n * std::mem::size_of::<f16>())
    } else {
        client.empty(q * n * std::mem::size_of::<f32>())
    };
    let flags = HostStaging::upload_slice(client, &flags_host);
    let rho = HostStaging::upload_slice(client, &rho_host);
    let u = HostStaging::upload_slice(client, &u_host);
    let f_field = HostStaging::upload_slice(client, &f_field_host);

    let t0 = Instant::now();
    let launch_res = catch_unwind(AssertUnwindSafe(|| {
        launch_init_equilibrium(client, cfg, &fi, &flags, &rho, &u);
        for t in 0..n_steps {
            launch_stream_collide(client, cfg, t, &fi, &flags, &rho, &u, &f_field);
        }
        launch_update_fields(client, cfg, n_steps, &fi, &flags, &rho, &u, &f_field);
        HostStaging::sync(client)
    }));
    match launch_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            return Err(format!(
                "device {} lbm_core({:?}, fp16s={fp16s}, les={les}): {e}",
                dev.id, lattice
            ));
        }
        Err(_) => {
            return Err(format!(
                "device {} lbm_core({:?}, fp16s={fp16s}, les={les}) panicked",
                dev.id, lattice
            ));
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let max_u_sq = launch_max_speed_sq(client, cfg, &flags, &u);
    let rho_out: Vec<f32> = HostStaging::read_typed(client, rho)?;
    let u_out: Vec<f32> = HostStaging::read_typed(client, u)?;

    if rho_out.iter().any(|v| !v.is_finite()) || u_out.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "device {} lbm_core({:?}, fp16s={fp16s}, les={les}) produced non-finite fields",
            dev.id, lattice
        ));
    }
    if !max_u_sq.is_finite() {
        return Err(format!(
            "device {} lbm_core({:?}, fp16s={fp16s}, les={les}) launch_max_speed_sq returned non-finite",
            dev.id, lattice
        ));
    }

    let host_max_u = compute_max_speed_host(&rho_out, &u_out, &flags_host);
    let gpu_max_u = max_u_sq.sqrt();
    if (gpu_max_u - host_max_u).abs() > 1e-5 {
        return Err(format!(
            "device {} lbm_core({:?}, fp16s={fp16s}, les={les}) max_u mismatch: gpu={gpu_max_u}, host={host_max_u}",
            dev.id, lattice
        ));
    }

    let sum_rho: f64 = rho_out.iter().map(|&r| r as f64).sum();
    let rel_mass_err = (sum_rho - (n as f64)).abs() / (n as f64);
    if rel_mass_err >= 1e-4 {
        return Err(format!(
            "device {} lbm_core({:?}, fp16s={fp16s}, les={les}) mass conservation error {rel_mass_err:.3e} >= 1e-4",
            dev.id, lattice
        ));
    }

    println!(
        "  [PASS] lbm_core({:?}, {}x{}x{}, fp16s={}, les={}): steps={}, rel_mass_err={rel_mass_err:.3e}, max_u={gpu_max_u:.5}, time={elapsed_ms:.2} ms",
        lattice, nx, ny, nz, fp16s, les, n_steps
    );
    Ok(())
}
