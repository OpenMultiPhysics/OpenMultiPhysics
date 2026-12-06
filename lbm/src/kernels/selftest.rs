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

use crate::flags::{CELL_FLUID, TYPE_BO, TYPE_MS, TYPE_S, is_fluid_or_ms};
use crate::fp16s::{FP16_RAW_MAX, FP16S_INV_SCALE, FP16S_SCALE, decode_fp16s, encode_fp16s};
use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::runtime::available_runtimes;
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{
    CoreLaunchCfg, compute_max_speed_host, host_compute_pool_budget, launch_init_equilibrium,
    launch_max_speed_sq, launch_stream_collide, launch_update_fields,
};
use crate::kernels::voxel::{
    launch_add_mass, launch_force_cells, launch_pool_cells, launch_refill, launch_set_u_cells,
    launch_update_moving_flags, launch_voxelize_mesh_box, launch_voxelize_poly_box, launch_wall_dv,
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

    // Phase 3 voxelizer, TYPE_MS, Wen (2014) momentum exchange, pool, wall_dv, refill, add_mass
    check_voxel_phase3(&client, dev, caps.shader_f16)?;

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

fn push_tri(out: &mut Vec<f32>, a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
    out.extend_from_slice(&a);
    out.extend_from_slice(&b);
    out.extend_from_slice(&c);
}

fn build_cube_tris(lo: f32, hi: f32) -> Vec<f32> {
    let mut t = Vec::with_capacity(12 * 9);
    let p000 = [lo, lo, lo];
    let p100 = [hi, lo, lo];
    let p010 = [lo, hi, lo];
    let p110 = [hi, hi, lo];
    let p001 = [lo, lo, hi];
    let p101 = [hi, lo, hi];
    let p011 = [lo, hi, hi];
    let p111 = [hi, hi, hi];

    // -z, +z
    push_tri(&mut t, p000, p010, p110);
    push_tri(&mut t, p000, p110, p100);
    push_tri(&mut t, p001, p101, p111);
    push_tri(&mut t, p001, p111, p011);
    // -x, +x
    push_tri(&mut t, p000, p001, p011);
    push_tri(&mut t, p000, p011, p010);
    push_tri(&mut t, p100, p110, p111);
    push_tri(&mut t, p100, p111, p101);
    // -y, +y
    push_tri(&mut t, p000, p100, p101);
    push_tri(&mut t, p000, p101, p001);
    push_tri(&mut t, p010, p011, p111);
    push_tri(&mut t, p010, p111, p110);
    t
}

fn build_sphere_tris(center: [f32; 3], radius: f32) -> Vec<f32> {
    let norm_scale = |v: [f32; 3]| -> [f32; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    };
    let mid = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        norm_scale([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])])
    };

    let xp = [1.0, 0.0, 0.0];
    let xm = [-1.0, 0.0, 0.0];
    let yp = [0.0, 1.0, 0.0];
    let ym = [0.0, -1.0, 0.0];
    let zp = [0.0, 0.0, 1.0];
    let zm = [0.0, 0.0, -1.0];

    let mut tris = vec![
        [zp, xp, yp],
        [zp, yp, xm],
        [zp, xm, ym],
        [zp, ym, xp],
        [zm, yp, xp],
        [zm, xm, yp],
        [zm, ym, xm],
        [zm, xp, ym],
    ];
    for _ in 0..2 {
        let mut next = Vec::with_capacity(tris.len() * 4);
        for [a, b, c] in tris {
            let ab = mid(a, b);
            let bc = mid(b, c);
            let ca = mid(c, a);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }

    let mut out = Vec::with_capacity(tris.len() * 9);
    for [a, b, c] in tris {
        for p in [a, b, c] {
            out.push(center[0] + radius * p[0]);
            out.push(center[1] + radius * p[1]);
            out.push(center[2] + radius * p[2]);
        }
    }
    out
}

fn check_voxel_phase3(client: &Client, dev: &DeviceInfo, shader_f16: bool) -> Result<(), String> {
    let t0 = Instant::now();
    let nx = 16_u32;
    let ny = 16_u32;
    let nz = 16_u32;
    let n_tot = (nx * ny * nz) as usize;

    // 1. 3D mesh cube [4, 12]^3 exact voxelization check
    let cube_tris = build_cube_tris(4.0, 12.0);
    let cube_tris_gpu = HostStaging::upload_slice(client, &cube_tris);
    let cube_mask_gpu = HostStaging::upload_slice(client, &vec![0_u32; n_tot]);
    launch_voxelize_mesh_box(
        client,
        nx,
        ny,
        nz,
        [0, 0, 0],
        [nx, ny, nz],
        &cube_tris_gpu,
        (cube_tris.len() / 9) as u32,
        &cube_mask_gpu,
    );
    HostStaging::sync(client)?;
    let cube_mask: Vec<u32> = HostStaging::read_typed(client, cube_mask_gpu)?;
    let mut solid_cells_3d = Vec::new();
    let mut uncovered_3d = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let idx = ((z * ny + y) * nx + x) as usize;
                let expected = u32::from(
                    (4..12).contains(&x) && (4..12).contains(&y) && (4..12).contains(&z),
                );
                if cube_mask[idx] != expected {
                    return Err(format!(
                        "device {} voxel cube mismatch at ({x},{y},{z}): got={}, expected={expected}",
                        dev.id, cube_mask[idx]
                    ));
                }
                if expected == 1 {
                    solid_cells_3d.push(idx as u32);
                    if x == 4 {
                        uncovered_3d.push(idx as u32);
                    }
                }
            }
        }
    }

    // 2. 3D mesh sphere (R=4.5 at center (8,8,8)) volume check
    let sphere_tris = build_sphere_tris([8.0, 8.0, 8.0], 4.5);
    let sphere_tris_gpu = HostStaging::upload_slice(client, &sphere_tris);
    let sphere_mask_gpu = HostStaging::upload_slice(client, &vec![0_u32; n_tot]);
    launch_voxelize_mesh_box(
        client,
        nx,
        ny,
        nz,
        [0, 0, 0],
        [nx, ny, nz],
        &sphere_tris_gpu,
        (sphere_tris.len() / 9) as u32,
        &sphere_mask_gpu,
    );
    HostStaging::sync(client)?;
    let sphere_mask: Vec<u32> = HostStaging::read_typed(client, sphere_mask_gpu)?;
    let sphere_cnt: u32 = sphere_mask.iter().sum();
    // 2-subdivision octahedron has polyhedral volume ~0.923 * (4/3 pi R^3) ~= 352.3.
    if !(340..=400).contains(&sphere_cnt) {
        return Err(format!(
            "device {} voxel sphere count {sphere_cnt} outside expected [340, 400]",
            dev.id
        ));
    }

    // 3. 2D poly circle (R=4.5 at center (8,8)) area check
    let n_verts = 64_u32;
    let mut poly_verts = Vec::with_capacity((n_verts as usize) * 2);
    for k in 0..n_verts {
        let th = std::f32::consts::TAU * (k as f32) / (n_verts as f32);
        poly_verts.push(8.0 + 4.5 * th.cos());
        poly_verts.push(8.0 + 4.5 * th.sin());
    }
    let poly_gpu = HostStaging::upload_slice(client, &poly_verts);
    let poly_mask_gpu = HostStaging::upload_slice(client, &vec![0_u32; (nx * ny) as usize]);
    launch_voxelize_poly_box(
        client,
        nx,
        ny,
        [0, 0],
        [nx, ny],
        &poly_gpu,
        n_verts,
        &poly_mask_gpu,
    );
    HostStaging::sync(client)?;
    let poly_mask: Vec<u32> = HostStaging::read_typed(client, poly_mask_gpu)?;
    let poly_cnt: u32 = poly_mask.iter().sum();
    if !(55..=74).contains(&poly_cnt) {
        return Err(format!(
            "device {} voxel poly circle count {poly_cnt} outside expected [55, 74]",
            dev.id
        ));
    }

    // 4. Moving flags, pool, Wen (2014) force, wall_dv invariance, refill, and add_mass
    //    across D3Q19 (FP32 + optional FP16S) and D2Q9 (FP32).
    check_moving_solid_kernels(
        client,
        dev,
        LatticeKind::D3Q19,
        nx,
        ny,
        nz,
        false,
        &solid_cells_3d,
        &uncovered_3d,
        480,
    )?;

    let mut solid_cells_2d = Vec::new();
    let mut uncovered_2d = Vec::new();
    for y in 4..12_u32 {
        for x in 4..12_u32 {
            let idx = y * nx + x;
            solid_cells_2d.push(idx);
            if x == 4 {
                uncovered_2d.push(idx);
            }
        }
    }
    check_moving_solid_kernels(
        client,
        dev,
        LatticeKind::D2Q9,
        nx,
        ny,
        1,
        false,
        &solid_cells_2d,
        &uncovered_2d,
        36,
    )?;

    if shader_f16 {
        check_moving_solid_kernels(
            client,
            dev,
            LatticeKind::D3Q19,
            nx,
            ny,
            nz,
            true,
            &solid_cells_3d,
            &uncovered_3d,
            480,
        )?;
    } else {
        println!(
            "  [SKIP] voxel_phase3(D3Q19, FP16S): SHADER_F16 unsupported (FP32 fallback active)"
        );
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [PASS] voxel_phase3(cube={}, sphere={sphere_cnt}, circle={poly_cnt}, D3Q19/D2Q9 + {}): time={elapsed_ms:.2} ms",
        solid_cells_3d.len(),
        if shader_f16 { "FP16S" } else { "FP32" }
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_moving_solid_kernels(
    client: &Client,
    dev: &DeviceInfo,
    lattice: LatticeKind,
    nx: u32,
    ny: u32,
    nz: u32,
    fp16s: bool,
    solid_cells: &[u32],
    uncovered: &[u32],
    expected_ms: usize,
) -> Result<(), String> {
    let cfg = CoreLaunchCfg {
        lattice,
        fp16s,
        les: false,
        nx,
        ny,
        nz,
        tau0: 0.8,
        f_vol: [0.0; 3],
    };
    let n_tot = cfg.cells();
    let q = cfg.q();
    let mut flags_host = vec![CELL_FLUID; n_tot];
    for &c in solid_cells {
        flags_host[c as usize] = TYPE_S;
    }
    let n_solid = solid_cells.len() as u32;
    let mut u_solid = Vec::with_capacity(solid_cells.len() * 3);
    for _ in 0..solid_cells.len() {
        u_solid.extend_from_slice(&[0.02_f32, 0.0, 0.0]);
    }

    let elem_bytes = if fp16s {
        std::mem::size_of::<f16>()
    } else {
        std::mem::size_of::<f32>()
    };
    let fi = client.empty(q * n_tot * elem_bytes);
    let flags = HostStaging::upload_slice(client, &flags_host);
    let rho = HostStaging::upload_slice(client, &vec![1.0_f32; n_tot]);
    let u = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_tot]);
    let f_field = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_tot]);
    let solid_cells_gpu = HostStaging::upload_slice(client, solid_cells);
    let u_solid_gpu = HostStaging::upload_slice(client, &u_solid);

    let all_cells: Vec<u32> = (0..n_tot as u32).collect();
    let all_cells_gpu = HostStaging::upload_slice(client, &all_cells);
    let pool_out_gpu = client.empty(4 * n_tot * std::mem::size_of::<f32>());

    launch_set_u_cells(client, cfg, &u, &solid_cells_gpu, &u_solid_gpu, n_solid);
    launch_update_moving_flags(client, cfg, &flags, &u);
    HostStaging::sync(client)?;
    let flags_ms: Vec<u32> = HostStaging::read_typed(client, flags.clone())?;
    let ms_cnt = flags_ms
        .iter()
        .filter(|&&f| (f & TYPE_BO) == TYPE_MS)
        .count();
    if ms_cnt != expected_ms {
        return Err(format!(
            "device {} update_moving_flags({lattice:?}) count {ms_cnt} != {expected_ms}",
            dev.id
        ));
    }

    launch_init_equilibrium(client, cfg, &fi, &flags, &rho, &u);
    launch_stream_collide(client, cfg, 0, &fi, &flags, &rho, &u, &f_field);
    launch_stream_collide(client, cfg, 1, &fi, &flags, &rho, &u, &f_field);
    launch_update_fields(client, cfg, 2, &fi, &flags, &rho, &u, &f_field);
    launch_pool_cells(
        client,
        cfg,
        2,
        &fi,
        &flags,
        &u,
        &all_cells_gpu,
        n_tot as u32,
        &pool_out_gpu,
    );
    HostStaging::sync(client)?;

    let pool_before_raw: Vec<f32> = HostStaging::read_typed(client, pool_out_gpu.clone())?;
    let sum_pool = |raw: &[f32]| -> [f64; 4] {
        let mut s = [0.0_f64; 4];
        for c in raw.chunks_exact(4) {
            s[0] += c[0] as f64;
            s[1] += c[1] as f64;
            s[2] += c[2] as f64;
            s[3] += c[3] as f64;
        }
        s
    };
    let pb = sum_pool(&pool_before_raw);

    let fi_bytes = HostStaging::read_sync(client, fi.clone())?;
    let rho_cur: Vec<f32> = HostStaging::read_typed(client, rho.clone())?;
    let u_cur: Vec<f32> = HostStaging::read_typed(client, u.clone())?;
    let budget = host_compute_pool_budget(cfg, 2, &fi_bytes, &flags_ms, &rho_cur, &u_cur, &[]);
    if (pb[0] - budget[4]).abs() > 2e-3 || (pb[1] - budget[5]).abs() > 2e-3 {
        return Err(format!(
            "device {} pool_cells({lattice:?}, fp16s={fp16s}) vs host_compute_pool_budget mismatch: gpu={pb:?}, host={:?}",
            dev.id,
            &budget[4..8]
        ));
    }

    // Wen (2014) momentum exchange + accumulate=true check
    let out_fx = client.empty(solid_cells.len() * std::mem::size_of::<f32>());
    let out_fy = client.empty(solid_cells.len() * std::mem::size_of::<f32>());
    let out_fz = client.empty(solid_cells.len() * std::mem::size_of::<f32>());
    launch_force_cells(
        client,
        cfg,
        2,
        &fi,
        &flags,
        &u,
        &solid_cells_gpu,
        n_solid,
        &out_fx,
        &out_fy,
        &out_fz,
        false,
    );
    launch_force_cells(
        client,
        cfg,
        2,
        &fi,
        &flags,
        &u,
        &solid_cells_gpu,
        n_solid,
        &out_fx,
        &out_fy,
        &out_fz,
        true,
    );
    HostStaging::sync(client)?;
    let fx_v: Vec<f32> = HostStaging::read_typed(client, out_fx)?;
    let fy_v: Vec<f32> = HostStaging::read_typed(client, out_fy)?;
    let fz_v: Vec<f32> = HostStaging::read_typed(client, out_fz)?;
    let fx_sum: f64 = fx_v.iter().map(|&v| v as f64).sum();
    let fy_sum: f64 = fy_v.iter().map(|&v| v as f64).sum();
    let fz_sum: f64 = fz_v.iter().map(|&v| v as f64).sum();
    let sym_tol = if fp16s { 5e-4 } else { 1e-4 };
    if !(fx_sum.is_finite() && fy_sum.is_finite() && fz_sum.is_finite())
        || fx_sum >= -1e-4
        || fy_sum.abs() > sym_tol
        || fz_sum.abs() > sym_tol
    {
        return Err(format!(
            "device {} force_cells({lattice:?}, fp16s={fp16s}) symmetry/sign unexpected: ({fx_sum}, {fy_sum}, {fz_sum})",
            dev.id
        ));
    }

    // wall_dv pool invariance check
    let du = [0.01_f32, -0.005, 0.0];
    let mut u_new_solid = Vec::with_capacity(solid_cells.len() * 3);
    let mut du_solid = Vec::with_capacity(solid_cells.len() * 3);
    for _ in 0..solid_cells.len() {
        u_new_solid.extend_from_slice(&[0.02 + du[0], du[1], du[2]]);
        du_solid.extend_from_slice(&du);
    }
    let u_new_gpu = HostStaging::upload_slice(client, &u_new_solid);
    let du_gpu = HostStaging::upload_slice(client, &du_solid);
    launch_set_u_cells(client, cfg, &u, &solid_cells_gpu, &u_new_gpu, n_solid);
    launch_wall_dv(client, cfg, 2, &fi, &flags, &solid_cells_gpu, &du_gpu, n_solid);
    launch_pool_cells(
        client,
        cfg,
        2,
        &fi,
        &flags,
        &u,
        &all_cells_gpu,
        n_tot as u32,
        &pool_out_gpu,
    );
    HostStaging::sync(client)?;
    let pool_after_raw: Vec<f32> = HostStaging::read_typed(client, pool_out_gpu.clone())?;
    let pa = sum_pool(&pool_after_raw);
    let pool_tol = if fp16s { 5e-3 } else { 1e-3 };
    for c in 0..4 {
        if (pa[c] - pb[c]).abs() > pool_tol {
            return Err(format!(
                "device {} wall_dv({lattice:?}, fp16s={fp16s}) broke pool invariance at component {c}: before={}, after={}",
                dev.id, pb[c], pa[c]
            ));
        }
    }

    // Pre-move neighbor-averaged refill_rho + refill + add_mass check
    let c_vels = lattice.velocities();
    let naxes = lattice.naxes();
    let mut refill_rhos = Vec::with_capacity(uncovered.len());
    let mut uncovered_u_old = Vec::with_capacity(uncovered.len() * 3);
    let mut flags_refill = flags_ms.clone();
    for &idx in uncovered {
        let cn = idx as usize;
        let x = (cn as u32 % nx) as i32;
        let y = ((cn as u32 / nx) % ny) as i32;
        let z = (cn as u32 / (nx * ny)) as i32;
        let mut r_sum = 0.0_f64;
        let mut r_cnt = 0.0_f64;
        for a in 1..=naxes {
            let nx_nb = (x + c_vels[a][0]).rem_euclid(nx as i32) as usize;
            let ny_nb = (y + c_vels[a][1]).rem_euclid(ny as i32) as usize;
            let nz_nb = (z + c_vels[a][2]).rem_euclid(nz as i32) as usize;
            let nb = (nz_nb * (ny as usize) + ny_nb) * (nx as usize) + nx_nb;
            if is_fluid_or_ms(flags_ms[nb]) {
                r_sum += rho_cur[nb] as f64;
                r_cnt += 1.0;
            }
        }
        refill_rhos.push(if r_cnt > 0.0 {
            (r_sum / r_cnt) as f32
        } else {
            1.0_f32
        });
        flags_refill[cn] = CELL_FLUID;
        uncovered_u_old.extend_from_slice(&[0.02_f32, 0.0, 0.0]);
    }
    let flags_refill_gpu = HostStaging::upload_slice(client, &flags_refill);
    let uncov_gpu = HostStaging::upload_slice(client, uncovered);
    let refill_rho_gpu = HostStaging::upload_slice(client, &refill_rhos);
    let uncov_u_gpu = HostStaging::upload_slice(client, &uncovered_u_old);
    launch_update_moving_flags(client, cfg, &flags_refill_gpu, &u);
    launch_refill(
        client,
        cfg,
        2,
        &fi,
        &flags_refill_gpu,
        &rho,
        &u,
        &uncov_gpu,
        &refill_rho_gpu,
        &uncov_u_gpu,
        uncovered.len() as u32,
    );
    launch_pool_cells(
        client,
        cfg,
        2,
        &fi,
        &flags_refill_gpu,
        &u,
        &all_cells_gpu,
        n_tot as u32,
        &pool_out_gpu,
    );
    HostStaging::sync(client)?;
    let rho_after_refill: Vec<f32> = HostStaging::read_typed(client, rho)?;
    for (&idx, &expected_r) in uncovered.iter().zip(refill_rhos.iter()) {
        if (rho_after_refill[idx as usize] - expected_r).abs() > 1e-6 {
            return Err(format!(
                "device {} refill({lattice:?}, fp16s={fp16s}) rho mismatch at {idx}: got={}, expected={expected_r}",
                dev.id, rho_after_refill[idx as usize]
            ));
        }
    }
    let pool_pre_add = sum_pool(&HostStaging::read_typed::<f32>(client, pool_out_gpu.clone())?);

    let add_cells: Vec<u32> = (0..32_u32).collect();
    let dm_vals = vec![0.01_f32; 32];
    let add_cells_gpu = HostStaging::upload_slice(client, &add_cells);
    let dm_gpu = HostStaging::upload_slice(client, &dm_vals);
    launch_add_mass(client, cfg, 2, &fi, &add_cells_gpu, &dm_gpu, 32);
    launch_pool_cells(
        client,
        cfg,
        2,
        &fi,
        &flags_refill_gpu,
        &u,
        &all_cells_gpu,
        n_tot as u32,
        &pool_out_gpu,
    );
    HostStaging::sync(client)?;
    let pool_post_add = sum_pool(&HostStaging::read_typed::<f32>(client, pool_out_gpu)?);
    let dm_measured = pool_post_add[0] - pool_pre_add[0];
    if (dm_measured - 0.32).abs() > pool_tol || (pool_post_add[1] - pool_pre_add[1]).abs() > sym_tol
    {
        return Err(format!(
            "device {} add_mass({lattice:?}, fp16s={fp16s}) pool delta mismatch: dm={dm_measured} (expected 0.32)",
            dev.id
        ));
    }

    Ok(())
}
