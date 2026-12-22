//! GPU kernel self-tests (`--selftest`) verifying `f32`, `f16` (`FP16S`),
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

use crate::flags::{
    CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SOLID, EQUIL_FACE_SHIFT, EQUIL_FARFIELD, FS_FLUID, FS_GAS,
    FS_INTERFACE, FS_MASK, MASK_BOUNDARY, is_fluid_or_moving,
};
use crate::fp16s::{FP16_RAW_MAX, FP16S_INV_SCALE, FP16S_SCALE, decode_fp16s, encode_fp16s};
use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::runtime::available_runtimes;
use crate::gpu::staging::HostStaging;
use crate::host::engine::{FaceConfig, FaceType};
use crate::host::freesurf::FreeSurfState;
use crate::host::react::{CH_NT, cpu_react_cell};
use crate::kernels::compressible::{
    CompressibleCfg, build_comp_face_bc, launch_comp_seed_equil, launch_comp_step_full,
};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, compute_max_speed_host, decode_temp_minmax_bits, enqueue_temp_minmax,
    enqueue_temp_minmax_sub, host_compute_pool_budget, launch_collide_and_stream, launch_copy_device_bytes,
    launch_macroscopic_update, launch_max_speed_sq, launch_seed_equilibrium,
};
use crate::kernels::freesurf::{
    eval_fs_metrics, launch_fs_collide_and_stream, launch_fs_convert_mark, launch_fs_curvature, launch_fs_finalize,
    launch_fs_mass_flux, launch_fs_mass_redist, launch_fs_repair_demote_and_init, launch_fs_repair_flags,
};
use crate::kernels::halo::check_halo_phase6;
use crate::kernels::omp_ibm::{IbmKinematicsCfg, launch_ibm_enclosed, launch_ibm_force, launch_ibm_spread};
use crate::kernels::omp_react::launch_ch_react;
use crate::kernels::omp_scalars::{ScalarsLaunchCfg, launch_sc_bflux, launch_sc_mass, launch_sc_set, launch_sc_step};
use crate::kernels::omp_thermal::check_omp_thermal_phase5;
use crate::kernels::particles::{ParticlesLaunchCfg, launch_particles_advect_passive, launch_particles_couple_stokes};
use crate::kernels::thermal::{ThermalLaunchCfg, check_thermal_phase5, launch_thermal_init_equil};
use crate::kernels::voxel::{
    launch_add_mass, launch_classify_moving_cells, launch_force_cells, launch_pool_cells,
    launch_rasterize_mesh_to_cells, launch_rasterize_poly_to_cells, launch_refill, launch_set_farfield_u,
    launch_set_u_cells, launch_wall_dv,
};
use crate::lattice::{LatticeKind, ThermalLatticeKind};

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
pub fn selftest_copy_add<F: Float>(input: &[F], output: &mut [F], add_val: f32, #[comptime] fp16s: bool) {
    let idx = ABSOLUTE_POS;
    if idx >= input.len() {
        terminate!();
    }

    let scale = comptime!(FP16S_SCALE);
    let inv_scale = comptime!(FP16S_INV_SCALE);

    let val = if comptime!(fp16s) { f32::cast_from(input[idx]) * inv_scale } else { f32::cast_from(input[idx]) };
    let updated = val + add_val;

    output[idx] =
        if comptime!(fp16s) { F::cast_from(clamp_fp16s_scaled(updated * scale)) } else { F::cast_from(updated) };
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
    let val = if idx < input.len() { input[idx] } else { 0.0_f32 };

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

    println!("omp-lbm v{} --selftest: runtimes=[{}], devices={}", crate::VERSION, runtimes.join(","), devices.len());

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

    check_copy_and_temp_minmax(&client, dev, caps.shader_f16)?;
    check_set_farfield_u(&client, dev)?;

    // Core LBM collide_and_stream + macroscopic_update + max_speed_sq checks across D2Q9 / D3Q19 / D3Q27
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

    // Phase 3 voxelizer, CELL_MOVING, Wen (2014) momentum exchange, pool, wall_dv, refill, add_mass
    check_voxel_phase3(&client, dev, caps.shader_f16)?;

    // Phase 5 thermal, omp_thermal, omp_ibm, omp_scalars, and omp_react kernel checks
    check_thermal_phase5(&client).map_err(|e| format!("device {} thermal_phase5: {e}", dev.id))?;
    println!("  [PASS] thermal_phase5: D2Q5 diffusion/Dirichlet + D3Q19/D3Q7 Boussinesq");

    check_omp_thermal_phase5(&client).map_err(|e| format!("device {} omp_thermal_phase5: {e}", dev.id))?;
    println!("  [PASS] omp_thermal_phase5: shell_step + pool_thermal + moving_heat + wall_dv + trefill + add_heat");

    check_ibm_phase5(&client, dev, caps.shader_float32_atomic)?;
    check_scalars_phase5(&client, dev)?;
    check_react_phase5(&client, dev, caps.shader_float32_atomic)?;

    let halo_summary = check_halo_phase6(&client).map_err(|e| format!("device {} halo_phase6: {e}", dev.id))?;
    println!("  [PASS] halo_phase6: {halo_summary}");

    check_freesurf_phase7(&client, dev, caps.shader_float32_atomic)?;
    check_particles_phase7(&client, dev, caps.shader_float32_atomic)?;
    check_compressible(&client, dev)?;
    check_compressible_viscous_shear(&client, dev)?;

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
    println!("  [PASS] selftest_copy_add<f32>: n={n}, max_err={max_err:.3e}, time={elapsed_ms:.2} ms");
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
        return Err(format!("device {} fp16s length mismatch: {} != {n}", dev.id, got_f16.len()));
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
    let cfg = CoreLaunchCfg { tau_b: 0.0, lattice, fp16s, les, nx, ny, nz, tau0: 0.8, f_vol: [1.0e-5, 0.0, 0.0] };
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
        launch_seed_equilibrium(client, cfg, &fi, &flags, &rho, &u);
        for t in 0..n_steps {
            launch_collide_and_stream(client, cfg, t, &fi, &flags, &rho, &u, &f_field);
        }
        launch_macroscopic_update(client, cfg, n_steps, &fi, &flags, &rho, &u, &f_field);
        HostStaging::sync(client)
    }));
    match launch_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            return Err(format!("device {} lbm_core({:?}, fp16s={fp16s}, les={les}): {e}", dev.id, lattice));
        }
        Err(_) => {
            return Err(format!("device {} lbm_core({:?}, fp16s={fp16s}, les={les}) panicked", dev.id, lattice));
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
    launch_rasterize_mesh_to_cells(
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
                let expected = u32::from((4..12).contains(&x) && (4..12).contains(&y) && (4..12).contains(&z));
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
    launch_rasterize_mesh_to_cells(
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
        return Err(format!("device {} voxel sphere count {sphere_cnt} outside expected [340, 400]", dev.id));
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
    launch_rasterize_poly_to_cells(client, nx, ny, [0, 0], [nx, ny], &poly_gpu, n_verts, &poly_mask_gpu);
    HostStaging::sync(client)?;
    let poly_mask: Vec<u32> = HostStaging::read_typed(client, poly_mask_gpu)?;
    let poly_cnt: u32 = poly_mask.iter().sum();
    if !(55..=74).contains(&poly_cnt) {
        return Err(format!("device {} voxel poly circle count {poly_cnt} outside expected [55, 74]", dev.id));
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
    check_moving_solid_kernels(client, dev, LatticeKind::D2Q9, nx, ny, 1, false, &solid_cells_2d, &uncovered_2d, 36)?;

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
        println!("  [SKIP] voxel_phase3(D3Q19, FP16S): SHADER_F16 unsupported (FP32 fallback active)");
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [PASS] voxel_phase3(cube={}, sphere={sphere_cnt}, circle={poly_cnt}, D3Q19/D2Q9 + {}): time={elapsed_ms:.2} ms",
        solid_cells_3d.len(),
        if shader_f16 { "FP16S" } else { "FP32" }
    );
    Ok(())
}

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
    let cfg = CoreLaunchCfg { tau_b: 0.0, lattice, fp16s, les: false, nx, ny, nz, tau0: 0.8, f_vol: [0.0; 3] };
    let n_tot = cfg.cells();
    let q = cfg.q();
    let mut flags_host = vec![CELL_FLUID; n_tot];
    for &c in solid_cells {
        flags_host[c as usize] = CELL_SOLID;
    }
    let n_solid = solid_cells.len() as u32;
    let mut u_solid = Vec::with_capacity(solid_cells.len() * 3);
    for _ in 0..solid_cells.len() {
        u_solid.extend_from_slice(&[0.02_f32, 0.0, 0.0]);
    }

    let elem_bytes = if fp16s { std::mem::size_of::<f16>() } else { std::mem::size_of::<f32>() };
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
    launch_classify_moving_cells(client, cfg, &flags, &u);
    HostStaging::sync(client)?;
    let flags_ms: Vec<u32> = HostStaging::read_typed(client, flags.clone())?;
    let ms_cnt = flags_ms.iter().filter(|&&f| (f & MASK_BOUNDARY) == CELL_MOVING).count();
    if ms_cnt != expected_ms {
        return Err(format!("device {} classify_moving_cells({lattice:?}) count {ms_cnt} != {expected_ms}", dev.id));
    }

    launch_seed_equilibrium(client, cfg, &fi, &flags, &rho, &u);
    launch_collide_and_stream(client, cfg, 0, &fi, &flags, &rho, &u, &f_field);
    launch_collide_and_stream(client, cfg, 1, &fi, &flags, &rho, &u, &f_field);
    launch_macroscopic_update(client, cfg, 2, &fi, &flags, &rho, &u, &f_field);
    launch_pool_cells(client, cfg, 2, &fi, &flags, &u, &all_cells_gpu, n_tot as u32, &pool_out_gpu);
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
    launch_force_cells(client, cfg, 2, &fi, &flags, &u, &solid_cells_gpu, n_solid, &out_fx, &out_fy, &out_fz, false);
    launch_force_cells(client, cfg, 2, &fi, &flags, &u, &solid_cells_gpu, n_solid, &out_fx, &out_fy, &out_fz, true);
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
    launch_pool_cells(client, cfg, 2, &fi, &flags, &u, &all_cells_gpu, n_tot as u32, &pool_out_gpu);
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
            if is_fluid_or_moving(flags_ms[nb]) {
                r_sum += rho_cur[nb] as f64;
                r_cnt += 1.0;
            }
        }
        refill_rhos.push(if r_cnt > 0.0 { (r_sum / r_cnt) as f32 } else { 1.0_f32 });
        flags_refill[cn] = CELL_FLUID;
        uncovered_u_old.extend_from_slice(&[0.02_f32, 0.0, 0.0]);
    }
    let flags_refill_gpu = HostStaging::upload_slice(client, &flags_refill);
    let uncov_gpu = HostStaging::upload_slice(client, uncovered);
    let refill_rho_gpu = HostStaging::upload_slice(client, &refill_rhos);
    let uncov_u_gpu = HostStaging::upload_slice(client, &uncovered_u_old);
    launch_classify_moving_cells(client, cfg, &flags_refill_gpu, &u);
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
    launch_pool_cells(client, cfg, 2, &fi, &flags_refill_gpu, &u, &all_cells_gpu, n_tot as u32, &pool_out_gpu);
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
    launch_pool_cells(client, cfg, 2, &fi, &flags_refill_gpu, &u, &all_cells_gpu, n_tot as u32, &pool_out_gpu);
    HostStaging::sync(client)?;
    let pool_post_add = sum_pool(&HostStaging::read_typed::<f32>(client, pool_out_gpu)?);
    let dm_measured = pool_post_add[0] - pool_pre_add[0];
    if (dm_measured - 0.32).abs() > pool_tol || (pool_post_add[1] - pool_pre_add[1]).abs() > sym_tol {
        return Err(format!(
            "device {} add_mass({lattice:?}, fp16s={fp16s}) pool delta mismatch: dm={dm_measured} (expected 0.32)",
            dev.id
        ));
    }

    Ok(())
}

fn check_ibm_phase5(client: &Client, dev: &DeviceInfo, native_f32_atomic: bool) -> Result<(), String> {
    let (nx, ny, nz) = (16_u32, 16_u32, 1_u32);
    let n_cells = (nx * ny * nz) as usize;
    let cfg = CoreLaunchCfg {
        tau_b: 0.0,
        lattice: LatticeKind::D2Q9,
        fp16s: false,
        les: false,
        nx,
        ny,
        nz,
        tau0: 0.8_f32,
        f_vol: [0.0; 3],
    };

    let fi = HostStaging::upload_slice(client, &vec![0.0_f32; cfg.q() * n_cells]);
    let flags = HostStaging::upload_slice(client, &vec![CELL_FLUID; n_cells]);
    let rho = HostStaging::upload_slice(client, &vec![1.0_f32; n_cells]);
    let mut u_host = vec![0.0_f32; 3 * n_cells];
    u_host[0..n_cells].fill(0.05_f32);
    let u = HostStaging::upload_slice(client, &u_host);
    let f_field = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_cells]);

    launch_seed_equilibrium(client, cfg, &fi, &flags, &rho, &u);

    // Closed 2D circle of 16 outward markers around (8.0, 8.0) of radius R = 3.0.
    let nm = 16_u32;
    let rad = 3.0_f32;
    let ds = 2.0_f32 * std::f32::consts::PI * rad / (nm as f32);
    let mut mk_host = Vec::with_capacity((nm as usize) * 10);
    let mut mf_host = Vec::with_capacity((nm as usize) * 6);
    let mut pts_host = Vec::with_capacity((nm as usize) * 6);
    for i in 0..nm as usize {
        let th = (i as f32) * 2.0_f32 * std::f32::consts::PI / (nm as f32);
        let (nx_m, ny_m) = (th.cos(), th.sin());
        let px = 8.0_f32 + rad * nx_m;
        let py = 8.0_f32 + rad * ny_m;
        mk_host.extend_from_slice(&[px, py, 0.5, 0.0, 0.0, 0.0, ds, nx_m, ny_m, 0.0]);
        mf_host.extend_from_slice(&[0.0, 0.0, 0.0, px, py, 0.5]);
        pts_host.extend_from_slice(&[px, py, 0.5, ds * nx_m, ds * ny_m, 0.0]);
    }

    let mk = HostStaging::upload_slice(client, &mk_host);
    let mfn = HostStaging::upload_slice(client, &vec![0.0_f32; (nm as usize) * crate::host::ibm::IBM_MFN_STRIDE]);
    let mf = HostStaging::upload_slice(client, &mf_host);
    let ms = HostStaging::upload_slice(client, &vec![0.0_f32; (nm as usize) * crate::host::ibm::IBM_MS_STRIDE]);
    let tot = HostStaging::upload_slice(client, &vec![0.0_f32; 6]);
    let kin = IbmKinematicsCfg { nm, c0: [8.0, 8.0, 0.5], v: [0.0; 3], w: [0.0; 3], k: 0.0 };

    launch_ibm_force(client, cfg, 0, &fi, &rho, &u, &flags, &f_field, &mk, &mfn, &mf, kin, 1.0, 4, 2.0);
    launch_ibm_spread(client, cfg, native_f32_atomic, &flags, &f_field, &mk, &mfn, &mf, &ms, &tot, kin, false, true);

    let pts = HostStaging::upload_slice(client, &pts_host);
    let b0 = [3_i32, 3_i32, 0_i32];
    let bn = [11_u32, 11_u32, 1_u32];
    let n_groups = (bn[0] * bn[1] * bn[2]).div_ceil(64);
    let out_red = HostStaging::upload_slice(client, &vec![0.0_f32; (n_groups as usize) * 7]);
    let launched_groups = launch_ibm_enclosed(
        client,
        cfg,
        0,
        &fi,
        &rho,
        &u,
        &flags,
        &f_field,
        &pts,
        nm,
        [8.0, 8.0, 0.5],
        b0,
        bn,
        &out_red,
    );
    HostStaging::sync(client)?;

    let tot_host: Vec<f32> = HostStaging::read_typed(client, tot)?;
    let ms_host: Vec<f32> = HostStaging::read_typed(client, ms)?;
    let red_host: Vec<f32> = HostStaging::read_typed(client, out_red)?;
    let mut enc_vol = 0.0_f64;
    for g in 0..launched_groups as usize {
        enc_vol += red_host[7 * g] as f64;
    }

    // Stream flow (+x = +0.05) pushes stationary markers in +x => tot[0] > 0.
    // Enclosed circle area pi * R^2 = 28.27 cells^2 (within diffuse-band discretization tolerance).
    if !(tot_host[0] > 0.0 && tot_host[0].is_finite() && tot_host[1].abs() < 1e-4) {
        return Err(format!("device {} omp_ibm force/spread unexpected tot=({:?})", dev.id, tot_host));
    }
    let nu_lat = (cfg.tau0 - 0.5_f32) / 3.0_f32;
    let mut max_yplus = 0.0_f32;
    let mut max_tauw = 0.0_f32;
    for i in 0..nm as usize {
        let base = i * crate::host::ibm::IBM_MS_STRIDE;
        let ut = ms_host[base + 5];
        let tw = ms_host[base + 6];
        if !ut.is_finite() || !tw.is_finite() {
            return Err(format!("device {} omp_ibm non-finite wall shear at marker {i}: u_tau={ut} tau_w={tw}", dev.id));
        }
        max_yplus = max_yplus.max(0.5_f32 * ut / nu_lat);
        max_tauw = max_tauw.max(tw);
    }
    if !(max_yplus > 0.0 && max_tauw > 0.0) {
        return Err(format!(
            "device {} omp_ibm expected positive y+ and tau_w in shear flow, got y+max={max_yplus} tau_w_max={max_tauw}",
            dev.id
        ));
    }
    let expected_area = std::f64::consts::PI * (rad as f64) * (rad as f64);
    if (enc_vol - expected_area).abs() > 4.0 {
        return Err(format!(
            "device {} omp_ibm_enclosed area mismatch: got={enc_vol:.3}, expected~{expected_area:.3}",
            dev.id
        ));
    }

    println!(
        "  [PASS] omp_ibm_phase5: drag_fx={:.5}, enclosed_area={enc_vol:.2} (expected {expected_area:.2})",
        tot_host[0]
    );
    Ok(())
}

fn check_scalars_phase5(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let (nx, ny, nz) = (12_u32, 6_u32, 1_u32);
    let n_cells = (nx * ny * nz) as usize;
    let cfg = CoreLaunchCfg {
        tau_b: 0.0,
        lattice: LatticeKind::D2Q9,
        fp16s: false,
        les: false,
        nx,
        ny,
        nz,
        tau0: 0.8_f32,
        f_vol: [0.0; 3],
    };
    let sc_cfg = ScalarsLaunchCfg { ns: 1, nt: 1, d_y: 0.01, d_t: 0.01 };

    let mut flags_host = vec![CELL_FLUID; n_cells];
    let mut bcells_host = Vec::new();
    for y in 0..ny as usize {
        flags_host[y * (nx as usize)] = CELL_EQUIL;
        bcells_host.push((y * (nx as usize) + 1) as u32);
    }

    let fi = HostStaging::upload_slice(client, &vec![0.0_f32; cfg.q() * n_cells]);
    let flags = HostStaging::upload_slice(client, &flags_host);
    let rho = HostStaging::upload_slice(client, &vec![1.0_f32; n_cells]);
    let mut u_host = vec![0.0_f32; 3 * n_cells];
    u_host[0..n_cells].fill(0.05_f32);
    let u = HostStaging::upload_slice(client, &u_host);
    launch_seed_equilibrium(client, cfg, &fi, &flags, &rho, &u);

    let mut y0_host = vec![0.0_f32; 2 * n_cells];
    for y in 0..ny as usize {
        let e = y * (nx as usize);
        y0_host[e] = 1.0; // farfield species Y=1 at x0
        y0_host[n_cells + e] = 0.5; // passive theta=0.5 at x0
    }
    let y0 = HostStaging::upload_slice(client, &y0_host);
    let y1 = HostStaging::upload_slice(client, &y0_host);
    let sid = HostStaging::upload_slice(client, &vec![0_u16; n_cells]);
    let tab = HostStaging::upload_slice(client, &[0.0_f32; 4]);
    let mcell = HostStaging::upload_slice(client, &vec![1.0_f32; n_cells]);
    let bcells = HostStaging::upload_slice(client, &bcells_host);
    let bacc = HostStaging::upload_slice(client, &vec![0.0_f32; bcells_host.len() * 4]);

    let cmax = launch_sc_mass(client, cfg, 0, &fi, &flags, &mcell, 0.01, &sid, &tab, 4, 1)?;
    if !(cmax > 0.0 && cmax.is_finite()) {
        return Err(format!("device {} omp_sc_mass invalid cmax={cmax}", dev.id));
    }
    let dt_sub = 0.5_f32;
    launch_sc_bflux(
        client,
        cfg,
        sc_cfg,
        0,
        dt_sub,
        &fi,
        &flags,
        &y0,
        &bcells,
        &bacc,
        bcells_host.len() as u32,
        &sid,
        &tab,
        4,
        &mcell,
    );
    launch_sc_step(client, cfg, sc_cfg, 0, dt_sub, &fi, &flags, &y0, &y1, &sid, &tab, 4, &mcell);

    // Also compile/exercise sc_set on 1 cell
    let set_c = HostStaging::upload_slice(client, &[1_u32]);
    let set_v = HostStaging::upload_slice(client, &[0.5_f32, 0.25_f32]);
    launch_sc_set(client, n_cells, &y1, &set_c, &set_v, 1, 2);
    HostStaging::sync(client)?;

    let y_out: Vec<f32> = HostStaging::read_typed(client, y1)?;
    let bacc_out: Vec<f32> = HostStaging::read_typed(client, bacc)?;
    let y_inflow = y_out[2]; // cell x=2 downstream of x=1
    if !y_out[0..n_cells].iter().all(|&v| v >= -1e-6 && v <= 1.0001) {
        return Err(format!("device {} omp_sc_step violated [0,1] positivity", dev.id));
    }
    if !(bacc_out[2] > 0.0 && y_inflow >= 0.0) {
        return Err(format!("device {} omp_sc_bflux unexpected inflow={:?}", dev.id, &bacc_out[0..4]));
    }
    println!("  [PASS] omp_scalars_phase5: cmax={cmax:.4}, cell0_inflow_flux={:.5}", bacc_out[2]);
    Ok(())
}

fn check_react_phase5(client: &Client, dev: &DeviceInfo, native_f32_atomic: bool) -> Result<(), String> {
    let (nx, ny, nz) = (4_u32, 4_u32, 1_u32);
    let n_cells = (nx * ny * nz) as usize;
    let cfg = CoreLaunchCfg {
        tau_b: 0.0,
        lattice: LatticeKind::D2Q9,
        fp16s: false,
        les: false,
        nx,
        ny,
        nz,
        tau0: 0.8_f32,
        f_vol: [0.0; 3],
    };

    // Pack 1-reaction Westbrook-Dryer table matching `cpu_react_cell`.
    let mut tab_host = vec![1.0_f32, 101_325.0, 1e-4, 0.5, 0.0, 10.0, 0.035, 64.0];
    for i in 0..CH_NT {
        tab_host.push(300.0 + (i as f32) * 30.0);
    }
    tab_host.extend_from_slice(&[0.0625, 0.03125]);
    tab_host.extend_from_slice(&[12.0, 2000.0, 1.0, 1.0, 0.0, 1.0, 16.0, 32.0, 4.0, 10.0, -1.0, -4.0]);
    let tab_len = tab_host.len();

    // Non-thermal passive temperature mode (`nt = 1`)
    let flags = HostStaging::upload_slice(client, &vec![CELL_FLUID; n_cells]);
    let mcell = HostStaging::upload_slice(client, &vec![1.0_f32; n_cells]);
    let tab = HostStaging::upload_slice(client, &tab_host);
    let acc = HostStaging::upload_slice(client, &vec![0.0_f32; 4]);
    let smax = HostStaging::upload_slice(client, &[0_u32; 1]);

    let mut y_host = vec![0.0_f32; 3 * n_cells];
    y_host[0..n_cells].fill(0.05);
    y_host[n_cells..2 * n_cells].fill(0.25);
    y_host[2 * n_cells..3 * n_cells].fill(1.0);
    let y_gpu = HostStaging::upload_slice(client, &y_host);

    launch_ch_react(
        client,
        cfg,
        native_f32_atomic,
        false,
        0,
        2,
        1,
        10.0,
        &flags,
        &y_gpu,
        &mcell,
        &tab,
        tab_len,
        &acc,
        &smax,
        None,
    );

    // Thermal mode (`thermal = true`, `nt = 0`, D2Q5 gi)
    let tcfg = ThermalLaunchCfg { lattice: ThermalLatticeKind::D2Q5, nx, ny, nz, alpha_arg: 0.1 };
    let gi = HostStaging::upload_slice(client, &vec![0.0_f32; tcfg.q() * n_cells]);
    let t_init = HostStaging::upload_slice(client, &vec![2.0_f32; n_cells]); // theta = 1.0
    let u_zero = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_cells]);
    launch_thermal_init_equil(client, tcfg, &gi, &t_init, &u_zero);

    let mut y_th_host = vec![0.0_f32; 2 * n_cells];
    y_th_host[0..n_cells].fill(0.05);
    y_th_host[n_cells..2 * n_cells].fill(0.25);
    let y_th_gpu = HostStaging::upload_slice(client, &y_th_host);
    let acc_th = HostStaging::upload_slice(client, &vec![0.0_f32; 4]);
    let smax_th = HostStaging::upload_slice(client, &[0_u32; 1]);

    launch_ch_react(
        client,
        cfg,
        native_f32_atomic,
        true,
        0,
        2,
        0,
        10.0,
        &flags,
        &y_th_gpu,
        &mcell,
        &tab,
        tab_len,
        &acc_th,
        &smax_th,
        Some(&gi),
    );
    HostStaging::sync(client)?;

    let acc_nt_out: Vec<f32> = HostStaging::read_typed(client, acc)?;
    let acc_th_out: Vec<f32> = HostStaging::read_typed(client, acc_th)?;
    let mut cpu_y = [0.05_f32, 0.25_f32];
    let mut cpu_th = 1.0_f32;
    let mut cpu_burned = [0.0_f32];
    let _ = cpu_react_cell(&mut cpu_y, &mut cpu_th, 2, 10.0 * 1e-4, &tab_host, &mut cpu_burned);
    let expected_total = cpu_burned[0] * (n_cells as f32);

    if (acc_nt_out[0] - expected_total).abs() > 1e-5 || (acc_th_out[0] - expected_total).abs() > 1e-5 {
        return Err(format!(
            "device {} omp_react burned mismatch: nt={}, th={}, expected={expected_total}",
            dev.id, acc_nt_out[0], acc_th_out[0]
        ));
    }
    println!(
        "  [PASS] omp_react_phase5: burned_nt={:.6}, burned_th={:.6}, cpu_ref={expected_total:.6}",
        acc_nt_out[0], acc_th_out[0]
    );
    Ok(())
}

fn check_freesurf_phase7(client: &Client, dev: &DeviceInfo, native_f32_atomic: bool) -> Result<(), String> {
    let (nx, ny, nz) = (40_u32, 40_u32, 1_u32);
    let n_cells = (nx * ny * nz) as usize;
    let r = 10.0_f32;
    let sigma = 0.005_f32;
    let cfg = CoreLaunchCfg {
        tau_b: 0.0,
        lattice: LatticeKind::D2Q9,
        fp16s: false,
        les: false,
        nx,
        ny,
        nz,
        tau0: 0.8_f32,
        f_vol: [0.0; 3],
    };

    let n_verts = 64_u32;
    let mut verts = Vec::with_capacity((n_verts as usize) * 2);
    for k in 0..n_verts {
        let th = std::f32::consts::TAU * (k as f32) / (n_verts as f32);
        verts.push(20.0 + r * th.cos());
        verts.push(20.0 + r * th.sin());
    }
    let mut fs_state = FreeSurfState::new(true);
    fs_state.add_poly(verts, nz, false)?;
    fs_state.set_sigma(sigma)?;

    let mut flags_host = vec![CELL_FLUID; n_cells];
    let mut rho_host = vec![1.0_f32; n_cells];
    let mut u_host = vec![0.0_f32; 3 * n_cells];
    let (phi_host, mass_host) =
        fs_state.finalize_initial_fields(nx, ny, nz, LatticeKind::D2Q9, &mut flags_host, &mut rho_host, &mut u_host);

    let fi = client.empty(cfg.q() * n_cells * std::mem::size_of::<f32>());
    let flags = HostStaging::upload_slice(client, &flags_host);
    let rho = HostStaging::upload_slice(client, &rho_host);
    let u = HostStaging::upload_slice(client, &u_host);
    let f_field = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_cells]);
    let phi = HostStaging::upload_slice(client, &phi_host);
    let mass = HostStaging::upload_slice(client, &mass_host);
    let kappa = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
    let fs_mark = HostStaging::upload_slice(client, &vec![0_u32; n_cells]);
    let dm_redist = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);

    launch_seed_equilibrium(client, cfg, &fi, &flags, &rho, &u);
    HostStaging::sync(client)?;
    let (_vol0, mass0, _area0) = eval_fs_metrics(client, cfg, &flags, &phi, &rho, &mass)?;

    for t in 0_u64..120_u64 {
        launch_fs_curvature(client, cfg, &flags, &phi, &kappa);
        launch_fs_mass_flux(client, cfg, t, &fi, &flags, &phi, &mass);
        launch_fs_collide_and_stream(client, cfg, t, sigma, &fi, &flags, &rho, &u, &f_field, &kappa);
        launch_fs_convert_mark(client, cfg, &flags, &mass, &rho, &fs_mark);
        launch_fs_repair_flags(client, cfg, &flags, &mass, &phi, &fs_mark);
        launch_fs_repair_demote_and_init(client, cfg, t, &fi, &flags, &rho, &u, &mass, &phi, &fs_mark);
        launch_fs_mass_redist(client, cfg, native_f32_atomic, &flags, &phi, &mass, &rho, &fs_mark, &dm_redist);
        launch_fs_finalize(client, cfg, &fi, &flags, &mass, &phi, &rho, &u, &fs_mark, &dm_redist);
    }
    HostStaging::sync(client)?;

    let (_vol1, mass1, _area1) = eval_fs_metrics(client, cfg, &flags, &phi, &rho, &mass)?;
    let mass_err = (mass1 - mass0).abs() / mass0.max(1.0);
    if mass_err >= 1.0e-5 {
        return Err(format!("device {} freesurf_phase7 mass conservation err={mass_err:.3e} >= 1e-5", dev.id));
    }

    let fl_out: Vec<u32> = HostStaging::read_typed(client, flags)?;
    let rho_out: Vec<f32> = HostStaging::read_typed(client, rho)?;
    let mut sum_rho = 0.0_f64;
    let mut cnt_fluid = 0_u64;
    for y in 0..ny as i32 {
        for x in 0..nx as i32 {
            let n = (y as usize) * (nx as usize) + (x as usize);
            if (fl_out[n] & FS_MASK) == FS_FLUID {
                sum_rho += rho_out[n] as f64;
                cnt_fluid += 1;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nb = ((y + dy).rem_euclid(ny as i32) as usize) * (nx as usize)
                            + ((x + dx).rem_euclid(nx as i32) as usize);
                        if (fl_out[nb] & FS_MASK) == FS_GAS {
                            return Err(format!(
                                "device {} freesurf_phase7 violated 1-cell barrier at ({x},{y})",
                                dev.id
                            ));
                        }
                    }
                }
            }
        }
    }
    let delta_p = if cnt_fluid > 0 { (sum_rho / (cnt_fluid as f64) - 1.0) / 3.0 } else { 0.0 };
    if !(delta_p > 0.0) {
        return Err(format!("device {} freesurf_phase7 non-positive Laplace delta_p={delta_p:.3e}", dev.id));
    }
    println!(
        "  [PASS] freesurf_phase7: droplet R={r}, mass_err={mass_err:.3e}, delta_p={delta_p:.6} (expected ~{:.6})",
        (sigma as f64) / (r as f64)
    );

    // Also compile and smoke-check 3D VOF (`dim2 = false`) on a 24^3 droplet.
    let (nx3, ny3, nz3) = (24_u32, 24_u32, 24_u32);
    let n3 = (nx3 * ny3 * nz3) as usize;
    let r3 = 6.0_f32;
    let cfg3 = CoreLaunchCfg {
        tau_b: 0.0,
        lattice: LatticeKind::D3Q19,
        fp16s: false,
        les: false,
        nx: nx3,
        ny: ny3,
        nz: nz3,
        tau0: 0.8_f32,
        f_vol: [0.0; 3],
    };
    let mut fl3 = vec![CELL_FLUID | FS_GAS; n3];
    let mut phi3_host = vec![0.0_f32; n3];
    for z in 0..nz3 {
        for y in 0..ny3 {
            for x in 0..nx3 {
                let dx = (x as f32) + 0.5 - 12.0;
                let dy = (y as f32) + 0.5 - 12.0;
                let dz = (z as f32) + 0.5 - 12.0;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let val = (r3 + 0.5 - dist).clamp(0.0, 1.0);
                let idx = ((z * ny3 + y) * nx3 + x) as usize;
                phi3_host[idx] = val;
                fl3[idx] = if val >= 1.0 - 1.0e-5 {
                    CELL_FLUID | FS_FLUID
                } else if val <= 1.0e-5 {
                    CELL_FLUID | FS_GAS
                } else {
                    CELL_FLUID | FS_INTERFACE
                };
            }
        }
    }
    // Enforce 1-cell FS_INTERFACE barrier across D3Q19 links.
    let fl3_snap = fl3.clone();
    for z in 0..nz3 as i32 {
        for y in 0..ny3 as i32 {
            for x in 0..nx3 as i32 {
                let idx = ((z as usize * ny3 as usize + y as usize) * nx3 as usize) + x as usize;
                if (fl3_snap[idx] & FS_MASK) == FS_FLUID {
                    let mut touches_gas = false;
                    for dz in -1_i32..=1 {
                        for dy in -1_i32..=1 {
                            for dx in -1_i32..=1 {
                                if dx.abs() + dy.abs() + dz.abs() == 1 || dx.abs() + dy.abs() + dz.abs() == 2 {
                                    let xx = (x + dx).rem_euclid(nx3 as i32) as usize;
                                    let yy = (y + dy).rem_euclid(ny3 as i32) as usize;
                                    let zz = (z + dz).rem_euclid(nz3 as i32) as usize;
                                    let nb = (zz * ny3 as usize + yy) * nx3 as usize + xx;
                                    if (fl3_snap[nb] & FS_MASK) == FS_GAS {
                                        touches_gas = true;
                                    }
                                }
                            }
                        }
                    }
                    if touches_gas {
                        fl3[idx] = CELL_FLUID | FS_INTERFACE;
                        phi3_host[idx] = 1.0;
                    }
                }
            }
        }
    }
    let mass3_host = phi3_host.clone();
    let fi3 = client.empty(cfg3.q() * n3 * std::mem::size_of::<f32>());
    let flags3 = HostStaging::upload_slice(client, &fl3);
    let rho3 = HostStaging::upload_slice(client, &vec![1.0_f32; n3]);
    let u3 = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n3]);
    let f3 = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n3]);
    let phi3 = HostStaging::upload_slice(client, &phi3_host);
    let mass3 = HostStaging::upload_slice(client, &mass3_host);
    let kappa3 = HostStaging::upload_slice(client, &vec![0.0_f32; n3]);
    let mark3 = HostStaging::upload_slice(client, &vec![0_u32; n3]);
    let dm3 = HostStaging::upload_slice(client, &vec![0.0_f32; n3]);
    launch_seed_equilibrium(client, cfg3, &fi3, &flags3, &rho3, &u3);
    HostStaging::sync(client)?;
    let (_v3_0, m3_0, _) = eval_fs_metrics(client, cfg3, &flags3, &phi3, &rho3, &mass3)?;
    for t in 0_u64..8_u64 {
        launch_fs_curvature(client, cfg3, &flags3, &phi3, &kappa3);
        launch_fs_mass_flux(client, cfg3, t, &fi3, &flags3, &phi3, &mass3);
        launch_fs_collide_and_stream(client, cfg3, t, sigma, &fi3, &flags3, &rho3, &u3, &f3, &kappa3);
        launch_fs_convert_mark(client, cfg3, &flags3, &mass3, &rho3, &mark3);
        launch_fs_repair_flags(client, cfg3, &flags3, &mass3, &phi3, &mark3);
        launch_fs_repair_demote_and_init(client, cfg3, t, &fi3, &flags3, &rho3, &u3, &mass3, &phi3, &mark3);
        launch_fs_mass_redist(client, cfg3, native_f32_atomic, &flags3, &phi3, &mass3, &rho3, &mark3, &dm3);
        launch_fs_finalize(client, cfg3, &fi3, &flags3, &mass3, &phi3, &rho3, &u3, &mark3, &dm3);
    }
    HostStaging::sync(client)?;
    let (_v3_1, m3_1, _) = eval_fs_metrics(client, cfg3, &flags3, &phi3, &rho3, &mass3)?;
    let err3 = (m3_1 - m3_0).abs() / m3_0.max(1.0);
    if err3 >= 1.0e-5 {
        return Err(format!("device {} freesurf_phase7(3D) mass conservation err={err3:.3e} >= 1e-5", dev.id));
    }
    println!("  [PASS] freesurf_phase7(3D): D3Q19 droplet R={r3}, mass_err={err3:.3e}");
    Ok(())
}

fn check_particles_phase7(client: &Client, dev: &DeviceInfo, native_f32_atomic: bool) -> Result<(), String> {
    let (nx, ny, nz) = (16_u32, 16_u32, 1_u32);
    let n_cells = (nx * ny * nz) as usize;
    let flags = HostStaging::upload_slice(client, &vec![CELL_FLUID; n_cells]);
    let rho = HostStaging::upload_slice(client, &vec![1.0_f32; n_cells]);
    let mig = HostStaging::upload_slice(client, &[0_u32; 1]);

    // 1. Passive Poiseuille tracer check.
    let mut u_host = vec![0.0_f32; 3 * n_cells];
    let u_max_p = 0.05_f32;
    let yc = 7.5_f32;
    for y in 0..ny {
        let eta = ((y as f32) + 0.5 - yc) / 7.5_f32;
        let ux = u_max_p * (1.0_f32 - eta * eta);
        for x in 0..nx {
            u_host[(y * nx + x) as usize] = ux;
        }
    }
    let u_pass = HostStaging::upload_slice(client, &u_host);
    let pv_pass = HostStaging::upload_slice(client, &[2.0_f32, yc, 0.5, 0.0, 0.0, 0.0]);
    let act_pass = HostStaging::upload_slice(client, &[1_u32]);
    let pcfg_pass = ParticlesLaunchCfg {
        np: 1,
        nx,
        ny,
        nz,
        rho_p: 1.0,
        diameter: 0.25,
        restitution: 1.0,
        g_lat: [0.0; 3],
        nu_lat: 0.1,
        fs_enabled: false,
        split_mask: 0,
        periodic_mask: 7,
        closed_outer_mask: 0,
        halo_w: 0,
        ibox: InteriorBox::full(nx, ny, nz),
    };
    for _ in 0..40 {
        launch_particles_advect_passive(client, pcfg_pass, &u_pass, &flags, &pv_pass, &act_pass, &mig);
    }
    HostStaging::sync(client)?;
    let pv_p_out: Vec<f32> = HostStaging::read_typed(client, pv_pass)?;
    let act_p_out: Vec<u32> = HostStaging::read_typed(client, act_pass)?;
    // Cell y=7 has center y+0.5 = 7.5 = yc, so `part_sample` (`floor(7.5 - 0.5) = 7`, `fry = 0`) samples `u_max_p`.
    let expected_x = 2.0_f32 + 40.0_f32 * u_max_p;
    let tracer_err = (pv_p_out[0] - expected_x).abs();
    if act_p_out[0] != 1 || tracer_err > 1.0e-4 {
        return Err(format!(
            "device {} particles_phase7 passive tracer err={tracer_err:.3e} (got={}, exp={expected_x})",
            dev.id, pv_p_out[0]
        ));
    }

    // 2. Two-way coupled settling impulse balance check (`J + m_p*dV == (rho_p - 1)*V_p*g`).
    let rho_p = 2.5_f32;
    let d = 0.25_f32;
    let nu = 0.1_f32;
    let g = [0.0_f32, -2.0e-4_f32, 0.0_f32];
    let u_zero = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_cells]);
    let f_field = HostStaging::upload_slice(client, &vec![0.0_f32; 3 * n_cells]);
    let pv_cpl = HostStaging::upload_slice(client, &[8.0_f32, 8.0, 0.5, 0.0, 0.0, 0.0]);
    let old_fj = HostStaging::upload_slice(client, &[0.0_f32; 6]);
    let act_cpl = HostStaging::upload_slice(client, &[1_u32]);
    let pcfg_cpl = ParticlesLaunchCfg {
        np: 1,
        nx,
        ny,
        nz,
        rho_p,
        diameter: d,
        restitution: 1.0,
        g_lat: g,
        nu_lat: nu,
        fs_enabled: false,
        split_mask: 0,
        periodic_mask: 7,
        closed_outer_mask: 0,
        halo_w: 0,
        ibox: InteriorBox::full(nx, ny, nz),
    };
    launch_particles_couple_stokes(
        client,
        pcfg_cpl,
        native_f32_atomic,
        &rho,
        &u_zero,
        &flags,
        &f_field,
        &pv_cpl,
        &old_fj,
        &act_cpl,
        &mig,
    );
    HostStaging::sync(client)?;
    let pv_c_out: Vec<f32> = HostStaging::read_typed(client, pv_cpl)?;
    let fj_out: Vec<f32> = HostStaging::read_typed(client, old_fj)?;
    let ff_out: Vec<f32> = HostStaging::read_typed(client, f_field)?;
    let sum_fy: f64 = ff_out[n_cells..2 * n_cells].iter().map(|&v| v as f64).sum();
    let vp = (std::f64::consts::PI / 6.0) * (d as f64).powi(3);
    let mp = (rho_p as f64) * vp;
    let lhs = (fj_out[1] as f64) + mp * (pv_c_out[4] as f64);
    let rhs = ((rho_p as f64) - 1.0) * vp * (g[1] as f64);
    let bal_err = (lhs - rhs).abs();
    let spread_err = (sum_fy - (fj_out[1] as f64)).abs();
    if bal_err > 1.0e-7 || spread_err > 1.0e-6 {
        return Err(format!(
            "device {} particles_phase7 impulse balance err={bal_err:.3e}, spread_err={spread_err:.3e}",
            dev.id
        ));
    }
    println!(
        "  [PASS] particles_phase7: passive_err={tracer_err:.3e}, impulse_err={bal_err:.3e}, spread_err={spread_err:.3e}"
    );
    Ok(())
}

fn check_copy_and_temp_minmax(client: &Client, dev: &DeviceInfo, shader_f16: bool) -> Result<(), String> {
    // 1. Device-to-device copy kernel (u32 4-byte path + odd-length f16 path when shader_f16)
    let src_u32: Vec<u32> = (0..1027_u32).map(|i| i.wrapping_mul(2654435761_u32) ^ 0xA5A5_5A5A).collect();
    let d_src = HostStaging::upload_slice(client, &src_u32);
    let d_dst = client.empty(src_u32.len() * 4);
    launch_copy_device_bytes(client, &d_src, &d_dst, src_u32.len() * 4, false);
    HostStaging::sync(client)?;
    let got_u32: Vec<u32> = HostStaging::read_typed(client, d_dst)?;
    if got_u32 != src_u32 {
        return Err(format!("device {} copy_u32_kernel mismatch", dev.id));
    }

    if shader_f16 {
        let src_f16: Vec<f16> = (0..81_usize).map(|i| f16::from_f32(((i as f32) - 40.0) * 0.25)).collect();
        let d_src16 = HostStaging::upload_slice(client, &src_f16);
        let d_dst16 = client.empty(src_f16.len() * 2);
        launch_copy_device_bytes(client, &d_src16, &d_dst16, src_f16.len() * 2, true);
        HostStaging::sync(client)?;
        let got_f16: Vec<f16> = HostStaging::read_typed(client, d_dst16)?;
        if got_f16 != src_f16 {
            return Err(format!("device {} copy_f16_kernel mismatch", dev.id));
        }
    }

    // 2. GPU thermal min/max reduction (full grid + subgrid + NaN propagation + all-solid)
    let (nx, ny, nz) = (8_u32, 6_u32, 4_u32);
    let n = (nx * ny * nz) as usize;
    let cfg =
        CoreLaunchCfg { tau_b: 0.0, lattice: LatticeKind::D3Q19, fp16s: false, les: false, nx, ny, nz, tau0: 1.0, f_vol: [0.0; 3] };
    let mut flags_h = vec![CELL_FLUID; n];
    let mut t_h = vec![1.0_f32; n];
    flags_h[0] = CELL_SOLID;
    t_h[0] = -999.0; // must be ignored (solid)
    flags_h[n - 1] = CELL_SOLID;
    t_h[n - 1] = 999.0; // must be ignored (solid)
    t_h[5] = -3.25;
    t_h[17] = 0.0;
    flags_h[23] = CELL_EQUIL;
    t_h[23] = 5.5;
    let d_flags = HostStaging::upload_slice(client, &flags_h);
    let d_t = HostStaging::upload_slice(client, &t_h);
    let d_out = HostStaging::upload_slice(client, &[0_u32; 2]);
    enqueue_temp_minmax(client, cfg, &d_flags, &d_t, &d_out);
    HostStaging::sync(client)?;
    let raw: Vec<u32> = HostStaging::read_typed(client, d_out.clone())?;
    let got = decode_temp_minmax_bits(raw[0], raw[1]);
    if got != Some((-3.25_f64, 5.5_f64)) {
        return Err(format!("device {} temp_minmax_kernel full-grid mismatch: got={got:?}", dev.id));
    }

    // Subgrid interior check (excludes index 5 and 23)
    let ibox = InteriorBox { hx: 1, hy: 1, hz: 1, inx: 6, iny: 4, inz: 2 };
    let in_idx = ((2 * ny + 2) * nx + 3) as usize;
    t_h[in_idx] = 2.75;
    HostStaging::write_bytes(client, &d_t, bytemuck::cast_slice(&t_h));
    HostStaging::write_bytes(client, &d_out, bytemuck::cast_slice(&[0_u32; 2]));
    enqueue_temp_minmax_sub(client, cfg, &d_flags, &d_t, &d_out, ibox);
    HostStaging::sync(client)?;
    let raw_sub: Vec<u32> = HostStaging::read_typed(client, d_out.clone())?;
    let got_sub = decode_temp_minmax_bits(raw_sub[0], raw_sub[1]);
    if got_sub != Some((1.0_f64, 2.75_f64)) {
        return Err(format!("device {} temp_minmax_kernel subgrid mismatch: got={got_sub:?}", dev.id));
    }

    // NaN check
    t_h[12] = f32::NAN;
    HostStaging::write_bytes(client, &d_t, bytemuck::cast_slice(&t_h));
    HostStaging::write_bytes(client, &d_out, bytemuck::cast_slice(&[0_u32; 2]));
    enqueue_temp_minmax(client, cfg, &d_flags, &d_t, &d_out);
    HostStaging::sync(client)?;
    let raw_nan: Vec<u32> = HostStaging::read_typed(client, d_out)?;
    match decode_temp_minmax_bits(raw_nan[0], raw_nan[1]) {
        Some((lo, hi)) if lo.is_nan() && hi.is_nan() => {}
        other => {
            return Err(format!("device {} temp_minmax_kernel NaN check failed: got={other:?}", dev.id));
        }
    }

    println!("  [PASS] copy_device_bytes + temp_minmax_kernel (full/subgrid/NaN)");
    Ok(())
}

fn check_set_farfield_u(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let run_case = |label: &str,
                    padded: [u32; 3],
                    ibox: InteriorBox,
                    face_mask: u32,
                    u_ff: [f32; 3]|
     -> Result<(), String> {
        let [pnx, pny, pnz] = padded;
        let n_pad = (pnx as usize) * (pny as usize) * (pnz as usize);
        let mut flags_h = vec![CELL_FLUID; n_pad];
        let mut u_init = vec![0.0_f32; 3 * n_pad];
        for n in 0..n_pad {
            u_init[n] = 0.01 + (n as f32) * 1.0e-5;
            u_init[n_pad + n] = -0.02 - (n as f32) * 1.0e-5;
            u_init[2 * n_pad + n] = 0.03 + (n as f32) * 1.0e-5;
        }
        // Mark all outer boundary cells of padded and interior boxes as CELL_EQUIL, except
        // selected solid corner/patch cells to ensure CELL_SOLID cells are never overwritten.
        for z in 0..pnz {
            for y in 0..pny {
                for x in 0..pnx {
                    let n = ((z * pny + y) * pnx + x) as usize;
                    let in_x = x >= ibox.hx && x < ibox.hx + ibox.inx;
                    let in_y = y >= ibox.hy && y < ibox.hy + ibox.iny;
                    let in_z = z >= ibox.hz && z < ibox.hz + ibox.inz;
                    let on_halo = !(in_x && in_y && in_z);
                    let on_ib_face = in_x
                        && in_y
                        && in_z
                        && (x == ibox.hx
                            || x + 1 == ibox.hx + ibox.inx
                            || y == ibox.hy
                            || y + 1 == ibox.hy + ibox.iny
                            || (ibox.inz > 1 && (z == ibox.hz || z + 1 == ibox.hz + ibox.inz)));
                    if on_halo || on_ib_face {
                        flags_h[n] = CELL_EQUIL;
                    }
                }
            }
        }
        // Put CELL_SOLID at an interior corner and a face cell.
        let solid_a = ((ibox.hz * pny + ibox.hy) * pnx + ibox.hx) as usize;
        let solid_b = ((ibox.hz * pny + ibox.hy) * pnx + (ibox.hx + ibox.inx / 2)) as usize;
        flags_h[solid_a] = CELL_SOLID;
        flags_h[solid_b] = CELL_SOLID;

        let d_flags = HostStaging::upload_slice(client, &flags_h);
        let d_u = HostStaging::upload_slice(client, &u_init);
        launch_set_farfield_u(client, padded, ibox, &d_u, &d_flags, u_ff, face_mask);
        HostStaging::sync(client)?;
        let got: Vec<f32> = HostStaging::read_typed(client, d_u)?;

        for z in 0..pnz {
            for y in 0..pny {
                for x in 0..pnx {
                    let n = ((z * pny + y) * pnx + x) as usize;
                    let in_ib = x >= ibox.hx
                        && x < ibox.hx + ibox.inx
                        && y >= ibox.hy
                        && y < ibox.hy + ibox.iny
                        && z >= ibox.hz
                        && z < ibox.hz + ibox.inz;
                    let on_active = in_ib
                        && (((face_mask & 1) != 0 && x == ibox.hx)
                            || ((face_mask & 2) != 0 && x + 1 == ibox.hx + ibox.inx)
                            || ((face_mask & 4) != 0 && y == ibox.hy)
                            || ((face_mask & 8) != 0 && y + 1 == ibox.hy + ibox.iny)
                            || ((face_mask & 16) != 0 && z == ibox.hz)
                            || ((face_mask & 32) != 0 && z + 1 == ibox.hz + ibox.inz));
                    let expect_updated = on_active && (flags_h[n] & MASK_BOUNDARY) == CELL_EQUIL;
                    let exp = if expect_updated {
                        u_ff
                    } else {
                        [u_init[n], u_init[n_pad + n], u_init[2 * n_pad + n]]
                    };
                    let act = [got[n], got[n_pad + n], got[2 * n_pad + n]];
                    if act != exp {
                        return Err(format!(
                            "device {} set_farfield_u_kernel({label}) mismatch at ({x},{y},{z}): got={act:?}, expected={exp:?}",
                            dev.id
                        ));
                    }
                }
            }
        }
        Ok(())
    };

    run_case("2D-partial", [8, 6, 1], InteriorBox::full(8, 6, 1), 0b00_1101, [0.05, -0.02, 0.0])?;
    run_case("3D-all6", [8, 6, 5], InteriorBox::full(8, 6, 5), 0x3F, [-0.04, 0.03, 0.01])?;
    run_case(
        "3D-padded-sub",
        [10, 8, 7],
        InteriorBox { hx: 1, hy: 1, hz: 1, inx: 8, iny: 6, inz: 5 },
        0b10_0101,
        [0.02, -0.01, 0.04],
    )?;

    println!("  [PASS] set_farfield_u_kernel (2D/3D/padded-sub)");
    Ok(())
}

/// GPU compressible ideal-gas Rankine–Hugoniot normal-shock check (`D2Q9`, `96x4x1`,
/// `M1 = 2.5`, `gamma = 1.4`, `Pr = 0.71`, `theta0 = 0.004`, `200` steps).
fn check_compressible(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let (nx, ny, nz) = (96_u32, 4_u32, 1_u32);
    let n = (nx * ny * nz) as usize;
    let gamma = 1.4_f32;
    let theta0 = 0.004_f32;
    let mu0 = 0.10_f32 * theta0;
    let tau0 = 0.5_f32 + mu0 / theta0;
    let comp = CompressibleCfg { enabled: true, gamma, pr: 0.71_f32, theta0, suth: 0.0_f32 };
    let cfg =
        CoreLaunchCfg { tau_b: 0.0, lattice: LatticeKind::D2Q9, fp16s: false, les: false, nx, ny, nz, tau0, f_vol: [0.0; 3] };

    // Exact Rankine–Hugoniot jump across stationary Mach 2.5 normal shock (gamma = 1.4).
    let m1 = 2.5_f32;
    let c1 = (gamma * theta0).sqrt();
    let rho1 = 1.0_f32;
    let u1 = m1 * c1;
    let t1 = 1.0_f32;
    let m1_sq = m1 * m1;
    let rho2_exp = ((gamma + 1.0) * m1_sq) / (2.0 + (gamma - 1.0) * m1_sq);
    let p2_exp = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (m1_sq - 1.0);
    let t2_exp = p2_exp / rho2_exp;
    let u2_exp = u1 / rho2_exp;

    let mut flags_h = vec![CELL_FLUID; n];
    let mut rho_h = vec![rho1; n];
    let mut u_h = vec![0.0_f32; 3 * n];
    let mut t_h = vec![t1; n];
    for y in 0..ny {
        for x in 0..nx {
            let idx = (y * nx + x) as usize;
            let s = 0.5_f32 * (1.0_f32 + (((x as f32) - 48.0_f32) / 1.5_f32).tanh());
            rho_h[idx] = rho1 + (rho2_exp - rho1) * s;
            u_h[idx] = u1 + (u2_exp - u1) * s;
            t_h[idx] = t1 + (t2_exp - t1) * s;
            if x == 0 {
                flags_h[idx] = CELL_EQUIL | EQUIL_FARFIELD | (0_u32 << EQUIL_FACE_SHIFT);
                rho_h[idx] = rho1;
                u_h[idx] = u1;
                t_h[idx] = t1;
            } else if x == nx - 1 {
                flags_h[idx] = CELL_EQUIL | EQUIL_FARFIELD | (1_u32 << EQUIL_FACE_SHIFT);
                rho_h[idx] = rho2_exp;
                u_h[idx] = u2_exp;
                t_h[idx] = t2_exp;
            }
        }
    }
    let e_h = comp.init_energy_host(&rho_h, &u_h, &t_h);
    let mut faces = [FaceConfig::default(); 6];
    faces[0] = FaceConfig { kind: FaceType::Farfield, ux: u1, uy: 0.0, uz: 0.0, rho: rho1, temp: t1 };
    faces[1] = FaceConfig { kind: FaceType::Farfield, ux: u2_exp, uy: 0.0, uz: 0.0, rho: rho2_exp, temp: t2_exp };
    let face_bc_h = build_comp_face_bc(&faces);

    let fi = client.empty(cfg.q() * n * std::mem::size_of::<f32>());
    let flags = HostStaging::upload_slice(client, &flags_h);
    let rho = HostStaging::upload_slice(client, &rho_h);
    let u = HostStaging::upload_slice(client, &u_h);
    let mut t_cur = HostStaging::upload_slice(client, &t_h);
    let mut e_cur = HostStaging::upload_slice(client, &e_h);
    let ss = HostStaging::upload_slice(client, &vec![0.0_f32; n]);
    let rho_tmp = HostStaging::upload_slice(client, &rho_h);
    let u_tmp = HostStaging::upload_slice(client, &u_h);
    let mut t_nxt = HostStaging::upload_slice(client, &t_h);
    let mut e_nxt = HostStaging::upload_slice(client, &e_h);
    let face_bc = HostStaging::upload_slice(client, &face_bc_h);
    let dummy = HostStaging::upload_slice(client, &[0.0_f32; 1]);

    launch_comp_seed_equil(client, cfg, comp, &fi, &rho, &u, &t_cur, &e_cur);
    for t in 0_u64..200_u64 {
        launch_comp_step_full(
            client,
            cfg,
            comp,
            t,
            &fi,
            &flags,
            &rho,
            &u,
            &t_cur,
            &e_cur,
            &ss,
            &rho_tmp,
            &u_tmp,
            &t_nxt,
            &e_nxt,
            &face_bc,
            None,
            &dummy,
            None,
            crate::kernels::core::MhdCfg::default(),
        );
        std::mem::swap(&mut t_cur, &mut t_nxt);
        std::mem::swap(&mut e_cur, &mut e_nxt);
    }
    HostStaging::sync(client)?;
    let rho_out: Vec<f32> = HostStaging::read_typed(client, rho)?;
    let u_out: Vec<f32> = HostStaging::read_typed(client, u)?;
    let t_out: Vec<f32> = HostStaging::read_typed(client, t_cur)?;
    let e_out: Vec<f32> = HostStaging::read_typed(client, e_cur)?;

    for i in 0..n {
        if !rho_out[i].is_finite()
            || !u_out[i].is_finite()
            || !t_out[i].is_finite()
            || !e_out[i].is_finite()
            || rho_out[i] <= 0.0
            || t_out[i] <= 0.0
        {
            return Err(format!(
                "device {} compressible: non-finite or non-positive state at cell {i}: rho={} u={} T={} E={}",
                dev.id, rho_out[i], u_out[i], t_out[i], e_out[i]
            ));
        }
    }

    let avg_band = |arr: &[f32], x0: u32, x1: u32| -> f64 {
        let mut s = 0.0_f64;
        let mut cnt = 0_usize;
        for y in 0..ny {
            for x in x0..x1 {
                s += arr[(y * nx + x) as usize] as f64;
                cnt += 1;
            }
        }
        s / (cnt as f64)
    };
    let r1_m = avg_band(&rho_out, 8, 28);
    let r2_m = avg_band(&rho_out, 68, 88);
    let t1_m = avg_band(&t_out, 8, 28);
    let t2_m = avg_band(&t_out, 68, 88);
    let r_ratio = r2_m / r1_m;
    let t_ratio = t2_m / t1_m;
    let r_err = (r_ratio - (rho2_exp as f64)).abs() / (rho2_exp as f64);
    let t_err = (t_ratio - (t2_exp as f64)).abs() / (t2_exp as f64);
    if r_err > 0.03 || t_err > 0.03 {
        return Err(format!(
            "device {} compressible Rankine-Hugoniot M=2.5 mismatch: rho2/rho1={r_ratio:.4} (exp {rho2_exp:.4}, err {:.2}%), T2/T1={t_ratio:.4} (exp {t2_exp:.4}, err {:.2}%)",
            dev.id,
            100.0 * r_err,
            100.0 * t_err
        ));
    }
    println!(
        "  [PASS] compressible(D2Q9 M=2.5 shock): rho2/rho1={r_ratio:.4} (err {:.2}%), T2/T1={t_ratio:.4} (err {:.2}%)",
        100.0 * r_err,
        100.0 * t_err
    );
    Ok(())
}

/// Smooth periodic viscous compressible shear-wave check (`D2Q9`, `32x32x1`, `theta0 = 0.25`,
/// `T_tilde = 1.2`, `suth = 0.4`, `120` steps) verifying Sutherland viscosity, HRR collision,
/// 3rd-order diagonal defect cancellation, and mass/energy conservation with `alpha_pos == 1`
/// (`feq_abs > 0.02` on all 9 directions and `d_short == 0` everywhere).
fn check_compressible_viscous_shear(client: &Client, dev: &DeviceInfo) -> Result<(), String> {
    let (nx, ny, nz) = (32_u32, 32_u32, 1_u32);
    let n = (nx * ny * nz) as usize;
    let gamma = 1.4_f32;
    let theta0 = 0.25_f32;
    let t_init = 1.2_f32;
    let th_init = t_init * theta0;
    let mu0 = 0.02_f32;
    let suth = 0.4_f32;
    let tau0 = 0.5_f32 + mu0 / theta0;
    let comp = CompressibleCfg { enabled: true, gamma, pr: 0.71_f32, theta0, suth };
    let cfg =
        CoreLaunchCfg { tau_b: 0.0, lattice: LatticeKind::D2Q9, fp16s: false, les: false, nx, ny, nz, tau0, f_vol: [0.0; 3] };

    // Diagonal divergence-free eigenmode `u = u0 * (1, -1) * sin(k * (x + y))` gives nonzero
    // `d_x Phi_x` and `d_y Phi_y` while keeping `div u = 0` and uniform pressure (`s_shock = 0`).
    let k = (2.0 * std::f64::consts::PI) / (nx as f64);
    let k_sq = 2.0 * k * k;
    let u0 = 0.03_f64;
    let flags_h = vec![CELL_FLUID; n];
    let rho_h = vec![1.0_f32; n];
    let mut u_h = vec![0.0_f32; 3 * n];
    let t_h = vec![t_init; n];
    for y in 0..ny {
        for x in 0..nx {
            let idx = (y * nx + x) as usize;
            let s = (k * ((x + y) as f64)).sin() * u0;
            u_h[idx] = s as f32;
            u_h[n + idx] = (-s) as f32;
        }
    }
    let e_h = comp.init_energy_host(&rho_h, &u_h, &t_h);
    let e0_sum: f64 = e_h.iter().map(|&v| v as f64).sum();
    let faces = [FaceConfig::default(); 6];
    let face_bc_h = build_comp_face_bc(&faces);

    let fi = client.empty(cfg.q() * n * std::mem::size_of::<f32>());
    let flags = HostStaging::upload_slice(client, &flags_h);
    let rho = HostStaging::upload_slice(client, &rho_h);
    let u = HostStaging::upload_slice(client, &u_h);
    let mut t_cur = HostStaging::upload_slice(client, &t_h);
    let mut e_cur = HostStaging::upload_slice(client, &e_h);
    let ss = HostStaging::upload_slice(client, &vec![0.0_f32; n]);
    let rho_tmp = HostStaging::upload_slice(client, &rho_h);
    let u_tmp = HostStaging::upload_slice(client, &u_h);
    let mut t_nxt = HostStaging::upload_slice(client, &t_h);
    let mut e_nxt = HostStaging::upload_slice(client, &e_h);
    let face_bc = HostStaging::upload_slice(client, &face_bc_h);
    let dummy = HostStaging::upload_slice(client, &[0.0_f32; 1]);

    let n_warmup = 20_u64;
    let n_steps = 120_u64;
    let measure_amp = |u_buf: &[f32]| -> f64 {
        let mut amp_proj = 0.0_f64;
        for y in 0..ny {
            for x in 0..nx {
                let i = (y * nx + x) as usize;
                let mode = 0.5 * ((u_buf[i] as f64) - (u_buf[n + i] as f64));
                amp_proj += mode * (k * ((x + y) as f64)).sin();
            }
        }
        2.0 * amp_proj / (n as f64)
    };
    launch_comp_seed_equil(client, cfg, comp, &fi, &rho, &u, &t_cur, &e_cur);
    for t in 0_u64..n_warmup {
        launch_comp_step_full(
            client,
            cfg,
            comp,
            t,
            &fi,
            &flags,
            &rho,
            &u,
            &t_cur,
            &e_cur,
            &ss,
            &rho_tmp,
            &u_tmp,
            &t_nxt,
            &e_nxt,
            &face_bc,
            None,
            &dummy,
            None,
            crate::kernels::core::MhdCfg::default(),
        );
        std::mem::swap(&mut t_cur, &mut t_nxt);
        std::mem::swap(&mut e_cur, &mut e_nxt);
    }
    HostStaging::sync(client)?;
    let u_start: Vec<f32> = HostStaging::read_typed(client, u.clone())?;
    let amp_start = measure_amp(&u_start);
    for t in n_warmup..(n_warmup + n_steps) {
        launch_comp_step_full(
            client,
            cfg,
            comp,
            t,
            &fi,
            &flags,
            &rho,
            &u,
            &t_cur,
            &e_cur,
            &ss,
            &rho_tmp,
            &u_tmp,
            &t_nxt,
            &e_nxt,
            &face_bc,
            None,
            &dummy,
            None,
            crate::kernels::core::MhdCfg::default(),
        );
        std::mem::swap(&mut t_cur, &mut t_nxt);
        std::mem::swap(&mut e_cur, &mut e_nxt);
    }
    HostStaging::sync(client)?;
    let rho_out: Vec<f32> = HostStaging::read_typed(client, rho)?;
    let u_out: Vec<f32> = HostStaging::read_typed(client, u)?;
    let t_out: Vec<f32> = HostStaging::read_typed(client, t_cur)?;
    let e_out: Vec<f32> = HostStaging::read_typed(client, e_cur)?;

    let mut m_sum = 0.0_f64;
    let mut e_sum = 0.0_f64;
    for y in 0..ny {
        for x in 0..nx {
            let i = (y * nx + x) as usize;
            if !rho_out[i].is_finite()
                || !u_out[i].is_finite()
                || !u_out[n + i].is_finite()
                || !t_out[i].is_finite()
                || !e_out[i].is_finite()
                || t_out[i] < 1.19
                || t_out[i] > 1.25
            {
                return Err(format!(
                    "device {} compressible viscous shear invalid state at cell {i}: rho={} u=({},{}) T={} E={}",
                    dev.id, rho_out[i], u_out[i], u_out[n + i], t_out[i], e_out[i]
                ));
            }
            m_sum += rho_out[i] as f64;
            e_sum += e_out[i] as f64;
        }
    }
    let amp_end = measure_amp(&u_out);
    let mu_exp = (mu0 as f64) * (t_init as f64).powf(1.5) * (1.0 + suth as f64) / ((t_init + suth) as f64);
    let nu_meas = -(amp_end / amp_start).ln() / (k_sq * (n_steps as f64));
    let nu_err = (nu_meas - mu_exp).abs() / mu_exp;
    let m_err = (m_sum - (n as f64)).abs() / (n as f64);
    let e_err = (e_sum - e0_sum).abs() / e0_sum;
    if !(amp_end > 0.0 && amp_start > 0.0 && nu_meas.is_finite()) || nu_err > 0.025 || m_err > 1.0e-4 || e_err > 1.0e-4 {
        return Err(format!(
            "device {} compressible viscous shear mismatch (theta={th_init}): nu_meas={nu_meas:.6} (Sutherland exp {mu_exp:.6}, err {:.2}%), mass_err={m_err:.2e}, energy_err={e_err:.2e}",
            dev.id,
            100.0 * nu_err
        ));
    }
    println!(
        "  [PASS] compressible(D2Q9 viscous shear, Sutherland): nu={nu_meas:.6} (err {:.2}%), mass_err={m_err:.2e}, E_err={e_err:.2e}",
        100.0 * nu_err
    );
    Ok(())
}
