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

use crate::fp16s::{FP16_RAW_MAX, FP16S_INV_SCALE, FP16S_SCALE, decode_fp16s, encode_fp16s};
use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::memory::{init_client, refine_capabilities};
use crate::gpu::runtime::available_runtimes;
use crate::gpu::staging::HostStaging;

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
