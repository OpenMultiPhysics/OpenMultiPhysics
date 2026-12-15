//! `--info` device inspection and `--selftest` 3D Drucker–Prager sand slump verification.

use std::time::Instant;

use crate::cpu::MpmCpuEngine;
use crate::gpu::MpmGpuEngine;
use crate::gpu_rt::{DeviceInfo, available_runtimes, enumerate_devices, init_client, refine_capabilities};
use crate::materials::{MaterialKind, MpmParams, SolverMode};

/// Prints active CubeCL runtimes and enumerated GPU/compute adapters.
pub fn print_info() -> Result<(), String> {
    let runtimes = available_runtimes();
    let devices = enumerate_devices()?;
    println!(
        "omp-mpm v{} (CubeCL 0.11.4 MLS-MPM / APIC): runtimes=[{}], devices={}",
        crate::VERSION,
        runtimes.join(","),
        devices.len()
    );
    for d in &devices {
        println!(
            "  device[{}]: name={:?} runtime={} backend={} mem={}MB cu={} is_gpu={} discrete={} f32_atomic={}",
            d.id,
            d.name,
            d.runtime,
            d.backend,
            d.memory_mb,
            d.compute_units,
            d.is_gpu as u8,
            d.is_discrete as u8,
            d.capabilities.shader_float32_atomic
        );
    }
    Ok(())
}

fn sand_column_params() -> MpmParams {
    MpmParams {
        material: MaterialKind::Sand,
        box_min: [0.0, 0.0, 0.0],
        box_max: [1.0, 1.0, 0.6],
        seed_min: [0.36, 0.36, 0.0],
        seed_max: [0.64, 0.64, 0.28],
        dx: 0.04,
        rho: 1800.0,
        young: 5.0e5,
        nu: 0.25,
        friction_angle: 30.0,
        hardening: 10.0,
        viscosity: 1.0,
        wall_friction: -1.0,
        side_wall_friction: -1.0,
        ppc: 8,
        cfl: 0.4,
        gravity: [0.0, 0.0, -9.81],
        init_vel: [0.0, 0.0, 0.0],
        solver_mode: SolverMode::Explicit,
    }
}

fn measure_repose_angle(particles: &[[f64; 6]], cx: f64, cy: f64) -> (f64, f64, f64) {
    let mut r_list = Vec::with_capacity(particles.len());
    let mut z_peak = 0.0_f64;
    for p in particles {
        let r = ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt();
        r_list.push(r);
        if r < 0.08 && p[2] > z_peak {
            z_peak = p[2];
        }
    }
    r_list.sort_by(f64::total_cmp);
    let idx95 = ((0.95 * r_list.len() as f64) as usize).min(r_list.len().saturating_sub(1));
    let r_toe = r_list.get(idx95).copied().unwrap_or(0.1).max(1e-6);
    let angle_deg = (z_peak / r_toe).atan().to_degrees();
    (z_peak, r_toe, angle_deg)
}

/// Runs 3D Drucker–Prager sand-column slumping verification on CPU and every enumerated GPU device.
pub fn run_selftest(require_device: bool) -> Result<(), String> {
    let params = sand_column_params();
    let t_sim = 0.25;

    // 1. Rayon CPU reference verification
    let t0 = Instant::now();
    let mut cpu = MpmCpuEngine::new(params.clone())?;
    let m0_cpu = cpu.total_mass;
    let (stats_cpu, _) = cpu.step_macro(t_sim, &[])?;
    let mass_err_cpu = (stats_cpu.total_mass - m0_cpu).abs() / m0_cpu;
    let cpu_pts = cpu.export_particles();
    let (hp_cpu, rt_cpu, ang_cpu) = measure_repose_angle(&cpu_pts, 0.5, 0.5);
    println!(
        "CPU reference: N={} mass_err={:.3e} h_peak={:.3}m r_toe={:.3}m angle={:.2} deg ({:.2}s)",
        stats_cpu.particle_count,
        mass_err_cpu,
        hp_cpu,
        rt_cpu,
        ang_cpu,
        t0.elapsed().as_secs_f64()
    );
    if mass_err_cpu > 1e-12 {
        return Err(format!("CPU mass conservation failed: rel_err={mass_err_cpu:.3e}"));
    }
    if !(15.0..=48.0).contains(&ang_cpu) {
        return Err(format!("CPU sand repose angle out of range: {ang_cpu:.2} deg"));
    }

    // 2. CubeCL GPU verification on all enumerated GPU adapters
    let devices = enumerate_devices()?;
    let gpus: Vec<&DeviceInfo> = devices.iter().filter(|d| d.is_gpu).collect();
    if gpus.is_empty() {
        if require_device {
            return Err("no GPU compute device found (--require-device set)".into());
        }
        eprintln!("omp-mpm --selftest: no GPU device found; CPU reference passed.");
        return Ok(());
    }

    for dev in gpus {
        let client = init_client(dev)?;
        let caps = refine_capabilities(&dev.capabilities, &client);
        let tg = Instant::now();
        let mut gpu = MpmGpuEngine::new_on_device(params.clone(), dev)?;
        let m0_gpu = f64::from(gpu.vol0) * params.rho * (gpu.np as f64);
        let (stats_gpu, _) = gpu.step_macro(t_sim, &[])?;
        let mass_err_gpu = (stats_gpu.total_mass - m0_gpu).abs() / m0_gpu;
        let gpu_pts = gpu.export_particles()?;
        let (hp_gpu, rt_gpu, ang_gpu) = measure_repose_angle(&gpu_pts, 0.5, 0.5);
        let com_diff = ((stats_gpu.com[0] - stats_cpu.com[0]).powi(2)
            + (stats_gpu.com[1] - stats_cpu.com[1]).powi(2)
            + (stats_gpu.com[2] - stats_cpu.com[2]).powi(2))
        .sqrt();
        println!(
            "GPU[{}] {:?} ({}, f32_atomic={}): N={} mass_err={:.3e} angle={:.2} deg com_diff={:.3e}m ({:.2}s)",
            dev.id,
            dev.name,
            dev.backend,
            caps.shader_float32_atomic,
            stats_gpu.particle_count,
            mass_err_gpu,
            ang_gpu,
            com_diff,
            tg.elapsed().as_secs_f64()
        );
        if mass_err_gpu > 1e-4 {
            return Err(format!(
                "GPU[{}] mass conservation error too large: {mass_err_gpu:.3e}",
                dev.id
            ));
        }
        if com_diff > 0.015 {
            return Err(format!(
                "GPU[{}] COM diverged from CPU reference by {com_diff:.3e} m",
                dev.id
            ));
        }
    }

    println!("omp-mpm --selftest: ALL CHECKS PASSED");
    Ok(())
}
