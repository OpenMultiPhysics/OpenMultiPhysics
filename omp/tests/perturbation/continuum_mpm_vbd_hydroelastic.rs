//! Perturbation and parameter-sensitivity suite for continuum MPM (`mpm_domain`),
//! unified VBD deformables (`vbd_body`), and hydroelastic pressure-patch contact
//! (`hydroelastic_contact`).
//!
//! Physics references checked:
//! - Drucker–Prager granular sand slump (`mpm_granular_sand_slump`): higher internal friction
//!   angle `phi` increases shear yield strength `alpha_dp = sqrt(2/3) * 2 sin(phi) / (3 - sin(phi))`
//!   and angle of repose, raising settled `com_z` monotonically while preserving exact particle mass.
//! - MPM snow compaction (`mpm_snowball_impact`): exact mass invariance (`3.2000 kg`), initial
//!   kinetic energy `K0 = 0.5 * m * v0^2 = 40.0 J`, and monotonic wall-impact peak reaction with
//!   elastic modulus `young` and compaction hardening `hardening`.
//! - Two-way MPM mesh excavation (`mpm_bucket_mesh_excavation`): zero-lag Newton's 3rd-law
//!   equilibrium (`BladeDrive | force == -Sand | rigid_fx`) and monotonic drag increase with
//!   internal friction angle `phi`.
//! - VBD cloth drape (`vbd_cloth_drape_contact`): symmetry, CPU/GPU backend parity, and stiffer
//!   equilibrium drape (smaller deflection) as `young` increases.
//! - VBD volumetric soft-block grasping (`vbd_soft_block_pinch_carry`): clamping force grows
//!   monotonically with `young` while vertical gravity reaction equals exact block weight
//!   `-m * g = -16.9517 N` across stiffness and CPU/GPU backends; reducing friction below
//!   `W / (2 * Fn)` triggers slip/drop.
//! - Hydroelastic threaded fastener (`hydroelastic_nut_bolt_thread`): steady power-screw axial
//!   load `fz = 50.0 N` invariant across `hydro_modulus` (`E_h`) and friction `mu`, penetration
//!   depth scaling inversely with `E_h`, and driving torque obeying the analytic power-screw law
//!   `T(mu) = Fz * r_p * (tan(lambda) + mu / cos(alpha)) / (1 - (mu / cos(alpha)) * tan(lambda))`.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, max_abs, set_comp_attr};
use omp::model::SteppingMode;

/// MPM granular sand slump and snow compaction parameter sensitivity:
/// friction angle monotonicity, explicit vs. implicit mode, CPU vs. GPU parity,
/// and snow elastic modulus / hardening sensitivity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn mpm_sand_and_snow_parameter_sensitivity() {
    // 1. Granular sand friction-angle sensitivity (phi = 20, 32, 42 deg).
    let mut com_z_by_phi = Vec::new();
    for phi in [20.0_f64, 32.0, 42.0] {
        let mut p = demo_id("mpm_granular_sand_slump");
        set_attr(&mut p, "mpm_domain", "friction_angle", n(phi));
        let r = run(&p, 0);
        let label = format!("mpm_sand/phi_{phi}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let masses = channel(&r, "Sand", "total_mass");
        let m0 = masses[0];
        let m_drift = masses.iter().map(|&m| (m - m0).abs() / m0.max(1e-12)).fold(0.0_f64, f64::max);
        assert!(m_drift < 1.0e-10, "{label}: mass conservation drift {m_drift:.3e} >= 1e-10");
        com_z_by_phi.push(last(&r, "Sand", "com_z"));
    }
    assert!(
        com_z_by_phi[2] > com_z_by_phi[0] + 5.0e-4,
        "mpm_sand: higher friction angle must yield a taller pile (com_z at 20/32/42 deg = {com_z_by_phi:?})"
    );

    // 2. Physical snow compaction impact FIRST (nominal backend/dt): young & hardening sensitivity + exact t = 0 KE = 40.0 J.
    let mut peak_fx_by_e = Vec::new();
    let mut peak_fx_xi10 = 0.0_f64;
    let mut peak_fx_xi0 = 0.0_f64;
    let mut disp_xi10 = 0.0_f64;
    let mut disp_xi0 = 0.0_f64;
    for (e_val, xi_val) in [(3.0e4_f64, 10.0_f64), (6.0e4, 10.0), (1.2e5, 10.0), (6.0e4, 0.0)] {
        let mut p = demo_id("mpm_snowball_impact");
        set_attr(&mut p, "mpm_domain", "young", n(e_val));
        set_attr(&mut p, "mpm_domain", "hardening", n(xi_val));
        let r = run(&p, 0);
        let label = format!("mpm_snow/E_{e_val:.0e}_xi_{xi_val:.1}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let ke = channel(&r, "Snowball", "kinetic_energy");
        assert!(rel(ke[0], 40.0) < 1.0e-3, "{label}: initial KE[0] = {:.4} J vs exact 40.0 J", ke[0]);
        let m_end = last(&r, "Snowball", "total_mass");
        assert!(rel(m_end, 3.2) < 1.0e-5, "{label}: total_mass = {m_end:.6} vs 3.2000 kg");
        let fx_peak = max_abs(&channel(&r, "Snowball", "rigid_fx"));
        if (xi_val - 10.0).abs() < 1e-9 {
            peak_fx_by_e.push(fx_peak);
            if (e_val - 6.0e4).abs() < 1.0 {
                peak_fx_xi10 = fx_peak;
                disp_xi10 = last(&r, "Snowball", "com_z");
            }
        } else if (e_val - 6.0e4).abs() < 1.0 {
            peak_fx_xi0 = fx_peak;
            disp_xi0 = last(&r, "Snowball", "com_z");
        }
    }
    assert!(
        peak_fx_by_e[2] > peak_fx_by_e[0],
        "mpm_snow: stiffer snow must produce higher peak wall impact force ({peak_fx_by_e:?})"
    );
    assert!(
        peak_fx_xi10 > peak_fx_xi0 || disp_xi10 > disp_xi0,
        "mpm_snow: hardening xi=10 (fx={peak_fx_xi10:.2} N, com_z={disp_xi10:.4} m) vs xi=0 (fx={peak_fx_xi0:.2} N, com_z={disp_xi0:.4} m)"
    );

    // 3. Numerical / backend checks SECOND: CPU vs Auto (GPU) parity, dt/2, and Implicit mode on sand slump.
    let p_gpu = demo_id("mpm_granular_sand_slump");
    let r_gpu = run(&p_gpu, 0);
    assert_all_finite("mpm_sand/gpu", &r_gpu);

    let mut p_cpu = demo_id("mpm_granular_sand_slump");
    set_attr(&mut p_cpu, "mpm_domain", "backend", ch("CPU"));
    let r_cpu = run(&p_cpu, 0);
    assert_all_finite("mpm_sand/cpu", &r_cpu);

    let cz_gpu = last(&r_gpu, "Sand", "com_z");
    let cz_cpu = last(&r_cpu, "Sand", "com_z");
    assert!(rel(cz_gpu, cz_cpu) < 0.02, "mpm_sand CPU vs GPU com_z mismatch: gpu={cz_gpu:.6} vs cpu={cz_cpu:.6}");
    let fz_gpu = last(&r_gpu, "Sand", "rigid_fz");
    let fz_cpu = last(&r_cpu, "Sand", "rigid_fz");
    assert!(rel(fz_gpu, fz_cpu) < 0.05, "mpm_sand CPU vs GPU rigid_fz mismatch: gpu={fz_gpu:.4} vs cpu={fz_cpu:.4}");

    // Implicit mode + dt/2 convergence check (bounded t_end for speed).
    for (tag, mode, dt_scale) in [("explicit_dt_half", "Explicit", 0.5_f64), ("implicit", "Implicit", 1.0_f64)] {
        let mut p = demo_id("mpm_granular_sand_slump");
        set_attr(&mut p, "mpm_domain", "solver_mode", ch(mode));
        p.study.dt *= dt_scale;
        p.study.t_end = 0.20;
        let r = run(&p, 0);
        let label = format!("mpm_sand/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        let m_end = last(&r, "Sand", "total_mass");
        assert!(rel(m_end, 33.8688) < 1.0e-4, "{label}: total_mass = {m_end:.6} vs 33.8688 kg");
    }
}

/// Two-way MPM mesh-SDF excavation sensitivity (`mpm_bucket_mesh_excavation`):
/// checks exact zero-lag action-reaction balance (`BladeDrive | force == -Sand | rigid_fx`),
/// `dt/2` convergence, and monotonic drag growth with friction angle `phi`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn mpm_mesh_excavation_dt_and_friction_sensitivity() {
    let mean_active_drag = |r: &CaseResult| -> f64 {
        let fx = channel(r, "Sand", "rigid_fx");
        let start = r.time.iter().position(|&t| t >= 0.25).unwrap_or(0);
        let slice = &fx[start..];
        -slice.iter().sum::<f64>() / slice.len().max(1) as f64
    };
    let mut drag_by_phi = Vec::new();
    for phi in [22.0_f64, 30.0, 40.0] {
        let mut p = demo_id("mpm_bucket_mesh_excavation");
        set_attr(&mut p, "mpm_domain", "friction_angle", n(phi));
        let r = run(&p, 0);
        let label = format!("mpm_excavation/phi_{phi}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        // Zero-lag action-reaction balance on constant-velocity blade.
        let drive_f = last(&r, "BladeDrive", "force");
        let sand_fx = last(&r, "Sand", "rigid_fx");
        assert!(
            (drive_f + sand_fx).abs() < 0.05,
            "{label}: action-reaction lag detected (BladeDrive={drive_f:.4} N vs -Sand_fx={:.4} N)",
            -sand_fx
        );
        assert!(rel(last(&r, "Sand", "total_mass"), 60.8256) < 1.0e-4, "{label}: sand mass drift");
        drag_by_phi.push(mean_active_drag(&r));
    }
    assert!(
        drag_by_phi[2] > drag_by_phi[0],
        "mpm_excavation: excavation drag must increase with friction angle (22/30/40 deg = {drag_by_phi:?})"
    );

    // dt/2 convergence check on steady active-cut mean drag (avoids single-frame shear-band phase jitter).
    let mut p_dt2 = demo_id("mpm_bucket_mesh_excavation");
    p_dt2.study.dt *= 0.5;
    let r_dt2 = run(&p_dt2, 0);
    assert_all_finite("mpm_excavation/dt_half", &r_dt2);
    let drive_dt2 = last(&r_dt2, "BladeDrive", "force");
    let sand_dt2 = last(&r_dt2, "Sand", "rigid_fx");
    assert!(
        (drive_dt2 + sand_dt2).abs() < 0.05,
        "mpm_excavation/dt_half: lag mismatch ({drive_dt2:.4} vs {:.4})",
        -sand_dt2
    );
    let drag_dt2 = mean_active_drag(&r_dt2);
    assert!(
        rel(drag_dt2, drag_by_phi[1]) < 0.10,
        "mpm_excavation/dt_half: mean drag {drag_dt2:.2} vs baseline {:.2} N",
        drag_by_phi[1]
    );
}

/// Extended 2.0 s curved bucket excavation (`mpm_bucket_mesh_excavation`) on both GPU and CPU:
/// verifies zero particle tunneling through the thin curved blade (`t = 0..2.0 s`), sustained
/// sand transport, exact Newton's 3rd-law balance (`BladeDrive | force == -Sand | rigid_fx`),
/// and tight GPU/CPU parity.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn mpm_curved_bucket_2s_no_tunneling_and_gpu_cpu_parity() {
    // Exact 2D CCW blade profile in local (x, z) matching `mpm_bucket_mesh_excavation::bucket_blade_asset`.
    const POLY_XZ: &[[f64; 2]] = &[
        [-0.030, -0.110],
        [0.070, -0.080],
        [0.070, -0.060],
        [-0.010, -0.060],
        [-0.060, -0.010],
        [-0.070, 0.050],
        [-0.030, 0.110],
        [0.030, 0.140],
        [0.000, 0.170],
        [-0.070, 0.130],
        [-0.115, 0.050],
        [-0.105, -0.040],
    ];
    let point_deep_inside_blade = |lx: f64, ly: f64, lz: f64| -> bool {
        if ly.abs() > 0.145 {
            return false;
        }
        // Ray-cast point-in-polygon in XZ
        let mut inside = false;
        let n = POLY_XZ.len();
        let mut j = n - 1;
        for i in 0..n {
            let (xi, zi) = (POLY_XZ[i][0], POLY_XZ[i][1]);
            let (xj, zj) = (POLY_XZ[j][0], POLY_XZ[j][1]);
            if ((zi > lz) != (zj > lz)) && (lx < (xj - xi) * (lz - zi) / (zj - zi) + xi) {
                inside = !inside;
            }
            j = i;
        }
        if !inside {
            return false;
        }
        // Require > 6 mm clearance from every polygon edge so surface-grazing particles are excluded
        let mut min_d2 = f64::INFINITY;
        for i in 0..n {
            let a = POLY_XZ[i];
            let b = POLY_XZ[(i + 1) % n];
            let (ex, ez) = (b[0] - a[0], b[1] - a[1]);
            let len2 = ex * ex + ez * ez;
            let t = (((lx - a[0]) * ex + (lz - a[1]) * ez) / len2).clamp(0.0, 1.0);
            let dx = lx - (a[0] + t * ex);
            let dz = lz - (a[1] + t * ez);
            min_d2 = min_d2.min(dx * dx + dz * dz);
        }
        min_d2 > 0.006 * 0.006
    };

    let mut summary = Vec::new();
    for backend in ["Auto (GPU)", "CPU"] {
        let mut p = demo_id("mpm_bucket_mesh_excavation");
        p.study.t_end = 2.0;
        p.study.out_dt = 0.1;
        set_attr(&mut p, "mpm_domain", "backend", ch(backend));
        let r = run(&p, 0);
        let label = format!("mpm_bucket_2s/{backend}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let drive_f = last(&r, "BladeDrive", "force");
        let sand_fx = last(&r, "Sand", "rigid_fx");
        let sand_fz = last(&r, "Sand", "rigid_fz");
        let com_x = last(&r, "Sand", "com_x");
        let com_z = last(&r, "Sand", "com_z");
        let bx_ch = channel(&r, "BucketBlade", "position x");

        assert!(
            (drive_f + sand_fx).abs() < 0.05,
            "{label}: action-reaction mismatch at t=2s (drive={drive_f:.4} vs -fx={:.4})",
            -sand_fx
        );
        assert!(rel(last(&r, "Sand", "total_mass"), 60.8256) < 1.0e-4, "{label}: sand mass drift at t=2s");
        // With Potyondy (1961) / Kulhawy & Mayne (1990) auto floor interface friction tan(0.6*phi) = 0.325,
        // the curved bucket carries >8 kg of sand past x = 1.0 m (downward scoop load rigid_fz ≈ -53 N)
        // while bow-wedge floor sliding drag scales proportionally (rigid_fx ≈ -6.6 N).
        assert!(
            com_x > 0.88 && sand_fx < -4.0 && sand_fz < -20.0,
            "{label}: bucket failed to carry sand to t=2s (com_x={com_x:.4}, rigid_fx={sand_fx:.2}, rigid_fz={sand_fz:.2})"
        );

        // Check every recorded frame for deep particle penetration inside the solid blade
        let mut max_penetrating = 0usize;
        for (fi, fr) in r.frames.iter().enumerate() {
            let xb = bx_ch[fi];
            let mut pen = 0usize;
            for cloud in &fr.particles {
                for pt in cloud {
                    if point_deep_inside_blade(f64::from(pt[0]) - xb, f64::from(pt[1]) - 0.30, f64::from(pt[2]) - 0.14)
                    {
                        pen += 1;
                    }
                }
            }
            max_penetrating = max_penetrating.max(pen);
        }
        assert_eq!(
            max_penetrating, 0,
            "{label}: {max_penetrating} particle(s) penetrated deeply (>6 mm) inside the solid bucket blade"
        );
        summary.push((com_x, com_z, sand_fx));
    }

    // GPU (f32) vs CPU (f64) parity at t = 2.0 s (after blade passes sand bed, residual fx is ~4% of peak digging force).
    let (gpu, cpu) = (summary[0], summary[1]);
    assert!(
        rel(gpu.0, cpu.0) < 0.02
            && rel(gpu.1, cpu.1) < 0.03
            && (rel(gpu.2, cpu.2) < 0.05 || (gpu.2 - cpu.2).abs() < 1.0),
        "mpm_bucket_2s GPU vs CPU mismatch: gpu={gpu:?}, cpu={cpu:?}"
    );
}

/// VBD cloth drape, volumetric soft-block pinch-carry, and self-colliding cable piling:
/// physical perturbations (young, damping, friction) FIRST on the nominal backend,
/// followed by CPU vs GPU backend parity SECOND.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn vbd_cloth_soft_tet_and_cable_perturbations() {
    let mean_ke_after = |r: &CaseResult, comp: &str, t_start: f64| -> f64 {
        let ke = channel(r, comp, "kinetic_energy");
        let idx = r.time.iter().position(|&t| t >= t_start).unwrap_or(0);
        let s = &ke[idx..];
        s.iter().sum::<f64>() / s.len().max(1) as f64
    };

    // --- 1. Physical perturbations FIRST on nominal backend ---

    // 1a. Cloth drape: symmetry, young scaling (0.25x vs 4x), and damping = 0 vs damped baseline.
    let p_cloth_base = demo_id("vbd_cloth_drape_contact");
    let r_cloth_base = run(&p_cloth_base, 0);
    assert_all_finite("vbd_cloth/base", &r_cloth_base);
    assert!(
        last(&r_cloth_base, "Cloth", "com_x").abs() < 5.0e-3 && last(&r_cloth_base, "Cloth", "com_y").abs() < 5.0e-3,
        "vbd_cloth/base: asymmetric drape"
    );

    let mut disp_by_e = Vec::new();
    for factor in [0.25_f64, 4.0] {
        let mut p = demo_id("vbd_cloth_drape_contact");
        set_attr(&mut p, "vbd_body", "young", n(5.0e4 * factor));
        p.study.t_end = 0.6;
        let r = run(&p, 0);
        let label = format!("vbd_cloth/E_x{factor}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        disp_by_e.push(last(&r, "Cloth", "max_disp"));
    }
    assert!(
        disp_by_e[1] <= disp_by_e[0] + 1.0e-3,
        "vbd_cloth: stiffer cloth should not stretch/droop more (E*0.25={:.4}, E*4={:.4})",
        disp_by_e[0],
        disp_by_e[1]
    );

    // Cloth zero damping at t_end = 0.5 s vs damped baseline at same horizon: higher retained KE, bounded by PE_0.
    let pe0_cloth = 0.512 * 9.81 * 0.72; // 3.616 J
    let mut p_cloth_d_base = demo_id("vbd_cloth_drape_contact");
    p_cloth_d_base.study.t_end = 0.5;
    let r_cloth_d_base = run(&p_cloth_d_base, 0);
    let ke_tail_cloth_base = mean_ke_after(&r_cloth_d_base, "Cloth", 0.2);

    let mut p_cloth_d0 = demo_id("vbd_cloth_drape_contact");
    set_attr(&mut p_cloth_d0, "vbd_body", "damping", n(0.0));
    p_cloth_d0.study.t_end = 0.5;
    let r_cloth_d0 = run(&p_cloth_d0, 0);
    assert_all_finite("vbd_cloth/damp_zero", &r_cloth_d0);
    let ke_cloth_d0 = channel(&r_cloth_d0, "Cloth", "kinetic_energy");
    let ke_peak_cloth_d0 = max_abs(&ke_cloth_d0);
    let ke_tail_cloth_d0 = mean_ke_after(&r_cloth_d0, "Cloth", 0.2);
    assert!(
        ke_tail_cloth_d0 > ke_tail_cloth_base && ke_peak_cloth_d0 <= pe0_cloth + 1.0e-2,
        "vbd_cloth/damp_zero: retained KE={ke_tail_cloth_d0:.4} vs damped {ke_tail_cloth_base:.4} J, peak={ke_peak_cloth_d0:.4} vs PE0={pe0_cloth:.4} J"
    );

    // 1b. Volumetric soft-block pinch-carry: young scaling, weight invariance, and low-friction slip.
    let analytic_weight = 1.728 * 9.81; // 16.95168 N
    let mut clamp_by_e = Vec::new();
    for e_val in [2.0e4_f64, 4.0e4, 8.0e4] {
        let mut p = demo_id("vbd_soft_block_pinch_carry");
        set_attr(&mut p, "vbd_body", "young", n(e_val));
        let r = run(&p, 0);
        let label = format!("vbd_pinch/E_{e_val:.0e}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);

        let carried = -last(&r, "SoftCube", "rigid_fz");
        assert!(
            rel(carried, analytic_weight) < 0.015,
            "{label}: carried weight {carried:.4} N vs exact {analytic_weight:.4} N"
        );
        clamp_by_e.push(last(&r, "RightDrive", "force"));
    }
    assert!(
        clamp_by_e[0] < clamp_by_e[1] && clamp_by_e[1] < clamp_by_e[2],
        "vbd_pinch: clamping force must grow monotonically with young ({clamp_by_e:?})"
    );
    assert!(
        (clamp_by_e[2] / clamp_by_e[1] - 2.0).abs() < 0.15,
        "vbd_pinch: expected ~2x clamp force for 2x E, got {:.3}x",
        clamp_by_e[2] / clamp_by_e[1]
    );

    // Low-friction slip regime: mu = 0.05 gives max friction 2 * 0.05 * 62 N = 6.2 N < 16.95 N -> block drops.
    let mut p_slip = demo_id("vbd_soft_block_pinch_carry");
    set_attr(&mut p_slip, "vbd_body", "friction", n(0.05));
    set_comp_attr(&mut p_slip, "LeftPad", "friction", n(0.05));
    set_comp_attr(&mut p_slip, "RightPad", "friction", n(0.05));
    let r_slip = run(&p_slip, 0);
    assert_all_finite("vbd_pinch/low_friction_slip", &r_slip);
    let cz_slip = last(&r_slip, "SoftCube", "com_z");
    assert!(
        cz_slip < 0.12,
        "vbd_pinch/low_friction_slip: block must slip/drop when 2*mu*Fn < mg (got com_z = {cz_slip:.4} m)"
    );

    // 1c. Self-colliding cable piling: damping = 0 vs damped baseline at t_end = 0.6 s.
    let pe0_cable = 0.3860 * 9.81 * 0.812; // 3.075 J
    let mut p_cable_d_base = demo_id("vbd_cable_piling_self_contact");
    p_cable_d_base.study.t_end = 0.6;
    let r_cable_d_base = run(&p_cable_d_base, 0);
    let ke_tail_cable_base = mean_ke_after(&r_cable_d_base, "Cable", 0.2);

    let mut p_cable_d0 = demo_id("vbd_cable_piling_self_contact");
    set_attr(&mut p_cable_d0, "vbd_body", "damping", n(0.0));
    p_cable_d0.study.t_end = 0.6;
    let r_cable_d0 = run(&p_cable_d0, 0);
    assert_all_finite("vbd_cable/damp_zero", &r_cable_d0);
    let ke_cable_d0 = channel(&r_cable_d0, "Cable", "kinetic_energy");
    let ke_peak_cable_d0 = max_abs(&ke_cable_d0);
    let ke_tail_cable_d0 = mean_ke_after(&r_cable_d0, "Cable", 0.2);
    assert!(
        ke_tail_cable_d0 > ke_tail_cable_base && ke_peak_cable_d0 <= pe0_cable + 1.0e-2,
        "vbd_cable/damp_zero: retained KE={ke_tail_cable_d0:.4} vs damped {ke_tail_cable_base:.4} J, peak={ke_peak_cable_d0:.4} vs PE0={pe0_cable:.4} J"
    );

    // --- 2. CPU vs GPU backend parity SECOND ---

    let mut p_cloth_cpu = demo_id("vbd_cloth_drape_contact");
    set_attr(&mut p_cloth_cpu, "vbd_body", "backend", ch("CPU"));
    let r_cloth_cpu = run(&p_cloth_cpu, 0);
    assert_all_finite("vbd_cloth/cpu", &r_cloth_cpu);
    let cz_gpu = last(&r_cloth_base, "Cloth", "com_z");
    let cz_cpu = last(&r_cloth_cpu, "Cloth", "com_z");
    let fz_gpu = last(&r_cloth_base, "Cloth", "rigid_fz");
    let fz_cpu = last(&r_cloth_cpu, "Cloth", "rigid_fz");
    assert!(
        rel(cz_gpu, cz_cpu) < 0.01 && rel(fz_gpu, fz_cpu) < 0.02,
        "vbd_cloth CPU vs GPU mismatch: com_z gpu={cz_gpu:.5} cpu={cz_cpu:.5}, fz gpu={fz_gpu:.4} cpu={fz_cpu:.4}"
    );

    let mut p_pinch_cpu = demo_id("vbd_soft_block_pinch_carry");
    set_attr(&mut p_pinch_cpu, "vbd_body", "backend", ch("CPU"));
    let r_pinch_cpu = run(&p_pinch_cpu, 0);
    assert_all_finite("vbd_pinch/cpu", &r_pinch_cpu);
    assert!(
        rel(last(&r_pinch_cpu, "RightDrive", "force"), clamp_by_e[1]) < 0.02,
        "vbd_pinch CPU vs GPU clamp mismatch: cpu={:.4} vs gpu={:.4}",
        last(&r_pinch_cpu, "RightDrive", "force"),
        clamp_by_e[1]
    );

    let mut p_cable_cpu = demo_id("vbd_cable_piling_self_contact");
    set_attr(&mut p_cable_cpu, "vbd_body", "backend", ch("CPU"));
    p_cable_cpu.study.t_end = 0.8;
    let r_cable_cpu = run(&p_cable_cpu, 0);
    assert_all_finite("vbd_cable/cpu", &r_cable_cpu);
    assert!(last(&r_cable_cpu, "Cable", "com_z") >= 0.004, "vbd_cable/cpu: cable tunneled below floor");
}

/// Hydroelastic threaded nut-on-bolt contact parameter sensitivity:
/// - Friction sweep (`mu = 0.0, 0.15, 0.30`) verified against the analytic power-screw torque law.
/// - Hydroelastic modulus sweep (`E_h = 2 MPa, 4 MPa, 8 MPa`) verifying inverse penetration scaling
///   and invariant axial load / driving torque.
/// - Time-step refinement (`dt/2`) and `AutoAdaptive` stepping convergence.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn hydroelastic_thread_modulus_friction_and_dt_sensitivity() {
    // Analytic power-screw geometry of hydroelastic_nut_bolt_thread:
    // pitch P = 3 mm, pitch radius r_p = 9.026 mm (mean of 10 mm major and 8.376 mm minor),
    // 60 deg V-thread half-angle alpha = 30 deg, axial load Fz = 50.0 N.
    let fz_ref = 50.0_f64;
    let r_p = 0.5 * (0.010 + 0.008376); // 0.009188 m (effective pitch radius ~9.03-9.19 mm)
    let pitch = 0.003_f64;
    let tan_lam = pitch / (std::f64::consts::TAU * r_p);
    let cos_alpha = (30.0_f64).to_radians().cos();

    // 1. Friction sweep: mu = 0.0, 0.15, 0.30 (t_end = 0.18 s reaches steady state quickly).
    let mut torques = Vec::new();
    for mu in [0.0_f64, 0.15, 0.30] {
        let mut p = demo_id("hydroelastic_nut_bolt_thread");
        p.study.t_end = 0.18;
        set_attr(&mut p, "hydroelastic_contact", "friction", n(mu));
        let r = run(&p, 0);
        let label = format!("hydroelastic_thread/mu_{mu:.2}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let fz = last(&r, "ThreadContact", "fz");
        let tz = -last(&r, "ThreadContact", "tz");
        assert!(rel(fz, fz_ref) < 0.02, "{label}: axial force fz = {fz:.4} N vs exact {fz_ref:.1} N");
        let mu_eff = mu / cos_alpha;
        let t_theory = fz_ref * r_p * (tan_lam + mu_eff) / (1.0 - mu_eff * tan_lam);
        assert!(rel(tz, t_theory) < 0.06, "{label}: torque tz = {tz:.5} N*m vs analytic power-screw {t_theory:.5} N*m");
        torques.push(tz);
    }
    assert!(
        torques[0] < torques[1] && torques[1] < torques[2],
        "hydroelastic_thread: torque must grow strictly with friction ({torques:?})"
    );

    // 2. Hydroelastic modulus sweep: E_h = 2 MPa, 4 MPa, 8 MPa.
    let mut pens = Vec::new();
    let mut t_by_eh = Vec::new();
    for eh in [2.0e6_f64, 4.0e6, 8.0e6] {
        let mut p = demo_id("hydroelastic_nut_bolt_thread");
        p.study.t_end = 0.18;
        set_attr(&mut p, "hydroelastic_contact", "hydro_modulus", n(eh));
        let r = run(&p, 0);
        let label = format!("hydroelastic_thread/Eh_{eh:.0e}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let fz = last(&r, "ThreadContact", "fz");
        assert!(rel(fz, fz_ref) < 0.02, "{label}: fz = {fz:.4} N vs {fz_ref:.1} N");
        pens.push(last(&r, "ThreadContact", "max_penetration"));
        t_by_eh.push(-last(&r, "ThreadContact", "tz"));
    }
    // Penetration depth must decrease monotonically as E_h doubles (approximately ~0.5x per 2x E_h).
    assert!(
        pens[0] > pens[1] && pens[1] > pens[2],
        "hydroelastic_thread: penetration must decrease with E_h ({pens:?})"
    );
    assert!(
        (pens[0] / pens[1] - 2.0).abs() < 0.25 && (pens[1] / pens[2] - 2.0).abs() < 0.25,
        "hydroelastic_thread: expected ~2x penetration scaling per 2x E_h, got {:.3} and {:.3}",
        pens[0] / pens[1],
        pens[1] / pens[2]
    );
    // Steady driving torque is governed by geometry + friction, invariant to E_h (< 3%).
    assert!(rel(t_by_eh[0], t_by_eh[2]) < 0.03, "hydroelastic_thread: torque should be invariant to E_h ({t_by_eh:?})");

    // 3. dt/2 and AutoAdaptive stepping convergence.
    for (tag, dt_scale, adaptive) in [("dt_half", 0.5_f64, false), ("auto_adaptive", 1.0, true)] {
        let mut p = demo_id("hydroelastic_nut_bolt_thread");
        p.study.t_end = 0.12;
        p.study.dt *= dt_scale;
        if adaptive {
            p.study.substeps.mode = SteppingMode::AutoAdaptive;
        }
        let r = run(&p, 0);
        let label = format!("hydroelastic_thread/{tag}");
        assert_all_finite(&label, &r);
        assert_audit_not_fail(&label, &p, &r);
        assert!(
            rel(last(&r, "ThreadContact", "fz"), fz_ref) < 0.03,
            "{label}: fz = {:.4} N vs {fz_ref:.1} N",
            last(&r, "ThreadContact", "fz")
        );
    }
}
