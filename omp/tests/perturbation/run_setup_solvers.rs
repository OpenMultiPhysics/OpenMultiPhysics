//! Direct linear solver parity, 0-DOF sparse solver safety, boxed VI clutch/brake solver parity,
//! and multi-threaded determinism checks.
//!
//! References:
//! - Series spring chain (`spring_chain`): 10 identical linear springs of stiffness `k = 5000 N/m` in series
//!   give `k_eff = 500 N/m`. With a 5 kg tip mass (`g = 9.81 m/s²`), static sag is `mg / k_eff = 0.0981 m`,
//!   oscillation period is `2*pi*sqrt(m / k_eff) = 0.6283 s`, and the mean nodal z-displacement of the linear
//!   chain is half the tip displacement; at `t = 2.0 s` (`3.18` cycles), baseline mean z-displacement is
//!   `-0.0315 m` (not `0.0`, which indicates a silent step-0 singular-matrix fallback).
//! - Boxed brake slip (`el_induction_brake_load`): 2.2 kW induction motor under V/Hz (50 Hz, ~157 rad/s)
//!   against a 10 N·m brake applied at `t = 1.5 s`. By rotational equilibrium during steady slip,
//!   `T_brake = -10.0 N·m`, rotor speed settles near `152.9 rad/s` (~2.7% slip), and DC-link current is
//!   `I_dc = P_elec / V_dc ≈ 1769 W / 600 V ≈ 2.95 A` (whereas a falsely locked brake stalls the motor
//!   near `20.18 A`).
//! - Thread determinism: deterministic physical observables must not depend on the OpenMP thread count
//!   (`threads = 1` vs `threads = 4`).

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, validation_error_texts};
use omp::model::LinearSolver;

/// Direct solver parity on `spring_chain`: `SparseQR`, `SparseLU`, and `PardisoMkl` (when available)
/// must all handle the step-0 lateral-DOF singularity and match the baseline mean z-displacement
/// (`≈ -0.0315 m`) without silently returning `0.0`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn direct_solver_parity_spring_chain() {
    let mut solvers = vec![LinearSolver::SparseQR, LinearSolver::SparseLU];
    if LinearSolver::PardisoMkl.available() {
        solvers.push(LinearSolver::PardisoMkl);
    }

    let mut baseline_final: Option<f64> = None;
    let mut baseline_min: Option<f64> = None;

    for solver in solvers {
        let mut p = demo_id("spring_chain");
        p.study.solver = Some(solver);
        p.study.solver_qr = solver == LinearSolver::SparseQR;
        let r = run(&p, 0);
        let label = format!("spring_chain/{solver:?}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let uz = channel(&r, "Chain", "part mean displacement z");
        let z_final = *uz.last().unwrap();
        let z_min = uz.iter().copied().fold(f64::INFINITY, f64::min);

        // Must not silently return 0.0 due to step-0 lateral-DOF singularity.
        assert!(
            (z_final - (-0.0315)).abs() < 2.0e-3,
            "{label}: final mean z displacement {z_final:.6} m deviates from expected -0.0315 m (min {z_min:.6} m)"
        );
        // Peak dynamic sag of the 10-spring chain mean is near -0.097 m (half the ~0.194 m tip swing).
        assert!(
            (z_min - (-0.097)).abs() < 5.0e-3,
            "{label}: min mean z displacement {z_min:.6} m deviates from expected -0.097 m"
        );

        match (baseline_final, baseline_min) {
            (None, None) => {
                baseline_final = Some(z_final);
                baseline_min = Some(z_min);
            }
            (Some(bf), Some(bm)) => {
                assert!(
                    (z_final - bf).abs() < 1.0e-3,
                    "{label}: final mean z {z_final:.6} m vs SparseQR {bf:.6} m"
                );
                assert!(
                    (z_min - bm).abs() < 1.0e-3,
                    "{label}: min mean z {z_min:.6} m vs SparseQR {bm:.6} m"
                );
            }
            _ => unreachable!(),
        }
    }
}

/// 0-DOF Chrono systems (`sens_depth_camera_lidar_ranges`, `vbd_cloth_drape_contact`) must not crash
/// or fail when solved with `PardisoMkl` (Apple Accelerate sparse QR on macOS, MKL Pardiso elsewhere).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn direct_solver_zero_dof_pardiso_no_crash() {
    if !LinearSolver::PardisoMkl.available() {
        eprintln!("skipping PardisoMkl 0-DOF check: PardisoMkl solver not compiled in");
        return;
    }

    // 1. Fixed sensor masts (0 free rigid DOFs). Skip gracefully if no ray-tracing backend exists.
    {
        let mut p = demo_id("sens_depth_camera_lidar_ranges");
        p.study.solver = Some(LinearSolver::PardisoMkl);
        p.study.solver_qr = false;
        p.study.t_end = 0.2;
        let errs = validation_error_texts(&p);
        if errs.iter().any(|e| e.contains("NO_RENDER")) {
            eprintln!("skipping sens_depth_camera_lidar_ranges: no ray-tracing backend (NO_RENDER)");
        } else {
            let r = run(&p, 0);
            assert_all_finite("sens_depth_camera_lidar_ranges/PardisoMkl", &r);
            assert_audit_not_fail("sens_depth_camera_lidar_ranges/PardisoMkl", &p, &r);
        }
    }

    // 2. VBD cloth sheet over fixed sphere and floor (0 free Chrono DOFs).
    {
        let mut p = demo_id("vbd_cloth_drape_contact");
        p.study.solver = Some(LinearSolver::PardisoMkl);
        p.study.solver_qr = false;
        p.study.t_end = 0.25;
        let r = run(&p, 0);
        assert_all_finite("vbd_cloth_drape_contact/PardisoMkl", &r);
        assert_audit_not_fail("vbd_cloth_drape_contact/PardisoMkl", &p, &r);
        let com_z = channel(&r, "Cloth", "com_z");
        let z_start = com_z[0];
        let z_end = *com_z.last().unwrap();
        assert!(
            z_end < z_start - 0.05 && z_end > 0.2,
            "vbd_cloth_drape_contact/PardisoMkl: cloth com_z {z_start:.4} -> {z_end:.4} m out of physical range"
        );
    }
}

/// Direct solver displacement parity (`SparseQR`, `SparseLU`, and `PardisoMkl` when available) on
/// `fea_contacts` (soft tetrahedral block and ANCF cable with SMC contact).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn direct_solver_parity_fea_contacts() {
    let mut solvers = vec![LinearSolver::SparseQR, LinearSolver::SparseLU];
    if LinearSolver::PardisoMkl.available() {
        solvers.push(LinearSolver::PardisoMkl);
    }

    let mut ref_block_z: Option<f64> = None;
    let mut ref_cube_z: Option<f64> = None;

    for solver in solvers {
        let mut p = demo_id("fea_contacts");
        p.study.solver = Some(solver);
        p.study.solver_qr = solver == LinearSolver::SparseQR;
        let r = run(&p, 0);
        let label = format!("fea_contacts/{solver:?}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let bz = last(&r, "Block", "part mean displacement z");
        let cz = last(&r, "Cube", "position z");

        // Block falls 0.15 m onto the 0.1 m cube (z = 0.05 m).
        assert!(
            (bz - (-0.148)).abs() < 0.01,
            "{label}: Block final mean z displacement {bz:.5} m vs expected ~-0.148 m"
        );
        assert!(
            (cz - 0.050).abs() < 0.005,
            "{label}: Cube final z {cz:.5} m vs expected ~0.050 m"
        );

        match (ref_block_z, ref_cube_z) {
            (None, None) => {
                ref_block_z = Some(bz);
                ref_cube_z = Some(cz);
            }
            (Some(rb), Some(rc)) => {
                // Tight parity across direct factorizations (small pivoting differences accumulate
                // through explicit SMC penalty impacts over 2000 steps).
                assert!(
                    (bz - rb).abs() < 2.0e-3,
                    "{label}: Block z {bz:.6} m vs SparseQR {rb:.6} m"
                );
                assert!(
                    (cz - rc).abs() < 2.0e-3,
                    "{label}: Cube z {cz:.6} m vs SparseQR {rc:.6} m"
                );
            }
            _ => unreachable!(),
        }
    }
}

/// Boxed clutch/brake VI solver parity on `el_induction_brake_load`: `Psor`, `Apgd`, and `Admm`
/// must all slip smoothly at `Brake | transmitted torque ≈ -10 N·m` and `Vdc | current ≈ 2.95 A`
/// rather than falsely locking the brake (`~20.18 A` locked-rotor current).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn boxed_vi_solver_parity_induction_brake() {
    for solver in [LinearSolver::Psor, LinearSolver::Apgd, LinearSolver::Admm] {
        let mut p = demo_id("el_induction_brake_load");
        p.study.solver = Some(solver);
        p.study.solver_qr = false;
        let r = run(&p, 0);
        let label = format!("el_induction_brake_load/{solver:?}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let tau = last(&r, "Brake", "transmitted torque");
        let slip = last(&r, "Brake", "slip speed");
        let idc = last(&r, "Vdc", "current");

        assert!(
            (tau - (-10.0)).abs() < 0.1,
            "{label}: Brake transmitted torque {tau:.4} N·m vs expected -10.0 N·m"
        );
        assert!(
            slip > 100.0 && slip < 160.0,
            "{label}: Brake slip speed {slip:.2} rad/s indicates brake locked or stalled (expected ~153 rad/s)"
        );
        assert!(
            (idc - 2.95).abs() < 0.15,
            "{label}: Vdc current {idc:.4} A vs expected ~2.95 A (locked-rotor artifact is ~20.18 A)"
        );
    }
}

/// Thread determinism: `threads = 1` vs `threads = 4` on representative modal, multibody, circuit,
/// FEA thermal, and refrigeration demos must match within `1e-4` relative.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn thread_determinism_single_vs_four_threads() {
    let run_with_threads = |id: &str, threads: usize| -> (Project, CaseResult) {
        let mut p = demo_id(id);
        p.study.threads = threads;
        let r = run(&p, 0);
        assert_all_finite(&format!("{id}/t{threads}"), &r);
        (p, r)
    };

    // 1. Modal study: cantilever_modal
    {
        let (_, r1) = run_with_threads("cantilever_modal", 1);
        let (_, r4) = run_with_threads("cantilever_modal", 4);
        assert_eq!(r1.modes.len(), r4.modes.len(), "cantilever_modal: mode count mismatch");
        assert!(!r1.modes.is_empty());
        for (k, (m1, m4)) in r1.modes.iter().zip(&r4.modes).enumerate() {
            assert!(
                rel(m4.freq, m1.freq) < 1e-4,
                "cantilever_modal mode {}: t1={} Hz vs t4={} Hz",
                k + 1,
                m1.freq,
                m4.freq
            );
        }
    }

    // 2. Transient / static channel parity on spring_mass_cases, el_rc_step, thermal, ref_co2_heat_pump
    let checks: &[(&str, &[(&str, &str)])] = &[
        ("spring_mass_cases", &[("Mass", "position z"), ("Mass", "velocity z")]),
        ("el_rc_step", &[("C1", "voltage"), ("R1", "current")]),
        ("thermal", &[("Slab", "hot temperature mean"), ("Slab", "cold temperature mean")]),
        (
            "ref_co2_heat_pump",
            &[("GasCooler", "heat rejected"), ("Compressor", "COP heating")],
        ),
    ];

    for &(id, chans) in checks {
        let (_, r1) = run_with_threads(id, 1);
        let (_, r4) = run_with_threads(id, 4);
        for &(comp, name) in chans {
            let v1 = channel(&r1, comp, name);
            let v4 = channel(&r4, comp, name);
            assert_eq!(v1.len(), v4.len(), "{id}: length mismatch on {comp}:{name}");
            let scale = v1
                .iter()
                .copied()
                .map(f64::abs)
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let max_diff = v1
                .iter()
                .zip(&v4)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff / scale < 1e-4,
                "{id} ({comp}:{name}): max |t4 - t1| / scale = {:.3e} >= 1e-4 (max_diff={max_diff:.3e}, scale={scale:.3e})",
                max_diff / scale
            );
        }
    }
}

/// 0-DOF Chrono systems under `LinearSolver::Admm` (`vbd_cloth_drape_contact`) must not hang in
/// Eigen's `SparseLU::memInit(0, 0, 0)`, and damped FEA modal analyses (`plate_modal`,
/// `block_modal`) must converge cleanly without Rayleigh-quotient inaccuracy errors.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn admm_zero_dof_and_damped_modal_fea() {
    // 1. 0-DOF Chrono system under ADMM
    {
        let mut p = demo_id("vbd_cloth_drape_contact");
        p.study.solver = Some(LinearSolver::Admm);
        p.study.t_end = 0.25;
        let t0 = Instant::now();
        let r = run(&p, 0);
        assert!(t0.elapsed().as_secs_f64() < 10.0, "vbd_cloth_drape_contact/Admm took {:.2} s", t0.elapsed().as_secs_f64());
        assert_all_finite("vbd_cloth_drape_contact/Admm", &r);
        assert_audit_not_fail("vbd_cloth_drape_contact/Admm", &p, &r);
    }

    // 2. Damped modal analysis on FEA shell (plate_modal) and solid (block_modal)
    for id in ["plate_modal", "block_modal"] {
        let mut p_u = demo_id(id);
        p_u.study.damped_modal = false;
        let r_u = run(&p_u, 0);
        assert!(!r_u.modes.is_empty(), "{id}: undamped returned no modes");

        let mut p_d = demo_id(id);
        p_d.study.damped_modal = true;
        let r_d = run(&p_d, 0);
        assert!(!r_d.modes.is_empty(), "{id}: damped returned no modes");
        assert_all_finite(&format!("{id}/damped_modal"), &r_d);
        assert_audit_not_fail(&format!("{id}/damped_modal"), &p_d, &r_d);
        let f1_u = r_u.modes[0].freq;
        let f1_d = r_d.modes[0].freq;
        assert!(
            rel(f1_d, f1_u) < 0.05,
            "{id}: fundamental damped mode {f1_d:.4} Hz deviates from undamped {f1_u:.4} Hz"
        );
    }
}
