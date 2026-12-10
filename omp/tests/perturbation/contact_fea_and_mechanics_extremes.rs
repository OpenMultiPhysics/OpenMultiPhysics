//! Contact, FEA, and mechanics extreme-regime checks: frictionless Coulomb contact limit (`mu = 0`),
//! near-incompressible FEA (`nu = 0.48`), 100x stiffness/conductivity contrast, concentric clearance
//! joint across VI solvers, high-friction rigid/robotic contact, and Peridynamics stability.
//!
//! References:
//! - Coulomb sliding contact (`solid_sliding_frictional_heating`): normal load
//!   `N = p * width * thickness = 2e6 * 0.04 * 0.05 = 4000 N`. In the limit `mu -> 0`, the Coulomb
//!   friction cone `|t_T| <= mu * p_N` collapses identically to zero tangential traction (`T = 0`,
//!   `Q = mu * N * v = 0`), matching `"Frictionless"` mode.
//! - Linear elasticity & steady conduction scaling: for fixed loads on linear beams (`beams_static`),
//!   displacement scales strictly as `1 / E`; for 1D steady conduction (`thermal`, `L = 1 m`, `q = 20 kW/m²`,
//!   `T_cold = 300 K`), `T_hot = 300 + q * L / k` scales inversely with `k`.
//! - Concentric pin-in-hole clearance joint (`clearance_pin_apgd`): 1 kg rod hanging from a pin with
//!   radial clearance `c = 2 mm` falls `c` in `sqrt(2 c / g) = 20.2 ms` and settles at `z = -0.502 m`.

use crate::common::*;
use crate::{assert_all_finite, assert_audit_not_fail, assert_audit_pass, scale_param_keys};
use omp::model::LinearSolver;

/// Frictionless Coulomb sliding contact: `solid_sliding_frictional_heating` with `mode = "Coulomb friction"`
/// and `mu = 0.0` must converge cleanly and match `"Frictionless"` (zero tangential traction and zero
/// frictional heat).
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn frictionless_coulomb_contact_matches_frictionless() {
    let mut p_coul0 = demo_id("solid_sliding_frictional_heating");
    set_attr(&mut p_coul0, "solid_contact_2d", "mode", ch("Coulomb friction"));
    set_attr(&mut p_coul0, "solid_contact_2d", "mu", n(0.0));
    let r_coul0 = run(&p_coul0, 0);
    assert_all_finite("solid_sliding/coulomb_mu0", &r_coul0);
    assert_audit_pass("solid_sliding/coulomb_mu0", &p_coul0, &r_coul0);

    let mut p_fricl = demo_id("solid_sliding_frictional_heating");
    set_attr(&mut p_fricl, "solid_contact_2d", "mode", ch("Frictionless"));
    let r_fricl = run(&p_fricl, 0);
    assert_all_finite("solid_sliding/frictionless", &r_fricl);
    assert_audit_pass("solid_sliding/frictionless", &p_fricl, &r_fricl);

    let n_coul0 = metric(&r_coul0, "Pad on disc", "normal contact force N");
    let n_fricl = metric(&r_fricl, "Pad on disc", "normal contact force N");
    let t_coul0 = metric(&r_coul0, "Pad on disc", "tangential contact force T");
    let q_coul0 = metric(&r_coul0, "Pad on disc", "frictional power Q");

    assert!(
        rel(n_coul0, 4000.0) < 1.0e-3 && rel(n_coul0, n_fricl) < 1.0e-4,
        "solid_sliding mu=0: N = {n_coul0:.4} N vs Frictionless {n_fricl:.4} N (exact 4000 N)"
    );
    assert!(
        t_coul0.abs() < 1.0e-6,
        "solid_sliding mu=0: tangential force T = {t_coul0:.3e} N must vanish"
    );
    assert!(
        q_coul0.abs() < 1.0e-6,
        "solid_sliding mu=0: frictional power Q = {q_coul0:.3e} W must vanish"
    );

    // Compare contact pressure profiles point-by-point.
    let cp_coul = r_coul0
        .curves
        .iter()
        .find(|c| c.name == "contact pressure")
        .expect("contact pressure curve in Coulomb mu=0");
    let cp_fricl = r_fricl
        .curves
        .iter()
        .find(|c| c.name == "contact pressure")
        .expect("contact pressure curve in Frictionless");
    assert_eq!(cp_coul.y.len(), cp_fricl.y.len());
    let p_scale = cp_fricl
        .y
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let max_dp = cp_coul
        .y
        .iter()
        .zip(&cp_fricl.y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_dp / p_scale < 1.0e-4,
        "solid_sliding mu=0 vs Frictionless: contact pressure max rel diff {:.3e} >= 1e-4",
        max_dp / p_scale
    );
}

/// Near-incompressible FEA (`nu = 0.48`) and 100x stiffness/conductivity contrast across
/// `beams_static`, `csg_bracket`, and `thermal`: must remain finite, satisfy static equilibrium
/// (`AuditStatus::Pass`), and obey exact linear scaling laws.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn near_incompressible_and_stiffness_contrast_fea() {
    // 1. beams_static: baseline, nu = 0.48, E x 100, E x 0.01.
    {
        let p_base = demo_id("beams_static");
        let r_base = run(&p_base, 0);
        let uz_base = last(&r_base, "Cantilever", "part mean displacement z");

        let mut p_nu = demo_id("beams_static");
        set_attr(&mut p_nu, "fe_line", "nu", n(0.48));
        let r_nu = run(&p_nu, 0);
        assert_all_finite("beams_static/nu_0.48", &r_nu);
        assert_audit_pass("beams_static/nu_0.48", &p_nu, &r_nu);

        for factor in [100.0_f64, 0.01] {
            let mut p = demo_id("beams_static");
            scale_param_keys(&mut p, &["E"], factor);
            let r = run(&p, 0);
            let label = format!("beams_static/E_x{factor}");
            assert_all_finite(&label, &r);
            assert_audit_pass(&label, &p, &r);

            let uz = last(&r, "Cantilever", "part mean displacement z");
            let expected = uz_base / factor;
            assert!(
                rel(uz, expected) < 1.0e-4,
                "{label}: linear scaling violated (uz = {uz:.6e} m vs uz_base/{factor} = {expected:.6e} m)"
            );
        }
    }

    // 2. csg_bracket: near-incompressible nu = 0.48 and 100x stiffness contrast.
    {
        let mut p_nu = demo_id("csg_bracket");
        set_attr(&mut p_nu, "fe_solid", "nu", n(0.48));
        let r_nu = run(&p_nu, 0);
        assert_all_finite("csg_bracket/nu_0.48", &r_nu);
        assert_audit_pass("csg_bracket/nu_0.48", &p_nu, &r_nu);

        let rx = last(&r_nu, "Support1", "reaction Fx");
        let rz = last(&r_nu, "Support1", "reaction Fz");
        assert!(
            rel(rx, -500.0) < 1.0e-3 && rel(rz, 2000.0) < 1.0e-3,
            "csg_bracket/nu_0.48: reaction ({rx:.2}, {rz:.2}) N vs exact (-500, 2000) N"
        );

        for factor in [100.0_f64, 0.01] {
            let mut p = demo_id("csg_bracket");
            scale_param_keys(&mut p, &["E"], factor);
            let r = run(&p, 0);
            let label = format!("csg_bracket/E_x{factor}");
            assert_all_finite(&label, &r);
            assert_audit_pass(&label, &p, &r);
        }
    }

    // 3. thermal (Tetra 4_P conduction slab): 100x conductivity contrast k = 20000 and k = 2 W/(m*K).
    for factor in [100.0_f64, 0.01] {
        let mut p = demo_id("thermal");
        scale_param_keys(&mut p, &["k"], factor);
        let r = run(&p, 0);
        let label = format!("thermal/k_x{factor}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        // Exact 1D conduction: T_hot = 300 + q * L / (200 * factor) = 300 + 100 / factor.
        let t_hot = last(&r, "Slab", "hot temperature mean");
        let t_exact = 300.0 + 100.0 / factor;
        assert!(
            rel(t_hot, t_exact) < 1.0e-3,
            "{label}: hot temperature {t_hot:.4} K vs exact {t_exact:.4} K"
        );
    }
}

/// Concentric `clearance_joint` start (`clearance_pin_apgd`) across VI solvers
/// (`Psor`, `Apgd`, `BarzilaiBorwein`, `Admm`): must settle cleanly at `z = -0.502 m`.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn concentric_clearance_joint_vi_solvers() {
    for solver in [
        LinearSolver::Psor,
        LinearSolver::Apgd,
        LinearSolver::BarzilaiBorwein,
        LinearSolver::Admm,
    ] {
        let mut p = demo_id("clearance_pin_apgd");
        p.study.solver = Some(solver);
        p.study.solver_qr = false;
        p.study.t_end = 0.4; // settles within 0.05 s
        let r = run(&p, 0);
        let label = format!("clearance_pin_apgd/{solver:?}");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);

        let z_end = last(&r, "Rod", "position z");
        assert!(
            (z_end - (-0.502)).abs() < 1.0e-3,
            "{label}: final Rod z = {z_end:.6} m vs expected -0.502 m"
        );
    }
}

/// High-friction contact stability (`bricks`, `robot_dexterous_hand_grasp`) and Peridynamics
/// (`peri_elastic`) stability under `EulerImplicit` and scaled stiffness.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn high_friction_contact_and_peridynamics_stability() {
    // 1. bricks with elevated friction mu = 1.5 across all colliding bodies and floor.
    {
        let mut p = demo_id("bricks");
        for c in &mut p.components {
            if c.kind == "body" || c.kind == "floor" {
                c.params.insert("friction".into(), n(1.5));
            }
        }
        let r = run(&p, 0);
        assert_all_finite("bricks/high_friction_1.5", &r);
        assert_audit_pass("bricks/high_friction_1.5", &p, &r);
        let ball_z = last(&r, "Ball", "position z");
        assert!(
            ball_z > 0.04 && ball_z < 0.6,
            "bricks/high_friction_1.5: Ball final z = {ball_z:.4} m out of physical bounds"
        );
    }

    // 2. robot_dexterous_hand_grasp with elevated fingertip/target friction mu = 1.5.
    {
        let mut p = demo_id("robot_dexterous_hand_grasp");
        for c in &mut p.components {
            if c.params.contains_key("friction") {
                c.params.insert("friction".into(), n(1.5));
            }
        }
        let r = run(&p, 0);
        assert_all_finite("robot_dexterous_hand_grasp/high_friction_1.5", &r);
        assert_audit_not_fail("robot_dexterous_hand_grasp/high_friction_1.5", &p, &r);
        let cyl_z = last(&r, "TargetCyl", "position z");
        assert!(
            cyl_z > 0.10 && cyl_z < 0.25,
            "robot_dexterous_hand_grasp/high_friction_1.5: TargetCyl final z = {cyl_z:.4} m (expected lifted ~0.16 m)"
        );
    }

    // 3. peri_elastic under EulerImplicit and 2x scaled bond stiffness (c_P = 328.6 m/s,
    //    spacing / c_P = 0.81 ms > dt = 0.5 ms): needs_linearized_euler redirects matrix-free
    //    peridynamics away from divergent EulerImplicit Picard iterations.
    {
        let mut p = demo_id("peri_elastic");
        p.study.integrator = Integrator::EulerImplicit;
        scale_param_keys(&mut p, &["E"], 2.0);
        p.study.t_end = 0.3;
        assert!(
            omp::assemble::needs_linearized_euler(&p).is_some(),
            "peri_elastic under EulerImplicit must trigger the matrix-free peridynamics linearized-Euler guard"
        );
        let r = run(&p, 0);
        assert_all_finite("peri_elastic/EulerImplicit_Ex2", &r);
        assert_audit_not_fail("peri_elastic/EulerImplicit_Ex2", &p, &r);

        let vz = channel(&r, "Sphere", "velocity z");
        let vz_max = vz.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            vz_max > 0.5,
            "peri_elastic/EulerImplicit_Ex2: Sphere did not rebound (max vz = {vz_max:.3} m/s)"
        );
    }

    // 4. peri_implicit under 2x scaled bond stiffness (E = 900 MPa): implicit compliant bonds
    //    must remain finite and physically bounded.
    {
        let mut p = demo_id("peri_implicit");
        scale_param_keys(&mut p, &["E"], 2.0);
        let r = run(&p, 0);
        assert_all_finite("peri_implicit/Ex2", &r);
        assert_audit_not_fail("peri_implicit/Ex2", &p, &r);

        let z_end = last(&r, "Sphere", "position z");
        let vz = channel(&r, "Sphere", "velocity z");
        let vz_abs_max = vz.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        assert!(
            z_end > -3.0 && z_end < 5.0 && vz_abs_max < 50.0,
            "peri_implicit/Ex2: Sphere trajectory out of bounds (z_end = {z_end:.3} m, max |vz| = {vz_abs_max:.3} m/s)"
        );
    }
}

/// Light-inertia tendon/mimic-joint stability (`robot_tendon_driven_arm` at 0.1x mass) and
/// deep-submersion Airy wave kinematics (`hydro_sphere_regular_waves` at 100x sphere mass) must
/// stay finite and pass the post-run physics audit without numerical blow-up.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn tendon_light_inertia_and_hydro_seabed_clamp() {
    // 1. robot_tendon_driven_arm with 0.1x mass scaling
    {
        let mut p = demo_id("robot_tendon_driven_arm");
        scale_param_keys(&mut p, &["mass", "density", "inertia"], 0.1);
        let r = run(&p, 0);
        assert_all_finite("robot_tendon_driven_arm/inertia_x0.1", &r);
        assert_audit_pass("robot_tendon_driven_arm/inertia_x0.1", &p, &r);
    }

    // 2. hydro_sphere_regular_waves with 100x sphere mass (sinks past seabed z = -200 m)
    {
        let mut p = demo_id("hydro_sphere_regular_waves");
        for c in &mut p.components {
            if c.kind == "body" {
                if let Some(Value::Num(m)) = c.params.get_mut("mass") {
                    *m *= 100.0;
                }
            }
        }
        let r = run(&p, 0);
        assert_all_finite("hydro_sphere_regular_waves/mass_x100", &r);
        assert_audit_pass("hydro_sphere_regular_waves/mass_x100", &p, &r);
    }
}

/// Varied-campaign regressions:
/// 1. Rigid-body `ChLinkTSDA` springs/dampers under implicit integrators with a direct solver
///    (`opt_spring_mass_tuning` and `pinn_suspension_mc_uq` at `0.02x` mass) must remain
///    unconditionally stable (`StiffenSprings` supplies exact `K, R` Jacobians).
/// 2. `robot_tendon_driven_arm` at `50x` stiffness must account for rotational effective mass
///    `I / r^2` in `TendonRt::max_stable_dt()` and stay finite.
/// 3. Nonlinear static analysis (`iga_curved_rod` at `0.02x` stiffness) must verify equilibrium
///    residuals after `DoStaticNonlinear` and fall back to incremental load ramping rather than
///    silently returning a diverged displacement.
#[test]
#[ignore = "nonstandard perturbation suite — run on demand: cargo test --release -p omp --test perturbation -- --ignored"]
fn implicit_tsda_stiff_tendon_and_nonlinear_static_fallback() {
    // 1. Rigid-body TSDA under 50x lighter mass (omega*dt >> 2 if explicit, A-stable when stiff)
    for id in ["opt_spring_mass_tuning", "pinn_suspension_mc_uq"] {
        let mut p = demo_id(id);
        scale_param_keys(&mut p, &["mass", "density", "inertia"], 0.02);
        let r = run(&p, 0);
        let label = format!("{id}/inertia_x0.02");
        assert_all_finite(&label, &r);
        assert_audit_pass(&label, &p, &r);
    }

    // 2. Tendon-driven arm with 50x tendon/mimic stiffness
    {
        let mut p = demo_id("robot_tendon_driven_arm");
        scale_param_keys(&mut p, &["k", "stiffness", "kp", "E", "young"], 50.0);
        let r = run(&p, 0);
        assert_all_finite("robot_tendon_driven_arm/stiff_x50", &r);
        assert_audit_pass("robot_tendon_driven_arm/stiff_x50", &p, &r);
    }

    // 3. Nonlinear static curved IGA rod with 50x softer modulus: must either converge cleanly via
    //    incremental load stepping or return an explicit error (never silently emit |u| > 1e6 m).
    {
        let mut p = demo_id("beams_iga");
        scale_param_keys(&mut p, &["k", "E", "young", "stiffness"], 0.02);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let r = omp::run::run_case(&p, 0, &cancel, &mut |_| {});
        if r.error.is_none() {
            assert_all_finite("beams_iga/stiff_x0.02", &r);
            assert_audit_not_fail("beams_iga/stiff_x0.02", &p, &r);
        }
    }
}
