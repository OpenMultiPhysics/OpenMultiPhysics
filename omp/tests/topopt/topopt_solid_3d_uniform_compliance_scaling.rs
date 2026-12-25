//! 3D continuum topology optimization component (`topopt_solid_3d`) of the example `topopt_bracket_3d_stress_am`: a Hex8 SIMP design of a
//! 0.16 × 0.06 × 0.08 m cantilever bracket (24 × 9 × 12 voxels, E = 110 GPa, ν = 0.34) clamped at x = 0 and loaded by 60 kN along −z on the tip edge.
//! The initial design is the uniform density V_f. The model is linear elastic and the SIMP modulus is E_min + V_f^p (E − E_min) with p = 3 and
//! E_min = 10⁻⁹ E, so the initial compliance C₀ = Fᵀu obeys exact scaling laws (the Heaviside projection is switched off, β = 0, and only two
//! iterations are run to keep the test short):
//!   * C₀ ∝ 1/E: doubling the Young's modulus of the design part halves it (1e-5, the residual is E_min),
//!   * C₀ ∝ F²: doubling the tip load quadruples it (1e-6),
//!   * C₀ ∝ (E_min + V_f^p ΔE)^-1: V_f = 0.45 instead of 0.30 gives the ratio (0.30/0.45)³ = 0.2963 (1e-5),
//! and the metrics are consistent: the reported volume fraction is the target (1e-3), `compliance_reduction_ratio` = 1 − C_final/C₀ (1e-6), two
//! iterations lower the compliance. As an engineering sanity check, the uniform bracket is a cantilever of effective modulus V_f^p E: the
//! Timoshenko tip deflection (bending F L³/(3 E I) plus shear F L/(κ G A), κ = 5/6) times F gives 776 J, and C₀ lies within 15 % of it (the coarse
//! Hex8 grid, the clamped root and the line load make the beam theory approximate; the run gives 850 J).

use crate::common::*;

fn project(beta_off: bool) -> Project {
    let mut p = demo_id("topopt_bracket_3d_stress_am");
    if beta_off {
        set(&mut p, "Bracket_3D_TopOpt", "heaviside_beta", n(0.0));
        set(&mut p, "Bracket_3D_TopOpt", "max_iter", i(2));
    }
    p
}

fn set(p: &mut Project, comp: &str, key: &str, v: Value) {
    let id = p.components.iter().find(|c| c.name == comp).unwrap_or_else(|| panic!("component {comp}")).id;
    p.comp_mut(id).unwrap().params.insert(key.into(), v);
}

fn metric(r: &CaseResult, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == "Bracket_3D_TopOpt" && m.1 == name).unwrap_or_else(|| panic!("metric {name}")).2
}

#[test]
fn initial_compliance_of_the_uniform_bracket_scales_with_modulus_load_and_volume_fraction() {
    let r0 = run(&project(true), 0);
    let c0 = metric(&r0, "initial_compliance_j");
    assert!(c0 > 0.0 && c0.is_finite(), "initial compliance {c0}");

    // consistency of the metrics
    assert!((metric(&r0, "volume_fraction") - 0.30).abs() < 1e-3, "volume fraction {}", metric(&r0, "volume_fraction"));
    let cf = metric(&r0, "final_compliance_j");
    assert!(cf < c0, "two iterations must lower the compliance: {c0} -> {cf}");
    assert!((metric(&r0, "compliance_reduction_ratio") - (1.0 - cf / c0)).abs() < 1e-6, "reduction ratio");
    assert_eq!(metric(&r0, "iterations") as i64, 2);

    // stiffness scaling
    let mut p = project(true);
    set(&mut p, "Bracket_3D_Envelope", "E", n(220.0e9));
    assert_rel_close(metric(&run(&p, 0), "initial_compliance_j") / c0, 0.5, 1e-5, "doubled modulus");

    // load scaling
    let mut p = project(true);
    set(&mut p, "Tip_Shear_Load", "dir", v3(0.0, 0.0, -120000.0));
    assert_rel_close(metric(&run(&p, 0), "initial_compliance_j") / c0, 4.0, 1e-6, "doubled load");

    // volume fraction scaling (SIMP penalization of the uniform design)
    let mut p = project(true);
    set(&mut p, "Bracket_3D_TopOpt", "vol_frac", n(0.45));
    let r = run(&p, 0);
    assert_rel_close(metric(&r, "initial_compliance_j") / c0, (0.30f64 / 0.45).powi(3), 1e-5, "volume fraction 0.45");
    assert!((metric(&r, "volume_fraction") - 0.45).abs() < 1e-3, "volume fraction {}", metric(&r, "volume_fraction"));

    // Timoshenko cantilever of the effective modulus
    let (e_eff, nu, l, b, h, f): (f64, f64, f64, f64, f64, f64) =
        (0.30f64.powi(3) * 110.0e9, 0.34, 0.16, 0.06, 0.08, 60000.0);
    let (a, inertia, g) = (b * h, b * h.powi(3) / 12.0, e_eff / (2.0 * (1.0 + nu)));
    let delta = f * l.powi(3) / (3.0 * e_eff * inertia) + f * l / (5.0 / 6.0 * g * a);
    assert!((c0 / (f * delta) - 1.0).abs() < 0.15, "initial compliance {c0} J vs Timoshenko {} J", f * delta);
}
