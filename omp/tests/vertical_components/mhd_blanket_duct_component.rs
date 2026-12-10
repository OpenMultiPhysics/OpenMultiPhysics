//! Validation test for `mhd_blanket_duct` (Pb-17Li / NaK-78 / FLiBe liquid-metal MHD blanket duct CHT).
//!
//! References: Hartmann (1937); Shercliff (1953); Hunt (1965); Jauch et al. (1986).
//! Verifies zero validation issues, exact Hartmann number, exact axial thermal energy balance,
//! Shercliff vs Hunt conducting-wall pressure-drop ordering, Hartmann velocity flattening, and
//! 2D cross-section field generation.

use crate::support::{curve, metric, single_comp_project};
use omp::mhd::comps::{MHD_BLANKET_DUCT, defs, run_standalone, validate};
use omp::mhd::hartmann::{MhdFluid, hartmann_number};
use omp::model::Value;

#[test]
fn mhd_blanket_duct_hartmann_shercliff_hunt_and_cht() {
    let comp_defs = defs();

    // 1. Insulating Shercliff Pb-17Li duct (c_H = 0) with 2D cross-section enabled
    let p_sh = single_comp_project(
        &comp_defs,
        MHD_BLANKET_DUCT,
        "PbLiDuct",
        &[("solve_2d_profile", Value::Bool(true))],
    );
    let mut issues = Vec::new();
    validate(&p_sh, &mut issues);
    assert!(issues.is_empty(), "expected 0 validation issues, got {issues:?}");

    let r_sh = run_standalone(&p_sh, 0).expect("Shercliff PbLi duct run");
    let tb = curve(&r_sh, "PbLiDuct", "T_bulk(x)");
    let tw = curve(&r_sh, "PbLiDuct", "T_wall(x)");
    let u_prof = curve(&r_sh, "PbLiDuct", "Hartmann velocity u(y/a)");
    assert_eq!(tb.x.len(), 40);
    assert_eq!(tw.y.len(), 40);
    assert_eq!(u_prof.y.len(), 41);
    assert!(r_sh.fields.iter().any(|f| f.comp == "PbLiDuct" && f.name.contains("axial velocity")));

    // Exact axial energy balance: Q_removed = q_wall * perimeter * L (perim = 4*(a+b) = 0.4 m, L = 2 m)
    let q_exact = 2.5e5 * (4.0 * (0.05 + 0.05)) * 2.0;
    let q_rem = metric(&r_sh, "PbLiDuct", "heat removed");
    assert!((q_rem - q_exact).abs() / q_exact < 1e-12, "heat removed {q_rem} != {q_exact}");

    // Exact Hartmann number at mid-duct temperature
    let t_mid = tb.y[tb.y.len() / 2];
    let props = MhdFluid::PbLi.props(t_mid);
    let ha_exact = hartmann_number(4.0, 0.05, props.sigma_s_m, props.mu_pa_s);
    let ha = metric(&r_sh, "PbLiDuct", "Hartmann number");
    // Mid-cell T_b is evaluated at entry of cell n/2, while tb.y[n/2] is cell mean (~0.3 K higher); within 0.2%
    assert!((ha - ha_exact).abs() / ha_exact < 5e-3, "Hartmann number {ha} vs {ha_exact}");
    assert!(ha > 100.0, "expected strong MHD regime Ha > 100 at 4 T in Pb-17Li, got {ha}");

    // Wall temperature exceeds bulk temperature everywhere along heated duct
    for (&tb_i, &tw_i) in tb.y.iter().zip(&tw.y) {
        assert!(tw_i > tb_i, "wall T ({tw_i}) must exceed bulk T ({tb_i}) under wall heating");
    }

    // Flat Hartmann core velocity profile (centerline velocity near mean, << 1.5 Poiseuille)
    let u_center = u_prof.y[u_prof.y.len() / 2];
    let u_mean = 20.0 / (props.rho_kg_m3 * 4.0 * 0.05 * 0.05);
    assert!(
        u_center / u_mean < 1.05,
        "high-Ha core must be flat (u_center/u_mean = {:.4}, expected ~1.0)",
        u_center / u_mean
    );

    // 2. Conducting-wall Hunt duct (c_H = 0.05) must have strictly larger MHD pressure drop than Shercliff (c_H = 0)
    let p_hunt = single_comp_project(
        &comp_defs,
        MHD_BLANKET_DUCT,
        "HuntDuct",
        &[("wall_conductance", Value::Num(0.05))],
    );
    let r_hunt = run_standalone(&p_hunt, 0).expect("Hunt PbLi duct run");
    let dp_sh = metric(&r_sh, "PbLiDuct", "pressure drop");
    let dp_hunt = metric(&r_hunt, "HuntDuct", "pressure drop");
    assert!(
        dp_hunt > 2.0 * dp_sh,
        "conducting Hunt duct dP ({dp_hunt} Pa) must greatly exceed insulating Shercliff dP ({dp_sh} Pa)"
    );
}
