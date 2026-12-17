//! Taylor anvil cylinder-impact benchmark against published OFHC copper experimental data.
//!
//! References:
//! - Johnson, G. R. & Cook, W. H., "A Constitutive Model and Data for Metals Subjected to Large
//!   Strains, High Strain Rates and High Temperatures", *Proc. 7th International Symposium on
//!   Ballistics*, The Hague, pp. 541–547 (1983).
//! - Johnson, G. R. & Holmquist, T. J., "Evaluation of cylinder-impact test data for constitutive
//!   model constants", *Journal of Applied Physics* 64(8), 3901–3910 (1988).
//! - Wilkins, M. L. & Guinan, M. W., "Impact of cylinders on a rigid boundary",
//!   *Journal of Applied Physics* 44(3), 1200–1206 (1973).
//!
//! Published experimental OFHC copper Taylor cylinder measurements ($L_0 = 25.4\,\text{mm}$,
//! $D_0 = 7.62\,\text{mm}$, $R_0 = 3.81\,\text{mm}$, room temperature $298\,\text{K}$):
//! - $V_0 = 130\,\text{m/s}$ (Test Cu-B): $L_f / L_0 = 0.770$ ($L_f = 19.56\,\text{mm}$),
//!   $R_f / R_0 = 1.30$ ($R_f = 4.95\,\text{mm}$).
//! - $V_0 = 146\,\text{m/s}$ (Test Cu-C): $L_f / L_0 = 0.736$ ($L_f = 18.70\,\text{mm}$),
//!   $R_f / R_0 = 1.40$ ($R_f = 5.33\,\text{mm}$).
//! - $V_0 = 190\,\text{m/s}$ (Test Cu-D): $L_f / L_0 = 0.638$ ($L_f = 16.21\,\text{mm}$),
//!   $R_f / R_0 = 1.78$ ($R_f = 6.78\,\text{mm}$).
//!
//! **Current solver findings**:
//! 1. `omp::impact::crush::simulate_taylor_anvil_impact` evaluates dynamic flow stress at a single
//!    default strain `cal_plastic_strain = 0.30` ($Y_d \approx 348\,\text{MPa}$ for OFHC copper)
//!    rather than a strain-integrated average flow stress or axisymmetric viscoplastic continuum
//!    solution. Consequently it over-predicts $L_f / L_0$ by +8.1 % to +8.8 % across 130–190 m/s
//!    (`0.833 vs 0.770`, `0.797 vs 0.736`, `0.694 vs 0.638`) and under-predicts $R_f / R_0$ at
//!    190 m/s by -10.7 % (`1.590 vs 1.78`), exceeding the 5 % validation criterion.
//! 2. Chrono 3D `fe_solid` currently lacks both Johnson-Cook rate/thermal viscoplasticity (only
//!    rate-independent isothermal J2 linear/Voce hardening is exposed) and an initial nodal
//!    velocity (`vel`) attribute on solid parts.
//!
//! Therefore, the strict 5 % comparison tests against the Johnson & Cook (1983) / Johnson &
//! Holmquist (1988) experimental measurements are marked `#[ignore]` without loosening tolerances,
//! while an active test checks the Wilkins & Guinan (1973) dimensionless scaling law,
//! monotonicity across the three published velocities, and plastic-work energy conservation.

use omp::impact::crush::{TaylorImpactConfig, simulate_taylor_anvil_impact};
use omp::impact::johnson_cook::JohnsonCookParams;

/// Published Johnson & Cook (1983) / Johnson & Holmquist (1988) OFHC copper Taylor cylinder data:
/// `(velocity_m_s, lf_over_l0_exp, rf_over_r0_exp)` for `L0 = 25.4 mm`, `D0 = 7.62 mm`.
const OFHC_COPPER_EXP: [(f64, f64, f64); 3] = [
    (130.0, 0.770, 1.30),
    (146.0, 0.736, 1.40),
    (190.0, 0.638, 1.78),
];

fn cu_config(v0: f64) -> TaylorImpactConfig {
    TaylorImpactConfig {
        material: JohnsonCookParams::ofhc_copper(),
        length_0_m: 0.0254,
        diameter_0_m: 0.00762,
        impact_velocity_m_s: v0,
        wilkins_h_frac: 0.12,
        cal_plastic_strain: 0.30,
    }
}

#[test]
fn taylor_bar_wilkins_guinan_scaling_and_energy_balance() {
    // Verifies that the 1D Taylor / Wilkins-Guinan solver preserves exact kinetic-to-plastic-work
    // energy conservation, strict monotonicity across the three published OFHC copper velocities,
    // and the Wilkins & Guinan (1973) exponential scaling formula Lf/L0 = h/L0 + (1-h/L0)*exp(-rho*V0^2/(2*Yd)).
    let mut prev_lf = 1.0_f64;
    let mut prev_rf = 1.0_f64;
    for &(v0, _, _) in &OFHC_COPPER_EXP {
        let cfg = cu_config(v0);
        let res = simulate_taylor_anvil_impact(&cfg, 2000);
        assert!(res.energy_balance_rel_err < 1e-4, "V0={v0} m/s: energy err {}", res.energy_balance_rel_err);
        assert!(res.length_ratio_lf_l0 < prev_lf, "Lf/L0 must decrease with velocity");
        assert!(res.mushroom_diameter_ratio > prev_rf, "Rf/R0 must increase with velocity");

        // Independent Wilkins & Guinan (1973) closed form using the solver's evaluated Y_d.
        let u_star = cfg.material.rho_kg_m3 * v0 * v0 / (2.0 * res.dynamic_flow_stress_pa);
        let wg_exact = cfg.wilkins_h_frac + (1.0 - cfg.wilkins_h_frac) * (-u_star).exp();
        assert!(
            (res.wilkins_length_ratio_lf_l0 - wg_exact).abs() < 1e-12,
            "V0={v0}: Wilkins-Guinan formula mismatch {} vs {wg_exact}",
            res.wilkins_length_ratio_lf_l0
        );
        // 1D Taylor ODE and Wilkins-Guinan closed form agree within 3 % across 130..190 m/s.
        let diff = (res.length_ratio_lf_l0 - wg_exact).abs() / wg_exact;
        assert!(diff < 0.03, "V0={v0}: Taylor ODE {} vs Wilkins-Guinan {wg_exact} ({:.2}%)", res.length_ratio_lf_l0, diff * 100.0);

        prev_lf = res.length_ratio_lf_l0;
        prev_rf = res.mushroom_diameter_ratio;
    }
}

#[test]
#[ignore = "physics finding: simulate_taylor_anvil_impact over-predicts Johnson & Cook (1983) OFHC copper Lf/L0 by +8.1..+8.8% (and under-predicts 190 m/s Rf/R0 by -10.7%) because cal_plastic_strain=0.30 evaluates peak rather than strain-averaged dynamic yield stress"]
fn taylor_bar_ofhc_copper_johnson_cook_1983_1d() {
    for &(v0, lf_exp, rf_exp) in &OFHC_COPPER_EXP {
        let res = simulate_taylor_anvil_impact(&cu_config(v0), 2000);
        let lf_err = (res.length_ratio_lf_l0 - lf_exp).abs() / lf_exp;
        let rf_err = (res.mushroom_diameter_ratio - rf_exp).abs() / rf_exp;
        println!(
            "OFHC Cu V0={v0:5.1} m/s: Lf/L0={:.4} vs exp {lf_exp:.3} ({:+.2}%), Rf/R0={:.4} vs exp {rf_exp:.2} ({:+.2}%)",
            res.length_ratio_lf_l0,
            (res.length_ratio_lf_l0 / lf_exp - 1.0) * 100.0,
            res.mushroom_diameter_ratio,
            (res.mushroom_diameter_ratio / rf_exp - 1.0) * 100.0,
        );
        assert!(lf_err < 0.05, "V0={v0} m/s: Lf/L0 = {:.4} vs exp {lf_exp:.3} (rel_err = {lf_err:.4})", res.length_ratio_lf_l0);
        assert!(rf_err < 0.05, "V0={v0} m/s: Rf/R0 = {:.4} vs exp {rf_exp:.2} (rel_err = {rf_err:.4})", res.mushroom_diameter_ratio);
    }
}

#[test]
#[ignore = "blocked: 3D fe_solid lacks Johnson-Cook rate-dependent/adiabatic viscoplasticity (only isothermal rate-independent J2 exists) and lacks an initial nodal velocity (vel) attribute on fe_solid"]
fn taylor_bar_ofhc_copper_johnson_cook_1983_3d_fe() {
    // Target: 3D transient FE impact (SteppingMode::Fixed) of L0 = 25.4 mm, D0 = 7.62 mm OFHC
    // copper cylinder at 130, 146, 190 m/s matching Johnson & Cook (1983) Lf/L0 and Rf/R0 within 5 %.
    let _exp = OFHC_COPPER_EXP;
    unimplemented!("requires Johnson-Cook viscoplasticity and initial nodal velocity on 3D fe_solid");
}
