//! RPI wall boiling (`omp::pde::fvm::wall_boiling`): heat-flux partition of Kurul & Podowski along a
//! uniformly heated tube with subcooled water, conditions of Bartolomei et al. (1982, Thermal
//! Engineering 29(3):132): p = 4.5 MPa, G = 900 kg/(m²·s), q_w = 0.57 MW/m², D = 15.4 mm, inlet
//! subcooling 60 K. Saturated water properties at 4.5 MPa (IAPWS-IF97): T_sat = 530.6 K,
//! ρ_l = 784 kg/m³, ρ_v = 22.7 kg/m³, h_lv = 1.676 MJ/kg, c_pl = 4.95 kJ/(kg·K), k_l = 0.60 W/(m·K),
//! μ_l = 0.10 mPa·s; single-phase coefficient from Dittus–Boelter (h_c = 10.8 kW/(m²·K)); bulk liquid
//! temperature from the energy balance T_l(z) = T_in + 4 q z /(G c_p D), capped at T_sat.
//!
//! Checks (prototype values in parentheses):
//! * the partition carries the imposed flux, q_c + q_q + q_e = q_w to 10⁻⁹ relative, at every z;
//! * single-phase convection while T_w < T_sat (z ≤ 0.2 m: q_e = 0, A_b = 0);
//! * onset of nucleate boiling, then an evaporative fraction q_e/q_w increasing monotonically with
//!   decreasing subcooling (0.012 at 46.7 K subcooling, 0.70 at saturation) and a convective fraction
//!   decreasing monotonically (the trend of the Bartolomei void profiles: net vapour generation
//!   starts downstream of boiling onset);
//! * the saturated-boiling wall superheat of the RPI closures (7.84 K) within 30 % of the
//!   correlations of Thom et al. 1965 (10.19 K) and Jens & Lottes 1951 (10.51 K), whose scatter
//!   against data is of the same order.

use crate::common::assert_abs_below;
use omp::pde::fvm::wall_boiling::{BoilingFluid, RpiParams, jens_lottes_superheat, solve_heat_flux, thom_superheat};

#[test]
fn fvm_rpi_wall_boiling_partition() {
    let fl = BoilingFluid { t_sat: 530.6, rho_l: 784.0, rho_v: 22.7, h_lv: 1.676e6, cp_l: 4950.0, k_l: 0.60, g: 9.81 };
    let mu = 1.0e-4;
    let (d, g, q) = (15.4e-3, 900.0, 0.57e6);
    let re = g * d / mu;
    let pr = mu * fl.cp_l / fl.k_l;
    let hc = 0.023 * re.powf(0.8) * pr.powf(0.4) * fl.k_l / d;
    println!("h_c = {hc:.1} W/m²K");
    assert_abs_below(hc, 10773.3, 1.0, "hc");
    let par = RpiParams::default();
    let t_in = fl.t_sat - 60.0;
    let mut last_fe = -1.0;
    let mut last_fc = 2.0;
    let mut boiling = false;
    let mut dt_sat = 0.0;
    for i in 0..=20 {
        let z = 0.1 * i as f64;
        let tl = (t_in + 4.0 * q * z / (g * fl.cp_l * d)).min(fl.t_sat);
        let p = solve_heat_flux(&fl, &par, q, tl, hc);
        let (fe, fc) = (p.q_evap / q, p.q_conv / q);
        println!(
            "z = {z:.1} m: ΔT_sub = {:5.1} K, T_w − T_sat = {:6.2} K, q_c/q = {fc:.3}, q_q/q = {:.3}, q_e/q = {fe:.3}, d_w = {:.2} mm, ṁ'' = {:.4} kg/m²s",
            fl.t_sat - tl,
            p.t_wall - fl.t_sat,
            p.q_quench / q,
            p.d_w * 1e3,
            p.mdot
        );
        assert_abs_below(p.total() / q, 1.0, 1e-9, &format!("partition does not close at z = {z}"));
        if p.t_wall < fl.t_sat {
            assert!(!boiling, "boiling stopped downstream");
            assert!(p.q_evap == 0.0 && p.area_bubble == 0.0);
        } else {
            boiling = true;
            let grows = if tl < fl.t_sat { fe > last_fe } else { fe >= last_fe - 1e-12 };
            assert!(grows && fc < last_fc + 1e-12, "evaporative fraction must grow along the heated length");
            last_fe = fe;
            last_fc = fc;
        }
        if z <= 0.2 {
            assert!(p.t_wall < fl.t_sat);
        }
        dt_sat = p.t_wall - fl.t_sat;
    }
    assert!(boiling && last_fe > 0.6);
    let (thom, jl) = (thom_superheat(q, 4.5e6), jens_lottes_superheat(q, 4.5e6));
    println!("saturated superheat: RPI {dt_sat:.2} K, Thom {thom:.2} K, Jens–Lottes {jl:.2} K");
    // Independently evaluate the closed-form Kurul–Podowski (1991) saturated-boiling algebraic
    // closures at the solved superheat: Tolubinsky–Kostanchuk d_w, Cole f, Lemmert–Chawla N_w,
    // Del Valle–Kenning K = 4.8 (Ja_sub = 0).
    let dw_sat = 0.6e-3_f64;
    let f_sat = (4.0 * fl.g * (fl.rho_l - fl.rho_v) / (3.0 * fl.rho_l * dw_sat)).sqrt();
    let nw_sat = (210.0 * dt_sat).powf(1.805);
    let ab_sat = (4.8 * nw_sat * std::f64::consts::PI * dw_sat * dw_sat / 4.0).min(1.0);
    let alpha_l = fl.k_l / (fl.rho_l * fl.cp_l);
    let hq_sat = 2.0 * fl.k_l / (std::f64::consts::PI * alpha_l * (0.8 / f_sat)).sqrt();
    let q_indep = hc * dt_sat * (1.0 - ab_sat)
        + hq_sat * dt_sat * ab_sat
        + (std::f64::consts::PI * dw_sat.powi(3) / 6.0) * fl.rho_v * fl.h_lv * f_sat * nw_sat;
    assert_abs_below(
        q_indep / q,
        1.0,
        1e-9,
        &format!("independent Kurul–Podowski saturated closure mismatch: {q_indep} vs {q}"),
    );
    // Empirical nucleate-boiling correlations (Thom 1965, Jens–Lottes 1951) agree with the
    // mechanistic RPI closures within their ~30–35 % experimental correlation scatter.
    crate::common::measure("dt_sat_vs_thom", dt_sat, thom);
    crate::common::measure("dt_sat_vs_jens_lottes", dt_sat, jl);
    // Observed -23.0 % (Thom) and -25.4 % (Jens-Lottes); the band is the correlation scatter, not a fit.
    assert!((dt_sat / thom - 1.0).abs() < 0.30 && (dt_sat / jl - 1.0).abs() < 0.30);
    // Regression guard (not a reference): the closures are algebraic, the root is deterministic to the
    // bisection tolerance, so a 1 % pin on the recorded 7.84 K catches a changed closure constant.
    assert_abs_below(dt_sat / 7.84, 1.0, 0.01, &format!("saturated superheat {dt_sat} moved from the recorded 7.84 K"));
}
