//! 2D axisymmetric finite-volume model of the H2/O2 rocket nozzle (80 % Rao bell, ε = 40, r_t = 25 mm, 7 MPa,
//! O/F = 6, frozen flow, back pressure 1.2 kPa): the divergence loss of the bell exit flow and the ideal-rocket
//! relations.
//!
//! References:
//! * Divergence loss (Sutton & Biblarz, Rocket Propulsion Elements, §3.4): the exit momentum of a flow leaving
//!   along radial streamlines of half angle α is reduced by λ = ½(1 + cos α); for the 9.24° exit wall angle of this
//!   bell λ = 0.99352. The quasi-1D analysis (uniform exit flow) has no loss, so C_F,2D / C_F,1D < 1; published
//!   Rao bells lose 0.8–1.5 % (λ_eff 0.985–0.992). Prototype value of this model on 80×12 cells: ratio 0.9871.
//! * Ideal rocket with constant γ (Sutton eqs. 3-25, 3-30): the exit Mach number follows from A_e/A_t = 40 and
//!   C_F = √(2γ²/(γ−1) (2/(γ+1))^((γ+1)/(γ−1)) (1 − (p_e/p_c)^((γ−1)/γ))) + (p_e − p_b)/p_c · A_e/A_t. With the frozen
//!   chamber value γ = 1.198 and p_b = 1.2 kPa: M_e = 4.228, C_F = 1.8795 (γ = 1.19 … 1.21 gives 1.888 … 1.867).
//! * The thrust of a steady flow is the same whether it is summed over the hardware (wall and inlet pressure and
//!   momentum fluxes) or over the exit plane, ṁ u_e + (p_e − p_b) A_e (momentum balance of the control volume).
//!
//! Run: 80×12 cells, steady start (chamber at its operating state, flow from the quasi-1D frozen solution), 1.5 ms
//! (the flow-through time of the 0.47 m nozzle at 2–3.7 km/s is 0.2 ms, so the start transient has left); about
//! 7 million cell updates, 10–15 s in release mode.

use crate::common::*;

#[test]
fn bell_nozzle_divergence_loss_matches_exit_angle_and_ideal_rocket() {
    if !crate::require_cantera() {
        return;
    }
    let p =
        nozzle_fv(omp::gas::nozzle::MODEL_2D, omp::gas::nozzle::CHEM_FROZEN, true, 1197.0, 1.5e-3, 3e-4, (80, 12, 16));
    let r = run(&p, 1);
    let m = |name: &str| metric(&r, "Nozzle", name);

    // divergence loss: C_F below the quasi-1D value, near the exit-angle factor of the wall
    let ratio = m("thrust coefficient ratio (multi-D / quasi-1D)");
    let lambda = 0.5 * (1.0 + m("exit wall angle").to_radians().cos());
    assert!((lambda - 0.99352).abs() < 1e-4, "divergence factor of the exit wall angle {lambda}");
    // The bell flow is not a uniform source flow and the grid is coarse: ratio 0.9871 (80×12), 0.9915 (48×8 … 60×10),
    // 0.9886 (120×30) are spread by ±0.3 % around 0.989; the band is the exit factor minus 1 % up to 1.
    assert!(ratio < 1.0 && ratio > lambda - 0.01, "C_F ratio 2D / quasi-1D {ratio}, exit-angle factor {lambda}");

    // momentum efficiency of the exit flow = λ of the exit angle (radial exit flow): 0.9933 measured vs 0.99352
    let eff = m("exit momentum efficiency Σṁu_x / Σṁ|u|");
    assert!(rel(eff, lambda) < 2e-3, "exit momentum efficiency {eff} vs ½(1 + cos θ_e) = {lambda}");

    // momentum balance: hardware thrust = exit-plane thrust (steady flow; a small unsteady storage term remains)
    let (f_hw, f_ex) = (m("thrust (final, transient)"), m("thrust (exit momentum) (final, transient)"));
    assert!(rel(f_hw, f_ex) < 3e-3, "hardware thrust {f_hw} N vs exit-plane thrust {f_ex} N");

    // thrust coefficient against the ideal-rocket equations with the frozen chamber γ
    let (g, eps, pb) = (1.198f64, 40.0f64, 1197.0f64);
    let area_ratio = |mach: f64| {
        (1.0 / mach) * (2.0 / (g + 1.0) * (1.0 + 0.5 * (g - 1.0) * mach * mach)).powf((g + 1.0) / (2.0 * (g - 1.0)))
    };
    let (mut lo, mut hi) = (1.0001f64, 30.0f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if area_ratio(mid) > eps {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let me = lo;
    let pc = m("chamber pressure (final, transient)");
    let pe = pc * (1.0 + 0.5 * (g - 1.0) * me * me).powf(-g / (g - 1.0));
    let cf_ideal = (2.0 * g * g / (g - 1.0)
        * (2.0 / (g + 1.0)).powf((g + 1.0) / (g - 1.0))
        * (1.0 - (pe / pc).powf((g - 1.0) / g)))
    .sqrt()
        + (pe - pb) / pc * eps;
    assert!((me - 4.228).abs() < 0.01 && (cf_ideal - 1.8795).abs() < 0.003, "ideal rocket M_e {me}, C_F {cf_ideal}");
    // Variable γ(T) of the real mixture lowers the 1D value by 1.3 % (1.855), the divergence loss by another 1.3 %.
    let cf = m("thrust coefficient (final, transient)");
    assert!(rel(cf, cf_ideal) < 4e-2, "C_F {cf} vs ideal rocket {cf_ideal}");
    // and its Isp = C_F c* / g0 identity (thrust over ṁ g0)
    let (isp, cstar) = (m("specific impulse (final, transient)"), m("characteristic velocity c* (final, transient)"));
    assert!(rel(isp, cf * cstar / 9.80665) < 5e-3, "Isp {isp} s vs C_F c*/g0 = {}", cf * cstar / 9.80665);

    // choked throat: the 2D sonic line of the 1.5 r_t throat arc passes slightly more mass than the 1D estimate
    // (c* is 0.4–0.6 % above the quasi-1D value on 80×12 … 120×30 cells)
    let cstar_1d = pc * std::f64::consts::PI * 0.025f64.powi(2) / m("quasi-1D steady: mass flow");
    assert!(rel(cstar, cstar_1d) < 1.5e-2, "c* {cstar} m/s vs quasi-1D {cstar_1d} m/s");

    // supersonic exit at the quasi-1D exit Mach number (area-weighted mean over the exit plane, 0.5 % higher on 80×12)
    let (me2, me1) = (m("exit Mach number (final, transient)"), m("quasi-1D steady: exit Mach number (shock-free)"));
    assert!(rel(me2, me1) < 2e-2, "exit Mach number {me2} vs quasi-1D {me1}");
}
