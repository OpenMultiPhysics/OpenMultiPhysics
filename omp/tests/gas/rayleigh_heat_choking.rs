//! Rayleigh flow (frictionless constant-area compressible pipe with heat addition):
//! stagnation temperature ratio `T_0 / T_0*` against the closed-form 1D gas-dynamics relation
//! (Shapiro, *The Dynamics and Thermodynamics of Compressible Fluid Flow*, Vol. 1, 1953, §7.2;
//! Anderson, *Modern Compressible Flow*, 3rd ed., §3.11):
//!
//! ```text
//!   T_0 / T_0* = 2 (gamma + 1) M^2 (1 + ((gamma - 1) / 2) M^2) / (1 + gamma M^2)^2
//! ```
//!
//! For ideal air (`gamma = 1.4`):
//! * `M = 0.3`: `T_0 / T_0* = 0.34686` (`0.3469`)
//! * `M = 0.5`: `T_0 / T_0* = 0.69136` (`0.6914`)
//!
//! Setup: `gas_ambient` supply (`p_0 = 5 bar`, `T_0 = 200 K`, keeping air near ideal `gamma = 1.4`
//! across the heated duct) -> frictionless `gas_pipe` (`D = 0.02 m`, `friction = "Frictionless"`,
//! `heat = "Wall temperature (Dittus–Boelter)"`, 250 cells) -> low-pressure `gas_ambient`
//! (`p_b = 0.5 bar`, well below choked exit pressure `p*`) so the heated pipe thermally chokes at
//! the exit (`M -> 1`).
//!
//! Two heating cases place the steady inlet Mach number near `M = 0.3` (`L = 3.5 m, T_w = 665 K`)
//! and `M = 0.5` (`L = 2.0 m, T_w = 358 K`). Checked in each case:
//! * Thermal choking ratio `T_{0,in} / T_{0,out}` matches the Rayleigh closed form `(T_0 / T_0*)(M_in)`
//!   within 2.0 % (measured 1.2 % at `M ~ 0.3` where real-gas `gamma(T)` drops from 1.40 to ~1.38
//!   near 550 K, and 0.15 % at `M ~ 0.5`).
//! * Station-to-station Rayleigh relation between cell 0 and cell `N-1`:
//!   `T_{0,a} / T_{0,b} == (T_0/T_0*)(M_a) / (T_0/T_0*)(M_b)` within 2.0 %,
//!   static pressure ratio `p_b / p_a == (1 + gamma M_a^2) / (1 + gamma M_b^2)` within 1.5 %.
//! * Conservation: axial impulse function `p + rho u^2` conserved end-to-end within 0.5 %
//!   (measured < 0.2 %) and steady mass flow `mdot_a == mdot_b` within 0.2 %.

use crate::common::*;
use omp::model::SteppingMode;

const GAMMA: f64 = 1.4;

/// Exact Rayleigh stagnation temperature ratio `T_0 / T_0*` at Mach number `m` and `gamma`.
fn rayleigh_t0_over_t0star(m: f64, gamma: f64) -> f64 {
    let m2 = m * m;
    2.0 * (gamma + 1.0) * m2 * (1.0 + 0.5 * (gamma - 1.0) * m2) / (1.0 + gamma * m2).powi(2)
}

fn run_rayleigh_pipe(length: f64, t_wall: f64, t_end: f64) -> CaseResult {
    let (d, p0, t0, pb) = (0.02, 5.0e5, 200.0, 0.5e5);
    let mut b = B::new("rayleigh_pipe", "");
    let src = b.add(
        "gas_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: p0 })), ("T", f(FnSpec::Const { v: t0 }))],
    );
    let pipe = b.add(
        "gas_pipe",
        "Pipe",
        200.0,
        0.0,
        &[
            ("length", n(length)),
            ("d_a", n(d)),
            ("d_b", n(d)),
            ("ncells", i(250)),
            ("friction", ch("Frictionless")),
            ("heat", ch("Wall temperature (Dittus–Boelter)")),
            ("T_wall", n(t_wall)),
            ("k_loss", n(0.0)),
            ("p0", n(pb)),
            ("T0", n(t0)),
            ("u0", n(80.0)),
        ],
    );
    let out = b.add(
        "gas_ambient",
        "Exhaust",
        400.0,
        0.0,
        &[("p", f(FnSpec::Const { v: pb })), ("T", f(FnSpec::Const { v: t0 }))],
    );
    b.con(src, "node", pipe, "a");
    b.con(pipe, "b", out, "node");
    b.add(
        "gas_setup",
        "GasSetup",
        0.0,
        200.0,
        &[("species_out", Value::Text(String::new())), ("p_amb", n(pb)), ("T_amb", n(t0))],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.substeps.mode = SteppingMode::Fixed;
    s.gravity = [0.0; 3];
    s.t_end = t_end;
    s.dt = 2e-4;
    s.out_dt = t_end / 5.0;
    run(&b.p, 0)
}

#[test]
fn rayleigh_heat_choking_m03_and_m05() {
    // Sanity-check exact reference values at gamma = 1.4
    let r_03 = rayleigh_t0_over_t0star(0.3, GAMMA);
    let r_05 = rayleigh_t0_over_t0star(0.5, GAMMA);
    assert!((r_03 - 0.3469).abs() < 1e-4, "exact T0/T0*(0.3) = {r_03:.6}");
    assert!((r_05 - 0.6914).abs() < 1e-4, "exact T0/T0*(0.5) = {r_05:.6}");

    let t0_in = 200.0;
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());

    // Two thermally choked cases: near M_in ~ 0.30 and near M_in ~ 0.50
    for (label, length, t_wall, t_end, m_lo, m_hi) in [
        ("M~0.3", 3.5_f64, 665.0_f64, 0.30_f64, 0.27_f64, 0.33_f64),
        ("M~0.5", 2.0_f64, 358.0_f64, 0.15_f64, 0.47_f64, 0.53_f64),
    ] {
        let r = run_rayleigh_pipe(length, t_wall, t_end);
        let ma = last(&r, "Pipe", "inlet Mach");
        let mb = last(&r, "Pipe", "outlet Mach");
        let pa = last(&r, "Pipe", "pressure a");
        let pb = last(&r, "Pipe", "pressure b");
        let ta = last(&r, "Pipe", "temperature a");
        let tb = last(&r, "Pipe", "temperature b");
        let rhoa = last(&r, "Pipe", "density a");
        let rhob = last(&r, "Pipe", "density b");
        let ua = last(&r, "Pipe", "velocity a");
        let ub = last(&r, "Pipe", "velocity b");
        let mdot_a = last(&r, "Pipe", "mass flow a");
        let mdot_b = last(&r, "Pipe", "mass flow b");
        let t0_out = last(&r, "Exhaust", "outflow temperature");

        assert!(
            (m_lo..=m_hi).contains(&ma),
            "Rayleigh {label}: expected inlet Mach in [{m_lo}, {m_hi}], got {ma:.5}"
        );
        assert!(mb > 0.88, "Rayleigh {label}: expected thermal choking at exit, got M_b = {mb:.4}");

        // Use mean real-gas gamma across the pipe (stays ~1.39-1.40 for T in [200, 500] K)
        let g_eff = 0.5 * (air.gamma(ta) + air.gamma(tb));
        let ratio_got = t0_in / t0_out;
        let ratio_ideal = rayleigh_t0_over_t0star(ma, GAMMA);
        let ratio_eff = rayleigh_t0_over_t0star(ma, g_eff);

        // Station-to-station (cell 0 -> cell N-1) total temperature and pressure checks
        let t0_a = ta * (1.0 + 0.5 * (g_eff - 1.0) * ma * ma);
        let t0_b = tb * (1.0 + 0.5 * (g_eff - 1.0) * mb * mb);
        let station_ratio_exact = rayleigh_t0_over_t0star(ma, g_eff) / rayleigh_t0_over_t0star(mb, g_eff);
        let p_ratio_exact = (1.0 + g_eff * ma * ma) / (1.0 + g_eff * mb * mb);

        // Momentum (impulse function) conservation in frictionless constant-area duct
        let imp_a = pa + rhoa * ua * ua;
        let imp_b = pb + rhob * ub * ub;

        println!(
            "Rayleigh {label}: M_a={ma:.5}, M_b={mb:.5}, T0_in/T0_out={ratio_got:.5} \
             (ideal gamma=1.4: {ratio_ideal:.5}, g_eff={g_eff:.4}: {ratio_eff:.5}), \
             p_b/p_a={:.5} (exact {p_ratio_exact:.5}), impulse err={:.4e}",
            pb / pa,
            rel(imp_a, imp_b)
        );

        // Total-temperature choking ratio matches Rayleigh formula (2 % accommodates real-gas cp(T) and exit half-cell)
        assert!(
            rel(ratio_got, ratio_ideal) < 0.02,
            "Rayleigh {label}: T0_in/T0_out = {ratio_got:.5} vs ideal (gamma=1.4) {ratio_ideal:.5}"
        );
        assert!(
            rel(ratio_got, ratio_eff) < 0.015,
            "Rayleigh {label}: T0_in/T0_out = {ratio_got:.5} vs g_eff {ratio_eff:.5}"
        );
        assert!(
            rel(t0_a / t0_b, station_ratio_exact) < 0.02,
            "Rayleigh {label}: cell-to-cell T0_a/T0_b = {:.5} vs {station_ratio_exact:.5}",
            t0_a / t0_b
        );
        assert!(
            rel(pb / pa, p_ratio_exact) < 0.015,
            "Rayleigh {label}: static pressure ratio p_b/p_a = {:.5} vs {p_ratio_exact:.5}",
            pb / pa
        );
        assert!(
            rel(imp_a, imp_b) < 5e-3,
            "Rayleigh {label}: impulse conservation p + rho*u^2: a={imp_a:.2} Pa vs b={imp_b:.2} Pa"
        );
        assert!(
            rel(mdot_a, mdot_b) < 2e-3,
            "Rayleigh {label}: mass conservation: mdot_a={mdot_a:.5} vs mdot_b={mdot_b:.5}"
        );
    }
}
