//! Valve lift -> flow area -> mass flow into an engine cylinder.
//!
//! A motored 4-stroke cylinder (86 mm bore and stroke, CR 10, 3000 rpm, adiabatic walls, air) breathes from a 1 bar,
//! 300 K reservoir through two intake valves (head diameter d = 32 mm, C_d = 0.6). The valve flow area is the curtain
//! area of a lifted poppet valve, A = n·π·d·h, capped at the seat area n·π·d²/4 (h > d/4 = 8 mm); the reservoir feeds the
//! cylinder through the compressible orifice law of the gas network
//!     ṁ = C_d·A·p0/√(R·T0)·ψ(p/p0, γ),   ψ = √(2γ/(γ−1)·(r^(2/γ) − r^((γ+1)/γ))), choked (ψ = ψ*) below r* = (2/(γ+1))^(γ/(γ−1))
//! (Anderson, Modern Compressible Flow; Heywood, Internal Combustion Engine Fundamentals, valve flow).
//! Checks, with the sinusoidal valve lift of the attributes (the lift channel of the cylinder):
//! * the peak of the lift channel is the 'Maximum lift' attribute (1 %);
//! * the effective area A_eff = ṁ / (C_d·p0/√(R T0)·ψ) recovered from the mass flow channel and the cylinder pressure
//!   equals n·π·d·h for h < d/4 (4 %, lifts above 0.5 mm; the tolerance covers the flow and pressure channels being
//!   sampled at slightly different instants within a 20 µs step and the linearized flow law the network uses above a
//!   pressure ratio of 0.98, which is therefore excluded), and the seat area n·π·d²/4 for h > d/4 (the 14 mm case,
//!   lifts above 9 mm);
//! * the mass that enters through the valve is the mass the cylinder gains: Δm_cylinder = ∫ ṁ dt over the run (the
//!   exhaust valve is shut, nothing is injected), within 1.5 % of the inflow.

use crate::common::*;

const P0: f64 = 1.0e5;
const T0: f64 = 300.0;
const D: f64 = 0.032;
const N: f64 = 2.0;
const CD: f64 = 0.6;
const DT: f64 = 2e-5;

fn case(lift: f64) -> CaseResult {
    let mut b = B::new("valve lift and flow area", "");
    let air =
        b.add("gas_ambient", "Air", 0.0, 0.0, &[("p", f(FnSpec::Const { v: P0 })), ("T", f(FnSpec::Const { v: T0 }))]);
    let cyl = b.add(
        "gas_cylinder",
        "Cylinder",
        200.0,
        0.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(10.0)),
            ("rpm", n(3000.0)),
            ("iv_lift", n(lift)),
            ("iv_d", n(D)),
            ("iv_n", i(N as i64)),
            ("iv_cd", n(CD)),
            ("ev_lift", n(0.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p0", n(P0)),
            ("T0", n(T0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    b.con(air, "node", cyl, "intake");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.08;
    s.dt = DT;
    s.out_dt = DT;
    run(&b.p, 0)
}

/// ψ of the isentropic orifice flow at the pressure ratio r = p_down / p_up.
fn psi(r: f64, g: f64) -> f64 {
    let crit = (2.0 / (g + 1.0)).powf(g / (g - 1.0));
    let r = r.clamp(crit, 1.0);
    (2.0 * g / (g - 1.0) * (r.powf(2.0 / g) - r.powf((g + 1.0) / g))).max(0.0).sqrt()
}

#[test]
fn valve_flow_area_follows_the_curtain_area_and_the_mass_through_the_valve_enters_the_cylinder() {
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let g = air.gamma(T0);
    let seat = N * 0.25 * std::f64::consts::PI * D * D;
    // (maximum lift, lift band to check, expected area as a function of the lift)
    for lift_max in [0.007, 0.014] {
        let r = case(lift_max);
        let h = channel(&r, "Cylinder", "intake valve lift");
        let md = channel(&r, "Cylinder", "intake mass flow (into cylinder)");
        let p = channel(&r, "Cylinder", "pressure");
        let m = channel(&r, "Cylinder", "mass");
        assert!(h.len() > 3000 && h.len() == md.len() && h.len() == p.len(), "{lift_max}: {} samples", h.len());
        let peak = h.iter().cloned().fold(f64::MIN, f64::max);
        assert!(rel(peak, lift_max) < 0.01, "peak lift {peak} m vs the attribute {lift_max} m");
        let (mut n_curtain, mut n_seat) = (0, 0);
        for k in 1..h.len() {
            // `md[k]` is the step-mean mass flow over [t_{k-1}, t_k], while `p[k]` and `h[k]` are
            // end-of-step snapshots. Evaluating the orifice relation at the step midpoint eliminates
            // the O(dt) phase offset (which is magnified by |d ln(psi)/d pr| ~ 10 near pr = 0.95).
            let p_mid = 0.5 * (p[k - 1] + p[k]);
            let h_mid = 0.5 * (h[k - 1] + h[k]);
            let pr = p_mid / P0;
            if md[k] <= 0.0
                || pr > 0.975
                || p[k - 1] / P0 > 0.975
                || p[k] / P0 > 0.975
                || h_mid < 1e-3
                || h[k - 1] < 1e-3
                || h[k] < 1e-3
            {
                continue;
            }
            let a_eff = md[k] / (CD * P0 / (air.r * T0).sqrt() * psi(pr, g));
            if h[k - 1] < 0.25 * D - 5e-4 && h[k] < 0.25 * D - 5e-4 {
                let a_ref = N * std::f64::consts::PI * D * h_mid;
                assert!(
                    rel(a_eff, a_ref) < 0.02,
                    "{lift_max}: t = {}: p = ({}, {}), h = ({}, {}) mm, md = {}, a_eff = {a_eff} vs a_ref = {a_ref}",
                    r.time[k],
                    p[k - 1],
                    p[k],
                    1e3 * h[k - 1],
                    1e3 * h[k],
                    md[k]
                );
                n_curtain += 1;
            } else if h[k - 1] > 0.25 * D + 1e-3 && h[k] > 0.25 * D + 1e-3 {
                assert!(
                    rel(a_eff, seat) < 0.02,
                    "{lift_max}: t = {}: lift {} mm above d/4, effective area {a_eff} m² vs seat area {seat} m²",
                    r.time[k],
                    1e3 * h_mid
                );
                n_seat += 1;
            }
        }
        assert!(n_curtain > 50, "{lift_max}: only {n_curtain} samples on the curtain branch");
        if lift_max > 0.25 * D {
            assert!(n_seat > 50, "{lift_max}: only {n_seat} samples on the seat-area branch");
        }
        // mass through the valve = mass gained by the cylinder (trapezoid rule)
        let inflow: f64 = (1..md.len()).map(|k| 0.5 * (md[k] + md[k - 1]) * (r.time[k] - r.time[k - 1])).sum();
        let gained = m[m.len() - 1] - m[0];
        assert!(inflow > 1e-4, "{lift_max}: inflow {inflow} kg");
        assert!(
            (gained - inflow).abs() < 0.01 * inflow,
            "{lift_max}: the cylinder gained {gained} kg, the valve passed {inflow} kg"
        );
    }
}
