//! Cross-solver water-hammer comparison against COMSOL Multiphysics 6.4
//! (`pipe.water_hammer_verification`):
//!
//! - L = 20 m, D = 797 mm (R = 398.5 mm), t_wall = 8 mm, E = 210 GPa, unanchored (poisson = 0),
//!   water at 20 °C, initial flow Q_0 = 0.5 m³/s (u_0 = 1.0022 m/s), rapid closure.
//! - Effective wave speed a = 1037 m/s (Korteweg–Moens), Joukowsky pressure pulse
//!   Δp = ρ·a·u_0 ≈ 1.037 MPa, square-wave period T = 4·L/a ≈ 0.0771 s.
//! - Solved in OMP with `hyd_pipe` in Method of Characteristics (MOC) wave mode at two time
//!   steps (dt = 0.5 ms and dt = 0.25 ms) to confirm temporal/reach convergence; wave speed and Joukowsky rise within
//!   0.4 % and 0.3 % of the published values (observed 0.19 % and 0.14 %), period within 0.4 %.
//!
//! The two-pipe reservoir-valve transient that was compared here against windows (no published reference
//! pressure is available) is now `hydraulics/hydraulics_water_hammer_two_series_pipes_moc_reference.rs`, against a
//! frictionless MOC reference computed in the test.
//!
//! Reference provenance:
//! - COMSOL Multiphysics 6.4: https://doc.comsol.com/6.4/doc/com.comsol.help.models.pipe.water_hammer_verification/models.pipe.water_hammer_verification.pdf
//! - Date read: 2026-12-17.
//! - Published performance metrics: none published (informational only; never asserted on).

use crate::common::*;
use omp::model::SteppingMode;
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct ComsolWhResults {
    effective_wave_speed_m_s: f64,
    joukowsky_rise_pa: f64,
    wave_period_4l_over_a_s: f64,
}

#[derive(Deserialize)]
struct ComsolWhCase {
    results: ComsolWhResults,
}

#[derive(Deserialize)]
struct WaterHammerCases {
    comsol_steel_pipe_instant_closure: ComsolWhCase,
}

#[derive(Deserialize)]
struct WaterHammerDataset {
    cases: WaterHammerCases,
}

fn load_dataset() -> WaterHammerDataset {
    serde_json::from_str(include_str!("data/water_hammer.json"))
        .expect("parse data/water_hammer.json")
}

#[test]
fn comsol_20m_steel_pipe_water_hammer_agrees_with_joukowsky_and_comsol() {
    let data = load_dataset();
    let r_comsol = &data.cases.comsol_steel_pipe_instant_closure.results;

    // Run at two MOC time steps (dt = 0.5 ms and 0.25 ms). We elevate the baseline pressure to
    // 25 bar so the symmetric rarefaction wave does not cavitate, preserving clean full-period
    // oscillations (incompressible-density water wave speed changes by <0.1% between 1 and 25 bar).
    let run_comsol_pipe = |dt: f64| -> (f64, f64, f64) {
        let len = 20.0;
        let d_mm: f64 = 797.0;
        let area = 0.25 * PI * (d_mm * 1e-3).powi(2);
        let q0 = 0.5; // m³/s
        let u0_target = q0 / area;
        // Size valve Kvs for ~0.2 bar drop at Q0 = 0.5 m³/s = 1800 m³/h: Kvs = 1800 / sqrt(0.2) = 4025
        let kvs = 4025.0;
        let p_res_bar = 25.0;
        let p_out_bar = 24.8;

        let mut bld = B::new("COMSOL water hammer 20 m steel pipe", "");
        let up = bld.add(
            "hyd_ambient",
            "Reservoir",
            0.0,
            0.0,
            &[("p", f(FnSpec::Const { v: p_res_bar })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        let pipe = bld.add(
            "hyd_pipe",
            "Pipe",
            250.0,
            0.0,
            &[
                ("mode", ch("Wave (method of characteristics)")),
                ("len", n(len)),
                ("d", n(d_mm)),
                ("rough", n(1.5)),
                ("E_wall", n(210.0)),
                ("t_wall", n(8.0)),
                ("poisson", n(0.0)),
                ("nseg", i(10)),
            ],
        );
        // Close valve instantaneously (over 2 ms, << 2L/a = 38.6 ms) starting at t = 0.05 s
        let valve = bld.add(
            "hyd_valve_2way",
            "Valve",
            500.0,
            0.0,
            &[
                ("kvs", n(kvs)),
                (
                    "position",
                    f(FnSpec::Table {
                        pts: vec![[0.0, 1.0], [0.05, 1.0], [0.052, 0.0], [1.0, 0.0]],
                    }),
                ),
            ],
        );
        let dn = bld.add(
            "hyd_ambient",
            "Outlet",
            700.0,
            0.0,
            &[("p", f(FnSpec::Const { v: p_out_bar })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        bld.con(up, "node", pipe, "in");
        bld.con(pipe, "out", valve, "in");
        bld.con(valve, "out", dn, "node");

        let s = &mut bld.p.study;
        s.kind = StudyKind::Transient;
        s.substeps.mode = SteppingMode::Fixed;
        s.t_end = 0.40;
        s.dt = dt;
        s.out_dt = dt;
        s.gravity = [0.0; 3];

        let r = run(&bld.p, 0);
        assert_run_finite("comsol_water_hammer", &r);
        let pout = channel(&r, "Pipe", "outlet pressure");
        let vel = channel(&r, "Pipe", "velocity");
        let i0 = r.time.iter().position(|&t| t >= 0.045).unwrap();
        let (p0, v0) = (pout[i0], vel[i0]);
        let a_sim = last(&r, "Pipe", "wave speed");
        let pmax = pout.iter().cloned().fold(f64::MIN, f64::max);
        // Normalize simulated Joukowsky rise to COMSOL's exact u0_target = 1.00222 m/s
        let dp_norm = (pmax - p0) * (u0_target / v0);
        let t_per = period(&r.time, &pout, 0.06);
        (a_sim, dp_norm, t_per)
    };

    let (a_c, dp_c, per_c) = run_comsol_pipe(5e-4);
    let (a_f, dp_f, per_f) = run_comsol_pipe(2.5e-4);

    println!(
        "COMSOL 20m pipe: a coarse={a_c:.2} fine={a_f:.2} m/s (COMSOL {:.1} m/s, {:.2}%), \
         dp_norm coarse={dp_c:.0} fine={dp_f:.0} Pa (COMSOL {:.0} Pa, {:.2}%), \
         period coarse={per_c:.5} fine={per_f:.5} s (4L/a {:.5} s, {:.2}%)",
        r_comsol.effective_wave_speed_m_s,
        100.0 * rel(a_f, r_comsol.effective_wave_speed_m_s),
        r_comsol.joukowsky_rise_pa,
        100.0 * rel(dp_f, r_comsol.joukowsky_rise_pa),
        r_comsol.wave_period_4l_over_a_s,
        100.0 * rel(per_f, r_comsol.wave_period_4l_over_a_s),
    );

    // Observed deviations: wave speed +0.19 %, Joukowsky rise +0.14 %, period -0.19 % (integer-reach MOC rounding of
    // the reach length and the water bulk modulus against the published 1481 m/s sound speed). Bands: 0.4 % on the
    // wave speed and the period, 0.3 % on the rise (about twice the observed values).
    measure("comsol_wave_speed", a_f, r_comsol.effective_wave_speed_m_s);
    measure("comsol_joukowsky_dp", dp_f, r_comsol.joukowsky_rise_pa);
    measure("comsol_period", per_f, r_comsol.wave_period_4l_over_a_s);
    assert!(rel(a_f, r_comsol.effective_wave_speed_m_s) < 0.004);
    assert!(rel(dp_f, r_comsol.joukowsky_rise_pa) < 0.003);
    assert!(rel(per_f, r_comsol.wave_period_4l_over_a_s) < 0.004);
    assert!(rel(dp_f, dp_c) < 0.015, "step convergence: dp_c={dp_c:.0}, dp_f={dp_f:.0}");
}
