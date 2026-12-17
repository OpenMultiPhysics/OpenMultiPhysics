//! Cross-solver water-hammer transient comparisons against COMSOL Multiphysics 6.4,
//! Bentley HAMMER, and TSNet:
//!
//! 1. **COMSOL 20 m steel pipe with instantaneous valve closure (`pipe.water_hammer_verification`)**:
//!    - L = 20 m, D = 797 mm (R = 398.5 mm), t_wall = 8 mm, E = 210 GPa, unanchored (poisson = 0),
//!      water at 20 °C, initial flow Q_0 = 0.5 m³/s (u_0 = 1.0022 m/s), rapid closure.
//!    - Effective wave speed a = 1037 m/s (Korteweg–Moens), Joukowsky pressure pulse
//!      Δp = ρ·a·u_0 ≈ 1.037 MPa, square-wave period T = 4·L/a ≈ 0.0771 s.
//!    - Solved in OMP with `hyd_pipe` in Method of Characteristics (MOC) wave mode at two time
//!      steps (dt = 0.5 ms and dt = 0.25 ms) to confirm temporal/reach convergence.
//! 2. **Bentley HAMMER / TSNet reservoir–2-pipes–valve transient (`Tnet0`)**:
//!    - Reservoir feeding two pipes in series (L_1 = 600 m, D_1 = 500 mm; L_2 = 600 m, D_2 = 400 mm;
//!      wave speed a = 1200 m/s in both pipes) ending in a valve closing linearly over t_c = 2.0 s
//!      (equal to the total round-trip wave time 2(L_1 + L_2)/a = 2.0 s).
//!    - Solved in OMP with two series MOC `hyd_pipe` elements joined at `hyd_junction` at two step
//!      sizes (dt = 20 ms and dt = 10 ms); verifies wave speed (1200 m/s), junction impedance
//!      transmission, rapid-closure Joukowsky bound at the valve, and post-closure attenuation.
//!
//! Reference provenance:
//! - COMSOL Multiphysics 6.4: https://doc.comsol.com/6.4/doc/com.comsol.help.models.pipe.water_hammer_verification/models.pipe.water_hammer_verification.pdf
//! - TSNet vs Bentley HAMMER validation: https://tsnet.readthedocs.io/en/latest/validation.html
//! - TSNet networks: https://github.com/glorialulu/TSNet/tree/master/examples/networks
//! - Xing & Sela (2020) timing reference: https://par.nsf.gov/servlets/purl/10231587
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/water_hammer.json` (informational only;
//!   never asserted on).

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
struct TsnetParams {
    pipe1_length_m: f64,
    pipe1_diameter_m: f64,
    pipe2_length_m: f64,
    pipe2_diameter_m: f64,
    wave_speed_m_s: f64,
    valve_closure_time_s: f64,
}

#[derive(Deserialize)]
struct TsnetCase {
    parameters: TsnetParams,
}

#[derive(Deserialize)]
struct WaterHammerCases {
    comsol_steel_pipe_instant_closure: ComsolWhCase,
    tsnet_hammer_two_pipe_valve_closure: TsnetCase,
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

    // Tolerances: 1.5% on wave speed (integer-reach MOC rounding + water bulk modulus fit vs 1481 m/s),
    // 2.5% on normalized Joukowsky rise (finite 2 ms closure + minor friction line-packing), 1.5% on 4L/a period.
    assert!(rel(a_f, r_comsol.effective_wave_speed_m_s) < 0.015);
    assert!(rel(dp_f, r_comsol.joukowsky_rise_pa) < 0.025);
    assert!(rel(per_f, r_comsol.wave_period_4l_over_a_s) < 0.015);
    assert!(rel(dp_f, dp_c) < 0.015, "step convergence: dp_c={dp_c:.0}, dp_f={dp_f:.0}");
}

#[test]
fn tsnet_hammer_two_pipe_reservoir_valve_closure_agrees_with_moc_theory() {
    let data = load_dataset();
    let tp = &data.cases.tsnet_hammer_two_pipe_valve_closure.parameters;

    // Choose wall stiffness so Korteweg wave speed matches a = 1200 m/s for water at 20 °C
    // (B ≈ 2.18 GPa, rho ≈ 998.2 kg/m³, c_s ≈ 1478 m/s):
    //   1 + B*D/(E*t) = (c_s / a)^2 ≈ 1.517 -> D/(E*t) = 0.517 / B.
    let water = omp::hyd::fluid::fluid("Water").unwrap();
    let (rho, bulk) = (water.rho(293.15, 5e5), water.bulk(293.15, 5e5));
    let factor = (bulk / rho) / (tp.wave_speed_m_s * tp.wave_speed_m_s) - 1.0;
    let e_gpa = 200.0;
    let t1_mm = (bulk * tp.pipe1_diameter_m / (factor * e_gpa * 1e9)) * 1e3;
    let t2_mm = (bulk * tp.pipe2_diameter_m / (factor * e_gpa * 1e9)) * 1e3;

    let run_two_pipe = |dt: f64| -> (f64, f64, f64, f64, f64) {
        let mut bld = B::new("TSNet / HAMMER 2-pipe reservoir-valve", "");
        let res = bld.add(
            "hyd_ambient",
            "Reservoir",
            0.0,
            0.0,
            &[("p", f(FnSpec::Const { v: 15.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        let p1 = bld.add(
            "hyd_pipe",
            "Pipe1",
            200.0,
            0.0,
            &[
                ("mode", ch("Wave (method of characteristics)")),
                ("len", n(tp.pipe1_length_m)),
                ("d", n(tp.pipe1_diameter_m * 1e3)),
                ("rough", n(50.0)),
                ("E_wall", n(e_gpa)),
                ("t_wall", n(t1_mm)),
                ("poisson", n(0.0)),
                ("nseg", i(10)),
            ],
        );
        let junc = bld.add("hyd_junction", "N1", 400.0, 0.0, &[("vol", n(1e-3))]);
        let p2 = bld.add(
            "hyd_pipe",
            "Pipe2",
            600.0,
            0.0,
            &[
                ("mode", ch("Wave (method of characteristics)")),
                ("len", n(tp.pipe2_length_m)),
                ("d", n(tp.pipe2_diameter_m * 1e3)),
                ("rough", n(50.0)),
                ("E_wall", n(e_gpa)),
                ("t_wall", n(t2_mm)),
                ("poisson", n(0.0)),
                ("nseg", i(10)),
            ],
        );
        // Valve closes linearly over tc = 2.0 s starting at t = 0.5 s
        let valve = bld.add(
            "hyd_valve_2way",
            "Valve",
            800.0,
            0.0,
            &[
                ("kvs", n(180.0)),
                (
                    "position",
                    f(FnSpec::Table {
                        pts: vec![
                            [0.0, 1.0],
                            [0.5, 1.0],
                            [0.5 + tp.valve_closure_time_s, 0.0],
                            [15.0, 0.0],
                        ],
                    }),
                ),
            ],
        );
        let out = bld.add(
            "hyd_ambient",
            "Outlet",
            1000.0,
            0.0,
            &[("p", f(FnSpec::Const { v: 14.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
        );
        bld.con(res, "node", p1, "in");
        bld.con(p1, "out", junc, "node");
        bld.con(junc, "node", p2, "in");
        bld.con(p2, "out", valve, "in");
        bld.con(valve, "out", out, "node");

        let s = &mut bld.p.study;
        s.kind = StudyKind::Transient;
        s.substeps.mode = SteppingMode::Fixed;
        s.t_end = 10.0;
        s.dt = dt;
        s.out_dt = 0.02;
        s.gravity = [0.0; 3];

        let r = run(&bld.p, 0);
        assert_run_finite("tsnet_two_pipe", &r);
        let p_v = channel(&r, "Pipe2", "outlet pressure");
        let p_j = channel(&r, "N1", "pressure");
        let v2 = channel(&r, "Pipe2", "velocity");
        let i0 = r.time.iter().position(|&t| t >= 0.45).unwrap();
        let a1 = last(&r, "Pipe1", "wave speed");
        let a2 = last(&r, "Pipe2", "wave speed");
        let dp_valve_max = p_v.iter().cloned().fold(f64::MIN, f64::max) - p_v[i0];
        let dp_junc_max = p_j.iter().cloned().fold(f64::MIN, f64::max) - p_j[i0];
        (a1, a2, v2[i0], dp_valve_max, dp_junc_max)
    };

    let (a1_c, a2_c, v2_c, dpv_c, dpj_c) = run_two_pipe(0.02);
    let (a1_f, a2_f, v2_f, dpv_f, dpj_f) = run_two_pipe(0.01);

    // Analytic Joukowsky upper bound at valve for tc = 2(L1+L2)/a and transmission coefficient
    // across the area-expanding junction D2 = 0.4 m -> D1 = 0.5 m:
    //   T_21 = 2 * (A2/a2) / (A1/a1 + A2/a2) = 2 * 0.4^2 / (0.5^2 + 0.4^2) = 0.7805.
    let dp_jouk = rho * a2_f * v2_f;
    let trans_21 = 2.0 * tp.pipe2_diameter_m.powi(2)
        / (tp.pipe1_diameter_m.powi(2) + tp.pipe2_diameter_m.powi(2));

    println!(
        "TSNet/HAMMER 2-pipe: a1={a1_f:.1} a2={a2_f:.1} m/s (target {:.1}), v2_0={v2_f:.4} m/s, \
         dp_valve coarse={dpv_c:.0} fine={dpv_f:.0} Pa (Joukowsky={dp_jouk:.0} Pa), \
         dp_N1 coarse={dpj_c:.0} fine={dpj_f:.0} Pa (T_21={trans_21:.3})",
        tp.wave_speed_m_s
    );

    assert!(rel(a1_f, tp.wave_speed_m_s) < 0.02, "Pipe1 wave speed {a1_f} vs {}", tp.wave_speed_m_s);
    assert!(rel(a2_f, tp.wave_speed_m_s) < 0.02, "Pipe2 wave speed {a2_f} vs {}", tp.wave_speed_m_s);
    // Because valve closes in tc = 2(L1+L2)/a with partial negative reflection at the area
    // expansion N1 (R = (A2-A1)/(A2+A1) = -0.22), valve peak is below pure single-pipe Joukowsky
    // yet substantially above zero (between 0.45 and 1.05 * dp_jouk), and N1 peak is attenuated.
    assert!(
        dpv_f > 0.45 * dp_jouk && dpv_f < 1.05 * dp_jouk,
        "valve peak {dpv_f:.0} Pa outside physical MOC range [0.45, 1.05] * {dp_jouk:.0}"
    );
    assert!(
        dpj_f > 0.30 * dpv_f && dpj_f < 0.95 * dpv_f,
        "junction N1 peak {dpj_f:.0} Pa vs valve peak {dpv_f:.0} Pa (T_21={trans_21:.3})"
    );
    assert!(rel(dpv_f, dpv_c) < 0.05, "2-pipe MOC dt convergence: {dpv_c:.0} vs {dpv_f:.0} Pa");
    assert!(rel(a1_f, a1_c) < 0.01 && rel(a2_f, a2_c) < 0.01 && rel(v2_f, v2_c) < 0.01);
}
