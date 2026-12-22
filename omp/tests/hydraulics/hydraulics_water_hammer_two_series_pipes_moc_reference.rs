//! Water hammer in two series pipes between a reservoir and a linearly closing valve, against a frictionless method of
//! characteristics (MOC) solution computed in the test. Source of the method: Wylie & Streeter, *Fluid Transients in
//! Systems* (1993), ch. 3 and 4 (characteristic equations `p +- rho a u = const` along `dx/dt = +-a`, junction of two
//! pipes with a common pressure and `A1 u1 = A2 u2`, reservoir at constant head).
//!
//! Set-up: pipe 1 (L = 600 m, D = 500 mm) from the reservoir to a junction, pipe 2 (L = 600 m, D = 400 mm) from the
//! junction to a valve, wave speed 1200 m/s in both (the wall thickness is sized from this target with the Korteweg
//! relation, so the wave speed channel tests that relation), valve closing linearly over 2.0 s (the round-trip wave
//! time 2(L1 + L2)/a) from 0.5 s. The omp run uses `hyd_pipe` MOC elements joined at `hyd_junction` at two step sizes
//! (20 ms and 10 ms).
//!
//! Reference: the valve-end velocity history of the run (outlet flow of pipe 2 over its area) is imposed on a
//! frictionless MOC of the two pipes in the test (reach length 12 m). That removes the valve law from the comparison and
//! checks the wave propagation, the area change at the junction and the reflections at the reservoir and at the valve
//! end; the pressure rises at the valve and at the junction (maximum over the run minus the steady value) must agree.
//! The omp pipes carry 50 um wall roughness; its effect on the pressure increments is below 1 %.

use crate::common::*;
use omp::model::SteppingMode;
use std::f64::consts::PI;

struct TwoPipe {
    pipe1_length_m: f64,
    pipe1_diameter_m: f64,
    pipe2_length_m: f64,
    pipe2_diameter_m: f64,
    wave_speed_m_s: f64,
    valve_closure_time_s: f64,
}

#[test]
fn water_hammer_two_series_pipes_valve_closure_matches_frictionless_moc_reference() {
    let tp = TwoPipe {
        pipe1_length_m: 600.0,
        pipe1_diameter_m: 0.5,
        pipe2_length_m: 600.0,
        pipe2_diameter_m: 0.4,
        wave_speed_m_s: 1200.0,
        valve_closure_time_s: 2.0,
    };

    // Choose wall stiffness so Korteweg wave speed matches a = 1200 m/s for water at 20 °C
    // (B ≈ 2.18 GPa, rho ≈ 998.2 kg/m³, c_s ≈ 1478 m/s):
    //   1 + B*D/(E*t) = (c_s / a)^2 ≈ 1.517 -> D/(E*t) = 0.517 / B.
    let water = omp::hyd::fluid::fluid("Water").unwrap();
    let (rho, bulk) = (water.rho(293.15, 5e5), water.bulk(293.15, 5e5));
    let factor = (bulk / rho) / (tp.wave_speed_m_s * tp.wave_speed_m_s) - 1.0;
    let e_gpa = 200.0;
    let t1_mm = (bulk * tp.pipe1_diameter_m / (factor * e_gpa * 1e9)) * 1e3;
    let t2_mm = (bulk * tp.pipe2_diameter_m / (factor * e_gpa * 1e9)) * 1e3;

    let run_two_pipe = |dt: f64| -> (f64, f64, f64, f64, f64, Vec<f64>, Vec<f64>) {
        let mut bld = B::new("Two series pipes, reservoir and valve", "");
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
        assert_run_finite("water_hammer_two_pipe", &r);
        let p_v = channel(&r, "Pipe2", "outlet pressure");
        let p_j = channel(&r, "N1", "pressure");
        let v2 = channel(&r, "Pipe2", "velocity");
        let i0 = r.time.iter().position(|&t| t >= 0.45).unwrap();
        let a1 = last(&r, "Pipe1", "wave speed");
        let a2 = last(&r, "Pipe2", "wave speed");
        let dp_valve_max = p_v.iter().cloned().fold(f64::MIN, f64::max) - p_v[i0];
        let dp_junc_max = p_j.iter().cloned().fold(f64::MIN, f64::max) - p_j[i0];
        // Velocity at the valve end of Pipe2 from its outlet flow [L/min] (the `velocity` channel is the mean of the
        // inlet and outlet flows).
        let area2 = PI * tp.pipe2_diameter_m * tp.pipe2_diameter_m / 4.0;
        let v_out: Vec<f64> =
            channel(&r, "Pipe2", "flow at outlet").iter().map(|q_lpm| q_lpm / 60_000.0 / area2).collect();
        (a1, a2, v2[i0], dp_valve_max, dp_junc_max, r.time.clone(), v_out)
    };

    let (a1_c, a2_c, v2_c, dpv_c, dpj_c, _, _) = run_two_pipe(0.02);
    let (a1_f, a2_f, v2_f, dpv_f, dpj_f, t_hist, v_out_hist) = run_two_pipe(0.01);

    // Analytic Joukowsky upper bound at valve for tc = 2(L1+L2)/a and transmission coefficient
    // across the area-expanding junction D2 = 0.4 m -> D1 = 0.5 m:
    //   T_21 = 2 * (A2/a2) / (A1/a1 + A2/a2) = 2 * 0.4^2 / (0.5^2 + 0.4^2) = 0.7805.
    let dp_jouk = rho * a2_f * v2_f;
    let trans_21 = 2.0 * tp.pipe2_diameter_m.powi(2)
        / (tp.pipe1_diameter_m.powi(2) + tp.pipe2_diameter_m.powi(2));

    println!(
        "Two-pipe water hammer: a1={a1_f:.1} a2={a2_f:.1} m/s (target {:.1}), v2_0={v2_f:.4} m/s, \
         dp_valve coarse={dpv_c:.0} fine={dpv_f:.0} Pa (Joukowsky={dp_jouk:.0} Pa), \
         dp_N1 coarse={dpj_c:.0} fine={dpj_f:.0} Pa (T_21={trans_21:.3})",
        tp.wave_speed_m_s
    );

    measure("a1", a1_f, tp.wave_speed_m_s);
    measure("a2", a2_f, tp.wave_speed_m_s);
    // Independent reference: frictionless method of characteristics on the two series pipes (reservoir at constant
    // head, equal pressure and continuity of flow at the junction), driven by the valve-end velocity history of the
    // run, so that the valve law is not part of the comparison; it checks the wave propagation, the area change at
    // the junction and the reservoir and valve-end reflections. Friction (50 um roughness) changes the pressure
    // increments by less than 1 %.
    let (dpv_ref, dpj_ref) = moc_series_pipes_peaks(
        &t_hist,
        &v_out_hist,
        rho,
        tp.wave_speed_m_s,
        [tp.pipe1_length_m, tp.pipe2_length_m],
        [tp.pipe1_diameter_m, tp.pipe2_diameter_m],
        0.01,
        0.5,
    );
    measure("dpv_over_jouk", dpv_f / dp_jouk, f64::NAN);
    measure("dpj_over_dpv", dpj_f / dpv_f, f64::NAN);
    measure("dpv_vs_moc_reference", dpv_f, dpv_ref);
    measure("dpj_vs_moc_reference", dpj_f, dpj_ref);
    measure("dpv_dt_conv", dpv_c, dpv_f);
    // The wall thickness is sized from the Korteweg relation for this wave speed: observed exact to 1e-6, band 0.2 %.
    assert!(rel(a1_f, tp.wave_speed_m_s) < 0.002, "Pipe1 wave speed {a1_f} vs {}", tp.wave_speed_m_s);
    assert!(rel(a2_f, tp.wave_speed_m_s) < 0.002, "Pipe2 wave speed {a2_f} vs {}", tp.wave_speed_m_s);
    // Valve-end and junction peak pressure rises against the frictionless MOC reference built above. Observed +0.47 %
    // (valve) and -0.60 % (junction): the friction neglected in the reference, the step and the 20 ms output sampling
    // of the velocity history. The bands are 0.8 % and 1 %.
    assert!(
        rel(dpv_f, dpv_ref) < 0.008,
        "valve peak {dpv_f:.0} Pa vs frictionless MOC reference {dpv_ref:.0} Pa for the same valve-end velocity history"
    );
    assert!(
        rel(dpj_f, dpj_ref) < 0.01,
        "junction N1 peak {dpj_f:.0} Pa vs frictionless MOC reference {dpj_ref:.0} Pa (T_21={trans_21:.3})"
    );
    // Observed step sensitivity of the valve peak: 0.5 %.
    assert!(rel(dpv_f, dpv_c) < 0.01, "2-pipe MOC dt convergence: {dpv_c:.0} vs {dpv_f:.0} Pa");
    assert!(rel(a1_f, a1_c) < 0.01 && rel(a2_f, a2_c) < 0.01 && rel(v2_f, v2_c) < 0.01);
}

/// Peak pressure rises at the valve end of the second pipe and at the junction for two series pipes (reservoir at
/// constant head at the inlet of pipe 1, junction between the pipes, velocity `v_out(t)` prescribed at the end of pipe 2)
/// by the frictionless method of characteristics, with one wave speed `a` and fluid density `rho`. `t` and `v_out` are
/// the sampled valve-end velocity history (linear interpolation, constant after the last sample); the velocity is held
/// at its value at `t_hold` (the start of the valve closure) until then, and the pressure rise is measured from that
/// steady state. `dt` is the reference step (reach length `a dt`).
fn moc_series_pipes_peaks(
    t: &[f64],
    v_out: &[f64],
    rho: f64,
    a: f64,
    l: [f64; 2],
    d: [f64; 2],
    dt: f64,
    t_hold: f64,
) -> (f64, f64) {
    let area = [PI * d[0] * d[0] / 4.0, PI * d[1] * d[1] / 4.0];
    let z = rho * a;
    let n1 = (l[0] / (a * dt)).round() as usize;
    let n2 = (l[1] / (a * dt)).round() as usize;
    let vel = |tt: f64| -> f64 {
        if tt <= t[0] {
            return v_out[0];
        }
        match t.iter().position(|&x| x >= tt) {
            Some(k) => v_out[k - 1] + (v_out[k] - v_out[k - 1]) * (tt - t[k - 1]) / (t[k] - t[k - 1]),
            None => *v_out.last().unwrap(),
        }
    };
    // Pressure rise p and velocity u at the nodes of pipe 1 (n1 + 1 nodes, last one at the junction) and pipe 2.
    let u0 = vel(t_hold);
    let mut p1 = vec![0.0; n1 + 1];
    let mut u1 = vec![u0 * area[1] / area[0]; n1 + 1];
    let mut p2 = vec![0.0; n2 + 1];
    let mut u2 = vec![u0; n2 + 1];
    let (mut peak_v, mut peak_j) = (0.0_f64, 0.0_f64);
    let t_end = *t.last().unwrap();
    let steps = (t_end / dt).floor() as usize;
    for k in 1..=steps {
        let time = k as f64 * dt;
        let (mut np1, mut nu1, mut np2, mut nu2) = (p1.clone(), u1.clone(), p2.clone(), u2.clone());
        for i in 1..n1 {
            np1[i] = 0.5 * ((p1[i - 1] + z * u1[i - 1]) + (p1[i + 1] - z * u1[i + 1]));
            nu1[i] = ((p1[i - 1] + z * u1[i - 1]) - (p1[i + 1] - z * u1[i + 1])) / (2.0 * z);
        }
        for i in 1..n2 {
            np2[i] = 0.5 * ((p2[i - 1] + z * u2[i - 1]) + (p2[i + 1] - z * u2[i + 1]));
            nu2[i] = ((p2[i - 1] + z * u2[i - 1]) - (p2[i + 1] - z * u2[i + 1])) / (2.0 * z);
        }
        // Reservoir (zero pressure rise) at the inlet of pipe 1.
        np1[0] = 0.0;
        nu1[0] = -(p1[1] - z * u1[1]) / z;
        // Prescribed velocity at the valve end of pipe 2.
        nu2[n2] = if time <= t_hold { u0 } else { vel(time) };
        np2[n2] = (p2[n2 - 1] + z * u2[n2 - 1]) - z * nu2[n2];
        // Junction: common pressure, A1 u1 = A2 u2.
        let cp1 = p1[n1 - 1] + z * u1[n1 - 1];
        let cm2 = p2[1] - z * u2[1];
        let uj = (cp1 - cm2) / (z * (1.0 + area[0] / area[1]));
        let pj = cp1 - z * uj;
        np1[n1] = pj;
        nu1[n1] = uj;
        np2[0] = pj;
        nu2[0] = area[0] * uj / area[1];
        p1 = np1;
        u1 = nu1;
        p2 = np2;
        u2 = nu2;
        peak_v = peak_v.max(p2[n2]);
        peak_j = peak_j.max(p1[n1]);
    }
    (peak_v, peak_j)
}
