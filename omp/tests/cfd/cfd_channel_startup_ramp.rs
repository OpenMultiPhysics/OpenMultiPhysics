//! Automatic startup ramp of a channel with a velocity inlet and a pressure outlet (2D lattice, `omp-lbm`).
//! Such a channel reflects sound at both ends with opposite signs (velocity fixed at the inlet, pressure fixed at the
//! outlet): a quarter-wave resonator whose lowest mode has the period T = 4·L/c_s, with c_s = Δx/(√3·Δt) four
//! acoustic transits of the channel, 4·√3·N LBM steps for N cells along it. An impulsive start excites that mode and
//! the flow rings. The quintic smooth step of the ramp leaves the share |∫ 30 s²(1−s)² exp(−2πi·k·s) ds| of the
//! mode when the ramp lasts k periods: 0.46 for one period, 0.12 for one and a half, 0.029 for two, 0.006 for three.
//! The automatic ramp of a channel is therefore two periods (eight transits).
//! Channel: 0.4 m × 0.1 m, 160 × 40 cells, parabolic inlet with a mean speed of 0.1 m/s (Re = 20 on the height),
//! lattice velocity 0.05 at the peak speed, so Δt = 0.8333 ms and T = 4·√3·160·Δt = 0.9238 s.
//! 1. The automatic ramp is 2·T (run log; 20 s run, so the cap of a tenth of the run does not bind), within 1 %.
//! 2. In a 2 s run the ramp is capped at 0.2 s and the run log says so once.
//! 3. Ringing: half the range of the centreline speed over one period from t = 6 s. Observed with ramps of
//!    0 / 1 / 1.5 / 2 / 3 periods: 6.7e-4 / 4.7e-4 / 1.7e-4 / 3.7e-5 / 2.5e-5 m/s, that is 0.70 / 0.25 / 0.055 / 0.038
//!    of the impulsive start (the mode decays by viscosity in all of them, and a longer ramp ends later). The
//!    automatic ramp has to leave less than 0.15 of the ringing of the impulsive start, and the centreline speed is
//!    1.5 times the mean speed within 2 %.
//! 4. Model check: 'Startup ramp time' 0 on this channel gives one warning; the automatic ramp, an explicit ramp and
//!    a box without inlet / outlet faces give none.
//! Skipped without `omp-lbm` or a compute device (legs 1 to 3).

use crate::common::*;
use omp::model::SteppingMode;
use omp::validate::validate;

const L: f64 = 0.4;
const H: f64 = 0.1;
const NX: i64 = 160;
const U_MEAN: f64 = 0.1;
const U_LAT: f64 = 0.05;

fn channel_model(bc_x: &str, t_ramp: f64, t_end: f64) -> Project {
    let mut bld = B::new("Channel startup ramp", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(NX)),
            ("fluid", ch("Custom")),
            ("rho", n(1.0)),
            ("nu", n(U_MEAN * H / 20.0)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: U_MEAN })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(true)),
            ("bc_x", ch(bc_x)),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(1.5 * U_MEAN)),
            ("u_lat", n(U_LAT)),
            ("t_ramp", n(t_ramp)),
            ("frame_px", i(16)),
        ],
    );
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [L, H], 0.0));
    let pr = bld.add("cfd_probe", "Mid", 200.0, 0.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(pr, "domain", dom, "objects");
    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.substeps.mode = SteppingMode::Fixed;
    p.study.gravity = [0.0; 3];
    p.study.t_end = t_end;
    p.study.dt = 0.02;
    p
}

const CHANNEL: &str = "Parabolic inlet / pressure outlet";

/// Period of the lowest acoustic mode of the channel [s].
fn period() -> f64 {
    let dt = (L / NX as f64) * U_LAT / (1.5 * U_MEAN);
    4.0 * 3f64.sqrt() * NX as f64 * dt
}

/// The ramp time [s] of the run-log line `startup ramp <t> s (...)`.
fn logged_ramp(r: &CaseResult) -> (f64, String) {
    let line = r
        .log
        .iter()
        .find(|l| l.contains(": startup ramp ") && l.contains("LBM steps"))
        .unwrap_or_else(|| panic!("no startup ramp line in the run log: {:#?}", r.log));
    let t = line.split("startup ramp ").nth(1).and_then(|s| s.split_whitespace().next()).and_then(|s| s.parse::<f64>().ok());
    (t.unwrap_or_else(|| panic!("no time in: {line}")), line.clone())
}

/// Half the range of the centreline speed over one period of the mode from t = 6 s, and its mean there.
fn ringing(r: &CaseResult) -> (f64, f64) {
    let u = channel(r, "Mid", "velocity x");
    let w: Vec<f64> = r.time.iter().zip(&u).filter(|(t, _)| **t >= 6.0 && **t <= 6.0 + period()).map(|(_, u)| *u).collect();
    let mean = w.iter().sum::<f64>() / w.len() as f64;
    (0.5 * (w.iter().cloned().fold(f64::MIN, f64::max) - w.iter().cloned().fold(f64::MAX, f64::min)), mean)
}

#[test]
fn automatic_ramp_of_a_channel_is_two_periods_of_its_acoustic_mode_and_stops_the_ringing() {
    if !crate::common::require_lbm() {
        return;
    }
    let t = period();
    // 1. the automatic ramp
    let auto = run(&channel_model(CHANNEL, -1.0, 20.0), 0);
    let (ramp, line) = logged_ramp(&auto);
    measure("automatic_ramp_s", ramp, 2.0 * t);
    assert_rel_below(ramp, 2.0 * t, 0.01, "automatic ramp vs two periods of the lowest acoustic mode of the channel");
    assert!(line.contains("of the x axis"), "the run log does not name the rule: {line}");
    assert!(!auto.log.iter().any(|l| l.contains("capped at a tenth of the run")), "cap line in a 20 s run");
    // 2. the cap of a tenth of the run
    let short = run(&channel_model(CHANNEL, -1.0, 2.0), 0);
    let (ramp_short, _) = logged_ramp(&short);
    assert_rel_below(ramp_short, 0.2, 0.01, "capped ramp of a 2 s run");
    let capped: Vec<&String> = short.log.iter().filter(|l| l.contains("capped at a tenth of the run")).collect();
    assert_eq!(capped.len(), 1, "cap lines in the run log: {capped:#?}");
    // 3. ringing with the ramp and with an impulsive start
    let impulsive = run(&channel_model(CHANNEL, 0.0, 8.0), 0);
    let ((a_auto, m_auto), (a_imp, _)) = (ringing(&auto), ringing(&impulsive));
    println!("centreline speed from 6 s: automatic ramp {m_auto:.5} ± {a_auto:.3e} m/s, impulsive start ± {a_imp:.3e} m/s");
    measure("ringing_automatic_over_impulsive", a_auto / a_imp, 0.029);
    assert_rel_below(m_auto, 1.5 * U_MEAN, 0.02, "centreline speed with the automatic ramp");
    assert!(a_imp > 2e-4, "the impulsive start does not ring ({a_imp:.3e} m/s): the comparison says nothing");
    assert!(a_auto < 0.15 * a_imp, "the ramp does not stop the ringing: {a_auto:.3e} (ramp) vs {a_imp:.3e} m/s (impulsive)");
}

#[test]
fn ramp_switched_off_on_a_channel_warns_once() {
    let ramp_warnings = |p: &Project| validate(p).iter().filter(|w| !w.error && w.msg.contains("Startup ramp is off")).count();
    assert_eq!(ramp_warnings(&channel_model(CHANNEL, 0.0, 12.0)), 1, "'Startup ramp time' 0 on a channel");
    assert_eq!(ramp_warnings(&channel_model(CHANNEL, -1.0, 12.0)), 0, "automatic ramp on a channel");
    assert_eq!(ramp_warnings(&channel_model(CHANNEL, 0.5, 12.0)), 0, "explicit ramp on a channel");
    assert_eq!(ramp_warnings(&channel_model("Far field (free stream)", 0.0, 12.0)), 0, "no inlet / outlet faces");
}
