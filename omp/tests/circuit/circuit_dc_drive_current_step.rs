//! DC drive current loop, locked-rotor current step: the 24 V / 100 W DC motor data (R_a = 0.5 Ω, L_a = 1.5 mH,
//! k = 0.06 N·m/A) behind an averaged H-bridge on 24 V, rotor held (J = 10⁶ kg·m²), speed reference 1000 rpm: the
//! speed PI saturates at once, so the current reference is the 8 A limit (a step). α_c = 2π·400 rad/s, T_s = 100 µs.
//!
//! Reference: the exact sampled-data loop i_{k+1} = a·i_k + (1 − a)·u_k/R_a (a = e^(−T_s·R_a/L_a), rotor at rest), with
//! u = k_p·e + I limited to ±24 V, k_p = α_c·L_a = 3.77 Ω, k_i = k_p·(1 − a)/T_s and anti-windup to the realizable
//! reference. k_p·8 A = 30.2 V exceeds the supply, so the first two samples are voltage limited; then the error decays
//! by ρ = 1 − (1 − a)·α_c·L_a/R_a ≈ 0.75 per sample: i = 7.494 A at 1 ms, 7.9704 A at 2 ms, 7.9983 A at 3 ms,
//! 8.0000 A from 5 ms on, u = R_a·i = 4 V. (The former anti-windup, which added half the voltage excess to the
//! integrator, gave 7.664 A at 3 ms and 7.968 A at 10 ms: an L_a/R_a = 3 ms tail.)
//! The first sample is taken at t = 0, before the first circuit step: the controller must see the real 24 V link there
//! (formerly the link read 0 V and the drive assumed a nominal 48 V, so it commanded 30.2 V unlimited while 15.1 V were
//! applied; the integrator then ran ahead of R_a·i and the current overshot to 8.06 A with an L_a/R_a = 3 ms tail).
//! Tolerance: 0.1 % of the limit (the circuit engine integrates the armature with one TR-BDF2 step per sampling
//! period, restarted at every new controller output; local error ≈ (T_s·R_a/L_a)³/12 ≈ 3·10⁻⁶).

use crate::common::*;

#[test]
fn dc_drive_locked_rotor_current_step() {
    let mut b = B::new("dc drive current step", "");
    let vs = b.add("el_vsource", "Vsupply", 0.0, 0.0, &[("dc", n(24.0))]);
    let hb = b.add("el_hbridge", "HBridge", 200.0, 0.0, &[("fsw", n(10e3))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let m = b.add("el_dc_motor", "Motor", 400.0, 0.0, &[("j", n(1e6)), ("b", n(0.0))]);
    let ctl = b.add(
        "el_dc_ctrl",
        "DriveCtrl",
        300.0,
        -100.0,
        &[("ref", f(FnSpec::Const { v: 1000.0 })), ("alpha_c", n(400.0)), ("j_est", n(1e-3)), ("i_max", n(8.0))],
    );
    b.con(vs, "p", hb, "dcp");
    b.con(vs, "n", g, "p");
    b.con(hb, "dcn", g, "p");
    b.con(hb, "a", m, "p");
    b.con(hb, "b", m, "n");
    b.con(ctl, "meas", m, "sense");
    b.con(ctl, "cmd", hb, "cmd");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.012;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-4;
    let r = run(&p, 0);
    let i = channel(&r, "Motor", "armature current");
    let vlim = channel(&r, "DriveCtrl", "voltage limited");
    let clim = channel(&r, "DriveCtrl", "current limited");
    // exact sampled-data loop
    let (ra, la, ts, vdc, imax) = (0.5, 1.5e-3, 1e-4, 24.0, 8.0);
    let (kp, a) = (2.0 * std::f64::consts::PI * 400.0 * la, (-ts * ra / la).exp());
    let (mut x, mut int) = (0.0f64, 0.0f64);
    let mut model = vec![0.0];
    for _ in 0..120 {
        let e = imax - x;
        let u = kp * e + int;
        let ul = u.clamp(-vdc, vdc);
        int += kp * (1.0 - a) * (e + (ul - u) / kp);
        x = a * x + (1.0 - a) * ul / ra;
        model.push(x);
    }
    let mut worst: f64 = 0.0;
    for (t, ik) in r.time.iter().zip(&i) {
        worst = worst.max((ik - model[(t / ts).round() as usize]).abs());
    }
    let at = |tt: f64| i[r.time.iter().position(|x| (*x - tt).abs() < 1e-7).unwrap()];
    println!(
        "i(1 ms) {} (model {}), i(3 ms) {}, i(10 ms) {}, largest deviation {worst:.2e} A",
        at(0.001),
        model[10],
        at(0.003),
        at(0.010)
    );
    assert!(worst < 1e-3 * imax, "deviation from the sampled-data model {worst} A");
    assert!((at(0.003) - 7.9983).abs() < 0.01, "i(3 ms) = {} A", at(0.003));
    assert!((at(0.010) - 8.0).abs() < 1e-3, "i(10 ms) = {} A (no L/R tail)", at(0.010));
    assert!(
        (last(&r, "DriveCtrl", "voltage command") - 4.0).abs() < 1e-3,
        "steady voltage {} V vs R·i = 4 V",
        last(&r, "DriveCtrl", "voltage command")
    );
    // limitation channels: the first samples are voltage limited, the speed loop sits at the current limit throughout
    assert!(vlim[1] >= 1.0 && vlim[2] >= 1.0, "voltage limited flags {:?}", &vlim[..4]);
    assert!(
        *vlim.last().unwrap() < 1.0 && clim.iter().skip(1).all(|c| *c == 1.0),
        "end: voltage limited {}, current limited {:?}",
        vlim.last().unwrap(),
        clim.last()
    );
    assert!(
        (last(&r, "DriveCtrl", "modulation index") - 4.0 / 24.0).abs() < 1e-3,
        "modulation index {}",
        last(&r, "DriveCtrl", "modulation index")
    );
}
