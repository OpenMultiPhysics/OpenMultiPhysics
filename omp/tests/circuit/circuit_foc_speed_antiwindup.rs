//! FOC speed loop anti-windup: a large speed step drives the speed PI into the current limit (12 A, about
//! 30 N·m with MTPA). The speed integrator must not wind up while the realized torque is limited, so the
//! speed settles at the reference with a small overshoot, and the torque reference never asks for more than
//! the current limit can give.

use crate::common::*;

#[test]
fn foc_speed_step_without_windup() {
    let mut b = B::new("foc windup", "");
    let vdc = b.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 200.0, 0.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let m = b.add("el_pmsm", "Motor", 400.0, 0.0, &[("j", n(0.05)), ("b", n(0.0))]);
    let step = FnSpec::Step { t0: 0.01, y0: 0.0, t1: 0.011, y1: 1000.0 };
    let foc = b.add(
        "el_foc",
        "FOC",
        300.0,
        -100.0,
        &[("ref", f(step)), ("alpha_c", n(400.0)), ("alpha_s", n(15.0)), ("j_est", n(0.05)), ("i_max", n(12.0))],
    );
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    for ph in ["a", "b", "c"] {
        b.con(inv, ph, m, ph);
    }
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.5;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-3;
    let r = run(&p, 0);
    let rpm = channel(&r, "Motor", "speed (rpm)");
    let peak = rpm.iter().cloned().fold(f64::MIN, f64::max);
    let t_ref_max = channel(&r, "FOC", "torque reference").iter().cloned().fold(f64::MIN, f64::max);
    let te_max = channel(&r, "Motor", "electromagnetic torque").iter().cloned().fold(f64::MIN, f64::max);
    println!(
        "peak {peak} rpm, final {} rpm, max torque reference {t_ref_max}, max torque {te_max}",
        rpm.last().unwrap()
    );
    assert_rel_below(*rpm.last().unwrap(), 1000.0, 2e-3, "final speed [rpm]");
    // the torque reference stays within what the current limit realizes
    assert!(t_ref_max < 1.03 * te_max, "torque reference {t_ref_max} vs realizable {te_max}");
    assert!(peak < 1030.0, "overshoot: peak {peak} rpm");
}
