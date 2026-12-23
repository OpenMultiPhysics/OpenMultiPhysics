//! FOC voltage timing: the averaged inverter applies the voltage commanded at a sampling instant over the
//! following PWM period, so the dq → abc rotation must use the rotor angle at the middle of that period
//! (θ + ½·ωe·Ts). At steady state (constant speed, torque mode) the commanded dq voltages then equal the
//! machine's steady-state voltages v_d = R_s·i_d − ωe·L_q·i_q, v_q = R_s·i_q + ωe·(L_d·i_d + ψ_f).

use crate::common::*;

#[test]
fn foc_commanded_voltage_matches_machine_equations() {
    let mut b = B::new("foc timing", "");
    let vdc = b.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 200.0, 0.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let w = 1500.0 * std::f64::consts::PI / 30.0;
    let m = b.add("el_pmsm", "Motor", 400.0, 0.0, &[("j", n(1e6)), ("b", n(0.0)), ("w0", n(w))]);
    let foc = b.add(
        "el_foc",
        "FOC",
        300.0,
        -100.0,
        &[("mode", ch("Torque")), ("ref", f(FnSpec::Const { v: 7.0 })), ("alpha_c", n(400.0)), ("i_max", n(12.0))],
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
    p.study.t_end = 0.1;
    p.study.dt = 1e-4;
    p.study.out_dt = 1e-3;
    // ten circuit steps per PWM period: the rotating dq voltage is integrated accurately (one step per period
    // shifts the effective angle by about 0.35·ωe·Ts, a numerical phase error of the integration rule)
    p.study.circuit.step = 1e-5;
    let r = run(&p, 0);
    // generic 2.2 kW interior-magnet data
    let (pp, rs, ld, lq, psif) = (3.0, 3.6, 0.036, 0.051, 0.545);
    let we = pp * last(&r, "Motor", "speed");
    let (id, iq) = (last(&r, "FOC", "id"), last(&r, "FOC", "iq"));
    let vd = rs * id - we * lq * iq;
    let vq = rs * iq + we * (ld * id + psif);
    let (vd_c, vq_c) = (last(&r, "FOC", "vd command"), last(&r, "FOC", "vq command"));
    println!("id {id} iq {iq}: vd {vd_c} vs {vd}, vq {vq_c} vs {vq}");
    assert_rel_below(last(&r, "Motor", "electromagnetic torque"), 7.0, 0.01, "electromagnetic torque");
    assert!(
        (vd_c - vd).abs() < 1.5 && (vq_c - vq).abs() < 1.5,
        "commanded ({vd_c}, {vq_c}) V vs machine ({vd}, {vq}) V"
    );
}
