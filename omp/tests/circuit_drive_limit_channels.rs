//! Limitation channels of the drive controllers: 'modulation index', 'voltage demand / limit' (max-hold of
//! |v_unlimited|/v_max), 'current limited' and 'voltage limited' (max-hold 0/1 flags) and the FOC's 'realizable torque' /
//! 'id field weakening', appended after the older channels (whose order must not move).
//!
//! * FOC in torque mode at a held 1500 rpm (generic 2.2 kW PMSM, 540 V averaged inverter, no field weakening),
//!   30 N·m requested: within the 12 A limit (30.87 N·m) but the back-EMF leaves too little voltage, so the
//!   current loops sit at the voltage limit for good. Then |v| = v_max = 0.95·V_dc/√3, i.e. the modulation index
//!   |v|/(V_dc/√3) is exactly 0.95, 'voltage demand / limit' (|v_unlimited|/v_max) is far above 1 (4.22 in the reference
//!   model of the sampled loop), the 'voltage limited' flag is 1, 'current limited' stays 0, and the realizable torque — that of the realizable
//!   references i_ref + (v_lim − v)/k_p, equal to the measured currents in steady limitation — is the torque the
//!   motor delivers (reference model 10.30 N·m; tolerance 1 % between the two channels, 3 % against the model
//!   for the integration of the rotating dq voltage). The metrics give a voltage-limited share of ≈ 100 % and the
//!   run log notes the limited drive.
//! * Modulation index of the FOC at every output: |(v_d, v_q) command|·√3/V_dc (identity, 10⁻⁹).
//! * V/Hz start-up example (600 V link, SVPWM): at 50 Hz the amplitude is 400·√(2/3) = 326.6 V, so the modulation
//!   index and 'voltage demand / limit' (amplitude per linear range V_dc/√3) are both 326.6·√3/600 = 0.9428, flag 0.

mod common;
use common::*;

#[test]
fn drive_limit_channels() {
    let mut b = B::new("drive limit channels", "");
    let vdc = b.add("el_vsource", "Vdc", 0.0, 0.0, &[("dc", n(540.0))]);
    let inv = b.add("el_inverter3", "Inverter", 200.0, 0.0, &[("fsw", n(10e3)), ("vdc_nom", n(540.0))]);
    let g = b.add("el_ground", "GND", 0.0, 200.0, &[]);
    let w = 1500.0 * std::f64::consts::PI / 30.0;
    let m = b.add("el_pmsm", "Motor", 400.0, 0.0, &[("j", n(1e9)), ("b", n(0.0)), ("w0", n(w))]);
    let foc = b.add("el_foc", "FOC", 300.0, -100.0, &[("mode", ch("Torque")), ("ref", f(FnSpec::Const { v: 30.0 })), ("alpha_c", n(400.0)), ("i_max", n(12.0))]);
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
    p.study.dt = 1e-3;
    p.study.out_dt = 1e-3;
    p.study.circuit.step = 1e-5;
    let r = run(&p, 0);
    // channel order: the eight older FOC channels first, the limitation channels appended
    let names: Vec<&str> = r.channels.iter().filter(|c| c.comp == "FOC").map(|c| c.name.as_str()).collect();
    let want = ["speed reference", "torque reference", "id reference", "iq reference", "id", "iq", "vd command", "vq command", "modulation index", "voltage demand / limit", "current limited", "realizable torque", "id field weakening", "voltage limited"];
    assert_eq!(names, want, "FOC channels");
    // modulation index = |v|·√3/V_dc at every output
    let (vd, vq, mi) = (channel(&r, "FOC", "vd command"), channel(&r, "FOC", "vq command"), channel(&r, "FOC", "modulation index"));
    for k in 0..r.time.len() {
        assert!((mi[k] - vd[k].hypot(vq[k]) * 3f64.sqrt() / 540.0).abs() < 1e-9, "t = {}: modulation index {} vs |v| {}", r.time[k], mi[k], vd[k].hypot(vq[k]));
    }
    // steady voltage limitation
    let (vl, vf, cl) = (last(&r, "FOC", "voltage demand / limit"), last(&r, "FOC", "voltage limited"), last(&r, "FOC", "current limited"));
    let (t_real, te, t_req) = (last(&r, "FOC", "realizable torque"), last(&r, "Motor", "electromagnetic torque"), last(&r, "FOC", "torque reference"));
    println!("modulation index {}, voltage demand / limit {vl}, flag {vf}, current limited {cl}, realizable torque {t_real}, motor torque {te}, requested {t_req}", mi.last().unwrap());
    assert!((mi.last().unwrap() - 0.95).abs() < 1e-9, "modulation index at the voltage limit {}", mi.last().unwrap());
    assert!(vl > 2.0 && vf == 1.0, "voltage demand / limit {vl}, voltage limited flag {vf}");
    assert!(cl == 0.0, "current limited {cl}");
    assert!(t_req == 30.0, "requested torque {t_req}");
    assert!(rel(t_real, te) < 0.01, "realizable torque {t_real} vs motor torque {te}");
    assert!(rel(te, 10.30) < 0.03, "voltage-limited torque {te} vs reference model 10.30 N·m");
    let share = r.metrics.iter().find(|m| m.0 == "FOC" && m.1 == "voltage-limited share of the run").map(|m| m.2).expect("metric");
    assert!(share > 99.0, "voltage-limited share {share} %");
    assert!(r.log.iter().any(|l| l.contains("FOC: voltage limited for")), "no run-log note on the limited drive");
    // V/Hz: modulation index and voltage limit ratio at 50 Hz
    let mut p = demo_id("el_induction_vhz");
    p.study.t_end = 1.2;
    let r = run(&p, 0);
    let names: Vec<&str> = r.channels.iter().filter(|c| c.comp == "VHz").map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["stator frequency", "voltage amplitude", "modulation index", "voltage demand / limit", "voltage limited"], "V/Hz channels");
    let expect = 400.0 * (2.0f64 / 3.0).sqrt() * 3f64.sqrt() / 600.0;
    let (mi, vl, vf) = (last(&r, "VHz", "modulation index"), last(&r, "VHz", "voltage demand / limit"), last(&r, "VHz", "voltage limited"));
    assert!((mi - expect).abs() < 1e-6 && (vl - expect).abs() < 1e-6 && vf == 0.0, "V/Hz modulation index {mi}, voltage demand / limit {vl} vs {expect}, flag {vf}");
}
