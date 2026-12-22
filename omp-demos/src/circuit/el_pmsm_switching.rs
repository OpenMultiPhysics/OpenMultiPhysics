use crate::prelude::*;

/// PMSM FOC with a switching IGBT inverter (PWM, dead time): current ripple, losses, junction temperature.
pub fn build() -> Project {
    let mut b = B::new(
        "PMSM drive with a switching IGBT inverter",
        "Power electronics + drive control: the PMSM / FOC drive with the inverter in 'Switching' mode — six IGBTs with free-wheeling diodes (generic 600 V / 50 A data), 10 kHz centre-aligned SVPWM, 1 µs dead time. The speed ramps to 1000 rpm against a Chrono flywheel shaft while a 4 N·m load acts from 0.08 s. The phase currents show the PWM ripple; the inverter reports conduction and switching losses per device and the junction temperatures from the Foster networks. Compare with 'PMSM drive with FOC and a Chrono flywheel' (averaged inverter).",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 120.0, &[("dc", n(540.0))]);
    let inv = b.add(
        "el_inverter3",
        "Inverter",
        240.0,
        120.0,
        &[("model", ch("Switching (PWM, power devices)")), ("device", ch("IGBT")), ("fsw", n(10e3)), ("dead", n(1e-6)), ("vdc_nom", n(540.0))],
    );
    let g = b.add("el_ground", "GND", 60.0, 260.0, &[]);
    let m = b.add("el_pmsm", "Motor", 440.0, 120.0, &[]);
    let foc = b.add("el_foc", "FOC", 340.0, 20.0, &[("ref", f(FnSpec::Table { pts: vec![[0.0, 0.0], [0.01, 0.0], [0.05, 1000.0], [0.15, 1000.0]] })), ("alpha_c", n(400.0)), ("alpha_s", n(20.0)), ("j_est", n(0.02)), ("i_max", n(12.0))]);
    let sh = b.add("shaft", "Flywheel", 620.0, 120.0, &[("inertia", n(0.02))]);
    let load = b.add("torque_source", "Load", 780.0, 120.0, &[("torque", f(FnSpec::Step { t0: 0.08, y0: 0.0, t1: 0.085, y1: -4.0 }))]);
    b.con(vdc, "p", inv, "dcp");
    b.con(vdc, "n", g, "p");
    b.con(inv, "dcn", g, "p");
    b.con(inv, "a", m, "a");
    b.con(inv, "b", m, "b");
    b.con(inv, "c", m, "c");
    b.con(foc, "meas", m, "sense");
    b.con(foc, "cmd", inv, "cmd");
    b.con(m, "shaft", sh, "shaft");
    b.con(load, "out", sh, "shaft");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.15;
    // 10 samples per 10 kHz PWM period so the Circuit and Timing viewers show the ripple instead of aliasing it
    s.dt = 1e-5;
    s.out_dt = 1e-5;
    b.p
}
