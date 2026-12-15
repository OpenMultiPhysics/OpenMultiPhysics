#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Two-level three-phase inverter (540 V link, generic 1200 V / 75 A IGBTs, 5 kHz) driven by an open-loop V/Hz controller into a star R-L load
/// (2 ohm + 10 mH per phase); the three cases only change the carrier PWM scheme (SPWM, SVPWM, DPWM).
/// The controller asks for the rated line voltage 300 V rms at 50 Hz, i.e. a phase amplitude 300 * sqrt(2/3) = 244.9 V (index 0.45 of V_dc, in the
/// linear range of all three schemes); the load impedance at 50 Hz is |Z| = sqrt(2^2 + (2 pi 50 0.01)^2) = 3.72 ohm, so the fundamental phase current
/// is 65.8 A peak for every scheme (simulated 65.5 A). DPWM clamps the largest phase to a rail, which removes about a third of the commutations:
/// the switching loss drops from 108 W (SPWM, SVPWM) to 78 W (ratio 0.72).
pub fn build() -> Project {
    let mut b = B::new(
        "Three-phase inverter modulation - SPWM, SVPWM and DPWM switching loss (cases)",
        "Two-level three-phase inverter (540 V DC link, generic 1200 V / 75 A IGBTs with free-wheeling diodes, 5 kHz carrier) fed by an open-loop V/Hz controller into a star-connected R-L load (2 Ω + 10 mH per phase). The V/Hz controller requests the rated 300 V rms line voltage at a constant 50 Hz, a phase-voltage amplitude of 300·√(2/3) = 244.9 V (0.45 of the DC link, inside the linear range of all three modulators). Three cases (Case Setup choice parameter [modulation]) select the carrier PWM scheme: sinusoidal PWM, space-vector PWM (min-max common-mode injection) and discontinuous PWM, where the phase with the largest reference magnitude is clamped to a DC rail so that it does not switch. Analytic check: the fundamental is the same in every case, |I| = V/|Z| with |Z| = √(R² + (2π·50·L)²) = 3.72 Ω, i.e. 65.8 A peak (65.5 A simulated after the device drops), because the common-mode voltage injected by SVPWM and DPWM does not appear between the load phases. The difference is in the losses: clamping a phase for 120° of its cycle removes about one third of its commutations (ideally a ratio of 2/3 when the clamp sits at the current peak); here the current lags the voltage by atan(2π·50·L/R) = 57°, so part of the clamped window falls where the current is lower and the simulated total switching loss falls from 108 W (SPWM, SVPWM) to 78 W (DPWM, ratio 0.72) while the conduction loss stays at 213 ... 215 W. Read the channels \"Inverter | total switching loss (average)\" and \"La | current\" of the three cases.",
    );
    let vdc = b.add("el_vsource", "Vdc", 60.0, 140.0, &[("dc", n(540.0))]);
    let inverter = b.add("el_inverter3", "Inverter", 260.0, 140.0, &[("model", ch("Switching (PWM, power devices)")), ("device", ch("IGBT")), ("igbt", ch("Generic 1200 V / 75 A IGBT")), ("fsw", n(5000.0)), ("dead", n(0.0)), ("modulation", Value::Param("modulation".into())), ("vdc_nom", n(540.0))]);
    let vhz = b.add("el_vhz", "VHz", 260.0, 20.0, &[("v_rated", n(300.0)), ("f_rated", n(50.0)), ("v_boost", n(0.0)), ("ramp", n(0.0)), ("f_ref", f(FnSpec::Const { v: 50.0 }))]);
    let gnd = b.add("el_ground", "GND", 60.0, 300.0, &[]);
    let ra = b.add("el_resistor", "Ra", 460.0, 40.0, &[("r", n(2.0))]);
    let la = b.add("el_inductor", "La", 600.0, 40.0, &[("l", n(0.01))]);
    let rb = b.add("el_resistor", "Rb", 460.0, 140.0, &[("r", n(2.0))]);
    let lb = b.add("el_inductor", "Lb", 600.0, 140.0, &[("l", n(0.01))]);
    let rc = b.add("el_resistor", "Rc", 460.0, 240.0, &[("r", n(2.0))]);
    let lc = b.add("el_inductor", "Lc", 600.0, 240.0, &[("l", n(0.01))]);
    b.con(vhz, "cmd", inverter, "cmd");
    b.con(vdc, "p", inverter, "dcp");
    b.con(vdc, "n", gnd, "p");
    b.con(inverter, "dcn", gnd, "p");
    b.con(inverter, "a", ra, "p");
    b.con(ra, "n", la, "p");
    b.con(inverter, "b", rb, "p");
    b.con(rb, "n", lb, "p");
    b.con(inverter, "c", rc, "p");
    b.con(rc, "n", lc, "p");
    b.con(la, "n", lb, "n");
    b.con(lb, "n", lc, "n");
    b.p.cases.cases = vec![
        Case { name: "SPWM".into(), active: true },
        Case { name: "SVPWM".into(), active: true },
        Case { name: "DPWM".into(), active: true },
    ];
    b.p.cases.choice_params = vec![
        ChoiceCaseParam { name: "modulation".into(), description: "PWM modulation of the inverter".into(), options: vec!["DPWM (clamped, fewer switchings)".into(), "SPWM (sinusoidal)".into(), "SVPWM (min-max injection)".into()], values: vec!["SPWM (sinusoidal)".into(), "SVPWM (min-max injection)".into(), "DPWM (clamped, fewer switchings)".into()] },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.06;
    s.dt = 1e-05;
    s.out_dt = 5e-05;
    s.circuit.sw_points = 20.0;
    b.p
}
