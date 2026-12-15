#![allow(unused_imports)]
use super::*;
use omp_core::model::{DcSweepSettings, FnSpec, Project, StudyKind, Value};

/// NPN BJT differential amplifier with NPN current-mirror tail sink: DC transfer and AC Bode response.
///
/// Split `+/-5 V` supplies feed an NPN Wilson/basic current mirror (`Q3`, `Q4`, `R_ref = 4.7 kΩ`)
/// biasing the differential pair (`Q1`, `Q2`) at tail current `I_EE ~ 2.0 mA` (`I_C1 = I_C2 ~ 1.0 mA`),
/// with collector load resistors `R_C1 = R_C2 = 2.2 kΩ` and load capacitors `C_L1 = C_L2 = 100 pF`.
/// Analytic checks at `25 °C` (`phi_t = 25.69 mV`):
/// - Large-signal DC transfer (`DcSweep` over `Vin_p` in `[-0.25, +0.25] V`):
///   `I_C1 - I_C2 = I_EE * tanh(V_id / (2 * phi_t))`, `V_od = V_C1 - V_C2 = -I_EE * R_C * tanh(V_id / (2 * phi_t))`.
/// - Small-signal differential gain (`Frequency` study, `ac_mag = 0.5 V` at `0 deg` / `180 deg`):
///   `g_m = I_C / phi_t ~ 38.9 mS`, `|A_dm| ~ g_m * R_C ~ 85 (38.6 dB)`, dominant output pole
///   `f_-3dB = 1 / (2 * pi * R_C * (C_L + C_jc)) ~ 709 kHz`.
pub fn build() -> Project {
    let mut b = B::new(
        "BJT differential pair - tanh transfer and Bode response",
        "NPN BJT differential amplifier with a diode-connected NPN current-mirror tail bias (I_EE ≈ 2.0 mA, R_C = 2.2 kΩ, C_L = 100 pF, ±5 V rails). DC Sweep varies Vin_p from −0.25 V to +0.25 V to trace the hyperbolic-tangent transfer I_C1 − I_C2 = I_EE·tanh(V_id/(2·φ_t)). Switch Study to Steady State (Frequency Domain) for the differential Bode plot: A_dm = g_m·R_C ≈ 85 (38.6 dB) and −3 dB pole f_−3dB = 1/(2π·R_C·(C_L + C_jc)) ≈ 709 kHz.",
    );

    let vcc = b.add("el_vsource", "Vcc", 460.0, 40.0, &[("wave", ch("DC")), ("dc", n(5.0))]);
    let vee = b.add("el_vsource", "Vee", 460.0, 580.0, &[("wave", ch("DC")), ("dc", n(-5.0))]);
    let gnd_rail = b.add("el_ground", "GND1", 620.0, 310.0, &[]);

    let r_ref = b.add("el_resistor", "Rref", 180.0, 180.0, &[("r", n(4.7e3))]);
    let q3 = b.add("el_npn", "Q3", 180.0, 400.0, &[("preset", ch("Generic Small-Signal NPN"))]);
    let q4 = b.add("el_npn", "Q4", 360.0, 400.0, &[("preset", ch("Generic Small-Signal NPN"))]);

    let vin_p = b.add(
        "el_vsource",
        "Vin_p",
        240.0,
        240.0,
        &[("wave", ch("DC")), ("dc", n(0.0)), ("ac_mag", n(0.5)), ("ac_phase", n(0.0))],
    );
    let vin_m = b.add(
        "el_vsource",
        "Vin_m",
        640.0,
        240.0,
        &[("wave", ch("DC")), ("dc", n(0.0)), ("ac_mag", n(0.5)), ("ac_phase", n(180.0))],
    );

    let q1 = b.add("el_npn", "Q1", 360.0, 240.0, &[("preset", ch("Generic Small-Signal NPN"))]);
    let q2 = b.add("el_npn", "Q2", 520.0, 240.0, &[("preset", ch("Generic Small-Signal NPN"))]);

    let rc1 = b.add("el_resistor", "Rc1", 360.0, 120.0, &[("r", n(2.2e3))]);
    let rc2 = b.add("el_resistor", "Rc2", 520.0, 120.0, &[("r", n(2.2e3))]);
    let cl1 = b.add("el_capacitor", "CL1", 720.0, 140.0, &[("c", n(100e-12))]);
    let cl2 = b.add("el_capacitor", "CL2", 720.0, 260.0, &[("c", n(100e-12))]);
    let vod = b.add("el_voltmeter", "Vod", 860.0, 200.0, &[]);
    let gnd_out = b.add("el_ground", "GND2", 860.0, 360.0, &[]);

    // Supplies
    b.con(vcc, "n", gnd_rail, "p");
    b.con(vee, "n", gnd_rail, "p");

    // Current mirror
    b.con(vcc, "p", r_ref, "p");
    b.con(r_ref, "n", q3, "c");
    b.con(q3, "c", q3, "b");
    b.con(q3, "b", q4, "b");
    b.con(q3, "e", vee, "p");
    b.con(q4, "e", vee, "p");
    b.con(q4, "c", q1, "e");
    b.con(q1, "e", q2, "e");

    // Differential pair & loads
    b.con(vin_p, "p", q1, "b");
    b.con(vin_p, "n", gnd_rail, "p");
    b.con(vin_m, "p", q2, "b");
    b.con(vin_m, "n", gnd_rail, "p");

    b.con(vcc, "p", rc1, "p");
    b.con(vcc, "p", rc2, "p");
    b.con(rc1, "n", q1, "c");
    b.con(rc2, "n", q2, "c");

    b.con(q1, "c", cl1, "p");
    b.con(cl1, "n", gnd_out, "p");
    b.con(q2, "c", cl2, "p");
    b.con(cl2, "n", gnd_out, "p");

    b.con(vod, "p", q1, "c");
    b.con(vod, "n", q2, "c");

    let s = &mut b.p.study;
    s.kind = StudyKind::DcSweep;
    s.dc_sweep = DcSweepSettings {
        primary_comp: "Vin_p".into(),
        primary_attr: "dc".into(),
        start: -0.25,
        stop: 0.25,
        steps: 101,
        log: false,
        secondary_enabled: false,
        ..Default::default()
    };
    s.f_min = 1e2;
    s.f_max = 1e8;
    s.n_freq = 150;
    s.freq_log = true;
    s.gravity = [0.0; 3];
    b.p
}
