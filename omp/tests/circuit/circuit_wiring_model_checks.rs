//! Model checks of the circuit wiring rules (converter / controller / machine interfaces, shafts, study kinds,
//! Run Setup consistency, parameters) and the pins that the new circuit examples must wire.
//!
//! Each case builds a minimal model that breaks exactly one rule and asserts that the check reports the message
//! with the right severity (an error stops the run, a warning does not). Reverse cases build the correctly wired
//! counterpart and assert that the same message is absent, so a check that fires unconditionally is caught too.
//! The expected messages are the rules written in `omp/src/circuit/link.rs`, quoted by a distinctive fragment.
//! Finally the five circuit examples with heat interfaces and bit / supply pins are checked clean: no pin of any
//! of their components is left open (`pin '<name>' is not connected`), and no error is reported.

use crate::common::*;

fn expect(label: &str, p: &Project, error: bool, needle: &str) {
    let prefix = if error { "ERROR " } else { "warning " };
    let t = validation_texts(p);
    assert!(
        t.iter().any(|x| x.starts_with(prefix) && x.contains(needle)),
        "{label}: expected {prefix}containing '{needle}', got {t:#?}"
    );
}

fn absent(label: &str, p: &Project, needle: &str) {
    let t = validation_texts(p);
    assert!(!t.iter().any(|x| x.contains(needle)), "{label}: '{needle}' must not be reported, got {t:#?}");
}

fn study(mut b: B, kind: StudyKind) -> Project {
    b.p.study.kind = kind;
    b.p
}

/// DC link of a three-phase inverter `inv`: source `v` (+) to dcp, dcn to ground.
fn dc_link(b: &mut B, g: u32, v: u32, inv: u32) {
    b.con(v, "p", inv, "dcp");
    b.con(inv, "dcn", g, "p");
}

/// Inverter `inv` wired phase by phase to machine `m`.
fn phases(b: &mut B, inv: u32, m: u32) {
    for ph in ["a", "b", "c"] {
        b.con(inv, ph, m, ph);
    }
}

/// Source, ground, inverter and PMSM with a shaft; the machine and the shaft of the Static / Modal / Frequency cases.
fn machine_with_shaft(kind: &str, study_kind: StudyKind) -> Project {
    let mut b = B::new("machine", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let m = b.add(kind, "M", 300.0, 100.0, &[]);
    let s = b.add("shaft", "S", 500.0, 100.0, &[]);
    b.con(v, "n", g, "p");
    b.con(m, "shaft", s, "shaft");
    if kind == "el_dc_motor" {
        b.con(v, "p", m, "p");
        b.con(m, "n", g, "p");
    } else {
        let inv = b.add("el_inverter3", "I", 150.0, 100.0, &[]);
        dc_link(&mut b, g, v, inv);
        phases(&mut b, inv, m);
    }
    study(b, study_kind)
}

fn source_resistor(b: &mut B) -> (u32, u32, u32) {
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let r = b.add("el_resistor", "R", 200.0, 100.0, &[]);
    b.con(v, "p", r, "p");
    b.con(r, "n", g, "p");
    b.con(v, "n", g, "p");
    (g, v, r)
}

#[test]
fn wiring_model_checks() {
    // reference node
    let mut b = B::new("noground", "");
    let v = b.add("el_vsource", "V", 0.0, 0.0, &[]);
    let r = b.add("el_resistor", "R", 100.0, 0.0, &[]);
    b.con(v, "p", r, "p");
    b.con(v, "n", r, "n");
    expect("no ground", &b.p, true, "no Electrical Ground");
    let mut b = B::new("ground", "");
    source_resistor(&mut b);
    absent("with ground", &b.p, "no Electrical Ground");

    // controller wired to the wrong converter / machine kinds
    let mut b = B::new("foc_wrong", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let hb = b.add("el_hbridge", "HB", 200.0, 100.0, &[]);
    let im = b.add("el_induction", "IM", 400.0, 100.0, &[]);
    let foc = b.add("el_foc", "F", 200.0, 300.0, &[]);
    b.con(v, "n", g, "p");
    b.con(v, "p", hb, "dcp");
    b.con(hb, "dcn", g, "p");
    b.con(foc, "cmd", hb, "cmd");
    b.con(foc, "meas", im, "sense");
    expect(
        "foc cmd on H-bridge",
        &b.p,
        true,
        "the cmd interface must be wired to the cmd interface of a Three-Phase Inverter",
    );
    expect(
        "foc meas on induction machine",
        &b.p,
        true,
        "the meas interface must be wired to the sense interface of a PMSM",
    );

    // correctly wired single controller: no controller wiring error
    let mut b = B::new("foc_ok", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let inv = b.add("el_inverter3", "I", 200.0, 100.0, &[]);
    let m = b.add("el_pmsm", "M", 400.0, 100.0, &[]);
    let foc = b.add("el_foc", "F", 200.0, 300.0, &[]);
    b.con(v, "n", g, "p");
    dc_link(&mut b, g, v, inv);
    phases(&mut b, inv, m);
    b.con(foc, "cmd", inv, "cmd");
    b.con(foc, "meas", m, "sense");
    for needle in [
        "the cmd interface must be wired",
        "the meas interface must be wired",
        "several converters",
        "several machines",
        "more than one controller",
    ] {
        absent("valid FOC wiring", &b.p, needle);
    }

    // one controller on two inverters and two machines
    let mut b = B::new("foc_many", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let i1 = b.add("el_inverter3", "I1", 200.0, 50.0, &[]);
    let i2 = b.add("el_inverter3", "I2", 200.0, 250.0, &[]);
    let m1 = b.add("el_pmsm", "M1", 400.0, 50.0, &[]);
    let m2 = b.add("el_pmsm", "M2", 400.0, 250.0, &[]);
    let foc = b.add("el_foc", "F", 200.0, 450.0, &[]);
    b.con(v, "n", g, "p");
    dc_link(&mut b, g, v, i1);
    dc_link(&mut b, g, v, i2);
    phases(&mut b, i1, m1);
    phases(&mut b, i2, m2);
    b.con(foc, "cmd", i1, "cmd");
    b.con(foc, "cmd", i2, "cmd");
    b.con(foc, "meas", m1, "sense");
    b.con(foc, "meas", m2, "sense");
    expect("cmd to two converters", &b.p, true, "the cmd interface is wired to several converters");
    expect("meas to two machines", &b.p, true, "the meas interface is wired to several machines");

    // two controllers on one converter
    let mut b = B::new("two_ctrl", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let inv = b.add("el_inverter3", "I", 200.0, 100.0, &[]);
    let m = b.add("el_pmsm", "M", 400.0, 100.0, &[]);
    let f1 = b.add("el_foc", "F1", 100.0, 300.0, &[]);
    let f2 = b.add("el_foc", "F2", 300.0, 300.0, &[]);
    b.con(v, "n", g, "p");
    dc_link(&mut b, g, v, inv);
    phases(&mut b, inv, m);
    b.con(f1, "cmd", inv, "cmd");
    b.con(f2, "cmd", inv, "cmd");
    b.con(f1, "meas", m, "sense");
    b.con(f2, "meas", m, "sense");
    expect("two controllers", &b.p, true, "more than one controller is wired to the cmd interface");

    // grid-side controllers: AFE phase sense pins a, b, c and DAB primary bridge
    let mut b = B::new("afe_dab", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let inv = b.add("el_inverter3", "I", 200.0, 100.0, &[]);
    let afe = b.add("el_afe_ctrl", "A", 200.0, 300.0, &[]);
    let hb = b.add("el_hbridge", "HB", 400.0, 100.0, &[]);
    let dab = b.add("el_dab_ctrl", "D", 400.0, 300.0, &[]);
    b.con(v, "n", g, "p");
    dc_link(&mut b, g, v, inv);
    b.con(afe, "cmd", inv, "cmd");
    b.con(v, "p", hb, "dcp");
    b.con(hb, "dcn", g, "p");
    b.con(dab, "cmd", hb, "cmd");
    expect("AFE without a, b, c", &b.p, true, "the grid voltage sense pins a, b, c must be connected");
    expect(
        "DAB without pri",
        &b.p,
        true,
        "the pri interface must be wired to the cmd interface of the primary H-Bridge",
    );
    // the sense pins wired literally to the three inverter phases
    for ph in ["a", "b", "c"] {
        b.con(afe, ph, inv, ph);
    }
    absent("AFE with a, b, c wired", &b.p, "the grid voltage sense pins a, b, c");

    // DAC fed by two ADCs
    let mut b = B::new("dac2", "");
    let a1 = b.add("el_adc", "A1", 0.0, 0.0, &[]);
    let a2 = b.add("el_adc", "A2", 0.0, 200.0, &[]);
    let d = b.add("el_dac", "D", 300.0, 100.0, &[]);
    b.con(a1, "sig_out", d, "sig_in");
    b.con(a2, "sig_out", d, "sig_in");
    expect("DAC sig_in from two ADCs", &b.p, true, "sig_in is wired to more than one signal driver");

    // shaft of a motor wired twice
    let mut b = B::new("shaft2", "");
    let m = b.add("el_dc_motor", "M", 0.0, 0.0, &[]);
    let s1 = b.add("shaft", "S1", 200.0, 0.0, &[]);
    let s2 = b.add("shaft", "S2", 200.0, 200.0, &[]);
    b.con(m, "shaft", s1, "shaft");
    absent("one shaft", &b.p, "the shaft interface is wired more than once");
    b.con(m, "shaft", s2, "shaft");
    expect("two shafts", &b.p, false, "the shaft interface is wired more than once");

    // study kinds that do not carry circuit machines
    expect(
        "PMSM in Static",
        &machine_with_shaft("el_pmsm", StudyKind::Static),
        false,
        "three-phase machines carry no current",
    );
    absent(
        "DC motor in Static",
        &machine_with_shaft("el_dc_motor", StudyKind::Static),
        "three-phase machines carry no current",
    );
    absent(
        "PMSM in Transient",
        &machine_with_shaft("el_pmsm", StudyKind::Transient),
        "three-phase machines carry no current",
    );
    for k in [StudyKind::Modal, StudyKind::Frequency] {
        expect(
            "PMSM in modal / frequency",
            &machine_with_shaft("el_pmsm", k),
            false,
            "take no part in modal and frequency-domain analyses",
        );
    }
    absent(
        "PMSM in Transient",
        &machine_with_shaft("el_pmsm", StudyKind::Transient),
        "take no part in modal and frequency-domain analyses",
    );
    let mut b = B::new("pure_modal", "");
    source_resistor(&mut b);
    expect(
        "pure circuit Modal",
        &study(b, StudyKind::Modal),
        true,
        "a modal analysis does not apply to a pure circuit",
    );

    // Run Setup: non-positive steps per switching period and tolerances
    let mut b = B::new("runsetup", "");
    source_resistor(&mut b);
    let mut p = b.p;
    p.study.circuit.sw_points = 0.5;
    p.study.circuit.reltol = 0.0;
    expect("sw_points < 1", &p, true, "steps per switching period must be at least 1");
    expect("reltol = 0", &p, true, "the circuit tolerances must be positive");
    p.study.circuit.sw_points = 20.0;
    p.study.circuit.reltol = 1e-3;
    absent("valid Run Setup", &p, "steps per switching period must be at least 1");
    absent("valid Run Setup", &p, "the circuit tolerances must be positive");

    // integration method against the circuit content
    let mut b = B::new("trap", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let q = b.add("el_igbt", "Q", 200.0, 100.0, &[]);
    let pwm = b.add("el_pwm", "P", 200.0, 300.0, &[]);
    let l = b.add("el_inductor", "L", 400.0, 100.0, &[]);
    let c = b.add("el_capacitor", "C", 600.0, 100.0, &[]);
    b.con(v, "p", q, "c");
    b.con(v, "n", g, "p");
    b.con(pwm, "p", q, "g");
    b.con(pwm, "n", g, "p");
    b.con(q, "e", l, "p");
    b.con(l, "n", c, "p");
    b.con(c, "n", g, "p");
    let mut p = b.p;
    p.study.circuit.method = omp::model::CircuitMethod::Trapezoidal;
    p.study.circuit.locate_events = false;
    expect("trapezoidal with switching", &p, false, "Trapezoidal integration is A-stable but not L-stable");
    expect("event location off", &p, false, "'Locate switching events' is off");
    p.study.circuit.method = omp::model::CircuitMethod::TrBdf2;
    p.study.circuit.locate_events = true;
    absent("TR-BDF2", &p, "not L-stable");
    absent("events located", &p, "'Locate switching events' is off");

    let mut b = B::new("be", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let l = b.add("el_inductor", "L", 200.0, 100.0, &[]);
    let c = b.add("el_capacitor", "C", 400.0, 100.0, &[]);
    b.con(v, "p", l, "p");
    b.con(l, "n", c, "p");
    b.con(c, "n", g, "p");
    b.con(v, "n", g, "p");
    let mut p = b.p;
    p.study.circuit.method = omp::model::CircuitMethod::BackwardEuler;
    expect("Backward Euler with LC", &p, false, "Backward Euler is first-order");
    p.study.circuit.method = omp::model::CircuitMethod::TrBdf2;
    absent("TR-BDF2 with LC", &p, "Backward Euler is first-order");

    // fixed circuit step against the source frequencies
    let mut b = B::new("fixed_sine", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[("wave", ch("Sine")), ("amp", n(1.0)), ("freq", n(1000.0))]);
    let r = b.add("el_resistor", "R", 200.0, 100.0, &[]);
    b.con(v, "p", r, "p");
    b.con(r, "n", g, "p");
    b.con(v, "n", g, "p");
    let mut p = b.p;
    p.study.circuit.adaptive = false;
    p.study.circuit.step = 2e-4;
    expect("5 steps per sine cycle", &p, false, "resolves only 5.0 steps per 1000 Hz sine cycle");
    p.study.circuit.step = 0.0;
    absent("automatic step", &p, "resolves only");
    let mut b = B::new("fixed_pwm", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let pwm = b.add("el_pwm", "P", 0.0, 100.0, &[("fsw", n(20000.0))]);
    let r = b.add("el_resistor", "R", 200.0, 100.0, &[]);
    b.con(pwm, "p", r, "p");
    b.con(r, "n", g, "p");
    b.con(pwm, "n", g, "p");
    let mut p = b.p;
    p.study.circuit.adaptive = false;
    p.study.circuit.step = 1e-5;
    expect("5 steps per switching period", &p, false, "resolves only 5.0 steps per 20000 Hz switching period");

    // non-physical parameters
    let mut b = B::new("params", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let l = b.add("el_inductor", "L", 200.0, 100.0, &[("l", n(-1.0))]);
    let c = b.add("el_capacitor", "C", 400.0, 100.0, &[("c", n(0.0))]);
    let k = b.add("el_coupled_inductors", "K", 200.0, 300.0, &[("k", n(1.2))]);
    b.con(v, "p", l, "p");
    b.con(l, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(c, "p", g, "p");
    b.con(c, "n", g, "p");
    for pin in ["p1", "n1", "p2", "n2"] {
        b.con(k, pin, g, "p");
    }
    expect("negative inductance", &b.p, true, "the inductance must be positive");
    expect("zero capacitance", &b.p, true, "the capacitance must be positive");
    expect("coupling above 1", &b.p, true, "the coupling factor must be in [0, 1)");

    // open IGBT gate; series current sources; heat interface on a mass and a self-heating device
    let mut b = B::new("gate_open", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let v = b.add("el_vsource", "V", 0.0, 100.0, &[]);
    let q = b.add("el_igbt", "Q", 200.0, 100.0, &[]);
    let r = b.add("el_resistor", "R", 400.0, 100.0, &[]);
    let pwm = b.add("el_pwm", "P", 200.0, 300.0, &[]);
    b.con(v, "p", q, "c");
    b.con(v, "n", g, "p");
    b.con(q, "e", r, "p");
    b.con(r, "n", g, "p");
    expect("IGBT gate open", &b.p, true, "pin 'g' is not connected");
    b.con(pwm, "p", q, "g");
    b.con(pwm, "n", q, "e");
    absent("IGBT gate wired", &b.p, "pin 'g' is not connected");

    let mut b = B::new("isrc", "");
    let g = b.add("el_ground", "G", 0.0, 0.0, &[]);
    let i1 = b.add("el_isource", "I1", 100.0, 0.0, &[]);
    let i2 = b.add("el_isource", "I2", 300.0, 0.0, &[]);
    let r = b.add("el_resistor", "R", 500.0, 0.0, &[]);
    b.con(i1, "n", g, "p");
    b.con(i1, "p", i2, "n");
    b.con(i2, "p", r, "p");
    b.con(r, "n", g, "p");
    expect("series current sources", &b.p, true, "only through current sources");

    let mut b = B::new("heat2", "");
    let (_, _, r) = source_resistor(&mut b);
    b.p.set(r, "thermal", Value::Bool(true));
    b.p.set(r, "c_th", n(10.0));
    let mass = b.add("th_mass", "Mass", 200.0, 300.0, &[]);
    absent("heat interface open", &b.p, "added to the node on top of that mass");
    b.con(r, "heat", mass, "node");
    expect("self-heating resistor on a thermal mass", &b.p, false, "added to the node on top of that mass");

    // pins that the circuit examples must wire (every pin of every component is connected, no error)
    for id in [
        "el_adc_dac_bit_bus_round_trip",
        "el_logic_cell_supply_die_heat",
        "el_igbt_inductor_heatsink_chopper",
        "el_pnp_pmos_opamp_stage_heat",
        "el_saturable_inductor_flux_current_heat",
    ] {
        let p = demo_id(id);
        absent(id, &p, "is not connected");
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{id}: model check errors {errs:?}");
    }
}
