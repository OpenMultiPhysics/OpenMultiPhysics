//! Core infrastructure validation:
//!   1. Subassembly layout preservation (`Flattener::scope`): flattening multiple `cmos_inv`
//!      instances placed at distinct map coordinates offsets inner component positions (`MN`, `MP`)
//!      around their respective instance coordinates without overlapping on top of each other.
//!   2. Clean-room `omp-device/v1` `import_device_json`: parses Switch, LogicMos, and Bjt JSON
//!      payloads and runs an `el_nmos` whose `device_json` overrides its preset parameters.
//!   3. `MIN_CIRCUIT_STEP` (`1e-15 s`) validation decoupling: pure electrical models accept
//!      `dt = out_dt = circuit.step = 1e-15 s` and reject `5e-16 s`, while mixed mechanical+circuit
//!      models still require `study.dt >= MIN_TIME_STEP = 1e-8 s` and allow `circuit.step = 1e-15 s`.

use crate::common::*;
use omp::circuit::devices::{ImportedDevice, SwitchKind, import_device_json};
use omp::circuit::stdcells::ensure_stdcell;
use omp::model::{MIN_CIRCUIT_STEP, MIN_TIME_STEP};

#[test]
fn subassembly_layout_device_json_and_min_circuit_step() {
    // 1. Subassembly Flattener::scope layout preservation
    let mut b = B::new("cmos_layout", "");
    ensure_stdcell(&mut b.p, "cmos_inv").unwrap();
    let vdd = b.add("el_vsource", "Vdd", 0.0, 0.0, &[("dc", n(1.8))]);
    let vin = b.add("el_vsource", "Vin", 0.0, 200.0, &[("dc", n(0.9))]);
    let inv1 = omp::subassembly::add_instance(&mut b.p, "cmos_inv", [200.0, 200.0], Some("Inv1")).unwrap();
    let inv2 = omp::subassembly::add_instance(&mut b.p, "cmos_inv", [600.0, 200.0], Some("Inv2")).unwrap();
    let gnd = b.add("el_ground", "GND", 400.0, 400.0, &[]);
    b.con(vdd, "n", gnd, "p");
    b.con(vin, "n", gnd, "p");
    b.con(vdd, "p", inv1, "vdd");
    b.con(vdd, "p", inv2, "vdd");
    b.con(gnd, "p", inv1, "vss");
    b.con(gnd, "p", inv2, "vss");
    b.con(vin, "p", inv1, "in");
    b.con(inv1, "out", inv2, "in");

    let flat = omp::subassembly::flatten(&b.p).expect("flatten");
    let pos_of = |name: &str| {
        flat.project
            .components
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("missing flattened component {name}"))
            .pos
    };
    let p1_mn = pos_of("Inv1/MN");
    let p1_mp = pos_of("Inv1/MP");
    let p2_mn = pos_of("Inv2/MN");
    let p2_mp = pos_of("Inv2/MP");
    assert!((p2_mn[0] - p1_mn[0] - 400.0).abs() < 1e-3, "Inv1/MN={p1_mn:?} vs Inv2/MN={p2_mn:?}");
    assert!((p2_mp[0] - p1_mp[0] - 400.0).abs() < 1e-3, "Inv1/MP={p1_mp:?} vs Inv2/MP={p2_mp:?}");
    assert!((p1_mp[1] - p1_mn[1]).abs() > 20.0, "MN and MP must not overlap inside Inv1");

    // 2. Clean-room omp-device/v1 import_device_json + end-to-end el_nmos device_json override
    let sw_json = r#"{
        "schema": "omp-device/v1",
        "name": "CleanRoom SiC FET",
        "kind": "mosfet",
        "v_max": 1200.0,
        "i_nom": 30.0,
        "v_th": 4.0,
        "conduction_points": [[0.0, 0.0], [20.0, 0.8]]
    }"#;
    let ImportedDevice::Switch { spec: sw_spec, .. } = import_device_json(sw_json).unwrap() else {
        panic!("expected Switch");
    };
    assert_eq!(sw_spec.kind, SwitchKind::Mosfet);
    assert!((sw_spec.r_on - 0.04).abs() < 1e-6);

    let bjt_json = r#"{ "schema": "omp-device/v1", "name": "TestNPN", "kind": "npn", "bf": 220.0, "vaf": 90.0 }"#;
    let ImportedDevice::Bjt { spec: bjt_spec, .. } = import_device_json(bjt_json).unwrap() else {
        panic!("expected Bjt");
    };
    assert!((bjt_spec.bf - 220.0).abs() < 1e-9);

    let mos_json = r#"{
        "schema": "omp-device/v1",
        "name": "CustomNMOS",
        "kind": "nmos",
        "w": 10e-6,
        "l": 1e-6,
        "tox": 4e-9,
        "vth0": 0.4,
        "mu0": 0.06,
        "gamma": 0.0,
        "theta": 0.0,
        "dibl": 0.0,
        "vsat": 1e12,
        "lambda": 0.0
    }"#;
    let mut bd = B::new("device_json_run", "");
    let vds = bd.add("el_vsource", "Vds", 200.0, 0.0, &[("dc", n(1.5))]);
    let vgs = bd.add("el_vsource", "Vgs", 0.0, 100.0, &[("dc", n(1.4))]);
    let m = bd.add("el_nmos", "M1", 100.0, 60.0, &[("device_json", Value::Text(mos_json.into()))]);
    let gd = bd.add("el_ground", "GND", 100.0, 180.0, &[]);
    bd.con(vds, "p", m, "d");
    bd.con(vgs, "p", m, "g");
    bd.con(m, "s", gd, "p");
    bd.con(m, "b", gd, "p");
    bd.con(vds, "n", gd, "p");
    bd.con(vgs, "n", gd, "p");
    let mut pd = bd.p;
    pd.study.kind = StudyKind::Static;
    let rd = run(&pd, 0);
    // Expected saturation I_D = 0.5 * 0.06 * (3.9*8.854e-12/4e-9) * 10 * (1.4 - 0.4)^2 = 2.5898 mA
    let cox = 3.9 * 8.854_187_817e-12 / 4.0e-9;
    let id_expected = 0.5 * 0.06 * cox * 10.0 * (1.4 - 0.4_f64).powi(2);
    measure("mos_sat_ids", last(&rd, "M1", "Ids"), id_expected);
    // square law without channel-length modulation is exact in the model: observed 6e-10 relative (the vacuum
    // permittivity constant above is rounded); 1e-8 allows for the Newton tolerance of the static solve
    assert!(rel(last(&rd, "M1", "Ids"), id_expected) < 1e-8);

    // 3. MIN_CIRCUIT_STEP (1e-15 s) validation decoupling
    assert_eq!(MIN_CIRCUIT_STEP, 1e-15);
    assert_eq!(MIN_TIME_STEP, 1e-8);

    // Pure circuit accepts 1e-15 s and rejects 5e-16 s
    let mut pc = demo_id("el_rc_step");
    pc.study.kind = StudyKind::Transient;
    pc.study.dt = 1e-15;
    pc.study.out_dt = 1e-15;
    pc.study.circuit.step = 1e-15;
    assert!(validation_errors(&pc).is_empty(), "{:?}", validation_errors(&pc));

    pc.study.dt = 5e-16;
    assert!(validation_errors(&pc).iter().any(|e| e.contains("time step")));
    pc.study.dt = 1e-15;
    pc.study.circuit.step = 5e-16;
    assert!(validation_errors(&pc).iter().any(|e| e.contains("circuit time step")));

    // Mechanical + circuit model still enforces MIN_TIME_STEP (1e-8 s) on study.dt while allowing 1e-15 s on circuit.step
    let mut pm = demo_id("el_dc_motor_arm");
    pm.study.kind = StudyKind::Transient;
    pm.study.dt = 1e-9;
    pm.study.circuit.step = 1e-15;
    assert!(validation_errors(&pm).iter().any(|e| e.contains("time step")));
    pm.study.dt = 1e-8;
    assert!(validation_errors(&pm).iter().all(|e| !e.contains("time step") && !e.contains("circuit time step")));
}
