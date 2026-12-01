//! Lumped heat transfer network (th_* components): analytic steady states and time constants,
//! energy conservation, circuit losses on heat interfaces and the coupling to painted FE surfaces.

mod common;
use common::*;
use omp::validate::{check_connection, validate};

fn errors(p: &Project) -> Vec<String> {
    validate(p).into_iter().filter(|i| i.error).map(|i| i.text(p)).collect()
}

/// Source P → node with capacity C → resistance R → fixed temperature T_a.
fn rc(p_w: f64, c: f64, r: f64, ta: f64, kind: StudyKind) -> Project {
    let mut b = B::new("rc", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(FnSpec::Const { v: p_w }))]);
    let m = b.add("th_mass", "M", 150.0, 0.0, &[("c", n(c)), ("T0", n(ta))]);
    let k = b.add("th_conduction", "R", 300.0, 0.0, &[("r", n(r))]);
    let a = b.add("th_temperature", "Amb", 450.0, 0.0, &[("T", f(FnSpec::Const { v: ta }))]);
    b.con(q, "node", m, "node");
    b.con(k, "a", m, "node");
    b.con(k, "b", a, "node");
    let mut p = b.p;
    p.study.kind = kind;
    p.study.t_end = 10.0 * r * c;
    p.study.dt = r * c / 200.0;
    p.study.out_dt = r * c / 20.0;
    p
}

#[test]
fn rc_network_time_constant_and_steady_state() {
    let (pw, c, r, ta) = (10.0, 50.0, 2.0, 300.0);
    let p = rc(pw, c, r, ta, StudyKind::Transient);
    assert!(errors(&p).is_empty(), "{:?}", errors(&p));
    let res = run(&p, 0);
    let t = channel(&res, "M", "temperature");
    let tau = r * c;
    let k = res.time.iter().position(|x| *x >= tau - 1e-9).unwrap();
    let exact = ta + pw * r * (1.0 - (-res.time[k] / tau).exp());
    assert!((t[k] - exact).abs() < 0.01 * pw * r, "T(τ) = {} vs {exact}", t[k]);
    assert!((t.last().unwrap() - (ta + pw * r)).abs() < 0.01, "{}", t.last().unwrap());
    // the path carries the source power at steady state, the fixed temperature absorbs it
    assert!(rel(last(&res, "R", "heat flow"), pw) < 1e-3);
    assert!(rel(last(&res, "Amb", "heat flow out"), pw) < 1e-3);
    // static study: steady state directly
    let s = run(&rc(pw, c, r, ta, StudyKind::Static), 0);
    assert!((last(&s, "M", "temperature") - (ta + pw * r)).abs() < 1e-6);
}

#[test]
fn radiation_and_convection_steady_state() {
    // P = h·A·(T − T_f) + ε·σ·A·(T⁴ − T_env⁴), both open ends at 290 K
    let (pw, h, eps, area, tinf) = (40.0, 10.0, 0.8, 0.05, 290.0);
    let mut b = B::new("rad", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[("P", f(FnSpec::Const { v: pw }))]);
    let cv = b.add("th_convection", "Conv", 150.0, 0.0, &[("h", n(h)), ("area", n(area)), ("Tf", f(FnSpec::Const { v: tinf }))]);
    let rd = b.add("th_radiation", "Rad", 150.0, 100.0, &[("emissivity", n(eps)), ("area", n(area)), ("Tenv", f(FnSpec::Const { v: tinf }))]);
    b.con(cv, "surface", q, "node");
    b.con(rd, "surface", q, "node");
    let mut p = b.p;
    p.study.kind = StudyKind::Static;
    let r = run(&p, 0);
    let t = last(&r, "Q", "temperature");
    let sigma = 5.670374419e-8;
    let balance = h * area * (t - tinf) + eps * sigma * area * (t.powi(4) - tinf.powi(4));
    assert!(rel(balance, pw) < 1e-6, "T = {t}: {balance} W");
    assert!(rel(last(&r, "Conv", "heat flow") + last(&r, "Rad", "heat flow"), pw) < 1e-6);
}

#[test]
fn isolated_masses_conserve_energy() {
    let mut b = B::new("two", "");
    let m1 = b.add("th_mass", "Hot", 0.0, 0.0, &[("c", n(100.0)), ("T0", n(400.0))]);
    let m2 = b.add("th_mass", "Cold", 300.0, 0.0, &[("c", n(300.0)), ("T0", n(300.0))]);
    let k = b.add("th_conduction", "Bar", 150.0, 0.0, &[("mode", ch("Geometry (k·A / L)")), ("k", n(200.0)), ("area", n(1e-4)), ("length", n(0.1))]);
    b.con(k, "a", m1, "node");
    b.con(k, "b", m2, "node");
    let mut p = b.p;
    // G = 0.2 W/K, τ = C1·C2/((C1 + C2)·G) = 375 s
    p.study.t_end = 4000.0;
    p.study.dt = 1.0;
    p.study.out_dt = 10.0;
    let r = run(&p, 0);
    let (t1, t2) = (last(&r, "Hot", "temperature"), last(&r, "Cold", "temperature"));
    let mix = (100.0 * 400.0 + 300.0 * 300.0) / 400.0;
    assert!((t1 - mix).abs() < 0.05 && (t2 - mix).abs() < 0.05, "{t1} {t2} vs {mix}");
}

#[test]
fn circuit_losses_flow_into_the_network() {
    // 10 V on 10 Ω: 10 W through 1 K/W to 300 K → 310 K at the resistor
    let mut b = B::new("rnet", "");
    let v = b.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(10.0))]);
    let r = b.add("el_resistor", "R1", 150.0, 0.0, &[("r", n(10.0))]);
    let g = b.add("el_ground", "GND", 75.0, 100.0, &[]);
    let m = b.add("th_mass", "Case", 150.0, 200.0, &[("c", n(20.0)), ("T0", n(300.0))]);
    let k = b.add("th_conduction", "Rth", 300.0, 200.0, &[("r", n(1.0))]);
    let a = b.add("th_temperature", "Amb", 450.0, 200.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    b.con(v, "p", r, "p");
    b.con(r, "n", g, "p");
    b.con(v, "n", g, "p");
    b.con(r, "heat", m, "node");
    b.con(k, "a", m, "node");
    b.con(k, "b", a, "node");
    let mut p = b.p;
    p.study.t_end = 400.0;
    p.study.dt = 0.1;
    p.study.out_dt = 1.0;
    assert!(errors(&p).is_empty(), "{:?}", errors(&p));
    let res = run(&p, 0);
    assert!((last(&res, "Case", "temperature") - 310.0).abs() < 0.05);
    assert!((last(&res, "R1", "temperature") - (310.0 - 273.15)).abs() < 0.05);
    assert!(rel(last(&res, "Rth", "heat flow"), 10.0) < 2e-3);
}

#[test]
fn heat_examples_and_fe_connection_rules() {
    for id in ["th_resistor_heatsink", "th_fe_heatsink_plate"] {
        let p = demo_id(id);
        assert!(errors(&p).is_empty(), "{id}: {:?}", errors(&p));
    }
    // lumped heat sink: settles near 49 °C heat sink, 59 °C resistor, ≈ 105 W
    let r = run(&demo_id("th_resistor_heatsink"), 0);
    let ths = last(&r, "HeatSink", "temperature (°C)");
    assert!((ths - 48.7).abs() < 1.5, "heat sink {ths} °C");
    assert!((last(&r, "PowerResistor", "temperature") - 59.3).abs() < 1.5);
    let q = last(&r, "AirCooling", "heat flow") + last(&r, "Radiation", "heat flow");
    assert!(rel(q, last(&r, "PowerResistor", "power")) < 0.02, "{q}");
    // a heat interface wires to a painted area of a thermal FE part, but not of an elastic one
    let mut p = demo_id("th_fe_heatsink_plate");
    let plate = p.components.iter().find(|c| c.name == "Plate").unwrap().id;
    let mut b = B { p: p.clone() };
    let extra = b.add("th_convection", "Extra", 0.0, 0.0, &[]);
    p = b.p;
    let pa = omp::model::InterfaceRef { comp: extra, interface: "surface".into() };
    let pb = omp::model::InterfaceRef { comp: plate, interface: "top".into() };
    assert!(check_connection(&p, &pa, &pb).is_ok(), "{:?}", check_connection(&p, &pa, &pb));
    p.comp_mut(plate).unwrap().params.insert("physics".into(), ch("Elastic (corotational / ANCF)"));
    assert!(errors(&p).iter().any(|e| e.contains("multiphysics thermal")), "{:?}", errors(&p));
    // a heat interface never wires to a mechanical interface of a rigid body
    let mut b = B::new("x", "");
    let body = b.add("body", "Box", 0.0, 0.0, &[]);
    let m = b.add("th_mass", "M", 100.0, 0.0, &[]);
    let p = b.p;
    assert!(check_connection(&p, &omp::model::InterfaceRef { comp: m, interface: "node".into() }, &omp::model::InterfaceRef { comp: body, interface: "frame".into() }).is_err());
}

#[test]
fn fe_plate_heated_by_a_resistor() {
    let r = run(&demo_id("th_fe_heatsink_plate"), 0);
    // the pad carries the resistor losses into the plate (the resistor node has little heat capacity)
    let pad = last(&r, "ThermalPad", "heat flow");
    let pw = last(&r, "Resistor", "power");
    assert!(rel(pad, pw) < 0.05, "pad {pad} W vs {pw} W");
    // the plate heats up and loses heat from its top face by convection and radiation
    let top = last(&r, "AirCooling", "surface temperature");
    assert!(top > 293.15 + 15.0, "top {top} K");
    assert!(last(&r, "AirCooling", "heat flow") > 0.0 && last(&r, "Radiation", "heat flow") > 0.0);
    // the resistor is hotter than the pad surface, which is hotter than the top face mean
    let t_pad = last(&r, "ThermalPad", "temperature b");
    assert!(last(&r, "ThermalPad", "temperature a") > t_pad && t_pad > top);
}

#[test]
fn coolant_flow_carries_heat_downstream() {
    // inlet at T_in → Coolant Flow → mass M (heated by P) → Coolant Flow (same flow) → drain:
    // the stream removes G·(T − T_in) with G = ṁ·c_p, so T_ss = T_in + P/G and τ = C/G
    let (pw, c, tin, lpm, rho, cp) = (600.0, 500.0, 300.0, 6.0, 850.0, 1900.0);
    let g = lpm / 60000.0 * rho * cp;
    let build = |kind: StudyKind| {
        let mut b = B::new("flow", "");
        let inlet = b.add("th_temperature", "Inlet", 0.0, 0.0, &[("T", f(FnSpec::Const { v: tin }))]);
        let fin = b.add("th_flow", "In", 150.0, 0.0, &[("q", n(lpm)), ("rho", n(rho)), ("cp", n(cp))]);
        let m = b.add("th_mass", "M", 300.0, 0.0, &[("c", n(c)), ("T0", n(tin))]);
        let q = b.add("th_heat_source", "Q", 300.0, 100.0, &[("P", f(FnSpec::Const { v: pw }))]);
        let fout = b.add("th_flow", "Out", 450.0, 0.0, &[("same_as", Value::Text("In".into()))]);
        let drain = b.add("th_temperature", "Drain", 600.0, 0.0, &[("T", f(FnSpec::Const { v: tin }))]);
        b.con(fin, "in", inlet, "node");
        b.con(fin, "out", m, "node");
        b.con(q, "node", m, "node");
        b.con(fout, "in", m, "node");
        b.con(fout, "out", drain, "node");
        let mut p = b.p;
        p.study.kind = kind;
        p.study.t_end = 10.0 * c / g;
        p.study.dt = c / g / 200.0;
        p.study.out_dt = c / g / 20.0;
        p
    };
    let p = build(StudyKind::Transient);
    assert!(errors(&p).is_empty(), "{:?}", errors(&p));
    let res = run(&p, 0);
    let t = channel(&res, "M", "temperature");
    let tau = c / g;
    let k = res.time.iter().position(|x| *x >= tau - 1e-9).unwrap();
    let exact = tin + pw / g * (1.0 - (-res.time[k] / tau).exp());
    assert!((t[k] - exact).abs() < 0.01 * pw / g, "T(τ) = {} vs {exact}", t[k]);
    assert!((t.last().unwrap() - (tin + pw / g)).abs() < 0.01, "{}", t.last().unwrap());
    assert!(rel(last(&res, "Out", "flow rate"), lpm) < 1e-9);
    let s = run(&build(StudyKind::Static), 0);
    assert!((last(&s, "M", "temperature") - (tin + pw / g)).abs() < 1e-6);
}
