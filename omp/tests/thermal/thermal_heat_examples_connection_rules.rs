//! Heat examples and the connection rules of heat interfaces. The examples `th_resistor_heatsink` and
//! `th_fe_heatsink_plate` pass the model check; the lumped heat sink example settles near 48.7 °C at the heat sink
//! (±1.5 K) and 59.3 °C at the resistor (±1.5 K), at about 105 W, and the air cooling plus radiation heat flows
//! carry the resistor power (2 %). A heat interface wires to a painted area of a thermal FE part,
//! but not of an elastic one (the model check then names "multiphysics thermal"), and a heat interface never wires to
//! a mechanical interface of a rigid body.

use crate::common::*;
use omp::validate::check_connection;

#[test]
fn thermal_heat_examples_connection_rules() {
    for id in ["th_resistor_heatsink", "th_fe_heatsink_plate"] {
        let p = demo_id(id);
        assert!(validation_errors(&p).is_empty(), "{id}: {:?}", validation_errors(&p));
    }
    // lumped heat sink: settles to exact steady state 48.72 °C heat sink, 59.28 °C resistor, ≈ 105.5 W
    let r = run(&demo_id("th_resistor_heatsink"), 0);
    let ths = last(&r, "HeatSink", "temperature (°C)");
    assert!((ths - 48.72).abs() < 0.3, "heat sink {ths} °C");
    let tr = last(&r, "PowerResistor", "temperature");
    assert!((tr - 59.28).abs() < 0.3, "resistor {tr} °C");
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
    assert!(validation_errors(&p).iter().any(|e| e.contains("multiphysics thermal")), "{:?}", validation_errors(&p));
    // a heat interface never wires to a mechanical interface of a rigid body
    let mut b = B::new("x", "");
    let body = b.add("body", "Box", 0.0, 0.0, &[]);
    let m = b.add("th_mass", "M", 100.0, 0.0, &[]);
    let p = b.p;
    assert!(check_connection(&p, &omp::model::InterfaceRef { comp: m, interface: "node".into() }, &omp::model::InterfaceRef { comp: body, interface: "frame".into() }).is_err());
}
