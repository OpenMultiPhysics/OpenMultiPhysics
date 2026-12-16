//! Model checks of the lumped heat transfer network: coolant streams must leave every lumped volume they
//! enter (the upwind stream carries ṁ·c_p·T in kelvin, so an unbalanced node creates heat); a heated group of
//! nodes needs a heat sink in a Static study (thermal masses only store heat) and a sink or heat capacity in a
//! Transient one.

use crate::common::*;
use omp::validate::validate;

fn issues(p: &Project, error: bool) -> Vec<String> {
    validate(p).into_iter().filter(|i| i.error == error).map(|i| i.text(p)).collect()
}

#[test]
fn coolant_mass_balance_and_static_heat_sinks() {
    // a stream from a supply node into a volume that has no outlet
    let mut b = B::new("x", "");
    let sup = b.add("th_temperature", "Supply", 0.0, 0.0, &[]);
    let vol = b.add("th_mass", "Volume", 0.0, 0.0, &[]);
    let fl = b.add("th_flow", "Pump", 0.0, 0.0, &[]);
    b.con(fl, "in", sup, "node");
    b.con(fl, "out", vol, "node");
    b.p.study.kind = StudyKind::Transient;
    assert!(issues(&b.p, true).iter().any(|e| e.contains("mass balance")), "{:?}", issues(&b.p, true));
    // an outlet stream back to the supply closes the balance
    let back = b.add("th_flow", "Return", 0.0, 0.0, &[("same_as", Value::Text("Pump".into()))]);
    b.con(back, "in", vol, "node");
    b.con(back, "out", sup, "node");
    assert!(!issues(&b.p, true).iter().any(|e| e.contains("mass balance")), "{:?}", issues(&b.p, true));
    // a return stream with its own pump: warned
    b.p.set(back, "same_as", Value::Text(String::new()));
    assert!(issues(&b.p, false).iter().any(|e| e.contains("different pumps")));
    // heat source on a thermal mass only: Static has no steady state, Transient is fine (adiabatic heating)
    let mut b = B::new("x", "");
    let m = b.add("th_mass", "Mass", 0.0, 0.0, &[]);
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[]);
    b.con(q, "node", m, "node");
    b.p.study.kind = StudyKind::Static;
    assert!(issues(&b.p, true).iter().any(|e| e.contains("no heat sink")), "{:?}", issues(&b.p, true));
    b.p.study.kind = StudyKind::Transient;
    assert!(issues(&b.p, true).is_empty(), "{:?}", issues(&b.p, true));
    // with a convection to open air the static problem is well posed
    let cv = b.add("th_convection", "Air", 0.0, 0.0, &[]);
    b.con(cv, "surface", m, "node");
    b.p.study.kind = StudyKind::Static;
    assert!(issues(&b.p, true).is_empty(), "{:?}", issues(&b.p, true));
    // heat source on a node with a conduction to another bare node: neither sink nor capacity in Transient
    let mut b = B::new("x", "");
    let q = b.add("th_heat_source", "Q", 0.0, 0.0, &[]);
    let k = b.add("th_conduction", "K", 0.0, 0.0, &[]);
    let k2 = b.add("th_conduction", "K2", 0.0, 0.0, &[]);
    b.con(q, "node", k, "a");
    b.con(k, "b", k2, "a");
    b.con(k2, "b", q, "node");
    b.p.study.kind = StudyKind::Transient;
    assert!(
        issues(&b.p, false).iter().any(|e| e.contains("neither a heat sink nor any heat capacity")),
        "{:?}",
        issues(&b.p, false)
    );
}
