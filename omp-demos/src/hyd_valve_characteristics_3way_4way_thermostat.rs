#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Four valve kinds with one shared choice parameter for the flow characteristic (linear, equal percentage, quick opening), all with Kvs = 5 m³/h between a 2 bar supply and a 1 bar drain.
pub fn build() -> Project {
    let mut b = B::new(
        "Control valve characteristics - 2-way, 3-way, 4-way valves and a wax thermostat",
        "A 2-way valve (stroke 0.5), a 3-way valve (stroke 0.25, both outlet branches to the drain), a 4-way valve (stroke 0.5, supply to port A and port B to the drain, a 10 mm orifice as the load between A and B) and a wax thermostat (supply at 55 °C, opening range 50-60 °C, so half open, radiator and bypass branches to the drain) share the case parameter 'char', the flow characteristic of the valve: linear Kv/Kvs = x, equal percentage Kv/Kvs = (50^x - 1)/49 (rangeability 50), quick opening Kv/Kvs = √x. Check (water at 20 °C, ρ = 998.2 kg/m³): the flow through an edge follows Q = Kv·√(Δp[bar]·1000/ρ) m³/h. 2-way valve, Δp = 1 bar, x = 0.5, Kvs = 5 m³/h: Kv = 2.50 / 0.62 / 3.54 m³/h, so 41.70 / 10.33 / 58.98 L/min for the linear / equal-percentage / quick-opening case. The 3-way valve at x = 0.25 sends (1 - x) through the common-to-a edge (x_a = 0.75) and x through the common-to-b edge (x_b = 0.25): linear 62.56 and 20.85 L/min (which sum to the full Kvs flow of 83.41 L/min), equal percentage 30.30 and 2.82 L/min, quick opening 72.23 and 41.70 L/min. The thermostat at half opening (55 °C water, ρ = 985.7 kg/m³) has equal radiator and bypass flows of 41.97 / 10.40 / 59.35 L/min each. In the 4-way valve the two valve edges (2.50 / 0.62 / 3.54 m³/h each) and the 10 mm orifice (Kv = 2.60 m³/h) are in series: 1/Kv² = 2/Kv_edge² + 1/2.60² gives Kv = 1.46 / 0.432 / 1.80 m³/h and 24.38 / 7.21 / 30.06 L/min for the three characteristics. The cases show how the characteristic sets valve authority: equal percentage is gentle near closed, quick opening is steep there.",
    );
    let c1 = b.add("hyd_ambient", "Supply", 118.0, 224.0, &[("p", fc(2.0)), ("T", fc(293.15))]);
    let c2 = b.add("hyd_valve_2way", "Valve2way", 290.0, 110.0, &[("kvs", n(5.0)), ("position", fc(0.5)), ("characteristic", Value::Param("char".into()))]);
    let c3 = b.add("hyd_valve_3way", "Valve3way", 290.0, 224.0, &[("kvs", n(5.0)), ("position", fc(0.25)), ("characteristic", Value::Param("char".into()))]);
    let c4 = b.add("hyd_valve_4way", "Valve4way", 290.0, 338.0, &[("kvs", n(5.0)), ("position", fc(0.5)), ("characteristic", Value::Param("char".into()))]);
    let c5 = b.add("hyd_orifice", "Load", 462.0, 338.0, &[("d", n(10.0)), ("cd", n(0.65))]);
    let c6 = b.add("hyd_ambient", "HotSupply", 806.0, 224.0, &[("p", fc(2.0)), ("T", fc(328.15))]);
    let c7 = b.add(
        "hyd_thermostat",
        "Thermostat",
        634.0,
        224.0,
        &[("T_open", n(323.15)), ("dT_full", n(10.0)), ("hyst", n(0.0)), ("tau_wax", n(2.0)), ("kvs", n(5.0)), ("characteristic", Value::Param("char".into()))],
    );
    let c8 = b.add("hyd_ambient", "Drain", 462.0, 224.0, &[("p", fc(1.0)), ("T", fc(293.15))]);
    b.con(c1, "node", c2, "in");
    b.con(c2, "out", c8, "node");
    b.con(c1, "node", c3, "common");
    b.con(c3, "a", c8, "node");
    b.con(c3, "b", c8, "node");
    b.con(c1, "node", c4, "p");
    b.con(c4, "t", c8, "node");
    b.con(c4, "a", c5, "in");
    b.con(c5, "out", c4, "b");
    b.con(c6, "node", c7, "common");
    b.con(c7, "rad", c8, "node");
    b.con(c7, "byp", c8, "node");
    b.p.cases.cases = ["Linear", "Equal percentage", "Quick opening"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "char".into(),
        description: "".into(),
        options: vec!["Linear", "Equal percentage", "Quick opening"].into_iter().map(String::from).collect(),
        values: vec!["Linear", "Equal percentage", "Quick opening"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 60.0;
    s.dt = 0.5;
    s.out_dt = 5.0;
    s.gravity = [0.0; 3];
    b.p
}
