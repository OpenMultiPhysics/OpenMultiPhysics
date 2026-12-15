#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, CaseParam, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A 2 kW module cooled through a cold plate by a closed water loop whose heat is rejected in a liquid-to-liquid heat exchanger; the exchanger arrangement (counter, parallel, cross flow) is the case parameter.
pub fn build() -> Project {
    let mut b = B::new(
        "Liquid cooling loop - tabulated pump curve, geometric cold plate and heat exchanger flow arrangements",
        "A 2 kW heat source warms a 20 kJ/K module. A cold plate takes the heat into a closed water loop (5 L tank, pump at 3000 rpm with a tabulated head curve 12 m at 0 and 0.5 m at 80 L/min, cold plate defined by its geometry: 10 channels of hydraulic diameter 3 mm and 0.12 m² wetted area, Nusselt correlation) and a liquid-to-liquid heat exchanger (UA = 1.2 kW/K, 1.5 bar / 15 °C coolant on the secondary side, secondary flow from the pressure drop) returns it to the tank. The exchanger flow arrangement is a case parameter: counter flow, parallel flow and cross flow with both fluids unmixed. Checks: (1) the pump operates where its table meets the loop resistance: 26.1 L/min at 10.2 m head, shaft power 78 W; (2) at the end of the 1200 s run the loop is at steady state, so the heat rejected in the exchanger equals the heater plus the pump shaft power: 2.08 kW; (3) the exchanger effectiveness ε = Q/(C_min·(T_hot,in - T_cold,in)) agrees with the ε-NTU relations for NTU = UA/C_min = 1.03 and C_r = C_min/C_max = 0.51: counter flow ε = (1 - e^(-NTU(1 - C_r)))/(1 - C_r·e^(-NTU(1 - C_r))) = 0.574, parallel flow ε = (1 - e^(-NTU(1 + C_r)))/(1 + C_r) = 0.524, cross flow both unmixed (series expansion of Kays and London) 0.554 (simulated 0.574 / 0.524 / 0.553). The module settles at 17.36 °C (counter flow), 17.55 °C (parallel flow): the better arrangement removes the heat at a smaller temperature difference.",
    );
    let c1 = b.add("hyd_tank", "Tank", 118.0, 275.0, &[("T0", n(293.15)), ("v_tank", n(5.0)), ("fluid", ch("Water"))]);
    let c2 = b.add(
        "hyd_pump",
        "Pump",
        290.0,
        335.0,
        &[
            ("speed", fc(3000.0)),
            ("curve", ch("Table (flow, head)")),
            ("table", f(FnSpec::Table { pts: vec![[0.0, 12.0], [20.0, 11.0], [40.0, 8.5], [60.0, 5.0], [80.0, 0.5]] })),
            ("eta_peak", n(0.6)),
            ("q_bep", n(35.0)),
        ],
    );
    let c3 = b.add(
        "hyd_cold_plate",
        "ColdPlate",
        462.0,
        335.0,
        &[("mode", ch("Geometry (Nusselt correlation)")), ("dh", n(3.0)), ("area", n(0.12)), ("n_ch", i(10)), ("q_rated", n(10.0)), ("dp_rated", n(15.0))],
    );
    let c4 = b.add(
        "hyd_hx",
        "HeatExchanger",
        462.0,
        218.0,
        &[
            ("secondary", ch("Liquid (in2 → out2)")),
            ("arrangement", Value::Param("arr".into())),
            ("ua", n(1200.0)),
            ("share", n(0.5)),
            ("q_rated", n(20.0)),
            ("dp_rated", n(10.0)),
            ("q_rated2", n(20.0)),
            ("dp_rated2", n(10.0)),
        ],
    );
    let c5 = b.add("hyd_junction", "Return", 290.0, 218.0, &[("vol", n(0.05))]);
    let c6 = b.add("th_mass", "Module", 634.0, 452.0, &[("c", n(20000.0)), ("T0", n(293.15))]);
    let c7 = b.add("th_heat_source", "Heater", 634.0, 338.0, &[("P", fc(2000.0))]);
    let c8 = b.add("hyd_ambient", "CoolantIn", 634.0, 110.0, &[("p", fc(1.5)), ("T", fc(288.15))]);
    let c9 = b.add("hyd_ambient", "CoolantOut", 634.0, 218.0, &[("p", fc(1.0)), ("T", fc(288.15))]);
    b.con(c1, "node", c2, "in");
    b.con(c2, "out", c3, "in");
    b.con(c3, "out", c4, "in");
    b.con(c4, "out", c5, "node");
    b.con(c5, "node", c1, "node");
    b.con(c3, "heat", c6, "node");
    b.con(c7, "node", c6, "node");
    b.con(c8, "node", c4, "in2");
    b.con(c4, "out2", c9, "node");
    b.p.cases.cases = ["Counter flow", "Parallel flow", "Cross flow"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "arr".into(),
        description: "".into(),
        options: vec!["Counter flow", "Parallel flow", "Cross flow (both unmixed)"].into_iter().map(String::from).collect(),
        values: vec!["Counter flow", "Parallel flow", "Cross flow (both unmixed)"].into_iter().map(String::from).collect(),
    }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1200.0;
    s.dt = 2.0;
    s.out_dt = 20.0;
    s.gravity = [0.0; 3];
    b.p
}
