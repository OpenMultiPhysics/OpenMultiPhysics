#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Once-through water loop in a Static study: a supply boundary at 300 K, a pump, a 2 m pipe, a cold plate (bench conductance 200 W/K at 10 L/min,
/// UA proportional to flow^0.8, three liquid cells) and a return boundary. The plate sits on a 3000 J/K thermal node that a 3 kW source heats.
/// Steady state: the liquid carries the heat away, Q + dissipation = m_dot c_p (T_out - T_in), and the node settles at the inlet temperature plus the
/// wall-to-liquid resistance times Q, T_node = T_in + Q / (m_dot c_p (1 - a^N)) with a = m_dot c_p / (m_dot c_p + G / N) for N well-mixed cells in series.
pub fn build() -> Project {
    let mut b = B::new(
        "Static cooling loop - pump, pipe and cold plate on a heated thermal node",
        concat!(
            "A water supply at 1 bar and 300 K feeds a pump (3000 rpm, 10 m shut-off head, 30 L/min free delivery) that pushes the liquid through a 2 m pipe and a cold plate ",
            "(bench conductance UA = 200 W/K at 10 L/min with UA ~ flow^0.8, 20 kPa at 10 L/min, three liquid cells) into a return reservoir. The plate wall is a 3000 J/K thermal node heated by a 3 kW source. ",
            "The study is Static: the steady liquid network is iterated against the wall temperature of the thermal network until the plate temperature stops changing.\n",
            "Analytic check: at steady state the heat of the source, plus the pressure-drop dissipation of the plate (dp Q), leaves with the liquid, Q = m_dot c_p (T_out - T_in) with c_p = 4180 J/(kg K), ",
            "about 2.3 K for a flow of about 18 L/min. The node temperature is T_in + Q / (m_dot c_p (1 - a^3)) with a = m_dot c_p / (m_dot c_p + G/3) for three well-mixed cells in series with the total wall conductance G of the plate ",
            "(G = 200 W/K x (flow / 10 L/min)^0.8), about 11 K above the inlet. A Transient run of the same model with a long end time reaches the same node temperature.",
        ),
    );
    let supply = b.add("hyd_ambient", "Supply", 0.0, 0.0, &[("fluid", ch("Water")), ("p", fc(1.0)), ("T", fc(300.0))]);
    let pump = b.add("hyd_pump", "Pump", 200.0, 0.0, &[("speed", fc(3000.0)), ("n_rated", n(3000.0)), ("h0", n(10.0)), ("q_max", n(30.0)), ("q_bep", n(15.0)), ("eta_peak", n(0.6))]);
    let pipe = b.add("hyd_pipe", "Pipe", 400.0, 0.0, &[("len", n(2.0)), ("d", n(20.0))]);
    let plate = b.add(
        "hyd_cold_plate",
        "ColdPlate",
        600.0,
        0.0,
        &[("mode", ch("Bench (rated conductance)")), ("ua", n(200.0)), ("expn", n(0.8)), ("q_rated", n(10.0)), ("dp_rated", n(20.0)), ("nseg", i(3)), ("T0", n(300.0))],
    );
    let ret = b.add("hyd_ambient", "Return", 800.0, 0.0, &[("fluid", ch("Water")), ("p", fc(1.0)), ("T", fc(300.0))]);
    let node = b.add("th_mass", "Module", 600.0, 200.0, &[("c", n(3000.0)), ("T0", n(300.0))]);
    let heat = b.add("th_heat_source", "Dissipation", 400.0, 200.0, &[("P", fc(3000.0))]);
    b.con(supply, "node", pump, "in");
    b.con(pump, "out", pipe, "in");
    b.con(pipe, "out", plate, "in");
    b.con(plate, "out", ret, "node");
    b.con(plate, "heat", node, "node");
    b.con(heat, "node", node, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0; 3];
    b.p
}
