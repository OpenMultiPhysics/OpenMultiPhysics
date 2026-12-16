//! Model checks on the topology of circuits (explicit branch pairs per component):
//! * an isolated transformer secondary is not bridged to the primary: without a ground on the secondary the check warns
//!   that part of the circuit has no connection to ground, with the secondary grounded it does not (the old pin-pair
//!   fallback tied both windings together and never warned);
//! * the control branch of a current-controlled source is a 0 V branch: a voltage source across it closes a loop of
//!   voltage-defined elements (singular equations), the same circuit without that source is valid;
//! * an ideal battery (R0 = 0, no RC pair) in parallel with a voltage source closes a loop too.
//! The reference is the circuit theory of modified nodal analysis: v_cp − v_cn = 0 and v_cp − v_cn = 5 V (or 4 V = EMF)
//! contradict each other.

use crate::common::*;

fn transformer(grounded_secondary: bool) -> Project {
    let mut m = B::new("transformer", "");
    let v = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(10.0))]);
    let g = m.add("el_ground", "GND", 100.0, 100.0, &[]);
    let t = m.add("el_ideal_transformer", "T", 150.0, 0.0, &[("ratio", n(2.0))]);
    let r = m.add("el_resistor", "RL", 300.0, 0.0, &[("r", n(10.0))]);
    m.con(v, "p", t, "p1");
    m.con(v, "n", g, "p");
    m.con(t, "n1", g, "p");
    m.con(t, "p2", r, "p");
    if grounded_secondary {
        m.con(t, "n2", g, "p");
        m.con(r, "n", g, "p");
    } else {
        m.con(t, "n2", r, "n");
    }
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1e-3;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-4;
    p
}

fn ccvs(with_parallel_source: bool) -> Project {
    let mut m = B::new("ccvs", "");
    let v1 = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(10.0))]);
    let g = m.add("el_ground", "GND", 100.0, 100.0, &[]);
    let h = m.add("el_ccvs", "H", 150.0, 0.0, &[("rm", n(2.0))]);
    let r1 = m.add("el_resistor", "R1", 300.0, 0.0, &[("r", n(10.0))]);
    let rl = m.add("el_resistor", "RL", 300.0, 100.0, &[("r", n(10.0))]);
    m.con(v1, "p", h, "cp");
    m.con(v1, "n", g, "p");
    m.con(h, "cn", r1, "p");
    m.con(r1, "n", g, "p");
    m.con(h, "p", rl, "p");
    m.con(h, "n", g, "p");
    m.con(rl, "n", g, "p");
    if with_parallel_source {
        let v2 = m.add("el_vsource", "V2", 0.0, 100.0, &[("dc", n(5.0))]);
        m.con(v2, "p", h, "cp");
        m.con(v2, "n", h, "cn");
    }
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1e-3;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-4;
    p
}

fn battery(parallel_source: bool) -> Project {
    let mut m = B::new("battery", "");
    let g = m.add("el_ground", "GND", 100.0, 100.0, &[]);
    let bt = m.add("el_battery", "B1", 150.0, 0.0, &[("r0", n(0.0)), ("n_rc", ch("0 (R_int only)"))]);
    let r = m.add("el_resistor", "RL", 300.0, 0.0, &[("r", n(10.0))]);
    m.con(bt, "p", r, "p");
    m.con(bt, "n", g, "p");
    m.con(r, "n", g, "p");
    if parallel_source {
        let v = m.add("el_vsource", "V1", 0.0, 0.0, &[("dc", n(4.0))]);
        m.con(v, "p", bt, "p");
        m.con(v, "n", g, "p");
    }
    let mut p = m.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 1e-3;
    p.study.dt = 1e-5;
    p.study.out_dt = 1e-4;
    p
}

#[test]
fn topology_checks_isolated_secondary_and_voltage_loops() {
    let ground_warning = |p: &Project| {
        validation_texts(p).iter().any(|t| t.starts_with("warning") && t.contains("no connection to ground"))
    };
    assert!(ground_warning(&transformer(false)), "isolated secondary: {:?}", validation_texts(&transformer(false)));
    assert!(
        validation_texts(&transformer(true)).is_empty(),
        "grounded secondary: {:?}",
        validation_texts(&transformer(true))
    );

    let loops = |p: &Project| validation_errors(p).iter().any(|t| t.contains("loop of voltage sources"));
    assert!(validation_errors(&ccvs(false)).is_empty(), "valid ccvs circuit: {:?}", validation_errors(&ccvs(false)));
    assert!(loops(&ccvs(true)), "source across the control branch: {:?}", validation_texts(&ccvs(true)));
    assert!(
        validation_errors(&battery(false)).is_empty(),
        "valid battery circuit: {:?}",
        validation_errors(&battery(false))
    );
    assert!(loops(&battery(true)), "ideal battery parallel to a source: {:?}", validation_texts(&battery(true)));
}
