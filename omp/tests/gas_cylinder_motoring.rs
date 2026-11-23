//! Motored engine cylinder, valves shut, adiabatic walls, air: a closed reversible compression, so the pressure ratio
//! between BDC and TDC is CR^γ (γ ≈ 1.39 near ambient, slightly lower on average as the air heats up) and the net
//! work over a full cycle is zero (compression work returned by the expansion).

mod common;
use common::*;

const CR: f64 = 10.0;
const P0: f64 = 1.0e5;
const T0: f64 = 300.0;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics.iter().find(|m| m.0 == comp && m.1 == name).unwrap_or_else(|| panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())).2
}

#[test]
fn motored_cylinder_polytropic_compression() {
    let mut b = B::new("Motored cylinder", "closed adiabatic compression of air");
    b.add(
        "gas_cylinder",
        "Cylinder",
        100.0,
        100.0,
        &[
            ("bore", n(0.086)),
            ("stroke", n(0.086)),
            ("rod", n(0.145)),
            ("cr", n(CR)),
            ("rpm", n(1200.0)),
            // the run starts at BDC of the compression stroke (cycle angle −180°)
            ("phase", n(-180.0)),
            ("iv_lift", n(0.0)),
            ("ev_lift", n(0.0)),
            ("comb", ch("Motored (no combustion)")),
            ("ht", ch("Adiabatic")),
            ("p0", n(P0)),
            ("T0", n(T0)),
            ("comp", ch("Air (Gas Setup oxidizer)")),
        ],
    );
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    // 4 revolutions at 1200 rpm: two compressions and two complete cycles
    s.t_end = 0.2;
    s.dt = 2e-5;
    s.out_dt = 1e-4;
    let r = run(&b.p, 0);
    let p = channel(&r, "Cylinder", "pressure");
    let t = channel(&r, "Cylinder", "temperature");
    let pmax = p.iter().cloned().fold(f64::MIN, f64::max);
    let tmax = t.iter().cloned().fold(f64::MIN, f64::max);
    // pressure at the start: the initial state at BDC
    assert!(rel(p[0], P0) < 1e-3, "p(0) = {}", p[0]);
    let ratio = pmax / P0;
    let ideal = CR.powf(1.39);
    assert!(rel(ratio, ideal) < 0.05, "pmax/p0 = {ratio} vs CR^1.39 = {ideal}");
    // temperature ratio of the same isentrope: T2/T1 = (p2/p1)^((γ−1)/γ) → CR^(γ−1)
    let tr = tmax / T0;
    assert!(tr > CR.powf(0.36) && tr < CR.powf(0.41), "Tmax/T0 = {tr}");
    // the compression is reversible: after a whole number of cycles the state returns to the initial one
    assert!(rel(*p.last().unwrap(), P0) < 0.01, "p(end) = {}", p.last().unwrap());
    // energy conservation: net indicated work over the last complete cycle ≈ 0
    let imep = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    assert!(imep.abs() < 0.05, "IMEP {imep} bar");
    let pk = metric(&r, "Cylinder", "peak pressure") * 1e5;
    assert!(rel(pk, pmax) < 0.01, "peak pressure metric {pk} vs {pmax}");
}
