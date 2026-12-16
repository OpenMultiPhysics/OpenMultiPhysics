//! Motored engine cylinder, valves shut, adiabatic walls, air: closed reversible compression with variable-γ
//! NASA-7 thermodynamics (`omp::gas::thermo`, GRI-Mech 3.0 air O2:1, N2:3.76, CR = 10 from 1 bar / 300 K).
//! Solving `s0(T2) − R·ln(T2) = s0(T0) − R·ln(T0) + R·ln(CR)` gives `T2 = 727.24 K`, `p2/p0 = CR·(T2/T0) = 24.2413`;
//! peak pressure and temperature match within 1 % (`dt = 20 µs` ODE integration and `out_dt = 100 µs` = 0.72°
//! crank-angle TDC sampling) and the net indicated work over a full cycle is zero (< 0.05 bar IMEP).

use crate::common::*;

const CR: f64 = 10.0;
const P0: f64 = 1.0e5;
const T0: f64 = 300.0;

fn metric(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .unwrap_or_else(|| {
            panic!("metric {comp}:{name} in {:?}", r.metrics.iter().map(|m| (&m.0, &m.1)).collect::<Vec<_>>())
        })
        .2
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

    // Exact variable-γ isentropic compression from NASA-7 polynomials:
    // s(T, v) = s0(T) − R·ln(R·T/(v·p_ref)) = const => s0(T2) − R·ln(T2) = s0(T0) − R·ln(T0) + R·ln(CR)
    let mech = omp::gas::thermo::load("gri30.yaml", "").unwrap();
    let air = mech.mix(&mech.y_of_x("O2:1, N2:3.76").unwrap());
    let target = air.s0(T0) - air.r * T0.ln() + air.r * CR.ln();
    let (mut lo, mut hi) = (T0, 3000.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if air.s0(mid) - air.r * mid.ln() > target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let t2_exact = 0.5 * (lo + hi);
    let pr_exact = CR * (t2_exact / T0);
    assert!((t2_exact - 727.24).abs() < 0.2, "reference variable-γ T2 = {t2_exact:.2} K vs 727.24 K");
    assert!((pr_exact - 24.2413).abs() < 0.02, "reference variable-γ p2/p1 = {pr_exact:.4} vs 24.2413");

    let ratio = pmax / P0;
    assert!(rel(ratio, pr_exact) < 0.01, "pmax/p0 = {ratio:.4} vs exact variable-γ isentropic {pr_exact:.4}");
    let tr = tmax / T0;
    let tr_exact = t2_exact / T0;
    assert!(
        rel(tr, tr_exact) < 0.01,
        "Tmax/T0 = {tr:.4} vs exact variable-γ isentropic {tr_exact:.4} (Tmax = {tmax:.2} K vs {t2_exact:.2} K)"
    );
    // the compression is reversible: after a whole number of cycles the state returns to the initial one
    assert!(rel(*p.last().unwrap(), P0) < 0.01, "p(end) = {}", p.last().unwrap());
    // energy conservation: net indicated work over the last complete cycle ≈ 0
    let imep = metric(&r, "Cylinder", "IMEP (net, last cycle)");
    assert!(imep.abs() < 0.05, "IMEP {imep} bar");
    let pk = metric(&r, "Cylinder", "peak pressure") * 1e5;
    assert!(rel(pk, pmax) < 0.01, "peak pressure metric {pk} vs {pmax}");
}
