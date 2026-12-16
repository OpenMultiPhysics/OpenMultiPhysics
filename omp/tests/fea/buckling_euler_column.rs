//! Linear buckling study (ChBucklingAnalysis) of Euler columns of Euler beam elements, 1:2 rectangular section:
//! the critical loads are P_n = π²·E·I/(K·L)², for a cantilever (K = 2) P_n = (2n − 1)²·π²·E·I_weak/(4·L²), so the
//! lowest load factors per unit compressive load are 1, 4 (strong axis, I_strong = 4·I_weak), 9 and 25 times P_cr;
//! for a pinned-pinned column (K = 1) P_1 = π²·E·I_weak/L². With 10 cubic beam elements the discretization error of
//! the first load factors is below 1e-5 (Chrono unit test utest_FEA_buckling_column); 1e-3 is allowed here.

use crate::common::*;

const L: f64 = 1.0;
const E: f64 = 210e9;
const WY: f64 = 0.01;
const WZ: f64 = 0.02;
const P: f64 = 100.0;

fn column(pinned: bool) -> Project {
    let mut bld = B::new("Euler column", "");
    let col = bld.add(
        "fe_line",
        "Column",
        300.0,
        100.0,
        &[
            ("element", ch("Euler beam")),
            ("size", n(L / 10.0)),
            ("min_size", n(L / 10.0)),
            ("wy", n(WY)),
            ("wz", n(WZ)),
            ("E", n(E)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(col, line(vec![[0.0; 3], [L, 0.0, 0.0]], vec![]));
    if pinned {
        // pin at A (torsion held), roller along x at B
        let pin = bld.add("fixed_support", "Pin", 100.0, 100.0, &[("cry", b(false)), ("crz", b(false))]);
        bld.con(pin, "to", col, "end A");
        let roller = bld.add(
            "fixed_support",
            "Roller",
            100.0,
            200.0,
            &[("cx", b(false)), ("crx", b(false)), ("cry", b(false)), ("crz", b(false))],
        );
        bld.con(roller, "to", col, "end B");
    } else {
        bld.fix(col, "end A", 100.0, 100.0);
    }
    let ld = bld.add("force", "Load", 500.0, 100.0, &[("dir", v3(-P, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", col, "end B");
    let mut p = bld.p;
    p.study.kind = StudyKind::Buckling;
    p.study.gravity = [0.0; 3];
    p.study.n_modes = 4;
    p
}

#[test]
fn buckling_euler_column() {
    let i_weak = WY.max(WZ) * WY.min(WZ).powi(3) / 12.0; // 1.667e-9 m⁴
    let pi2 = std::f64::consts::PI.powi(2);
    let mut fails = vec![];

    // cantilever
    let r = run(&column(false), 0);
    let lcr = pi2 * E * i_weak / (4.0 * L * L) / P; // 8.636
    let expected = [1.0, 4.0, 9.0, 25.0];
    if r.modes.len() < 4 {
        fails.push(format!("cantilever: {} load factors, expected 4", r.modes.len()));
    }
    for (k, (m, x)) in r.modes.iter().zip(expected).enumerate() {
        let tol = if k < 2 { 1e-3 } else { 1e-2 };
        if rel(m.freq, x * lcr) >= tol {
            fails.push(format!("cantilever load factor {}: {:.6} vs {:.6}", k + 1, m.freq, x * lcr));
        }
    }
    if rel(metric(&r, "study", "critical load factor"), lcr) >= 1e-3 {
        fails.push(format!("critical load factor metric {} vs {lcr}", metric(&r, "study", "critical load factor")));
    }
    if r.modes.iter().any(|m| m.frames.is_empty()) {
        fails.push("buckling modes without mode-shape frames".into());
    }

    // pinned-pinned
    let r = run(&column(true), 0);
    let lcr = pi2 * E * i_weak / (L * L) / P; // 34.54
    if r.modes.is_empty() || rel(r.modes[0].freq, lcr) >= 1e-3 {
        fails.push(format!("pinned-pinned load factor {:?} vs {lcr:.6}", r.modes.first().map(|m| m.freq)));
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
