//! Operating point of a pump with a tabulated head-flow curve (`curve = Table (flow, head)`) on an orifice line: the
//! intersection of the piecewise-linear pump curve with the quadratic system curve.
//!
//! Pump curve at the rated speed (flow in L/min, head in m): (0, 20), (30, 18.5), (60, 13), (90, 0), linearly
//! interpolated between the nodes. Orifice of diameter d and C_d = 0.7 between the pump and a return reservoir at the
//! same pressure: rho g H = rho Q^2 / (2 (C_d A)^2), so the operating flow solves
//!   H_table(Q) = Q^2 / (2 g (C_d A)^2),
//! independent of the density. The intersection is found here by bisection on the table (a monotone difference of a
//! decreasing and an increasing function), without any omp code. Three orifices (6, 8, 10 mm) put the operating point on
//! the three different table segments.
//! Tolerance 0.5 %: the same as the quadratic-curve operating point test; the run is 0.5 s long, far beyond the
//! hydraulic settling time of the loop, and the table interpolation is exact between its nodes.

use crate::common::*;

const G: f64 = 9.80665;
const TABLE: [[f64; 2]; 4] = [[0.0, 20.0], [30.0, 18.5], [60.0, 13.0], [90.0, 0.0]];

/// Piecewise-linear head [m] at flow `q_lpm`.
fn table_head(q_lpm: f64) -> f64 {
    for w in TABLE.windows(2) {
        if q_lpm <= w[1][0] {
            let t = (q_lpm - w[0][0]) / (w[1][0] - w[0][0]);
            return w[0][1] + t * (w[1][1] - w[0][1]);
        }
    }
    0.0
}

/// Intersection of the table with the orifice law, by bisection [L/min, m].
fn exact_operating_point(d_mm: f64, cd: f64) -> (f64, f64) {
    let a = std::f64::consts::PI / 4.0 * (d_mm * 1e-3).powi(2);
    let h_sys = |q_lpm: f64| {
        let q = q_lpm / 60_000.0;
        q * q / (2.0 * G * (cd * a) * (cd * a))
    };
    let (mut lo, mut hi) = (0.0_f64, 90.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if table_head(mid) > h_sys(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let q = 0.5 * (lo + hi);
    (q, table_head(q))
}

fn run_with_orifice(d_mm: f64, cd: f64) -> (f64, f64) {
    let mut b = B::new("pump table", "operating point");
    let up = b.add(
        "hyd_ambient",
        "Supply",
        0.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    let pump = b.add(
        "hyd_pump",
        "Pump",
        200.0,
        0.0,
        &[
            ("speed", f(FnSpec::Const { v: 3000.0 })),
            ("n_rated", n(3000.0)),
            ("curve", ch("Table (flow, head)")),
            ("table", f(FnSpec::Table { pts: TABLE.to_vec() })),
        ],
    );
    let ori = b.add("hyd_orifice", "Orifice", 400.0, 0.0, &[("d", n(d_mm)), ("cd", n(cd))]);
    let dn = b.add(
        "hyd_ambient",
        "Return",
        600.0,
        0.0,
        &[("p", f(FnSpec::Const { v: 1.0 })), ("T", f(FnSpec::Const { v: 293.15 }))],
    );
    b.con(up, "node", pump, "in");
    b.con(pump, "out", ori, "in");
    b.con(ori, "out", dn, "node");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.5;
    s.dt = 0.01;
    s.out_dt = 0.05;
    s.gravity = [0.0; 3];
    let r = run(&b.p, 0);
    (last(&r, "Pump", "flow"), last(&r, "Pump", "head"))
}

#[test]
fn pump_table_curve_operating_point() {
    let cd = 0.7;
    for &d_mm in &[6.0, 8.0, 10.0] {
        let (q_ref, h_ref) = exact_operating_point(d_mm, cd);
        let (q, h) = run_with_orifice(d_mm, cd);
        measure(&format!("flow_l_min_d{d_mm:.0}mm"), q, q_ref);
        measure(&format!("head_m_d{d_mm:.0}mm"), h, h_ref);
        assert!(rel(q, q_ref) < 0.005, "d = {d_mm} mm: flow {q} L/min vs {q_ref} L/min");
        assert!(rel(h, h_ref) < 0.005, "d = {d_mm} mm: head {h} m vs {h_ref} m");
    }
}
