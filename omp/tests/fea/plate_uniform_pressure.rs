//! Square plate under uniform pressure q (Reissner 4-node shells, linear static):
//! 1. Clamped on all four edges (16 × 16 mesh): centre deflection w = 0.00126·q·a⁴/D with
//!    D = E·h³/(12(1 − ν²)) (Timoshenko & Woinowsky-Krieger, Table 35, ν = 0.3; 3 % mesh tolerance).
//! 2. Simply supported on all four edges (edge translations held, rotations free; 20 × 20 mesh):
//!    centre bending moment M = 0.0479·q·a² (Timoshenko & Woinowsky-Krieger, Table 8, ν = 0.3),
//!    giving peak surface principal stress σ_max = 6·M/h² (2 % mesh tolerance).

use crate::common::*;

const A: f64 = 0.5;
const H: f64 = 0.002;
const E: f64 = 2.1e11;
const NU: f64 = 0.3;
const Q: f64 = 200.0;

fn run_square_plate(clamped: bool, n_div: f64) -> CaseResult {
    let mut bld = B::new("plate", "");
    let pl = bld.add(
        "fe_shell",
        "Panel",
        300.0,
        200.0,
        &[("element", ch("Reissner shell (4-node)")), ("t", n(H)), ("E", n(E)), ("nu", n(NU)), ("rho", n(7800.0))],
    );
    let mut ifaces = omp::geom::convert::rect_edge_interfaces(
        [0.5 * A, 0.5 * A],
        [A, A],
        0.0,
        ["edge x0", "edge x1", "edge y0", "edge y1"],
        Some(omp::library::Domain::Mech),
    );
    ifaces.push(near_iface("center", [0.5 * A, 0.5 * A, 0.0]));
    ifaces.push(geom_iface("surface", GeomEntityKind::Face, GeomSelector::All));
    bld.set_geom(
        pl,
        shell_asset(
            vec![geom_union(GeomOp::Rect {
                center: omp::demos::pv2([0.5 * A, 0.5 * A]),
                size: omp::demos::pv2([A, A]),
                angle_deg: omp::demos::pnum(0.0),
            })],
            ifaces,
            A / n_div,
        ),
    );
    for (k, edge) in ["edge x0", "edge x1", "edge y0", "edge y1"].iter().enumerate() {
        if clamped {
            bld.fix(pl, edge, 100.0, 60.0 + 80.0 * k as f32);
        } else {
            let prm: Vec<(&str, Value)> =
                ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(!c.starts_with("cr")))).collect();
            let s = bld.add("fixed_support", &format!("Pin {edge}"), 100.0, 60.0 + 80.0 * k as f32, &prm);
            bld.con(s, "to", pl, edge);
        }
    }
    let pr = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(Q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", pl, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    run(&p, 0)
}

#[test]
fn plate_uniform_pressure() {
    // 1. Clamped plate: centre deflection (Timoshenko & Woinowsky-Krieger, Table 35)
    let r_clamped = run_square_plate(true, 16.0);
    let d = E * H.powi(3) / (12.0 * (1.0 - NU * NU));
    let w_exact = 0.00126 * Q * A.powi(4) / d;
    let w_got = last(&r_clamped, "Panel", "center displacement z").abs();
    assert!(rel(w_got, w_exact) < 0.03, "clamped centre deflection {w_got:.6e} vs {w_exact:.6e}");

    // 2. Simply supported plate: peak surface bending stress (Timoshenko & Woinowsky-Krieger, Table 8)
    let r_pinned = run_square_plate(false, 20.0);
    let s_exact = 6.0 * 0.0479 * Q * A * A / (H * H);
    let s_got = last(&r_pinned, "Panel", "max principal stress");
    assert!(rel(s_got, s_exact) < 0.02, "simply supported max principal {s_got:.6e} vs {s_exact:.6e}");
}
