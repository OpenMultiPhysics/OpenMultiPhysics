//! Square plate clamped on all four edges under a uniform pressure q (Reissner shells, linear
//! static): centre deflection w = 0.00126·q·a⁴/D, D = E·h³/(12(1 − ν²)) (Timoshenko &
//! Woinowsky-Krieger, Table 35, ν = 0.3).

use crate::common::*;

#[test]
fn plate_uniform_pressure() {
    let (a, h, e, nu, q) = (0.5f64, 0.002f64, 2.1e11f64, 0.3f64, 200.0f64);
    let mut bld = B::new("plate", "");
    let pl = bld.add(
        "fe_shell",
        "Panel",
        300.0,
        200.0,
        &[("element", ch("Reissner shell (4-node)")), ("t", n(h)), ("E", n(e)), ("nu", n(nu)), ("rho", n(7800.0))],
    );
    let mut ifaces = omp::geom::convert::rect_edge_interfaces(
        [0.5 * a, 0.5 * a],
        [a, a],
        0.0,
        ["edge x0", "edge x1", "edge y0", "edge y1"],
        Some(omp::library::Domain::Mech),
    );
    ifaces.push(near_iface("center", [0.5 * a, 0.5 * a, 0.0]));
    ifaces.push(geom_iface("surface", GeomEntityKind::Face, GeomSelector::All));
    bld.set_geom(
        pl,
        shell_asset(
            vec![geom_union(GeomOp::Rect {
                center: omp::demos::pv2([0.5 * a, 0.5 * a]),
                size: omp::demos::pv2([a, a]),
                angle_deg: omp::demos::pnum(0.0),
            })],
            ifaces,
            a / 16.0,
        ),
    );
    for (k, edge) in ["edge x0", "edge x1", "edge y0", "edge y1"].iter().enumerate() {
        bld.fix(pl, edge, 100.0, 60.0 + 80.0 * k as f32);
    }
    let pr = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", pl, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let exact = 0.00126 * q * a.powi(4) / d;
    let got = last(&r, "Panel", "center displacement z").abs();
    assert!(rel(got, exact) < 0.03, "{got:.6e} vs {exact:.6e}");
}
