//! Reactions of a fully clamped edge (Fixed Support on the rotational nodes of a shell edge): a
//! cantilever plate (length L) loaded by a total force P along −z on its free edge needs the
//! support force Fz = P and the moment My = −P·(L + u_x) ≈ −P·L about the clamped edge (static
//! equilibrium; the small deflection changes the lever arm by u_x only).

use crate::common::*;

#[test]
fn clamped_support_reaction_moment() {
    let (l, w, p) = (0.6f64, 0.4f64, 5.0f64);
    let mut bld = B::new("plate", "");
    let pl = bld.add("fe_shell", "Plate", 300.0, 200.0, &[("element", ch("Reissner shell (4-node)")), ("t", n(0.004))]);
    let mut ifaces = omp::geom::convert::rect_edge_interfaces(
        [0.5 * l, 0.5 * w],
        [l, w],
        0.0,
        ["edge x0", "edge x1", "edge y0", "edge y1"],
        Some(omp::library::Domain::Mech),
    );
    ifaces.push(geom_iface("surface", GeomEntityKind::Face, GeomSelector::All));
    bld.set_geom(
        pl,
        shell_asset(
            vec![geom_union(GeomOp::Rect {
                center: omp::demos::pv2([0.5 * l, 0.5 * w]),
                size: omp::demos::pv2([l, w]),
                angle_deg: omp::demos::pnum(0.0),
            })],
            ifaces,
            (l / 12.0).min(w / 8.0),
        ),
    );
    let clamp = bld.add("fixed_support", "Clamp", 100.0, 200.0, &[]);
    bld.con(clamp, "to", pl, "edge x0");
    let ld = bld.add("force", "Load", 500.0, 200.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(ld, "to", pl, "edge x1");
    let mut prj = bld.p;
    // nonlinear statics: equilibrium of the (corotational) element forces in the deformed state
    static_study(&mut prj);
    let r = run(&prj, 0);
    let fz = last(&r, "Clamp", "reaction Fz");
    let my = last(&r, "Clamp", "reaction Ty");
    let (mx, mz) = (last(&r, "Clamp", "reaction Tx"), last(&r, "Clamp", "reaction Tz"));
    assert!(rel(fz, p) < 1e-3, "Fz = {fz} vs {p}");
    assert!(rel(my, -p * l) < 1e-2, "My = {my} vs {}", -p * l);
    assert!(mx.abs() < 1e-3 * p * l && mz.abs() < 1e-3 * p * l, "Mx = {mx}, Mz = {mz}");
}
