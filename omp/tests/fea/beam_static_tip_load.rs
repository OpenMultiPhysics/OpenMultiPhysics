//! Linear static cantilever with a tip load: δ = P·L³/(3·E·I) for every beam element
//! (Euler, IGA, Timoshenko, ANCF 3243 / 3333; slender section, so shear is negligible).

use crate::common::*;

const L: f64 = 1.0;
const W: f64 = 0.01;
const E: f64 = 2e11;
const P: f64 = 0.1;

/// Cantilever along x, clamped at "end A", tip force `p` (N) in -z at "end B": a component `kind` whose attribute `key` is
/// set to `option` (the beam element), square w x w section, mesh size `h`.
fn cantilever(kind: &str, key: &str, option: &str, h: f64) -> Project {
    let (l, w, e, p) = (L, W, E, P);
    let mut bld = B::new("cantilever", "");
    let bm = bld.add(
        kind,
        "Beam",
        300.0,
        100.0,
        &[(key, ch(option)), ("wy", n(w)), ("wz", n(w)), ("E", n(e)), ("nu", n(0.0)), ("rho", n(1000.0)), ("gravity", b(false))],
    );
    bld.set_geom_mesh(bm, line_asset(vec![[0.0; 3], [l, 0.0, 0.0]], vec![], h), ElemShape::Seg2, h, h, 1.3);
    bld.fix(bm, "end A", 100.0, 100.0);
    let fz =
        bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(fz, "to", bm, "end B");
    let mut pr = bld.p;
    static_study(&mut pr);
    pr
}

/// Tip deflection z of a cantilever of the given element after a static solve.
fn tip_z(kind: &str, key: &str, option: &str, h: f64) -> f64 {
    let r = run(&cantilever(kind, key, option, h), 0);
    last(&r, "Beam", "end B displacement z")
}

#[test]
fn beam_static_tip_load() {
    let ei = E * W.powi(4) / 12.0;
    let exact = P * L.powi(3) / (3.0 * ei);
    let rows = [
        ("fe_line", "element", "Euler beam"),
        ("fe_line", "element", "IGA beam (Cosserat rod)"),
        ("fe_line", "element", "Tapered Timoshenko beam"),
    ];
    for (kind, key, el) in rows {
        let z = tip_z(kind, key, el, 0.1);
        measure(&format!("beam_tip_{}", el.replace([' ', '(', ')'], "_")), -z, exact);
        assert_rel_below(-z, exact, 2e-3, &format!("{el}: tip deflection vs closed form"));
    }
    // Continuum ANCF 3243/3333 exhibit mild curvature/shear stiffening (~0.2%) on coarse 10-element meshes; verify O(h^2) convergence.
    let ancf_rows = [("fe_line", "element", "ANCF beam 3243"), ("fe_line", "element", "ANCF beam 3333")];
    for (kind, key, el) in ancf_rows {
        let z_c = tip_z(kind, key, el, 0.1);
        let z_f = tip_z(kind, key, el, 0.05);
        let (ec, ef) = (rel(-z_c, exact), rel(-z_f, exact));
        measure(&format!("beam_tip_{}_coarse", el.replace([' ', '(', ')'], "_")), -z_c, exact);
        measure(&format!("beam_tip_{}_fine", el.replace([' ', '(', ')'], "_")), -z_f, exact);
        assert!(ec < 3e-3, "{el} (h=0.1): {} vs {exact} (rel={ec:.3e})", -z_c);
        assert!(ef < 1e-3 && ef < ec, "{el} (h=0.05): {} vs {exact} (rel={ef:.3e} vs {ec:.3e})", -z_f);
    }
}
