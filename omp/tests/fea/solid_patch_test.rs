//! Patch test of the solid elements under a uniform pressure: a block on three symmetry rollers
//! (x = 0, y = 0, z = 0) loaded by a pressure p on its face x = L is in uniform uniaxial stress
//! σx = −p, so every node of that face moves by ux = −p·L/E and the lateral faces by
//! +ν·p·b/E. Holds exactly for every element (linear and quadratic) only with consistent nodal loads.

use crate::common::*;

#[test]
fn solid_patch_test() {
    let (l, bw, e, nu, pr) = (0.4f64, 0.1f64, 1e9f64, 0.3f64, 1e6f64);
    let mut fails = vec![];
    for el in ["Tetra 4 (corotational)", "Tetra 10 (corotational)", "Hexa 8 (corotational)", "Hexa 20 (corotational)"] {
        let mut bld = B::new("patch", "");
        let blk = bld.add(
            "fe_solid",
            "Block",
            300.0,
            100.0,
            &[
                ("element", ch(el)),
                ("size", n(0.05)),
                ("min_size", n(0.05)),
                ("E", n(e)),
                ("nu", n(nu)),
                ("rho", n(1000.0)),
                ("gravity", b(false)),
            ],
        );
        bld.set_fe(
            blk,
            solid_box(
                [0.0; 3],
                [l, bw, bw],
                vec![
                    plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                    plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                    plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                    plane_area("x1", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    plane_area("y1", [0.0, bw, 0.0], [0.0, 1.0, 0.0]),
                ],
            ),
        );
        for (k, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz")].iter().enumerate() {
            let mut prm: Vec<(&str, Value)> =
                ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == mask))).collect();
            prm.truncate(6);
            let s = bld.add("fixed_support", &format!("Roller {area}"), 100.0, 100.0 + 80.0 * k as f32, &prm);
            bld.con(s, "to", blk, area);
        }
        let p = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(pr)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(p, "surface", blk, "x1");
        let mut prj = bld.p;
        static_study(&mut prj);
        prj.study.static_nonlinear = false;
        let r = run(&prj, 0);
        let ux = -pr * l / e;
        let uy = nu * pr * bw / e;
        let corner = (ux * ux + 2.0 * uy * uy).sqrt();
        for (what, got, exact) in [
            ("face x1 mean ux", last(&r, "Block", "x1 mean displacement x"), ux),
            ("face x1 max |u|", last(&r, "Block", "x1 max displacement |u|"), corner),
            ("face y1 mean uy", last(&r, "Block", "y1 mean displacement y"), uy),
        ] {
            if rel(got, exact) >= 1e-3 {
                fails.push(format!("{el} {what}: {got:.6e} vs {exact:.6e}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
