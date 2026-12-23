//! Cantilever strip of BST thin shell (L = 0.5 m, b = 0.1 m, h = 2 mm, E = 2.1e11 Pa, ν = 0, element size 0.02 m)
//! clamped at one end with a tip load P = 0.01 N (linear static). Beam theory with the plate stiffness
//! D = E·h³/(12(1 − ν²)) = 140 N·m for ν = 0 (no anticlastic stiffening): δ = P·L³/(3·D·b) = 2.976e-5 m.
//! Tolerance: 3 % (discretization error of the coarse triangle mesh).

use crate::common::*;

#[test]
fn bst_plate_cantilever_strip() {
    let (l, bw, pz) = (0.5f64, 0.1f64, 0.01f64);
    let mut bld = B::new("strip", "");
    let sh = bst_shell(&mut bld, 0.0, 0.02);
    bld.set_fe(
        sh,
        shell(
            vec![union(Shape::Rect { center: [0.5 * l, 0.5 * bw], size: [l, bw], angle: 0.0 })],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bld.fix(sh, "root", 100.0, 100.0);
    let fz = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -pz))]);
    bld.con(fz, "to", sh, "tip");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    let exact = pz * l.powi(3) / (3.0 * bst_plate_stiffness(0.0) * bw);
    let z = -last(&r, "Plate", "tip mean displacement z");
    println!("cantilever strip: tip deflection {z:.6e} ({:.4}× beam theory)", z / exact);
    assert_rel_below(z, exact, 0.03, "strip tip deflection");
}
