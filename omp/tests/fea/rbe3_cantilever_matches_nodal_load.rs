//! Distributing (RBE3) coupling (ChLinkNodeSetFrame) does not stiffen the part it loads.
//!
//! A steel cantilever (1 × 0.05 × 0.05 m, Hexa 8 corotational, E = 210 GPa, ν = 0.3) is loaded at its tip by a force of
//! 1 kN in −z:
//! * through an RBE3 coupling of the tip face to a reference body at the face centroid, the force acting on the body;
//! * directly, split equally over the tip face nodes.
//!
//! With equal weights and the reference at the centroid, the RBE3 coupling applies F/n to each node (the rotation rows
//! carry no moment), so both models deflect the same: tip displacements equal within 2e-5 (relative; the run gives 4e-6, see the check). Both also agree
//! with the Timoshenko beam, δ = P L³/(3 E I) + P L/(κ G A), within the 6 % of this Hexa 8 mesh (see
//! solid_cantilever_tip_load). A rigid coupling (RBE2) of the tip face would stiffen the section and deflect less.

use crate::common::*;

fn cantilever(rbe3: bool) -> f64 {
    let (l, h, p) = (1.0f64, 0.05f64, 1e3f64);
    let mut bld = B::new("cantilever", "");
    let bar = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        100.0,
        &[
            ("element", ch("Hexa 8 (corotational)")),
            ("size", n(0.0125)),
            ("min_size", n(0.0125)),
            ("E", n(2.1e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        bar,
        solid_box(
            [0.0; 3],
            [l, h, h],
            vec![plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]), plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0])],
        ),
    );
    bld.fix(bar, "root", 100.0, 100.0);
    if rbe3 {
        let refb = bld.add(
            "body",
            "Reference",
            700.0,
            100.0,
            &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.01)), ("pos", v3(l, h / 2.0, h / 2.0))],
        );
        let c = bld.add("fe_rbe3", "RBE3", 500.0, 100.0, &[]);
        bld.con(c, "nodes", bar, "tip");
        bld.con(c, "ref", refb, "frame");
        let f =
            bld.add("force", "TipLoad", 700.0, 250.0, &[("dir", v3(0.0, 0.0, -p)), ("point", v3(l, h / 2.0, h / 2.0))]);
        bld.con(f, "to", refb, "frame");
    } else {
        let f = bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p))]);
        bld.con(f, "to", bar, "tip");
    }
    let mut pr = bld.p;
    static_study(&mut pr);
    pr.study.static_nonlinear = false;
    let r = run(&pr, 0);
    last(&r, "Bar", "tip mean displacement z")
}

#[test]
fn rbe3_cantilever_matches_nodal_load() {
    let (l, h, e, nu, p) = (1.0f64, 0.05f64, 2.1e11f64, 0.3f64, 1e3f64);
    let i_ = h.powi(4) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let exact = p * l.powi(3) / (3.0 * e * i_) + p * l / (5.0 / 6.0 * g * h * h);

    let z_rbe3 = cantilever(true);
    let z_direct = cantilever(false);
    // The RBE3 run differs from the nodal loads by 4.0e-6 (-2.938805 mm against -2.938793 mm). The gap is linear in the
    // load (the same at 10 N and 1 kN), the same with SparseLU, SparseQR and the Accelerate core, and independent of the
    // mass of the reference body, so it is no second-order effect of the rotation constraint. It has the size of the
    // accuracy of the constraint force of the same solve: the coupling reaction reads 999.99 N for the 1 kN load (1e-5
    // low) while the support reads 1000.00 N. The tolerance is that 1e-5 solve accuracy, 2e-5.
    assert!(rel(z_rbe3, z_direct) < 2e-5, "RBE3 {z_rbe3} vs nodal forces {z_direct}");
    assert!(rel(-z_rbe3, exact) < 0.06, "{} vs beam {exact}", -z_rbe3);
}
