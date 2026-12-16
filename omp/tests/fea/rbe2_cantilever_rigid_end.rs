//! Rigid (RBE2) coupling `fe_rbe2` of an FE face or edge to a reference body.
//!
//! 1. Solid cantilever (1 x 0.05 x 0.05 m, Hexa 8 corotational, E = 210 GPa, nu = 0.3, element size 0.0125 m) with a force
//!    of 1 kN in -z on a reference body at the centroid of the tip face, tied to the tip face by an RBE2. The rigid face
//!    cannot deform, so it is stiffer than the load-distributing coupling (RBE3, uniform nodal forces F/n): by the
//!    minimum-potential-energy principle, the RBE2 solution minimizes Pi = U - F.u_mean over a subspace of the displacements
//!    over which the RBE3 solution minimizes it, so |u_tip| (RBE2) <= |u_tip| (RBE3) exactly. Both agree with the Timoshenko
//!    beam, delta = P L^3/(3 E I) + P L/(kappa G A) = 3.054 mm (kappa = 5/6), within 6 % (the Hexa 8 mesh is too stiff in
//!    shear: -3.8 % in the runs, see solid_cantilever_tip_load); the cantilever is slender, so the two couplings differ by
//!    about 1e-5 only (RBE2 -2.93878 mm, RBE3 -2.93881 mm). The reference body carries the whole load: reaction |Fz| = 1 kN
//!    within 1e-3 (the body weighs 0.01 kg).
//! 2. Constrained components (`cm`): a strip of Reissner shells (L = 1 m, b = 0.1 m, h = 20 mm, E = 200 GPa, nu = 0) clamped
//!    at x = 0 under the uniform pressure q = 1 kPa (line load w = q b = 100 N/m), its edge x = L tied by an RBE2 to a fixed
//!    body at the middle of the edge.
//!    * cm = 123456: the edge is clamped as well (clamped-clamped beam): reaction force wL/2 = 50 N and moment wL^2/12 =
//!      8.333 N m (Roark, Formulas for Stress and Strain, table 8.1 case 1e).
//!    * cm = 123: only the translations are tied, the rotations of the edge are free (clamped-pinned beam): reaction force
//!      3wL/8 = 37.5 N and no moment (Roark, case 1b); the root moment is wL^2/8 = 12.5 N m.
//!    Tolerance 1 % on the forces and the moments (shell and Euler beam differ by (h/L)^2 shear: 4e-4; the runs gave 8.3125
//!    N m, 37.526 N, 12.474 N m, within 0.3 %); the free moment of cm = 123 must be below 1e-3 of w L^2/12.
//!
//! Needs a build with `fe_rbe2` (`omp/src/assemble.rs`).

use crate::common::*;

/// Tip mean displacement z of the solid cantilever, and the z reaction and constraint violation of its coupling (`kind` =
/// "fe_rbe2" or "fe_rbe3").
fn solid_cantilever(kind: &str) -> (f64, f64, f64) {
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
    let refb = bld.add(
        "body",
        "Reference",
        700.0,
        100.0,
        &[("mass_mode", ch("Given mass (scaled inertia)")), ("mass", n(0.01)), ("pos", v3(l, h / 2.0, h / 2.0))],
    );
    let c = bld.add(kind, "Coupling", 500.0, 100.0, &[]);
    bld.con(c, "nodes", bar, "tip");
    bld.con(c, "ref", refb, "frame");
    let f = bld.add("force", "TipLoad", 700.0, 250.0, &[("dir", v3(0.0, 0.0, -p)), ("point", v3(l, h / 2.0, h / 2.0))]);
    bld.con(f, "to", refb, "frame");
    let mut pr = bld.p;
    static_study(&mut pr);
    pr.study.static_nonlinear = false;
    let r = run(&pr, 0);
    (
        last(&r, "Bar", "tip mean displacement z"),
        last(&r, "Coupling", "reaction Fz"),
        last(&r, "Coupling", "constraint violation"),
    )
}

#[test]
fn rbe2_cantilever_is_rigid_and_stiffer_than_rbe3() {
    let (l, h, e, nu, p) = (1.0f64, 0.05f64, 2.1e11f64, 0.3f64, 1e3f64);
    let i_ = h.powi(4) / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let exact = p * l.powi(3) / (3.0 * e * i_) + p * l / (5.0 / 6.0 * g * h * h);
    let (z2, fz2, viol2) = solid_cantilever("fe_rbe2");
    let (z3, _, _) = solid_cantilever("fe_rbe3");
    assert!(z2.abs() <= z3.abs(), "RBE2 must not be softer than RBE3: {z2} vs {z3}");
    assert!(rel(-z2, exact) < 0.06, "RBE2 tip {} vs Timoshenko beam {exact}", -z2);
    assert!(rel(-z3, exact) < 0.06, "RBE3 tip {} vs Timoshenko beam {exact}", -z3);
    assert!(rel(fz2.abs(), p) < 1e-3, "RBE2 reaction {fz2} N vs the load {p} N");
    assert!(viol2.abs() < 1e-6, "RBE2 constraint violation {viol2} m");
}

/// Reaction force z and moment y of the RBE2 (about the body at the middle of the edge) and of the root support of a clamped
/// shell strip under pressure, the tip edge coupled with the constrained components `cm`.
fn strip(cm: &str) -> (f64, f64, f64) {
    let (l, bw, t, q) = (1.0f64, 0.1f64, 0.02f64, 1e3f64);
    let mut bld = B::new("strip", "");
    let sh = bld.add(
        "fe_shell",
        "Strip",
        300.0,
        100.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("t", n(t)),
            ("E", n(2e11)),
            ("nu", n(0.0)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        sh,
        shell(
            vec![union(Shape::Rect { center: [0.5 * l, 0.5 * bw], size: [l, bw], angle: 0.0 })],
            vec![
                plane_area("root", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("tip", [l, 0.0, 0.0], [1.0, 0.0, 0.0]),
                all_area("surface"),
            ],
        ),
    );
    let root = bld.fix(sh, "root", 100.0, 100.0);
    let clamp = bld.add(
        "body",
        "Clamp",
        700.0,
        100.0,
        &[("fixed", b(true)), ("mass_mode", ch("Point mass")), ("mass", n(1.0)), ("pos", v3(l, bw / 2.0, 0.0))],
    );
    let c = bld.add("fe_rbe2", "RBE2", 500.0, 100.0, &[("cm", Value::Text(cm.into()))]);
    bld.con(c, "nodes", sh, "tip");
    bld.con(c, "ref", clamp, "frame");
    let load = bld.add("pressure", "Load", 300.0, 250.0, &[("p", n(q)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(load, "surface", sh, "surface");
    let mut pr = bld.p;
    static_study(&mut pr);
    pr.study.static_nonlinear = false;
    let name = pr.comp(root).unwrap().name.clone();
    let r = run(&pr, 0);
    (last(&r, "RBE2", "reaction Fz"), last(&r, "RBE2", "reaction Ty"), last(&r, &name, "reaction Ty"))
}

#[test]
fn rbe2_cm_mask_selects_clamped_or_pinned_edge() {
    let (w, l) = (1e3 * 0.1, 1.0f64);
    // cm = 123456: clamped-clamped
    let (fz, my, _) = strip("123456");
    assert!(rel(fz.abs(), 0.5 * w * l) < 0.01, "cm 123456: reaction force {fz} N vs wL/2 = {} N", 0.5 * w * l);
    assert!(
        rel(my.abs(), w * l * l / 12.0) < 0.01,
        "cm 123456: reaction moment {my} N m vs wL^2/12 = {} N m",
        w * l * l / 12.0
    );
    // cm = 123: translations tied, rotations free: clamped-pinned
    let (fz, my, my_root) = strip("123");
    assert!(
        rel(fz.abs(), 3.0 * w * l / 8.0) < 0.01,
        "cm 123: reaction force {fz} N vs 3wL/8 = {} N",
        3.0 * w * l / 8.0
    );
    assert!(my.abs() < 1e-3 * w * l * l / 12.0, "cm 123: the free rotation transmits a moment {my} N m");
    assert!(
        rel(my_root.abs(), w * l * l / 8.0) < 0.01,
        "cm 123: root moment {my_root} N m vs wL^2/8 = {} N m",
        w * l * l / 8.0
    );
}
