//! The default direct solver (SparseQR choice) on static models it used to be slow or wrong on. A
//! steel bar of linear tetrahedra on three symmetry rollers (x = 0, y = 0, z = 0: one constraint row
//! per supported node and axis) pulled by a uniform traction σ on its end x = L is in uniaxial stress
//! (patch test, exact for every mesh): the end moves by ux = σ·L/E, the faces y = W and z = W by
//! −ν·σ·W/E, and the x = 0 rollers carry σ·W².
//! * A coarse bar with the x = 0 roller applied twice (redundant constraints, a singular matrix), of
//!   steel and badly scaled (E = 1e18 Pa against unit constraint rows): the redundant rows are left out
//!   (the log says so), the displacements are exact and the two rollers together carry σ·W².
//! * The badly scaled bar without the redundant roller: no support may be dropped.
//! * Only the x = 0 roller (free lateral motions): solved by sparse QR (basic solution, the log says
//!   so); the axial displacement and reaction stay exact.
//! * ~55k unknowns, once with the three rollers and once with every roller applied twice (all
//!   constraint rows redundant): fast factorizations of about a second; the rank-revealing sparse QR of
//!   earlier versions did not finish within 30 minutes on these models.

use crate::common::*;

const L: f64 = 1.0;
const W: f64 = 0.2;
const NU: f64 = 0.3;
const SIGMA: f64 = 1e7;

#[derive(Clone, Copy, PartialEq)]
enum Rollers {
    /// x = 0, y = 0, z = 0
    Three,
    /// the three and the x = 0 roller once more
    XTwice,
    /// each of the three twice
    AllTwice,
    /// only x = 0: lateral translations and the rotation about x are free
    OnlyX,
}

fn bar(size: f64, e: f64, rollers: Rollers) -> Project {
    let mut bld = B::new("bar", "");
    let blk = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        160.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("size", n(size)),
            ("min_size", n(size)),
            ("E", n(e)),
            ("nu", n(NU)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        blk,
        solid_box(
            [0.0; 3],
            [L, W, W],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("x1", [L, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_area("y1", [0.0, W, 0.0], [0.0, 1.0, 0.0]),
                plane_area("z1", [0.0, 0.0, W], [0.0, 0.0, 1.0]),
            ],
        ),
    );
    let mut list = vec![("x0", "cx", "Roller x0"), ("y0", "cy", "Roller y0"), ("z0", "cz", "Roller z0")];
    match rollers {
        Rollers::Three => {}
        Rollers::XTwice => list.push(("x0", "cx", "Roller x0 again")),
        Rollers::AllTwice => list.extend([
            ("x0", "cx", "Roller x0 again"),
            ("y0", "cy", "Roller y0 again"),
            ("z0", "cz", "Roller z0 again"),
        ]),
        Rollers::OnlyX => list.truncate(1),
    }
    for (k, (area, mask, name)) in list.into_iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(*c == mask))).collect();
        let s = bld.add("fixed_support", name, 100.0, 80.0 + 80.0 * k as f32, &prm);
        bld.con(s, "to", blk, area);
    }
    // traction: a negative pressure pulls on the face
    let p = bld.add("pressure", "Traction", 500.0, 160.0, &[("p", n(-SIGMA)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(p, "surface", blk, "x1");
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    assert!(prj.study.solver_qr && prj.study.solver.is_none(), "the default solver is under test");
    prj
}

fn solver_line(r: &CaseResult) -> String {
    r.log.iter().find(|l| l.contains("direct solver:")).cloned().unwrap_or_default()
}

/// Checks the uniaxial stress state; `x0_rollers` are the supports that share the axial reaction
/// (`lateral`: the lateral faces are held, so their displacements are defined).
fn check(r: &CaseResult, e: f64, x0_rollers: &[&str], lateral: bool) {
    let ux = SIGMA * L / e;
    let uyz = -NU * SIGMA * W / e;
    // positions are stored absolute: at E = 1e18 the displacements (1e-11 m) keep ~5 digits
    let tol = if e > 1e15 { 1e-4 } else { 1e-6 };
    let mut fails = vec![];
    // a dropped roller would let its node slide
    let ux0 = last(r, "Bar", "x0 mean displacement x");
    if ux0.abs() > 1e-6 * ux {
        fails.push(format!("x0 mean ux: {ux0:.3e} (rollers)"));
    }
    let mut checks = vec![
        ("x1 mean ux", last(r, "Bar", "x1 mean displacement x"), ux),
        (
            "x0 axial reaction |Fx|",
            x0_rollers.iter().map(|s| last(r, s, "reaction Fx")).sum::<f64>().abs(),
            SIGMA * W * W,
        ),
    ];
    if lateral {
        checks.push(("y1 mean uy", last(r, "Bar", "y1 mean displacement y"), uyz));
        checks.push(("z1 mean uz", last(r, "Bar", "z1 mean displacement z"), uyz));
    }
    for (what, got, exact) in checks {
        if rel(got, exact) >= tol {
            fails.push(format!("{what}: {got:.9e} vs {exact:.9e}"));
        }
    }
    assert!(fails.is_empty(), "{fails:#?}\n{}", solver_line(r));
}

#[test]
fn static_solver_large_model() {
    // redundant constraints (a singular matrix): left out before the fast factorization, steel and badly scaled
    for e in [2e11, 1e18] {
        let r = run(&bar(0.05, e, Rollers::XTwice), 0);
        let line = solver_line(&r);
        assert!(
            line.contains("redundant constraints") && !line.contains("sparse QR"),
            "redundant rows left out expected: {line}"
        );
        check(&r, e, &["Roller x0", "Roller x0 again"], true);
    }
    // badly scaled, regular: fast factorization, no support may be dropped
    let r = run(&bar(0.05, 1e18, Rollers::Three), 0);
    check(&r, 1e18, &["Roller x0"], true);
    // free motions: sparse QR, basic solution
    let r = run(&bar(0.05, 2e11, Rollers::OnlyX), 0);
    let line = solver_line(&r);
    assert!(line.contains("sparse QR") && line.contains("leave free"), "QR fallback expected: {line}");
    check(&r, 2e11, &["Roller x0"], false);

    // ~55k unknowns, with and without redundant constraints; generous time bounds (optimized builds only)
    let e = 2e11;
    for rollers in [Rollers::Three, Rollers::AllTwice] {
        let t = Instant::now();
        let r = run(&bar(0.014, e, rollers), 0);
        let secs = t.elapsed().as_secs_f64();
        let line = solver_line(&r);
        assert!(line.contains("direct solver:") && !line.contains("sparse QR"), "fast factorization expected: {line}");
        if rollers == Rollers::AllTwice {
            assert!(line.contains("redundant constraints"), "redundant rows left out expected: {line}");
            check(&r, e, &["Roller x0", "Roller x0 again"], true);
        } else {
            check(&r, e, &["Roller x0"], true);
        }
        if !cfg!(debug_assertions) {
            assert!(secs < 120.0, "static run took {secs:.1} s ({line})");
        }
    }
}
