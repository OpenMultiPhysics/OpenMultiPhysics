//! Circular plate clamped along its edge (FE Shell Part on a circle, Reissner shells on the
//! unstructured all-quadrilateral mesh, size a/10, modal study): f01 = 10.2158/(2π·a²)·√(D/(ρ·h)) (Leissa).
//! Also the static centre deflection under a uniform pressure q, w = q·a⁴/(64·D).

use crate::common::*;

fn plate(size: f64, modal: bool) -> CaseResult {
    let a = 0.2;
    let ring: Vec<[f64; 3]> = (0..720)
        .map(|k| {
            let t = (k as f64 * 0.5).to_radians();
            [a * t.cos(), a * t.sin(), 0.0]
        })
        .collect();
    let edge = fe::Area {
        name: "edge".into(),
        sel: vec![fe::Selector::Paint { pts: ring, radius: 0.1 * size }],
        surface_only: true,
    };
    let mut bld = B::new("circular plate", "");
    let pl = bld.add(
        "fe_shell",
        "Plate",
        300.0,
        200.0,
        &[
            ("element", ch("Reissner shell (4-node)")),
            ("size", n(size)),
            ("min_size", n(size)),
            ("t", n(0.002)),
            ("E", n(7e10)),
            ("nu", n(0.33)),
            ("rho", n(2700.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        pl,
        shell(
            vec![union(Shape::Circle { center: [0.0, 0.0], r: a })],
            vec![edge, near_area("center", [0.0; 3]), all_area("all")],
        ),
    );
    bld.fix(pl, "edge", 100.0, 200.0);
    if !modal {
        let q = bld.add("pressure", "Load", 500.0, 200.0, &[("p", n(100.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
        bld.con(q, "surface", pl, "all");
    }
    let mut p = bld.p;
    if modal {
        p.study.kind = StudyKind::Modal;
        p.study.gravity = [0.0; 3];
        p.study.n_modes = 3;
    } else {
        static_study(&mut p);
        p.study.static_nonlinear = false;
    }
    p.study.solver_qr = false;
    run(&p, 0)
}

#[test]
fn clamped_circular_plate_mode() {
    let (a, h, e, nu, rho) = (0.2f64, 0.002f64, 7e10f64, 0.33f64, 2700.0f64);
    let d = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let f_ex = 10.2158 / (2.0 * std::f64::consts::PI * a * a) * (d / (rho * h)).sqrt();
    let w_ex = 100.0 * a.powi(4) / (64.0 * d);
    let f = plate(0.02, true).modes[0].freq;
    let w = -last(&plate(0.02, false), "Plate", "center displacement z");
    println!("f01 {f:.3} Hz vs {f_ex:.3}; w {w:.5e} vs {w_ex:.5e}");
    assert!(rel(f, f_ex) < 0.03, "{f:.3} Hz vs {f_ex:.3} Hz");
    assert!(rel(w, w_ex) < 0.05, "w = {w:.5e} vs {w_ex:.5e} m");
}
