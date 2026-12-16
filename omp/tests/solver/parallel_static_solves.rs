//! Static solves running at the same time in one process (parallel cases in the app, test threads), with
//! the default direct solver: a BST plate (nonsymmetric matrix: sparse LU) and a solid bar on rollers
//! (symmetric: LDLᵀ) are each solved by 8 threads 3 times over. Every solve must finish and give the same
//! result as a solve on its own (Apple Accelerate's symbolic LU factorization is not re-entrant: the
//! parallel solves crashed inside it before it was serialized).

use crate::common::*;

fn plate() -> Project {
    let a = 0.5;
    let mut bld = B::new("plate", "");
    let sh = bld.add(
        "fe_shell",
        "Plate",
        300.0,
        100.0,
        &[
            ("element", ch("BST thin shell (triangle)")),
            ("size", n(0.025)),
            ("min_size", n(0.025)),
            ("t", n(0.002)),
            ("E", n(2.1e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    let edges = fe::Area {
        name: "edges".into(),
        sel: vec![
            fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [a, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [0.0; 3], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
            fe::Selector::Plane { point: [0.0, a, 0.0], normal: [0.0, 1.0, 0.0], tol: 1e-6 },
        ],
        surface_only: true,
    };
    bld.set_fe(
        sh,
        shell(
            vec![union(Shape::Rect { center: [0.5 * a, 0.5 * a], size: [a, a], angle: 0.0 })],
            vec![edges, all_area("surface")],
        ),
    );
    let prm: Vec<(&str, Value)> = ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(true))).collect();
    let s = bld.add("fixed_support", "Support", 100.0, 100.0, &prm);
    bld.con(s, "to", sh, "edges");
    let pr = bld.add("pressure", "Load", 500.0, 100.0, &[("p", n(0.02)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(pr, "surface", sh, "surface");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    p
}

fn bar() -> Project {
    let mut bld = B::new("bar", "");
    let blk = bld.add(
        "fe_solid",
        "Bar",
        300.0,
        160.0,
        &[
            ("element", ch("Tetra 4 (corotational)")),
            ("size", n(0.05)),
            ("min_size", n(0.05)),
            ("E", n(2e11)),
            ("nu", n(0.3)),
            ("rho", n(7800.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(
        blk,
        solid_box(
            [0.0; 3],
            [1.0, 0.2, 0.2],
            vec![
                plane_area("x0", [0.0; 3], [1.0, 0.0, 0.0]),
                plane_area("y0", [0.0; 3], [0.0, 1.0, 0.0]),
                plane_area("z0", [0.0; 3], [0.0, 0.0, 1.0]),
                plane_area("x1", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
        ),
    );
    for (k, (area, mask)) in [("x0", "cx"), ("y0", "cy"), ("z0", "cz")].iter().enumerate() {
        let prm: Vec<(&str, Value)> =
            ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(c == mask))).collect();
        let s = bld.add("fixed_support", &format!("Roller {area}"), 100.0, 80.0 + 80.0 * k as f32, &prm);
        bld.con(s, "to", blk, area);
    }
    let p = bld.add("pressure", "Traction", 500.0, 160.0, &[("p", n(-1e7)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(p, "surface", blk, "x1");
    let mut prj = bld.p;
    static_study(&mut prj);
    prj.study.static_nonlinear = false;
    prj
}

fn answer(r: &CaseResult, plate: bool) -> f64 {
    if plate { last(r, "Plate", "part max displacement |u|") } else { last(r, "Bar", "x1 mean displacement x") }
}

#[test]
fn parallel_static_solves() {
    let models = [(plate(), true), (bar(), false)];
    let alone: Vec<f64> = models
        .iter()
        .map(|(p, pl)| {
            let r = run(p, 0);
            let line = r.log.iter().find(|l| l.contains("direct solver:")).cloned().unwrap_or_default();
            // the plate's matrix is not symmetric: an LU (Accelerate before macOS 15.5: QR) of the build
            let fast = if *pl {
                line.contains("LU") || line.contains("Accelerate QR")
            } else {
                line.contains("LDLᵀ") || line.contains("LU")
            };
            assert!(fast && !line.contains("sparse QR"), "fast factorization expected: {line}");
            answer(&r, *pl)
        })
        .collect();
    assert!(alone.iter().all(|v| v.abs() > 0.0), "{alone:?}");
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..8)
            .map(|t| {
                let models = &models;
                std::thread::Builder::new()
                    .stack_size(64 << 20)
                    .spawn_scoped(sc, move || {
                        let mut out = vec![];
                        for k in 0..3 {
                            let (p, pl) = &models[(t + k) % 2];
                            out.push(((t + k) % 2, answer(&run(p, 0), *pl)));
                        }
                        out
                    })
                    .unwrap()
            })
            .collect();
        for h in handles {
            for (m, v) in h.join().expect("a parallel static solve failed") {
                assert!(rel(v, alone[m]) < 1e-9, "model {m}: {v:e} in parallel vs {:e} alone", alone[m]);
            }
        }
    });
}
