//! Section resultants of FE line parts: a cantilever of length L with a tip load P has the shear
//! force |Vz| = P along its span and the root bending moment |My| = P·L (statics); an axially
//! loaded truss bar carries N = P and σ = P/A. IGA and ANCF beams recover the resultants by nodal
//! equilibrium (exact for this statically determinate case), the others evaluate them in the elements.

use crate::common::*;

#[test]
fn fe_section_forces() {
    let (l, w, e, p) = (1.0f64, 0.01f64, 2e11f64, 0.1f64);
    let mut fails = vec![];
    let mut check = |what: String, got: f64, exact: f64| {
        if rel(got, exact) >= 0.01 {
            fails.push(format!("{what}: {got:.6e} vs {exact:.6e}"));
        }
    };
    for el in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam", "ANCF beam 3243", "ANCF beam 3333"] {
        let r = run(&beam_cantilever(el, l, w, e, p, 0.1), 0);
        check(format!("{el} Vz"), last(&r, "Beam", "section shear force Vz (peak)").abs(), p);
        check(format!("{el} My"), last(&r, "Beam", "section bending moment My (peak)").abs(), p * l);
    }

    // the simple Beam kind (ChBuilderBeamEuler)
    let mut bld = B::new("builder cantilever", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[("element", ch("Euler beam")), ("E", n(e)), ("nu", n(0.3)), ("rho", n(1000.0)), ("wy", n(w)), ("wz", n(w))],
    );
    bld.set_geom(
        bm,
        line_asset(
            vec![[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
            vec![geom_iface("all nodes", GeomEntityKind::Point, GeomSelector::All)],
            l / 10.0,
        ),
    );
    bld.fix(bm, "end A", 100.0, 100.0);
    let fz =
        bld.add("force", "TipLoad", 500.0, 100.0, &[("dir", v3(0.0, 0.0, -p)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(fz, "to", bm, "end B");
    let mut pr = bld.p;
    static_study(&mut pr);
    let r = run(&pr, 0);
    check("Beam kind Vz".into(), last(&r, "Beam", "section shear force Vz (peak)").abs(), p);
    check("Beam kind My".into(), last(&r, "Beam", "section bending moment My (peak)").abs(), p * l);

    // truss bar along x: fixed at end A, end B on a roller (y, z held), pulled along x
    let (d, pb) = (0.01f64, 1000.0f64);
    let area = std::f64::consts::PI * d * d / 4.0;
    let mut bld = B::new("bar", "");
    let bar = bld.add(
        "fe_line",
        "Bar",
        300.0,
        100.0,
        &[
            ("element", ch("Truss bar")),
            ("size", n(l)),
            ("min_size", n(l)),
            ("d", n(d)),
            ("E", n(e)),
            ("nu", n(0.3)),
            ("rho", n(1000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bar, line(vec![[0.0; 3], [l, 0.0, 0.0]], vec![]));
    bld.fix(bar, "end A", 100.0, 100.0);
    let prm: Vec<(&str, Value)> =
        ["cx", "cy", "cz", "crx", "cry", "crz"].iter().map(|c| (*c, b(*c == "cy" || *c == "cz"))).collect();
    let roller = bld.add("fixed_support", "Roller", 100.0, 200.0, &prm);
    bld.con(roller, "to", bar, "end B");
    let fx = bld.add("force", "Pull", 500.0, 100.0, &[("dir", v3(pb, 0.0, 0.0)), ("fn", f(FnSpec::Const { v: 1.0 }))]);
    bld.con(fx, "to", bar, "end B");
    let mut pr = bld.p;
    static_study(&mut pr);
    pr.study.static_nonlinear = false;
    let r = run(&pr, 0);
    check("bar N".into(), last(&r, "Bar", "section axial force N (peak)"), pb);
    check("bar σ".into(), last(&r, "Bar", "axial stress (peak)"), pb / area);

    // linear static section forces on straight cantilevers (small and moderate load) and curved beams_iga
    for el in ["Euler beam", "IGA beam (Cosserat rod)", "Tapered Timoshenko beam"] {
        for p_lin in [0.1, 20.0] {
            let mut pr = beam_cantilever(el, l, w, e, p_lin, 0.1);
            pr.study.static_nonlinear = false;
            let r = run(&pr, 0);
            check(format!("{el} linear P={p_lin} Vz"), last(&r, "Beam", "section shear force Vz (peak)").abs(), p_lin);
            check(
                format!("{el} linear P={p_lin} My"),
                last(&r, "Beam", "section bending moment My (peak)").abs(),
                p_lin * l,
            );
        }
    }
    let mut pr_iga = demo_id("beams_iga");
    pr_iga.study.static_nonlinear = false;
    pr_iga.study.gravity = [0.0; 3];
    let r_iga = run(&pr_iga, 0);
    check("beams_iga linear Vy".into(), last(&r_iga, "Rod", "section shear force Vy (peak)").abs(), 20.0);

    assert!(fails.is_empty(), "{fails:#?}");
}
