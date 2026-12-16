//! Orientation of beam sections: a cantilever with a rectangular wy × wz section (wy ≠ wz, wy
//! along the section Y direction) bends about its weak or strong axis depending on the load
//! direction: δz = P·L³/(3·E·wy·wz³/12), δy = P·L³/(3·E·wz·wy³/12), the same for every beam
//! element; a circular section of diameter d gives δ = 64·P·L³/(3·π·E·d⁴).

use crate::common::*;

fn tip(element: &str, circular: bool, dir: [f64; 3]) -> [f64; 3] {
    let (wy, wz) = (0.02, 0.01);
    let mut bld = B::new("cantilever", "");
    let mut prm = vec![
        ("element", ch(element)),
        ("size", n(0.1)),
        ("min_size", n(0.1)),
        ("wy", n(wy)),
        ("wz", n(wz)),
        ("E", n(2e11)),
        ("nu", n(0.0)),
        ("rho", n(1000.0)),
        ("gravity", b(false)),
    ];
    if circular {
        prm.push(("section", ch("Circular")));
    }
    let bm = bld.add("fe_line", "Beam", 300.0, 100.0, &prm);
    bld.set_fe(bm, line(vec![[0.0; 3], [1.0, 0.0, 0.0]], vec![]));
    bld.fix(bm, "end A", 100.0, 100.0);
    let fz = bld.add(
        "force",
        "TipLoad",
        500.0,
        100.0,
        &[("dir", v3(dir[0], dir[1], dir[2])), ("fn", f(FnSpec::Const { v: 1.0 }))],
    );
    bld.con(fz, "to", bm, "end B");
    let mut p = bld.p;
    static_study(&mut p);
    p.study.static_nonlinear = false;
    let r = run(&p, 0);
    [
        last(&r, "Beam", "end B displacement x"),
        last(&r, "Beam", "end B displacement y"),
        last(&r, "Beam", "end B displacement z"),
    ]
}

#[test]
fn beam_rect_section_orientation() {
    let (l, e, p) = (1.0f64, 2e11f64, 0.1f64);
    let (wy, wz, d) = (0.02f64, 0.01f64, 0.02f64);
    let dz = p * l.powi(3) / (3.0 * e * wy * wz.powi(3) / 12.0);
    let dy = p * l.powi(3) / (3.0 * e * wz * wy.powi(3) / 12.0);
    let dc = 64.0 * p * l.powi(3) / (3.0 * std::f64::consts::PI * e * d.powi(4));
    let mut fails = vec![];
    for el in [
        "Euler beam",
        "IGA beam (Cosserat rod)",
        "Tapered Timoshenko beam",
        "Tapered Timoshenko beam (FPM)",
        "ANCF beam 3243",
        "ANCF beam 3333",
    ] {
        let tol = if el.starts_with("ANCF") { 0.03 } else { 0.02 };
        let z = -tip(el, false, [0.0, 0.0, -p])[2];
        let y = -tip(el, false, [0.0, -p, 0.0])[1];
        let c = -tip(el, true, [0.0, 0.0, -p])[2];
        for (what, got, exact) in [("load z (weak axis)", z, dz), ("load y (strong axis)", y, dy), ("circular", c, dc)]
        {
            if rel(got, exact) >= tol {
                fails.push(format!("{el} {what}: {got:.4e} vs {exact:.4e}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
