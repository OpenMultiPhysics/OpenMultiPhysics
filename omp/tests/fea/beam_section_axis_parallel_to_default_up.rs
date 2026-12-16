//! A beam whose axis is parallel to the default section Y direction (global +Y) gets a defined section frame: the
//! bridge falls back to +Z for the section Y direction, the same for the nodes and the elements of Euler and
//! Timoshenko beams. The elements used to have no fallback, so their frame was undefined and disagreed with the node
//! frames.
//!
//! Cantilever of 1 m along global +Y, rectangular section wy = 20 mm (section Y direction) × wz = 10 mm, E = 200 GPa,
//! ν = 0, tip force 0.1 N. With the fallback the section Y axis is global Z and the section Z axis global X
//! (Z = X × Y with X = beam axis +Y, Y = +Z), so
//! * a load along −Z bends the stiff direction: δ = P·L³/(3·E·wz·wy³/12) = 25.0 µm,
//! * a load along −X bends the weak direction:  δ = P·L³/(3·E·wy·wz³/12) = 100.0 µm.
//! Tolerance 2 % (as in `beam_rect_section_orientation`; the runs gave 25.000 / 100.00 µm for Euler beams and
//! 25.006 / 100.006 µm for the Timoshenko beam, whose shear deformation adds 0.02 %).

use crate::common::*;

fn tip(element: &str, dir: [f64; 3]) -> [f64; 3] {
    let mut bld = B::new("cantilever along Y", "");
    let bm = bld.add(
        "fe_line",
        "Beam",
        300.0,
        100.0,
        &[
            ("element", ch(element)),
            ("size", n(0.1)),
            ("min_size", n(0.1)),
            ("wy", n(0.02)),
            ("wz", n(0.01)),
            ("E", n(2e11)),
            ("nu", n(0.0)),
            ("rho", n(1000.0)),
            ("gravity", b(false)),
        ],
    );
    bld.set_fe(bm, line(vec![[0.0; 3], [0.0, 1.0, 0.0]], vec![]));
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
fn beam_section_axis_parallel_to_default_up() {
    let (l, e, p, wy, wz) = (1.0f64, 2e11f64, 0.1f64, 0.02f64, 0.01f64);
    let stiff = p * l.powi(3) / (3.0 * e * wz * wy.powi(3) / 12.0);
    let weak = p * l.powi(3) / (3.0 * e * wy * wz.powi(3) / 12.0);
    let mut fails = vec![];
    for el in ["Euler beam", "Tapered Timoshenko beam", "Tapered Timoshenko beam (FPM)"] {
        let z = -tip(el, [0.0, 0.0, -p])[2];
        let x = -tip(el, [-p, 0.0, 0.0])[0];
        for (what, got, exact) in [("load along −Z", z, stiff), ("load along −X", x, weak)] {
            if !got.is_finite() || rel(got, exact) > 0.02 {
                fails.push(format!("{el}, {what}: tip deflection {got:e} vs {exact:e}"));
            }
        }
    }
    assert!(fails.is_empty(), "{fails:#?}");
}
