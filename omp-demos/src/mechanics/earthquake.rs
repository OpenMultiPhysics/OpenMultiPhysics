use crate::prelude::*;

/// A 2 m floor slab with its halves of the four corner columns: up to mid-storey height (`above`) and down from it
/// (`below`), each with a splice plate where the bushing that stands for the columns acts. With `footing`, grade beams
/// under the slab.
fn floor_asset(name: &str, above: bool, below: bool, footing: bool) -> GeometryAsset {
    let bx =
        |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let mut shapes = vec![("Slab", bx([0.0; 3], [2.0, 2.0, 0.2]))];
    // local heights: slab faces at 0.1 m, the joint between the halves 0.75 m away with a 40 mm gap
    for (k, (x, y)) in [(-0.85, -0.85), (0.85, -0.85), (-0.85, 0.85), (0.85, 0.85)].into_iter().enumerate() {
        for (on, s, column, plate) in [
            (
                above,
                1.0,
                ["Column up 1", "Column up 2", "Column up 3", "Column up 4"],
                ["Splice up 1", "Splice up 2", "Splice up 3", "Splice up 4"],
            ),
            (
                below,
                -1.0,
                ["Column down 1", "Column down 2", "Column down 3", "Column down 4"],
                ["Splice down 1", "Splice down 2", "Splice down 3", "Splice down 4"],
            ),
        ] {
            if on {
                shapes.push((column[k], bx([x, y, s * 0.405], [0.1, 0.1, 0.65])));
                shapes.push((plate[k], bx([x, y, s * 0.7225], [0.18, 0.18, 0.015])));
            }
        }
    }
    if footing {
        shapes.push(("Grade beam front", bx([0.0, -0.85, -0.18], [2.0, 0.25, 0.18])));
        shapes.push(("Grade beam rear", bx([0.0, 0.85, -0.18], [2.0, 0.25, 0.18])));
    }
    cad_union(name, shapes)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Earthquake",
        "After demo_MBS_earthquake: a two-storey frame of floors on elastic columns (bushings) stands on a foundation shaken horizontally by a Prescribed Motion (x = 5 cm·(cos 2π·1.5 t − 1): the foundation starts at rest, then sways 10 cm peak to peak at 1.5 Hz). The columns of each storey are drawn in two halves that meet where its bushing acts.",
    );
    // mass and inertia of a plain 2 x 2 x 0.2 m slab; the columns and beams are drawn only
    let slab = |b: &mut B, name: &str, y: f32, m: f64, z: f64| {
        let inertia = v3(m * 4.04 / 12.0, m * 4.04 / 12.0, m * 8.0 / 12.0);
        let params = [
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("inertia", inertia),
            ("pos", v3(0.0, 0.0, z)),
        ];
        b.add("body", name, 400.0, y, &params)
    };
    let base = slab(&mut b, "Foundation", 400.0, 1000.0, -0.1);
    b.set_geom(base, floor_asset("Foundation", true, false, true));
    let shake = b.add(
        "prescribed_motion",
        "Ground motion",
        160.0,
        400.0,
        &[
            ("x", f(FnSpec::Sine { amp: 0.05, freq: 1.5, phase: std::f64::consts::FRAC_PI_2, offset: -0.05 })),
            ("z", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    let f1 = slab(&mut b, "Floor1", 240.0, 500.0, 1.5);
    b.set_geom(f1, floor_asset("Floor1", true, true, false));
    let f2 = slab(&mut b, "Floor2", 80.0, 500.0, 3.0);
    b.set_geom(f2, floor_asset("Floor2", false, true, false));
    let c1 = b.add(
        "bushing",
        "Columns1",
        620.0,
        320.0,
        &[
            ("pos", v3(0.0, 0.0, 0.75)),
            ("kt", v3(2e5, 2e5, 1e8)),
            ("ct", v3(500.0, 500.0, 1e4)),
            ("kr", v3(1e7, 1e7, 1e7)),
            ("cr", v3(100.0, 100.0, 100.0)),
        ],
    );
    let c2 = b.add(
        "bushing",
        "Columns2",
        620.0,
        160.0,
        &[
            ("pos", v3(0.0, 0.0, 2.25)),
            ("kt", v3(2e5, 2e5, 1e8)),
            ("ct", v3(500.0, 500.0, 1e4)),
            ("kr", v3(1e7, 1e7, 1e7)),
            ("cr", v3(100.0, 100.0, 100.0)),
        ],
    );
    b.con(shake, "to", base, "frame");
    b.con(c1, "A", f1, "frame");
    b.con(c1, "B", base, "frame");
    b.con(c2, "A", f2, "frame");
    b.con(c2, "B", f1, "frame");
    let s = &mut b.p.study;
    s.t_end = 6.0;
    s.dt = 1e-3;
    s.out_dt = 0.02;
    b.p
}
