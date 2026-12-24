use crate::prelude::*;
use BoolOpOrMod::{Subtract, Union};

/// Seven lock-formulation joints, each between two free bodies (A: 1 kg, 0.02 kg m2; B: 3 kg, 0.06 kg m2) whose
/// centres of mass coincide at the joint point, so a constraint force produces no torque on either body.
/// Rows: (name, kind, locked translation axes, locked rotation axes).
const JOINTS: [(&str, &str, &str, &str); 7] = [
    ("Plane", "point_plane", "z", ""),
    ("Line", "point_line", "yz", ""),
    ("Oldham", "oldham", "z", "xyz"),
    ("Align", "align", "", "xyz"),
    ("RevPris", "rev_prismatic", "yz", "xy"),
    ("Dist", "distance_z", "z", ""),
    ("Parallel", "parallel", "", "xy"),
];

/// The components of `v` on the axes named in `axes`, the others zero.
fn on_axes(v: [f64; 3], axes: &str) -> [f64; 3] {
    [0usize, 1, 2].map(|k| if axes.contains(['x', 'y', 'z'][k]) { v[k] } else { 0.0 })
}

fn block(c: [f64; 3], size: [f64; 3]) -> GeomOp {
    GeomOp::Box { center: pv3(c), size: pv3(size), rot_deg: pv3([0.0; 3]) }
}

fn rod(a: [f64; 3], b: [f64; 3], r: f64) -> GeomOp {
    GeomOp::Cylinder { a: pv3(a), b: pv3(b), radius: pnum(r) }
}

fn ring(z: f64, major: f64, minor: f64) -> GeomOp {
    GeomOp::Torus { center: pv3([0.0, 0.0, z]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(major), minor: pnum(minor) }
}

/// Bodies A and B of a pair, drawn around the common joint point so that the free and locked motions can be read off.
fn pair_assets(name: &str, kind: &str) -> (GeometryAsset, GeometryAsset) {
    let (a, b) = match kind {
        // a puck on a plate
        "point_plane" => (
            vec![
                ("Puck", Union, rod([0.0, 0.0, -0.05], [0.0, 0.0, 0.05], 0.14)),
                ("Knob", Union, rod([0.0; 3], [0.0, 0.0, 0.1], 0.045)),
            ],
            vec![("Plate", Union, block([0.0, 0.0, -0.075], [0.8, 0.8, 0.05]))],
        ),
        // a sleeve on a round bar along x
        "point_line" => (
            vec![
                ("Sleeve", Union, rod([-0.14, 0.0, 0.0], [0.14, 0.0, 0.0], 0.11)),
                ("Bore", Subtract, rod([-0.2, 0.0, 0.0], [0.2, 0.0, 0.0], 0.05)),
            ],
            vec![
                ("Bar", Union, rod([-0.55, 0.0, 0.0], [0.55, 0.0, 0.0], 0.045)),
                ("End block 1", Union, block([-0.55, 0.0, 0.0], [0.08, 0.16, 0.16])),
                ("End block 2", Union, block([0.55, 0.0, 0.0], [0.08, 0.16, 0.16])),
            ],
        ),
        // middle disc with a tongue on each face, between a slot along x below and a slot along y above
        "oldham" => (
            vec![
                ("Middle disc", Union, rod([0.0, 0.0, -0.025], [0.0, 0.0, 0.025], 0.2)),
                ("Lower tongue", Union, block([0.0, 0.0, -0.045], [0.34, 0.07, 0.05])),
                ("Upper tongue", Union, block([0.0, 0.0, 0.045], [0.07, 0.34, 0.05])),
            ],
            vec![
                ("Lower hub", Union, rod([0.0, 0.0, -0.13], [0.0, 0.0, -0.04], 0.3)),
                ("Lower slot", Subtract, block([0.0, 0.0, -0.045], [0.7, 0.08, 0.05])),
                ("Upper jaw 1", Union, block([-0.07, 0.0, 0.05], [0.06, 0.66, 0.05])),
                ("Upper jaw 2", Union, block([0.07, 0.0, 0.05], [0.06, 0.66, 0.05])),
                ("Jaw bridge 1", Union, block([0.0, -0.33, 0.05], [0.2, 0.05, 0.05])),
                ("Jaw bridge 2", Union, block([0.0, 0.33, 0.05], [0.2, 0.05, 0.05])),
                ("Side post 1", Union, block([0.0, -0.33, -0.03], [0.06, 0.05, 0.16])),
                ("Side post 2", Union, block([0.0, 0.33, -0.03], [0.06, 0.05, 0.16])),
                ("Post foot 1", Union, block([0.0, -0.29, -0.1], [0.06, 0.1, 0.05])),
                ("Post foot 2", Union, block([0.0, 0.29, -0.1], [0.06, 0.1, 0.05])),
            ],
        ),
        // a cube inside a cube frame of the same orientation
        "align" => {
            let mut cage = Vec::new();
            let edges = [
                ["Edge x1", "Edge x2", "Edge x3", "Edge x4"],
                ["Edge y1", "Edge y2", "Edge y3", "Edge y4"],
                ["Edge z1", "Edge z2", "Edge z3", "Edge z4"],
            ];
            for (axis, names) in edges.iter().enumerate() {
                for (k, edge) in names.iter().enumerate() {
                    let (u, v) = (if k % 2 == 0 { -0.22 } else { 0.22 }, if k / 2 == 0 { -0.22 } else { 0.22 });
                    let (mut c, mut size) = ([0.0; 3], [0.04; 3]);
                    c[(axis + 1) % 3] = u;
                    c[(axis + 2) % 3] = v;
                    size[axis] = 0.48;
                    cage.push((*edge, Union, block(c, size)));
                }
            }
            (vec![("Core", Union, block([0.0; 3], [0.2, 0.2, 0.2]))], cage)
        }
        // a pin with a head in a slot between two bars along x
        "rev_prismatic" => (
            vec![
                ("Pin", Union, rod([0.0, 0.0, -0.09], [0.0, 0.0, 0.09], 0.065)),
                ("Head", Union, rod([0.0, 0.0, 0.065], [0.0, 0.0, 0.11], 0.12)),
            ],
            vec![
                ("Slot bar 1", Union, block([0.0, -0.11, 0.0], [0.9, 0.08, 0.09])),
                ("Slot bar 2", Union, block([0.0, 0.11, 0.0], [0.9, 0.08, 0.09])),
                ("End block 1", Union, block([-0.47, 0.0, 0.0], [0.07, 0.3, 0.11])),
                ("End block 2", Union, block([0.47, 0.0, 0.0], [0.07, 0.3, 0.11])),
            ],
        ),
        // a disc kept level with a flat ring
        "distance_z" => (
            vec![("Disc", Union, rod([0.0, 0.0, -0.04], [0.0, 0.0, 0.04], 0.14))],
            vec![
                ("Ring", Union, rod([0.0, 0.0, -0.04], [0.0, 0.0, 0.04], 0.38)),
                ("Opening", Subtract, rod([0.0, 0.0, -0.1], [0.0, 0.0, 0.1], 0.28)),
            ],
        ),
        // a disc on a shaft inside a cage of two rings
        _ => (
            vec![
                ("Disc", Union, rod([0.0, 0.0, -0.025], [0.0, 0.0, 0.025], 0.14)),
                ("Shaft", Union, rod([0.0, 0.0, -0.22], [0.0, 0.0, 0.22], 0.035)),
            ],
            vec![
                ("Lower ring", Union, ring(-0.17, 0.3, 0.025)),
                ("Upper ring", Union, ring(0.17, 0.3, 0.025)),
                ("Post 1", Union, rod([0.3, 0.0, -0.17], [0.3, 0.0, 0.17], 0.02)),
                ("Post 2", Union, rod([-0.15, 0.26, -0.17], [-0.15, 0.26, 0.17], 0.02)),
                ("Post 3", Union, rod([-0.15, -0.26, -0.17], [-0.15, -0.26, 0.17], 0.02)),
            ],
        ),
    };
    (cad_csg(&format!("{name}A"), a), cad_csg(&format!("{name}B"), b))
}

pub fn build() -> Project {
    let (ma, mb, ia, ib) = (1.0, 3.0, 0.02, 0.06);
    let (force, moment) = ([2.0, 3.0, 5.0], [0.016, 0.012, 0.008]);
    let mut b = B::new(
        "Lock joints between two bodies: free and locked degrees of freedom",
        "Seven lock-formulation joints (Point on Plane, Point on Line, Oldham coupling, Align, Revolute-Prismatic, Distance Along Axis with distance 0, Parallel axes), each between two free bodies A (1 kg, 0.02 kg m2) and B (3 kg, 0.06 kg m2) whose centres of mass coincide at the joint point (frame axes = world axes, joint axis z), without gravity. Body A carries a force through its centre of mass along the translation axes the joint locks, and a moment about the rotation axes it locks (the force vector is fixed in the body, the moment in space; both are small so the bodies turn by less than 0.03 rad in the 0.5 s run). \
         A locked coordinate is common to both bodies: they move as one mass, a = F / (m_A + m_B) = 1.25 m/s2 for the 5 N on the z axis, so z = a t^2 / 2 = 0.156 m at 0.5 s, and the joint carries the share of the load that accelerates B, F m_B / (m_A + m_B) = 3.75 N; likewise the moment 0.016 N m about x turns both at alpha = M / (I_A + I_B) = 0.2 rad/s2 and the joint carries I_B alpha = 0.012 N m. A free coordinate is not carried: a body pushed along it alone would move at F / m_A and leave B at rest. \
         Free and locked axes of each joint (translations / rotations): Point on Plane: x y free / all free, z locked; Point on Line: x free, y z locked / all rotations free; Oldham: x y free, z locked / all rotations locked; Align: all translations free / all rotations locked; Revolute-Prismatic: x free, y z locked / rotation about z free, x y locked; Distance Along Axis: x y free, z locked / all rotations free; Parallel axes: all translations free / rotation about z free, x y locked. The test joint_two_body_dofs loads the free axes instead (initial velocities) and checks momentum sharing along the locked ones. Each pair is drawn around the joint point as a mechanism with the same freedoms (puck on plate, sleeve on bar, Oldham disc with tongues and slots, cube in a cube frame, pin in slot, disc in ring, disc in ring cage); the mass properties are the ones given above.",
    );
    let mut row = 0.0f32;
    for (name, kind, lt, lr) in JOINTS {
        let y = 90.0 + 140.0 * row;
        let p = v3(0.0, 3.0 * row as f64, 0.0);
        let body = |b: &mut B, n_: &str, x: f32, m: f64, i_: f64| {
            b.add(
                "body",
                n_,
                x,
                y,
                &[
                    ("mass_mode", ch("Given mass, COM and inertia")),
                    ("mass", n(m)),
                    ("inertia", v3(i_, i_, i_)),
                    ("pos", p.clone()),
                ],
            )
        };
        let a = body(&mut b, &format!("{name}A"), 260.0, ma, ia);
        let bb = body(&mut b, &format!("{name}B"), 640.0, mb, ib);
        let (shape_a, shape_b) = pair_assets(name, kind);
        b.set_geom(a, shape_a);
        b.set_geom(bb, shape_b);
        // Align locks all three rotations and has no axis of its own
        let mut jp = vec![("pos", p.clone())];
        if kind != "align" {
            jp.push(("axis", v3(0.0, 0.0, 1.0)));
        }
        if kind == "distance_z" {
            jp.push(("distance", n(0.0)));
        }
        let j = b.add(kind, name, 450.0, y, &jp);
        b.con(j, "A", a, "frame");
        b.con(j, "B", bb, "frame");
        let fv = on_axes(force, lt);
        let fl = b.add(
            "force",
            &format!("{name}F"),
            90.0,
            y - 35.0,
            &[
                ("type", ch("Force")),
                ("dir", v3(fv[0], fv[1], fv[2])),
                ("point", v3(0.0, 0.0, 0.0)),
                ("local", Value::Bool(true)),
            ],
        );
        b.con(fl, "to", a, "frame");
        let mv = on_axes(moment, lr);
        let ml = b.add(
            "force",
            &format!("{name}M"),
            90.0,
            y + 35.0,
            &[("type", ch("Moment")), ("dir", v3(mv[0], mv[1], mv[2]))],
        );
        b.con(ml, "to", a, "frame");
        row += 1.0;
    }
    let s = &mut b.p.study;
    s.t_end = 0.5;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    s.gravity = [0.0; 3];
    b.p
}
