#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Integrator, Project, StudyKind, Value};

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

pub fn build() -> Project {
    let (ma, mb, ia, ib) = (1.0, 3.0, 0.02, 0.06);
    let (force, moment) = ([2.0, 3.0, 5.0], [0.016, 0.012, 0.008]);
    let mut b = B::new(
        "Lock joints between two bodies: free and locked degrees of freedom",
        "Seven lock-formulation joints (Point on Plane, Point on Line, Oldham coupling, Align, Revolute-Prismatic, Distance Along Axis with distance 0, Parallel axes), each between two free bodies A (1 kg, 0.02 kg m2) and B (3 kg, 0.06 kg m2) whose centres of mass coincide at the joint point (frame axes = world axes, joint axis z), without gravity. Body A carries a force through its centre of mass along the translation axes the joint locks, and a moment about the rotation axes it locks (the force vector is fixed in the body, the moment in space; both are small so the bodies turn by less than 0.03 rad in the 0.5 s run). \
         A locked coordinate is common to both bodies: they move as one mass, a = F / (m_A + m_B) = 1.25 m/s2 for the 5 N on the z axis, so z = a t^2 / 2 = 0.156 m at 0.5 s, and the joint carries the share of the load that accelerates B, F m_B / (m_A + m_B) = 3.75 N; likewise the moment 0.016 N m about x turns both at alpha = M / (I_A + I_B) = 0.2 rad/s2 and the joint carries I_B alpha = 0.012 N m. A free coordinate is not carried: a body pushed along it alone would move at F / m_A and leave B at rest. \
         Free and locked axes of each joint (translations / rotations): Point on Plane: x y free / all free, z locked; Point on Line: x free, y z locked / all rotations free; Oldham: x y free, z locked / all rotations locked; Align: all translations free / all rotations locked; Revolute-Prismatic: x free, y z locked / rotation about z free, x y locked; Distance Along Axis: x y free, z locked / all rotations free; Parallel axes: all translations free / rotation about z free, x y locked. The test joint_two_body_dofs loads the free axes instead (initial velocities) and checks momentum sharing along the locked ones.",
    );
    let mut row = 0.0f32;
    for (name, kind, lt, lr) in JOINTS {
        let y = 90.0 + 140.0 * row;
        let p = v3(0.0, 3.0 * row as f64, 0.0);
        let body = |b: &mut B, n_: &str, x: f32, m: f64, i_: f64| {
            b.add("body", n_, x, y, &[("mass_mode", ch("Given mass and inertia")), ("mass", n(m)), ("inertia", v3(i_, i_, i_)), ("pos", p.clone())])
        };
        let a = body(&mut b, &format!("{name}A"), 260.0, ma, ia);
        let bb = body(&mut b, &format!("{name}B"), 640.0, mb, ib);
        b.set_geom(a, sphere_asset(&format!("{name}A"), [0.0; 3], 0.1));
        b.set_geom(bb, box_asset(&format!("{name}B"), [0.0; 3], [0.3, 0.3, 0.3], [0.0; 3]));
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
        let fl = b.add("force", &format!("{name}F"), 90.0, y - 35.0, &[("type", ch("Force")), ("dir", v3(fv[0], fv[1], fv[2])), ("point", v3(0.0, 0.0, 0.0)), ("local", Value::Bool(true))]);
        b.con(fl, "to", a, "frame");
        let mv = on_axes(moment, lr);
        let ml = b.add("force", &format!("{name}M"), 90.0, y + 35.0, &[("type", ch("Moment")), ("dir", v3(mv[0], mv[1], mv[2]))]);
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
