use crate::prelude::*;

/// Bed with two guide ways under the range of the table (x from 0 to 0.5 m, z from -0.1 to 0.1 m).
fn bed_asset() -> GeometryAsset {
    let bx = |c: [f64; 3], s: [f64; 3]| GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) };
    cad_union(
        "Bed",
        vec![
            ("Bed plate", bx([0.25, 0.0, -0.17], [0.82, 0.24, 0.03])),
            ("Front way", bx([0.25, -0.07, -0.148], [0.8, 0.03, 0.016])),
            ("Rear way", bx([0.25, 0.07, -0.148], [0.8, 0.03, 0.016])),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Imposed motion",
        "After demo_MBS_imposed_motion: a body follows an imposed trajectory (ChLinkMotionImposed): X from a table (as imported from a CSV file), Z a sine, plus a rotation about Z. Check: the body follows the table (x = 0.125 m at 0.25 s, 0.5 m from 1 s to 2 s, 0 at 3 s), z = 0.1 sin(2 pi t) m (0.1 m at 0.25 s) and a yaw ramp of 1 rad/s (3 rad = 171.89 deg at 3 s); the run reproduces all of these to six digits. The follower is an imported motion table with a locating peg that shows the yaw, above a fixed bed.",
    );
    let blk = b.add(
        "body",
        "Follower",
        400.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1.0)),
            ("inertia", v3(0.0125 / 12.0, 0.0425 / 12.0, 0.05 / 12.0)),
        ],
    );
    import_step(&mut b, blk, "joint_motion_table");
    let pm = b.add(
        "prescribed_motion",
        "Trajectory",
        200.0,
        200.0,
        &[
            ("x", f(FnSpec::Table { pts: vec![[0.0, 0.0], [1.0, 0.5], [2.0, 0.5], [3.0, 0.0]] })),
            ("z", f(FnSpec::Sine { amp: 0.1, freq: 1.0, phase: 0.0, offset: 0.0 })),
            ("angle", f(FnSpec::Ramp { y0: 0.0, slope: 1.0 })),
        ],
    );
    b.con(pm, "to", blk, "frame");
    b.note(80.0, 40.0, "Each history can be imported from a CSV file (Data file option in the function editor).");
    let bed = b.add("body", "Bed", 600.0, 120.0, &[("fixed", yes())]);
    b.p.comp_mut(bed).unwrap().material = Some("steel_s355".into());
    b.set_geom(bed, bed_asset());
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
