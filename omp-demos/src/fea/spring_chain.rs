use crate::prelude::*;

/// The 5 kg hanging weight: three slotted disks of 90 mm on a spindle. The origin is the center of the middle disk.
fn weight_asset() -> GeometryAsset {
    let cyl =
        |z0: f64, z1: f64, r: f64| GeomOp::Cylinder { a: pv3([0.0, 0.0, z0]), b: pv3([0.0, 0.0, z1]), radius: pnum(r) };
    cad_union(
        "Mass",
        vec![
            ("Lower disk", cyl(-0.05, -0.019, 0.045)),
            ("Middle disk", cyl(-0.0165, 0.0165, 0.045)),
            ("Upper disk", cyl(0.019, 0.05, 0.045)),
            ("Spindle", cyl(-0.056, 0.064, 0.012)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Spring chain",
        "A chain of 10 ChElementSpring elements (FE Line Part) hanging from a support with a mass at its end. Checks: ten springs of 5000 N/m in series give 500 N/m, so the 5 kg mass sags m g / k = 0.0981 m statically; released at the unstretched length it swings to twice that, 0.196 m (run: 0.194 m, the small damping removes the rest), with period 2 pi sqrt(m / k) = 0.628 s (run: 0.628 s).",
    );
    let c = b.add("fe_line", "Chain", 320.0, 200.0, &[("element", ch("Spring-damper")), ("k", n(5e3)), ("c", n(2.0))]);
    b.set_geom(c, line_asset(vec![[0.0; 3], [0.0, 0.0, -1.0]], vec![], 0.1));
    b.fix(c, "end A", 120.0, 200.0);
    // inertia of a 5 kg ball of 50 mm radius; the slotted weight is only drawn
    let j = 0.4 * 5.0 * 0.05 * 0.05;
    let m = b.add(
        "body",
        "Mass",
        520.0,
        200.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(5.0)),
            ("inertia", v3(j, j, j)),
            ("pos", v3(0.0, 0.0, -1.0)),
        ],
    );
    b.set_geom(m, weight_asset());
    b.con(c, "end B", m, "frame");
    let s = &mut b.p.study;
    s.t_end = 2.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
