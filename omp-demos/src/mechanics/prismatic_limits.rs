use crate::prelude::*;

/// Box in the frame of the 45 deg guide: `s` along the travel, `h` normal to it, from the middle of the travel.
fn tilted(s: f64, h: f64, y: f64, size: [f64; 3]) -> GeomOp {
    let c = std::f64::consts::FRAC_1_SQRT_2;
    GeomOp::Box { center: pv3([c * (s + h), y, c * (h - s)]), size: pv3(size), rot_deg: pv3([0.0, 45.0, 0.0]) }
}

/// Saddle that rides on the guide rail: top plate and two side skirts.
fn block_asset() -> GeometryAsset {
    cad_union(
        "Block",
        vec![
            ("Saddle", tilted(0.0, 0.011, 0.0, [0.2, 0.2, 0.118])),
            ("Front skirt", tilted(0.0, -0.069, 0.058, [0.2, 0.026, 0.046])),
            ("Rear skirt", tilted(0.0, -0.069, -0.058, [0.2, 0.026, 0.046])),
        ],
    )
}

/// Inclined rail with its two end stops on columns down to the floor; the origin is the middle of the travel.
fn rail_bed_asset() -> GeometryAsset {
    let c = std::f64::consts::FRAC_1_SQRT_2;
    // columns under the rail at s = -0.6 m and s = +0.6 m, down to 1 m below the middle of the travel
    let column = |s: f64, z_top: f64| {
        let h = z_top + 1.0;
        GeomOp::Box {
            center: pv3([c * (s - 0.08), 0.0, z_top - 0.5 * h]),
            size: pv3([0.06, 0.06, h]),
            rot_deg: pv3([0.0; 3]),
        }
    };
    let foot = |s: f64| GeomOp::Box {
        center: pv3([c * (s - 0.08), 0.0, -0.99]),
        size: pv3([0.22, 0.22, 0.02]),
        rot_deg: pv3([0.0; 3]),
    };
    cad_union(
        "RailBed",
        vec![
            ("Rail", tilted(0.0, -0.07, 0.0, [1.32, 0.084, 0.04])),
            ("Lower stop", tilted(0.63, -0.01, 0.0, [0.06, 0.08, 0.08])),
            ("Upper stop", tilted(-0.63, -0.01, 0.0, [0.06, 0.08, 0.08])),
            ("Upper column", column(-0.6, c * 0.52)),
            ("Lower column", column(0.6, c * -0.68)),
            ("Upper foot", foot(-0.6)),
            ("Lower foot", foot(0.6)),
        ],
    )
}

pub fn build() -> Project {
    let mut b = B::new(
        "Prismatic limits",
        "After demo_MBS_prismatic_limits: a block slides down an inclined prismatic guide whose travel is limited to [−0.5, 0.5] m (ChLinkLockPrismatic with LimitZ). Checks: on the 45 deg guide the block accelerates at g sin 45 deg = 6.94 m/s^2 (x velocity 0.981 m/s at 0.2 s, as g/2 * t) and hits the stop at 0.5 m of travel after sqrt(2 * 0.5 / 6.94) = 0.380 s, where it stays: x = 0.5 cos 45 deg = 0.3536 m, z = 0.6464 m (run: 0.3536 / 0.6464 m, at rest from 0.4 s). The saddle rides on a rail whose end blocks sit at the two travel limits.",
    );
    let gnd = b.add("ground", "Ground", 80.0, 300.0, &[]);
    let blk = b.add(
        "body",
        "Block",
        380.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(5.0)),
            ("inertia", v3(0.4 / 12.0, 0.4 / 12.0, 0.4 / 12.0)),
            ("pos", v3(0.0, 0.0, 1.0)),
        ],
    );
    b.set_geom(blk, block_asset());
    let j = b.add(
        "prismatic",
        "Rail",
        230.0,
        200.0,
        &[
            ("pos", v3(0.0, 0.0, 1.0)),
            ("axis", v3(std::f64::consts::FRAC_1_SQRT_2, 0.0, -std::f64::consts::FRAC_1_SQRT_2)),
            ("limits", Value::Bool(true)),
            ("lim_min", n(-0.5)),
            ("lim_max", n(0.5)),
        ],
    );
    b.con(j, "A", blk, "frame");
    b.con(j, "B", gnd, "frame");
    let bed = b.add("body", "RailBed", 80.0, 160.0, &[("fixed", yes()), ("pos", v3(0.0, 0.0, 1.0))]);
    b.p.comp_mut(bed).unwrap().material = Some("steel_s355".into());
    b.set_geom(bed, rail_bed_asset());
    let s = &mut b.p.study;
    s.t_end = 3.0;
    s.dt = 1e-3;
    s.out_dt = 0.01;
    b.p
}
