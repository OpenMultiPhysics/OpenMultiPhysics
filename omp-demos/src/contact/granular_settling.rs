//! Granular settling on Chrono::Multicore (after Chrono's btest_MCORE_settling).
use crate::prelude::*;

/// One bin wall of outer size `size` at `pos`: a panel on the inner face (0.30 m from the bin axis) in a frame of top
/// rim, middle stiffener and plinth down to the floor top at z = -0.04 m; the walls across x also carry the corner posts.
fn bin_wall_asset(name: &str, pos: [f64; 3], size: [f64; 3]) -> GeometryAsset {
    let across_x = size[0] < size[1];
    let (axis, len) = if across_x { (0, size[1]) } else { (1, size[0]) };
    let out = pos[axis].signum();
    // box from (thickness, length, height) coordinates
    let bx = |u: f64, v: f64, z: f64, du: f64, dv: f64, dz: f64| {
        let (c, s) = if across_x { ([u, v, z], [du, dv, dz]) } else { ([v, u, z], [dv, du, dz]) };
        GeomOp::Box { center: pv3(c), size: pv3(s), rot_deg: pv3([0.0; 3]) }
    };
    let mut parts = vec![
        ("Panel", bx(-out * 0.014, 0.0, 0.0, 0.012, len, 0.40)),
        ("Top rim", bx(0.0, 0.0, 0.19, 0.04, len, 0.02)),
        ("Plinth", bx(0.0, 0.0, -0.2195, 0.04, len, 0.041)),
        ("Middle stiffener", bx(0.0, 0.0, -0.02, 0.04, 0.03, 0.44)),
    ];
    if across_x {
        parts.push(("Corner post rear", bx(0.0, -0.32, -0.02, 0.04, 0.04, 0.44)));
        parts.push(("Corner post front", bx(0.0, 0.32, -0.02, 0.04, 0.04, 0.44)));
    }
    cad_union(name, parts)
}

pub fn build() -> Project {
    let mut b = B::new(
        "Granular settling",
        "After Chrono's btest_MCORE_settling: about 1200 spheres (r = 2 cm, ρ = 2000 kg/m³) generated on a lattice settle in a fixed bin under gravity with smooth (SMC) contact. With this many colliding bodies the model runs on Chrono::Multicore (ChSystemMulticoreSMC: parallel collision detection and solver; Run Setup → Multicore = Auto), about 5 times faster than the standard ChSystemSMC (7–8 s against 37 s on a 14-core machine). The number of OpenMP threads follows the body count (about one per 250 bodies, at least 2, at most the number of cores and 8: 4 threads here; the Threads setting of the Run Setup overrides it). The threads add little at this size: 1 / 2 / 4 / 8 threads took 8.3 / 7.3 / 7.3 / 11.2 s (idle machine, three runs each, spread below 0.2 s), so more than 4 threads are slower; the speed-up comes mostly from the Multicore system itself. Results: bed height, maximum and mean sphere speed, kinetic energy.",
    );
    let floor = b.add(
        "floor",
        "Floor",
        140.0,
        280.0,
        &[("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(2e6))],
    );
    b.set_geom(floor, box_asset("Floor", [0.0, 0.0, -0.09], [1.6, 1.6, 0.10], [0.0; 3]));
    b.p.comp_mut(floor).unwrap().material = Some("steel_s355".into());

    let bed = b.add(
        "granular",
        "Bed",
        340.0,
        200.0,
        &[("radius", n(0.02)), ("layers", i(6)), ("density", n(2000.0)), ("friction", n(0.4)), ("restitution", n(0.1)), ("young", n(2e6)), ("bin_height", n(0.4))],
    );
    b.set_geom(bed, box_asset("FillVolume", [0.0, 0.0, 0.2], [0.6, 0.6, 0.4], [0.0; 3]));

    // Transparent polycarbonate containment walls aligned with the granular bin footprint
    // (collide = false so spheres contact only Bed's internal bin without altering settling physics).
    let bin_walls: [(&str, [f64; 3], [f64; 3], f32, f32); 4] = [
        ("BinWallNegX", [-0.32, 0.0, 0.20], [0.04, 0.68, 0.40], 540.0, 120.0),
        ("BinWallPosX", [0.32, 0.0, 0.20], [0.04, 0.68, 0.40], 540.0, 200.0),
        ("BinWallNegY", [0.0, -0.32, 0.20], [0.60, 0.04, 0.40], 540.0, 280.0),
        ("BinWallPosY", [0.0, 0.32, 0.20], [0.60, 0.04, 0.40], 540.0, 360.0),
    ];
    for (name, pos, size, px, py) in bin_walls {
        let w = b.add("body", name, px, py, &[("fixed", yes()), ("collide", no()), ("pos", v3(pos[0], pos[1], pos[2]))]);
        b.set_geom(w, bin_wall_asset(name, pos, size));
        b.p.comp_mut(w).unwrap().material = Some("polycarbonate".into());
    }

    b.note(180.0, 70.0, "Granular bed settling inside its walled bin on a steel floor with transparent polycarbonate enclosure walls");
    let s = &mut b.p.study;
    s.t_end = 1.0;
    s.dt = 2e-4;
    s.out_dt = 0.01;
    s.multicore = MulticoreMode::Auto;
    b.p
}
