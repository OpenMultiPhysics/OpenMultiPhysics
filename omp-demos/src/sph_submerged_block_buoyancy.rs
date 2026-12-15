#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::sph::defs::{
    BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, SOLVERS, WALL_MODES,
};

/// Archimedes buoyancy on a fixed, fully submerged block in a hydrostatic 2D SPH tank.
///
/// Reference (Archimedes' principle): the net fluid force on a submerged body equals the weight of
/// the displaced liquid, `F = rho * g * V`. Block `0.08 m x 0.08 m`, out-of-plane depth `0.05 m`,
/// `V = 3.2e-4 m^3`, `rho = 998.2 kg/m^3`: `F_y = +3.135 N` (upwards). Equivalently the pressure
/// difference between the probes `0.048 m` below and above the block centre is `rho g * 0.096 m = 940 Pa`.
pub fn build() -> Project {
    let mut b = B::new(
        "SPH submerged block - Archimedes buoyancy force",
        "A fixed 0.08 m x 0.08 m block (out-of-plane depth 0.05 m, volume 3.2e-4 m^3) sits 0.06..0.14 m \
         above the floor of a closed 0.20 m x 0.30 m water tank (depth 0.20 m, Delta x = 10 mm, DFSPH, \
         g = 9.81 m/s^2). Archimedes: the time-averaged 'Block FSI | fluid force y' equals the weight \
         of displaced water rho g V = 998.2 x 9.81 x 3.2e-4 = 3.135 N, upwards, with zero horizontal \
         force. The two pressure probes 0.048 m below and above the block centre differ by \
         rho g (0.096 m) = 940 Pa.",
    );

    let water = b.add(
        "sph_liquid",
        "Water",
        120.0,
        120.0,
        &[
            ("source", ch(LIQUID_SOURCES[0])),
            ("center", v3(0.10, 0.10, 0.0)),
            ("size", v3(0.20, 0.20, 0.05)),
        ],
    );

    let blk = b.add(
        "body",
        "Block",
        120.0,
        360.0,
        &[("density", n(500.0)), ("pos", v3(0.10, 0.10, 0.0)), ("fixed", yes())],
    );
    b.set_geom(blk, box_asset("Block", [0.0; 3], [0.08, 0.08, 0.05], [0.0; 3]));

    let fsi = b.add(
        "sph_body",
        "Block FSI",
        380.0,
        360.0,
        &[("source", ch(BODY_SOURCES[0])), ("loads", yes())],
    );

    let dom = b.add(
        "sph_domain",
        "Tank",
        380.0,
        200.0,
        &[
            ("dim", ch(DIMS[0])),
            ("solver", ch(SOLVERS[0])),
            ("fluid", ch(FLUIDS[0])),
            ("wall_mode", ch(WALL_MODES[0])),
            ("center", v3(0.10, 0.15, 0.0)),
            ("size", v3(0.20, 0.30, 0.05)),
            ("detail", ch(DETAIL_LEVELS[5])),
            ("dx", n(0.01)),
            ("cfl", n(0.2)),
            ("surface_tension", n(0.0)),
            ("output_detail", ch(OUTPUT_DETAILS[1])),
            ("frame_px", i(80)),
            ("gravity", yes()),
        ],
    );

    let below = b.add("sph_probe", "Probe below", 640.0, 300.0, &[("pos", v3(0.10, 0.052, 0.0))]);
    let above = b.add("sph_probe", "Probe above", 640.0, 100.0, &[("pos", v3(0.10, 0.148, 0.0))]);

    b.con(water, "domain", dom, "objects");
    b.con(fsi, "body", blk, "frame");
    b.con(fsi, "domain", dom, "objects");
    b.con(below, "domain", dom, "objects");
    b.con(above, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 1.0;
    s.dt = 0.005;
    s.out_dt = 0.005;
    b.p
}
