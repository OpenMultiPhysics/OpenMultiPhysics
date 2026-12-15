#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::sph::defs::{
    BODY_HEATS, BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, SOLVERS,
    WALL_MODES,
};

/// Heated body in a closed liquid sump: the heat lost by the body equals the internal energy
/// gained by the liquid (first law for an adiabatic closed system).
///
/// Closed 2D sump `0.04 m x 0.04 m` (out-of-plane depth `d = 0.020 m`, particle spacing 2 mm,
/// 364 particles after the body cut-out) filled with a liquid metal (Ga-In-Sn, `rho = 6360 kg/m^3`,
/// `c_p = 365 J/(kg K)`, `k = 24 W/(m K)`, open-literature values), liquid mass `M = 0.1852 kg`,
/// `M c_p = 67.6 J/K`. A `0.012 m` square block with heat capacity `C = 70 J/K` starts at
/// `T_b0 = 333.15 K`, the liquid at `T_f0 = 293.15 K`. All walls are adiabatic, so
///   `C (T_b0 - T_b) = integral of Q dt = M c_p (T_f,mean - T_f0)`
/// at every time and, once equilibrated, `T_eq = (C T_b0 + M c_p T_f0) / (C + M c_p) = 313.50 K`.
pub fn build() -> Project {
    let mut b = B::new(
        "SPH sump heat balance - body heat = liquid internal energy",
        "A 12 mm square block with heat capacity C = 70 J/K starts at 333.15 K inside a closed 40 mm x \
         40 mm liquid-metal sump (Ga-In-Sn, c_p = 365 J/(kg K), k = 24 W/(m K), out-of-plane depth \
         20 mm, 364 particles, M = 0.1852 kg, M c_p = 67.6 J/K) at 293.15 K. The sump walls are \
         adiabatic and gravity is off, so the liquid is at rest and heat moves only by conduction. \
         First law: C (T_b0 - T_b) = integral of 'Hot block FSI | heat transfer to fluid' dt = \
         M c_p (mean liquid temperature - 293.15 K) at every instant, and after about 60 s the block \
         and all four probes approach the equilibrium T_eq = (C T_b0 + M c_p T_f0) / (C + M c_p) = \
         313.50 K.",
    );

    let blk = b.add(
        "body",
        "Hot block",
        120.0,
        340.0,
        &[
            ("fixed", yes()),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
            ("density", n(8000.0)),
        ],
    );
    b.set_geom(blk, box_asset("Hot block", [0.0; 3], [0.012, 0.012, 0.02], [0.0; 3]));

    let cap = b.add(
        "th_mass",
        "Block heat capacity",
        360.0,
        480.0,
        &[("mode", ch("Heat capacity")), ("c", n(70.0)), ("T0", n(333.15))],
    );

    let fsi = b.add(
        "sph_body",
        "Hot block FSI",
        360.0,
        340.0,
        &[
            ("source", ch(BODY_SOURCES[0])),
            ("loads", no()),
            ("heat", ch(BODY_HEATS[1])),
            ("h_wall", n(1.0)),
        ],
    );

    let liq = b.add(
        "sph_liquid",
        "Liquid metal",
        120.0,
        100.0,
        &[
            ("source", ch(LIQUID_SOURCES[0])),
            ("center", v3(0.0, 0.0, 0.0)),
            ("size", v3(0.04, 0.04, 0.02)),
            ("T0", n(293.15)),
        ],
    );

    let dom = b.add(
        "sph_domain",
        "Sump",
        620.0,
        220.0,
        &[
            ("dim", ch(DIMS[0])),
            ("solver", ch(SOLVERS[0])),
            ("fluid", ch("Liquid Metal (GaInSn)")),
            ("wall_mode", ch(WALL_MODES[0])),
            ("center", v3(0.0, 0.0, 0.0)),
            ("size", v3(0.04, 0.04, 0.02)),
            ("detail", ch(DETAIL_LEVELS[5])),
            ("dx", n(0.002)),
            ("cfl", n(0.2)),
            ("surface_tension", n(0.0)),
            ("thermal", yes()),
            ("T0", n(293.15)),
            ("buoyancy", no()),
            ("output_detail", ch(OUTPUT_DETAILS[1])),
            ("frame_px", i(60)),
            ("gravity", no()),
        ],
    );

    b.con(blk, "frame", fsi, "body");
    b.con(fsi, "heat", cap, "node");
    b.con(fsi, "domain", dom, "objects");
    b.con(liq, "domain", dom, "objects");

    let probes = [
        ("Probe 1", [0.0, 0.0165, 0.0], 900.0, 60.0),
        ("Probe 2", [0.0165, 0.0, 0.0], 900.0, 180.0),
        ("Probe 3", [0.0165, 0.0165, 0.0], 900.0, 300.0),
        ("Probe 4", [-0.014, -0.014, 0.0], 900.0, 420.0),
    ];
    for (name, pos, x, y) in probes {
        let pr = b.add("sph_probe", name, x, y, &[("pos", v3(pos[0], pos[1], pos[2]))]);
        b.con(pr, "domain", dom, "objects");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 80.0;
    s.dt = 0.05;
    s.out_dt = 0.05;
    b.p
}
