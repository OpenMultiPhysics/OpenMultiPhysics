#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::sph::defs::{DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, SOLVERS, WALL_MODES};

/// Hydrostatic pressure profile of a water column at rest in a 2D SPH tank.
///
/// Reference (any fluid mechanics textbook, e.g. White, *Fluid Mechanics*, ch. 2): in a liquid at
/// rest the pressure grows linearly with depth, `p(y) = rho * g * (H - y)`, so `dp/dy = -rho * g`.
/// With `rho = 998.2 kg/m^3`, `g = 9.81 m/s^2` and a column height `H = 0.100 m`, the four probes at
/// `y = 0.01, 0.03, 0.05, 0.07 m` read `881, 685, 490, 294 Pa` and the gradient is `9792 Pa/m`.
/// The liquid mass is `rho * 0.10 * 0.10 * 0.05 = 0.4991 kg`.
pub fn build() -> Project {
    let mut b = B::new(
        "SPH hydrostatic tank - pressure profile rho g h",
        "A 0.100 m deep water column (Water at 20 C, rho = 998.2 kg/m^3) rests in an open-top 2D tank \
         (0.10 m wide, out-of-plane depth 0.05 m, particle spacing 2.5 mm, 1600 particles, DFSPH) under \
         g = 9.81 m/s^2. After the initial settling, the four 'Probe' components read the hydrostatic \
         pressure p = rho g (H - y): 881, 685, 490 and 294 Pa at y = 0.01, 0.03, 0.05 and 0.07 m, a \
         gradient of rho g = 9792 Pa/m. The liquid mass stays at rho V = 0.4991 kg. SPH pressure noise \
         is a few percent, so compare the time average over the last 0.3 s.",
    );

    let col = b.add(
        "sph_liquid",
        "Water column",
        120.0,
        220.0,
        &[
            ("source", ch(LIQUID_SOURCES[0])),
            ("center", v3(0.05, 0.05, 0.0)),
            ("size", v3(0.10, 0.10, 0.05)),
        ],
    );

    let dom = b.add(
        "sph_domain",
        "Tank",
        380.0,
        220.0,
        &[
            ("dim", ch(DIMS[0])),
            ("solver", ch(SOLVERS[0])),
            ("fluid", ch(FLUIDS[0])),
            ("wall_mode", ch(WALL_MODES[1])),
            ("center", v3(0.05, 0.07, 0.0)),
            ("size", v3(0.10, 0.14, 0.05)),
            ("detail", ch(DETAIL_LEVELS[5])),
            ("dx", n(0.0025)),
            ("cfl", n(0.2)),
            ("surface_tension", n(0.0)),
            ("output_detail", ch(OUTPUT_DETAILS[1])),
            ("frame_px", i(120)),
            ("gravity", yes()),
        ],
    );

    b.con(col, "domain", dom, "objects");
    for (k, y) in [0.01, 0.03, 0.05, 0.07].iter().enumerate() {
        let probe = b.add(
            "sph_probe",
            &format!("Probe {}", k + 1),
            640.0,
            60.0 + 120.0 * k as f32,
            &[("pos", v3(0.05, *y, 0.0))],
        );
        b.con(probe, "domain", dom, "objects");
    }

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 0.6;
    s.dt = 0.005;
    s.out_dt = 0.005;
    b.p
}
