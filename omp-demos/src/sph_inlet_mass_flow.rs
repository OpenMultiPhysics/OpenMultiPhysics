#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use omp_core::sph::defs::{DETAIL_LEVELS, DIMS, FLUIDS, INLET_OPENINGS, OUTPUT_DETAILS, SOLVERS, WALL_MODES};

/// Continuous SPH emitter (`sph_inlet`) discharging a free water jet: injected mass flow rate.
///
/// Reference (mass conservation across the nozzle): `m_dot = rho * u * A`, with `A = a * d` the
/// nozzle cross-section in a 2D domain of out-of-plane depth `d`. For `rho = 998.2 kg/m^3`,
/// `u = 1.0 m/s`, `a = 0.040 m` and `d = 0.020 m`: `m_dot = 0.7986 kg/s`. The jet is a free stream
/// of constant speed `u` (no gravity), so the front reaches the probe at `x = 0.15 m` after
/// `(0.15 - 0.04) / u = 0.11 s`.
pub fn build() -> Project {
    let mut b = B::new(
        "SPH nozzle emitter - injected mass flow rho u A",
        "A 0.040 m wide nozzle (sph_inlet, 4 particles per layer at 10 mm spacing) discharges water at \
         u = 1.0 m/s along +x into an open 0.40 m x 0.20 m domain (out-of-plane depth 0.020 m, no gravity). \
         Mass conservation across the nozzle gives the injected mass flow m_dot = rho u a d = \
         998.2 x 1.0 x 0.040 x 0.020 = 0.7986 kg/s, so 'Open box | liquid mass' grows linearly with that \
         slope (layers of 8.0 g every 10 ms). 'Jet probe' at x = 0.15 m reads the jet speed u = 1.0 m/s \
         once the front, travelling at u from the nozzle at x = 0.04 m, has passed (about 0.11 s).",
    );

    let nozzle = b.add(
        "sph_inlet",
        "Nozzle",
        120.0,
        220.0,
        &[
            ("opening", ch(INLET_OPENINGS[0])),
            ("pos", v3(0.04, 0.10, 0.0)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("size_a", n(0.04)),
            ("layer_spacing", n(1.0)),
            ("speed", fc(1.0)),
            ("t_start", n(0.0)),
            ("t_end", n(10.0)),
            ("max_particles", i(5000)),
        ],
    );

    let dom = b.add(
        "sph_domain",
        "Open box",
        380.0,
        220.0,
        &[
            ("dim", ch(DIMS[0])),
            ("solver", ch(SOLVERS[0])),
            ("fluid", ch(FLUIDS[0])),
            ("wall_mode", ch(WALL_MODES[2])),
            ("center", v3(0.20, 0.10, 0.0)),
            ("size", v3(0.40, 0.20, 0.02)),
            ("detail", ch(DETAIL_LEVELS[5])),
            ("dx", n(0.01)),
            ("surface_tension", n(0.0)),
            ("output_detail", ch(OUTPUT_DETAILS[1])),
            ("frame_px", i(80)),
            ("gravity", no()),
        ],
    );

    let probe = b.add("sph_probe", "Jet probe", 640.0, 220.0, &[("pos", v3(0.15, 0.10, 0.0))]);

    b.con(nozzle, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, 0.0, 0.0];
    s.t_end = 0.30;
    s.dt = 0.005;
    s.out_dt = 0.005;
    b.p
}
