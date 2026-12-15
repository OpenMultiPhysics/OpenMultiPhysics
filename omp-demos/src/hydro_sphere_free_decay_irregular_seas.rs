#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Project, StudyKind, Value};

/// Heave free decay and irregular seas of the TDPF sphere (radius 5 m, mass 261.8 t, half submerged), after Chrono's
/// demo_FSI-TDPF_sphere_reg_waves: still water with the convolution and with the state-space radiation model, then a
/// JONSWAP and a Pierson-Moskowitz sea of significant height 2 m and peak period 8 s, with a 50 t added-mass element
/// (a heave plate) attached to the sphere.
///
/// Checks (a Chrono build with Chrono::FSI-TDPF is needed):
/// * free decay: the sphere released 0.5 m above its equilibrium (z = -2 m, centre of gravity) oscillates in heave about -2 m at
///   T_d = 2 pi sqrt((m + A + 50 t)/K) = 4.6 s for K = rho g pi R^2 = 770 kN/m and a hydrodynamic added mass A of about 0.4 of
///   the displaced mass, with a peak amplitude of 0.325 m after one cycle (ratio 0.55 per cycle, damping ratio 0.09 from the
///   radiation damping alone) and settles at -2.001 m;
/// * the state-space radiation model reproduces the convolution (0.327 m against 0.325 m after the first cycle);
/// * irregular seas: the wave elevation has 4 sigma = H_s = 2 m (1.95 m and 1.99 m in the 400 s record).
pub fn build() -> Project {
    let mut b = B::new(
        "Floating sphere - free decay and irregular seas, radiation convolution and state-space (TDPF)",
        "The half-submerged sphere of the TDPF example (radius 5 m, mass 261.8 t, BEM data file of the sphere) is guided in heave and carries a 50 t heave plate (an added-mass element of 5e4 kg in z). Four cases of 400 s: (1) still water, radiation force by convolution of the impulse response (RIRF); (2) still water, radiation by the state-space model fitted to the same data; (3) a JONSWAP sea (H_s = 2 m, T_p = 8 s, γ = 3.3, seed 42) with the state-space radiation model; (4) a Pierson-Moskowitz sea of the same H_s and T_p. In the still-water cases the sphere starts 0.5 m above its equilibrium (centre of gravity at z = -2 m). Checks: (1) hydrostatics fix the equilibrium and the stiffness K = ρ·g·π·R² = 770 kN/m, so the free decay is a heave oscillation about z = -2 m (final -2.001 m) with the damped period 2π·√((m + A + 50 t)/K) = 4.6 s for a hydrodynamic added mass A of about 0.4 of the displaced mass (observed 4.6 s), amplitude 0.325 m after the first cycle and a ratio of 0.55 between successive peaks (0.325, 0.18, 0.10, 0.056 m) from radiation damping alone; (2) the state-space radiation model agrees with the convolution (0.327 m, 0.185 m, 0.103 m, 0.058 m); (3) in an irregular sea of significant wave height H_s the elevation variance gives H_s = 4σ: 1.95 m (JONSWAP) and 1.99 m (Pierson-Moskowitz) for the 2 m input in the single 400 s record (65 waves, within the ±5 % sampling scatter of a one-realisation estimate), zero-crossing period about 6.3 s and 6.1 s. Needs Chrono built with Chrono::FSI-TDPF. Each case runs in about 1.4 s.",
    );
    let gnd = b.add("ground", "SeaBed", 80.0, 300.0, &[]);
    let geom = b.add_geom(sphere_asset("Sphere", [0.0, 0.0, 2.0], 5.0));
    let sphere = b.add(
        "body",
        "Sphere",
        420.0,
        160.0,
        &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(261.8e3)), ("com", v3(0.0, 0.0, 0.0)), ("inertia", v3(2.618e6, 2.618e6, 2.618e6)), ("pos", v3(0.0, 0.0, -1.5))],
    );
    b.bind_geom(sphere, geom);
    let guide = b.add("prismatic", "HeaveGuide", 250.0, 230.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let plate = b.add("hydro_added_mass", "HeavePlate", 420.0, 330.0, &[("m", v3(0.0, 0.0, 5.0e4)), ("j", v3(0.0, 0.0, 0.0)), ("frame", ch("Inertial (absolute)"))]);
    let hydro = b.add(
        "hydro_body",
        "Waves",
        640.0,
        160.0,
        &[
            ("h5", txt("fsi-tdpf/sphere_5.0/sphere.h5")),
            ("hydro_name", txt("body1")),
            ("wave", Value::Param("wave".into())),
            ("radiation", Value::Param("rad".into())),
            ("height", n(2.0)),
            ("period", n(8.0)),
            ("seed", i(42)),
            ("direction", n(0.0)),
            ("ramp", n(0.0)),
        ],
    );
    b.con(guide, "A", sphere, "frame");
    b.con(guide, "B", gnd, "frame");
    b.con(plate, "body", sphere, "frame");
    b.con(hydro, "body", sphere, "frame");
    let wave_opts = ["Still water", "Regular (Airy)", "Irregular (JONSWAP)", "Irregular (Pierson-Moskowitz)"];
    let rad_opts = ["Convolution (RIRF)", "State-space"];
    b.p.cases.cases = ["Still water, convolution", "Still water, state-space", "JONSWAP sea", "Pierson-Moskowitz sea"].iter().map(|c| Case { name: c.to_string(), active: true }).collect();
    b.p.cases.choice_params = vec![
        ChoiceCaseParam {
            name: "wave".into(),
            description: "wave model of the hydrodynamic body".into(),
            options: wave_opts.iter().map(|s| (*s).into()).collect(),
            values: vec![wave_opts[0].into(), wave_opts[0].into(), wave_opts[2].into(), wave_opts[3].into()],
        },
        ChoiceCaseParam {
            name: "rad".into(),
            description: "radiation force model (convolution of the impulse response or state-space realisation)".into(),
            options: rad_opts.iter().map(|s| (*s).into()).collect(),
            values: vec![rad_opts[0].into(), rad_opts[1].into(), rad_opts[1].into(), rad_opts[1].into()],
        },
    ];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 400.0;
    s.dt = 0.05;
    s.out_dt = 0.2;
    b.p
}
