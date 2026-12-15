#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Floating sphere in regular waves: after Chrono's demo_FSI-TDPF_sphere_reg_waves (HydroChrono sphere of radius 5 m).
///
/// Sphere of radius R = 5 m and mass m = (2/3)·pi·R^3·rho = 261.8 t (half submerged in still water), centre of gravity at
/// z = -2 m, guided in heave by a prismatic joint with a linear damper c = 1e5 N s/m to the sea bed (the power take-off).
/// Regular wave of height H = 5 m (amplitude 2.5 m) and period T = 5 s.
///
/// Checks (a Chrono build with Chrono::FSI-TDPF is needed; not run in a build without it):
/// * the wave elevation channel is a sine of amplitude H/2 = 2.5 m and period 5 s (linear Airy wave);
/// * hydrostatic heave stiffness K = rho g pi R^2 = 770 kN/m (waterplane of radius 5 m) and mass m + A_inf: the heave
///   natural period is 2 pi sqrt((m + A_inf) / K), about 4.5 s for A_inf of the half-sphere (about 0.5 of the displaced
///   mass), close to the wave period, so the heave response is strong; after the start-up transient the heave oscillates at the
///   wave period T = 5 s with a constant amplitude, centred on the initial position (mean heave about 0).
pub fn build() -> Project {
    let mut b = B::new(
        "Floating sphere in regular waves (TDPF)",
        "After demo_FSI-TDPF_sphere_reg_waves (HydroChrono): a sphere of radius 5 m and mass 261.8 t floats in regular waves of height 5 m and period 5 s; the hydrostatic, wave excitation and radiation forces (Cummins equation) come from the BEM data file of the sphere. The sphere is guided in heave and loaded by a damper (power take-off) of 1e5 N s/m. Checks: wave elevation amplitude H/2 = 2.5 m with period 5 s; heave stiffness rho g pi R^2 = 770 kN/m, so the heave natural period 2 pi sqrt((m + A_inf)/K) is about 4.5 s and the response at 5 s is strong; after the start-up transient the heave oscillates at 5 s about the initial position. Needs Chrono built with Chrono::FSI-TDPF.",
    );
    let gnd = b.add("ground", "SeaBed", 80.0, 300.0, &[]);
    let geom = b.add_geom(sphere_asset("Sphere", [0.0, 0.0, 2.0], 5.0));
    let sphere = b.add("body", "Sphere", 420.0, 160.0, &[("mass_mode", ch("Given mass, COM and inertia")), ("mass", n(261.8e3)), ("com", v3(0.0, 0.0, 0.0)), ("inertia", v3(2.618e6, 2.618e6, 2.618e6)), ("pos", v3(0.0, 0.0, -2.0))]);
    b.bind_geom(sphere, geom);
    let guide = b.add("prismatic", "HeaveGuide", 250.0, 230.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let pto = b.add("tsda", "PowerTakeOff", 250.0, 330.0, &[("pa", v3(0.0, 0.0, -5.0)), ("pb", v3(0.0, 0.0, -2.0)), ("k", n(0.0)), ("c", n(1.0e5)), ("l0", n(3.0))]);
    let hydro = b.add(
        "hydro_body",
        "Waves",
        640.0,
        160.0,
        &[
            ("h5", txt("fsi-tdpf/sphere_5.0/sphere.h5")),
            ("hydro_name", txt("body1")),
            ("wave", ch("Regular (Airy)")),
            ("height", n(5.0)),
            ("period", n(5.0)),
            ("direction", n(0.0)),
            ("ramp", n(10.0)),
        ],
    );
    b.con(guide, "A", sphere, "frame");
    b.con(guide, "B", gnd, "frame");
    b.con(pto, "A", gnd, "frame");
    b.con(pto, "B", sphere, "frame");
    b.con(hydro, "body", sphere, "frame");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 40.0;
    s.dt = 0.01;
    s.out_dt = 0.05;
    b.p
}
