#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::PROBE_MODES;
use omp_core::model::{FnSpec, Project, StudyKind, Value};
use std::f64::consts::PI;

/// Far-field noise of a shedding sphere (3D lattice Boltzmann + Ffowcs Williams–Hawkings surface).
///
/// Sphere `D = 0.02 m` (12 cells) in air (`ρ = 1.204 kg/m³`, `ν = 1.516e-5 m²/s`) at `U∞ = 0.2274 m/s`
/// (`Re = U∞·D/ν = 300`), box `0.28 × 0.12 × 0.12 m` (`168 × 72 × 72` cells of `1.667 mm`, far-field faces).
/// A spherical permeable FW-H surface of radius `0.05 m` (2.5 D, 8 × 16 panels) around the sphere feeds three
/// observers at `r = 0.5 m` (on the y axis, the z axis and downstream).
/// Checks:
/// - the wake sheds at `St = f·D/U∞ ≈ 0.137` (Sakamoto and Haniu 1990, `300 < Re < 350`): `f ≈ 1.56 Hz`;
///   the lateral force and `p'` at the observers oscillate at this frequency;
/// - the alternating lateral force is a compact dipole (`ka ≈ 2π·1.56·0.5/343 ≈ 0.014`, so the observers are in its
///   incompressible near field): `p'(r, t) = F'(t)·cos θ/(4π r²)` along the force direction with `F' = −force on
///   the sphere`, i.e. `rms(p' at observer y) ≈ rms(force y)/(4π r²)` and likewise for z (the shedding plane may sit
///   anywhere about the axis, the sum of both squares is the invariant), with `r = 0.5 m`: `1/(4π r²) = 0.318 m⁻²`;
/// - the downstream observer lies on the node of the lateral dipole: it hears the (much weaker) fluctuating drag.
pub fn build() -> Project {
    let d = 0.02;
    let u = 0.2274;
    let mut b = B::new(
        "Sphere wake noise (3D CFD + FW-H surface)",
        "A sphere of D = 20 mm (12 cells) in an air stream: U∞ = 0.2274 m/s, Re = U∞·D/ν = 300 (air 20 °C, ν = 1.516e-5 m²/s), \
         box 0.28 × 0.12 × 0.12 m with 168 × 72 × 72 cells of 1.67 mm and far-field faces (D3Q19, LES). Above Re ≈ 280 the wake sheds vortices \
         with a Strouhal number St = f·D/U∞ ≈ 0.137 (Sakamoto and Haniu 1990), here f ≈ 1.56 Hz (period 0.64 s). The probe 'Noise surface' is in 'FW-H surface' mode: \
         a sphere of radius 50 mm (2.5 D, 8 × 16 Gauss-Legendre panels) around the sphere records p', ρ' = p'/c0² and u every exchange (step 20 ms, 32 \
         samples per period) and propagates them to three observers 0.5 m from the sphere (y axis, z axis, downstream) with Farassat's formulation 1A for a medium at rest with c0 = 343 m/s \
         (the lattice is incompressible at this Mach number 6.6e-4: its acoustics is not resolved, the hydrodynamic near field p' is the source; 'Speed of sound' therefore \
         carries the physical value). The running means (3 s = 4.7 periods) of the surface data are removed, so the steady loading does not radiate. \
         Analytic checks: (1) the oscillation of 'force y' / 'force z' of the sphere and of p' at the observers has the frequency f = St·U∞/D ≈ 1.56 Hz (the lattice with 12 cells across the sphere gives St within ±20 %); \
         (2) the lateral force is a compact dipole (ka ≈ 0.014), whose pressure at the distance r on its axis is p' = F'/(4π r²) (near field, F' the force on the fluid = minus the force on the sphere): \
         rms(p' at observer 1)² + rms(p' at observer 2)² = (rms(force y)² + rms(force z)²)/(4π r²)² with r = 0.5 m, 1/(4π r²) = 0.318 m⁻² (the surface cuts the wake 2.5 D downstream, whose Reynolds stress is part of L_i \
         through the ρu uₙ term but whose far wake is outside: expect ±25 %); (3) the downstream observer is on the node of the lateral dipole and only hears the weaker drag fluctuation. \
         Plots: 'p' at observer i' and 'OASPL at observer i' of 'Noise surface' (the observers hear nothing before r/c0 = 1.5 ms), 'force y' and 'force z' of the sphere; \
         the run summary lists 'OASPL observer i'. Run time on a GPU: some minutes (about 32 000 lattice steps).",
    );
    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        360.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(168)),
            ("u_inf", fc(u)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Far field (free stream)")),
            ("bc_z", ch("Far field (free stream)")),
            ("gravity", no()),
            ("u_ref", n(0.3)),
            ("u_lat", n(0.1)),
            ("precision", ch("FP32")),
            ("frame_px", i(240)),
            ("vol_cells", i(50000)),
        ],
    );
    b.set_geom(dom, box_asset("Wind tunnel", [0.02, 0.0, 0.0], [0.28, 0.12, 0.12], [0.0; 3]));
    let r = 0.5 * d;
    let sphere = b.add("cfd_body", "Sphere", 140.0, 120.0, &[("source", ch("Geometry asset")), ("a_ref", n(PI * r * r)), ("gravity", no())]);
    b.set_geom(sphere, sphere_asset("Sphere", [-0.04, 0.0, 0.0], r));
    let noise = b.add(
        "cfd_probe",
        "Noise surface",
        580.0,
        120.0,
        &[
            ("mode", ch(PROBE_MODES[1])),
            ("pos", v3(-0.04, 0.0, 0.0)),
            ("fwh_radius", n(0.05)),
            ("fwh_panels", i(8)),
            ("fwh_observers", Value::Text("-0.04, 0.5, 0; -0.04, 0, 0.5; 0.46, 0, 0".into())),
            ("fwh_c0", n(343.0)),
            ("tau", n(3.0)),
        ],
    );
    let wake = b.add("cfd_probe", "Wake probe", 580.0, 400.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    b.con(sphere, "domain", dom, "objects");
    b.con(noise, "domain", dom, "objects");
    b.con(wake, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 18.0;
    s.dt = 0.02;
    s.out_dt = 0.02;
    b.p
}
