#![allow(unused_imports)]
use super::*;
use omp_core::cfd::defs::{BCS, DIMS, PARTICLE_MODES, PARTICLE_REGIONS};
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// A passive tracer and an inertial particle released at rest into a uniform stream of air (3D lattice Boltzmann, `omp-lbm`).
///
/// The tracer (`cfd_particles` mode 'Passive tracers (one-way)') takes the velocity of the lattice flow at its position, the
/// inertial particle (mode 'Two-way coupled') relaxes to the flow with the Schiller-Naumann drag: with Stokes time
/// tau_p = rho_p d^2 / (18 mu), dv/dt = f(Re_p)(U - v)/tau_p and f = 1 + 0.15 Re_p^0.687 (Schiller and Naumann, 1935; Crowe et al.,
/// Multiphase Flows with Droplets and Particles, 2nd ed., CRC Press 2011, sec. 4.1).
pub fn build() -> Project {
    let mut b = B::new(
        "Passive tracer and inertial particle released in a uniform stream - Schiller-Naumann relaxation (3D CFD, cases)",
        "A uniform stream of air-like fluid (ρ = 1.204 kg/m³, ν = 1×10⁻³ m²/s so that the lattice stays well resolved; this is also the viscosity of the particle drag, μ = 1.204×10⁻³ Pa·s) at U∞ = 0.5 m/s flows through a periodic 0.2 × 0.1 × 0.1 m box \
(40 × 20 × 20 cells, Δx = 5 mm, far-field x faces, periodic y and z faces, no startup ramp). Two Particle Sets are released at rest at x = −0.08 m: the 'Tracer' (mode 'Passive tracers (one-way)', RK2 advection with the trilinearly interpolated lattice velocity, no force on the fluid) and the 'Inertial particle' \
(mode 'Two-way coupled', ρ_p = 1000 kg/m³, diameter d from the case parameter [d]: Schiller–Naumann drag with the opposite impulse spread onto the lattice by Peskin weights; a point particle, d = 0.12 to 0.2 cells). \
Analytic check: the particle obeys dv/dt = f(Re_p)·(U∞ − v)/τ_p with the Stokes time τ_p = ρ_p·d²/(18·μ) and the Schiller–Naumann factor f = 1 + 0.15·Re_p^0.687, Re_p = ρ·d·|U∞ − v|/μ (Crowe et al., Multiphase Flows with Droplets and Particles, sec. 4.1); \
the tracer follows the stream at once, x(t) = x₀ + U∞·t. Case 1 d = 0.6 mm (τ_p = 16.6 ms, Re_p(0) = 0.30): the ODE gives v = 0.4773 / 0.4989 m/s and x = −0.06262 / −0.03797 m at t = 0.05 / 0.1 s, the lattice 0.4741 / 0.4978 m/s and −0.06276 / −0.03821 m (x(0.3 s) 0.0617 m against 0.0620 m). \
Case 2 d = 1.0 mm (τ_p = 46.1 ms, Re_p(0) = 0.50): ODE v = 0.3422 / 0.4483 / 0.4942 / 0.4993 m/s at t = 0.05 / 0.1 / 0.2 / 0.3 s, lattice 0.3345 / 0.4409 / 0.4912 / 0.4983 m/s (2 % low at 0.05 s); x(0.3 s) = 0.0482 m (ODE) against 0.0469 m (lattice). \
The tracer reaches 0.494 to 0.498 m/s at 0.05 s and 0.4996 to 0.4999 m/s at 0.3 s: its x(0.3 s) is 0.0697 m (case 1) and 0.0691 m (case 2) against the exact x₀ + U∞·t = 0.0700 m (the lattice flow starts with a 1 % transient). \
Plots: 'mean vx' and 'mean x' of both sets: the inertial particle lags behind the tracer by U∞·τ_p, 0.5 × 16.6 ms = 8.3 mm and 0.5 × 46.1 ms = 23 mm (Stokes limit; measured at 0.3 s: 8.0 mm and 22.3 mm, the finite-Re_p factor shortens the lag a little). Each case runs in under 1 s.",
    );
    let dom = b.add(
        "cfd_domain",
        "Air stream",
        360.0,
        260.0,
        &[
            ("dim", ch(DIMS[1])),
            ("cells", i(40)),
            ("fluid", ch("Custom")),
            ("rho", n(1.204)),
            ("nu", n(1.0e-3)),
            ("k", n(0.0257)),
            ("cp", n(1005.0)),
            ("beta", n(3.43e-3)),
            ("gravity", no()),
            ("u_inf", fc(0.5)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("t_ramp", n(0.0)),
            ("bc_x", ch(BCS[0])),
            ("bc_y", ch(BCS[1])),
            ("bc_z", ch(BCS[1])),
            ("u_ref", n(0.75)),
            ("u_lat", n(0.05)),
            ("precision", ch("FP32")),
            ("frame_px", i(160)),
            ("vol_cells", i(12800)),
        ],
    );
    b.set_geom(dom, box_asset("Air stream", [0.0; 3], [0.2, 0.1, 0.1], [0.0; 3]));
    let release = |b: &mut B, name: &str, y: f32, mode: &str, d: Value| {
        b.add(
            "cfd_particles",
            name,
            140.0,
            y,
            &[
                ("mode", ch(mode)),
                ("count", i(1)),
                ("rho_p", n(1000.0)),
                ("diameter", d),
                ("v0", v3(0.0, 0.0, 0.0)),
                ("restitution", n(0.8)),
                ("seed", i(1)),
                ("region", ch(PARTICLE_REGIONS[1])),
                ("center", v3(-0.08, 0.0, 0.0)),
                ("stride", i(1)),
            ],
        )
    };
    let tracer = release(&mut b, "Tracer", 120.0, PARTICLE_MODES[0], n(1.0e-3));
    let heavy = release(&mut b, "Inertial particle", 400.0, PARTICLE_MODES[1], Value::Param("d".into()));
    b.con(tracer, "domain", dom, "objects");
    b.con(heavy, "domain", dom, "objects");
    b.p.cases.cases = vec![Case { name: "d 0.6 mm".into(), active: true }, Case { name: "d 1.0 mm".into(), active: true }];
    b.p.cases.params = vec![CaseParam { name: "d".into(), unit: "m".into(), description: "diameter of the inertial particle".into(), values: vec![6.0e-4, 1.0e-3] }];
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.3;
    s.dt = 0.005;
    s.out_dt = 0.005;
    b.p
}
