#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Two-way coupled Lagrangian particle settling to Stokes / Schiller–Naumann terminal velocity.
///
/// Closed 3D vertical column `0.10 m × 0.16 m × 0.10 m` (`20 × 32 × 20` cells, `Δx = 0.005 m`, `FP32`),
/// viscous glycerin-like fluid (`ρ_f = 1260 kg/m³`, `ν = 1.0e-3 m²/s`, `μ = 1.26 Pa·s`), gravity `g = 9.81 m/s²` (`−y`),
/// steel sphere (`ρ_p = 7800 kg/m³`, `d = 2.2e-3 m = 0.44 Δx`).
/// Analytic check:
/// - Stokes terminal speed `v_Stokes = (ρ_p − ρ_f)·g·d² / (18·μ) = 0.01369 m/s`.
/// - Particle Reynolds number `Re_p = v_t·d / ν = 0.0297 < 0.5`; Schiller–Naumann factor
///   `C_sn = 1 + 0.15·Re_p^0.687 = 1.0134` gives relative settling speed `v_t = 0.01351 m/s`; two-way Peskin
///   momentum spreading entrains a ~`0.002 m/s` downward fluid wake, giving lab-frame `mean vy ≈ −0.0155 m/s`.
pub fn build() -> Project {
    let mut b = B::new(
        "Stokes settling of coupled particles (two-way drag)",
        "A steel sphere (d = 2.2 mm = 0.44 Δx, ρ_p = 7800 kg/m³) released from rest in a closed vertical column \
         (0.10 m × 0.16 m × 0.10 m, 20 × 32 × 20 cells, FP32, no-slip walls) filled with viscous glycerin \
         (ρ_f = 1260 kg/m³, ν = 1.0×10⁻³ m²/s, μ = 1.26 Pa·s) under gravity g = 9.81 m/s² (−y). Two-way Lagrangian \
         point-particle coupling applies Schiller–Naumann drag and buoyancy to the particle and spreads the equal and \
         opposite hydrodynamic impulse back onto the fluid via Peskin trilinear weights. \
         Analytic check: Stokes terminal speed v_Stokes = (ρ_p − ρ_f)·g·d²/(18·μ) = 0.01369 m/s; at particle Reynolds \
         number Re_p = v_t·d/ν = 0.0297 (< 0.5), the Schiller–Naumann correction C_sn = 1 + 0.15·Re_p^0.687 = 1.0134 \
         gives relative terminal velocity v_t = 0.01351 m/s. Two-way Peskin force spreading entrains a ~0.0020 m/s \
         downward wake in the fluid around the sphere, yielding a lab-frame settling speed of v_t + u_wake ≈ 0.0155 m/s \
         (particle 'mean vy' ≈ −0.0155 m/s, 'Settling column | max. flow speed' ≈ 0.0020 m/s). \
         The particle starts at y = +0.05 m and settles ~23 mm over 1.5 s (allowing the initial hydrostatic acoustic \
         transient to decay completely) without reaching the bottom wall (y = −0.08 m). \
         Plots: particle 'mean vy' and 'mean y'; 3D view: particle trajectory and quiescent hydrostatic column.",
    );

    let dom = b.add(
        "cfd_domain",
        "Settling column",
        360.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(32)),
            ("fluid", ch("Custom")),
            ("rho", n(1260.0)),
            ("nu", n(1.0e-3)),
            ("k", n(0.285)),
            ("cp", n(2400.0)),
            ("beta", n(5.0e-4)),
            ("gravity", yes()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.50)),
            ("u_lat", n(0.05)),
            ("precision", ch("FP32")),
            ("frame_px", i(160)),
            ("vol_cells", i(12800)),
        ],
    );
    b.set_geom(dom, box_asset("Settling column", [0.0, 0.0, 0.0], [0.10, 0.16, 0.10], [0.0; 3]));

    let parts = b.add(
        "cfd_particles",
        "Settling sphere",
        140.0,
        120.0,
        &[
            ("mode", ch("Two-way coupled (Schiller–Naumann drag)")),
            ("count", i(1)),
            ("rho_p", n(7800.0)),
            ("diameter", n(2.2e-3)),
            ("v0", v3(0.0, 0.0, 0.0)),
            ("restitution", n(0.8)),
            ("seed", i(1)),
            ("region", ch("Point / single particle")),
            ("center", v3(0.0, 0.05, 0.0)),
            ("stride", i(1)),
        ],
    );

    let probe = b.add(
        "cfd_probe",
        "Mid probe",
        560.0,
        120.0,
        &[("pos", v3(0.0, 0.0, 0.0))],
    );

    b.con(parts, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 1.5;
    s.dt = 0.02;
    s.out_dt = 0.02;
    b.p
}
