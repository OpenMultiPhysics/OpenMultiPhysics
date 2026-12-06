#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};
use std::f64::consts::PI;

/// Steady 3D flow past a sphere at Re = 20 using D3Q27 lattice and 2-subdomain intra-GPU splitting.
///
/// Box `0.120 m × 0.072 m × 0.072 m` (`120 × 72 × 72` cells, `Δx = 0.001 m`), sphere `D = 0.015 m` (`15` cells,
/// `A_ref = π·(0.0075)² = 1.767e-4 m²`), Air at 20 °C (`ρ = 1.204 kg/m³`, `ν = 1.516e-5 m²/s`),
/// `U∞ = 0.02021 m/s` (`Re = U∞·D/ν = 20.0`), `u_lat = 0.12` (`τ = 0.770`).
/// Analytic / correlation check:
/// - Schiller–Naumann drag correlation at `Re = 20`: `C_d = (24/Re)·(1 + 0.15·Re^0.687) = 2.609`
///   (Clift–Grace–Weber standard curve ≈ `2.71`); 15-cell voxel staircase discretization and finite `120 × 72 × 72`
///   periodic lateral blockage (`3.4 %`) give `C_d ≈ 3.0` (`+10–15 %` above the unconfined smooth-sphere correlation).
pub fn build() -> Project {
    let mut b = B::new(
        "Flow past a sphere (3D D3Q27, multi-subdomain)",
        "Steady laminar flow of air (20 °C, ρ = 1.204 kg/m³, ν = 1.516×10⁻⁵ m²/s) at U∞ = 0.02021 m/s past a fixed \
         sphere of diameter D = 15 mm (Re = U∞·D/ν = 20.0) in a 120 mm × 72 mm × 72 mm box (120 × 72 × 72 cells, \
         Δx = 1 mm, 15 cells across the sphere, far-field x faces, periodic y/z). Uses the 27-velocity D3Q27 lattice \
         in FP32 with two-subdomain decomposition ('devices = 0,0' for 2 intra-GPU subdomains on single-GPU machines; \
         set 'devices = 0,1' to distribute across two GPUs). \
         Analytic check: Schiller–Naumann drag correlation for an unconfined smooth sphere at Re = 20 gives \
         C_d = (24/Re)·(1 + 0.15·Re^0.687) = 2.609 (standard sphere drag curve ≈ 2.71). With 15-cell voxel staircase \
         discretization and finite 120 × 72 × 72 periodic lateral blockage (3.4 %), the lattice obtains C_d ≈ 3.0 \
         (+10–15 % above the unconfined smooth-sphere value). CFD view: wake velocity deficit, pressure stagnation and \
         subdomain partition; Plots: 'Sphere' drag coefficient C_d and 'Wake probe' velocity 1.5 D downstream.",
    );

    let dom = b.add(
        "cfd_domain",
        "Wind tunnel",
        360.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(120)),
            ("u_inf", fc(0.02021)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("Periodic")),
            ("bc_z", ch("Periodic")),
            ("gravity", no()),
            ("revox", i(1)),
            ("u_lat", n(0.12)),
            ("lattice", ch("D3Q27")),
            ("precision", ch("FP32")),
            ("devices", txt("0,0")),
            ("frame_px", i(240)),
            ("vol_cells", i(50000)),
        ],
    );
    b.set_geom(dom, box_asset("Wind tunnel", [0.0, 0.0, 0.0], [0.120, 0.072, 0.072], [0.0; 3]));

    let r = 0.0075;
    let sphere = b.add(
        "cfd_body",
        "Sphere",
        140.0,
        120.0,
        &[
            ("source", ch("Geometry asset")),
            ("a_ref", n(PI * r * r)),
            ("gravity", no()),
        ],
    );
    b.set_geom(sphere, sphere_asset("Sphere", [-0.020, 0.0, 0.0], r));

    let probe = b.add(
        "cfd_probe",
        "Wake probe",
        560.0,
        120.0,
        &[("pos", v3(0.0025, 0.0, 0.0))],
    );

    b.con(sphere, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 3.5;
    s.dt = 0.1;
    s.out_dt = 0.1;
    b.p
}
