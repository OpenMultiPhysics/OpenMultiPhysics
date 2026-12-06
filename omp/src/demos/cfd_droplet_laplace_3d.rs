#![allow(unused_imports)]
use super::*;
use crate::model::{FnSpec, Project, StudyKind, Value};

/// 3D spherical droplet capillary equilibrium and Young–Laplace pressure jump (VOF free surface).
///
/// Periodic cube `0.018 m × 0.018 m × 0.018 m` (`36³` cells, `Δx = 5.0e-4 m`, `D3Q19`, `FP32`),
/// droplet radius `R = 0.005 m` (`10` cells), `σ = 0.0728 N/m`, `ρ = 1000 kg/m³`, `ν = 5.0e-4 m²/s`,
/// `u_ref = 0.80 m/s`, `u_lat = 0.05` (`Δt = 3.125e-5 s`, `τ = 0.6875`, `σ_lat = 5.69e-4`), run for `30 ms` (`960` steps).
/// Analytic check: Young–Laplace jump `Δp = 2·σ / R = 2 × 0.0728 / 0.005 = 29.12 Pa`, measured by
/// 'Center probe' channel 'pressure difference' relative to 'Ambient probe'; volume `5.236e-7 m³`, mass `5.236e-4 kg`.
pub fn build() -> Project {
    let mut b = B::new(
        "3D droplet Laplace pressure jump (VOF surface tension)",
        "Spherical liquid droplet (R = 5.0 mm, diameter 10 mm) suspended in zero gravity inside an 18 mm × 18 mm × 18 mm \
         periodic box (D3Q19, FP32, 36 × 36 × 36 cells, Δx = 0.50 mm, ρ = 1000 kg/m³, ν = 5.0×10⁻⁴ m²/s aqueous-glycerin, \
         surface tension σ = 0.0728 N/m, u_ref = 0.80 m/s, u_lat = 0.05, τ = 0.6875, lattice σ_lat = 5.69×10⁻⁴). \
         Capillary curvature reconstructs the spherical interface pressure jump and viscous damping settles oscillations \
         calmly over 30 ms (960 LBM steps). \
         Analytic check: Young–Laplace law gives Δp = 2σ/R = 2 × 0.0728 / 0.005 = 29.12 Pa. 'Center probe' references \
         'Ambient probe' so its 'pressure difference' channel directly reports p_in − p_out ≈ 29.12 Pa, while \
         'liquid volume' (4/3·πR³ = 5.236×10⁻⁷ m³) and 'liquid mass' (5.236×10⁻⁴ kg) stay conserved. CFD view: fill \
         fraction φ isosurface and mid-plane pressure; Plots: Center probe pressure difference vs. 29.12 Pa.",
    );

    let dom = b.add(
        "cfd_domain",
        "Droplet box",
        360.0,
        260.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(36)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(5.0e-4)),
            ("k", n(0.6)),
            ("cp", n(4182.0)),
            ("beta", n(2.0e-4)),
            ("gravity", no()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("Periodic")),
            ("bc_z", ch("Periodic")),
            ("free_surface", yes()),
            ("surface_tension", n(0.0728)),
            ("u_ref", n(0.80)),
            ("u_lat", n(0.05)),
            ("lattice", ch("D3Q19")),
            ("precision", ch("FP32")),
            ("frame_px", i(144)),
            ("vol_cells", i(27000)),
        ],
    );
    b.set_geom(dom, box_asset("Droplet box", [0.0, 0.0, 0.0], [0.018, 0.018, 0.018], [0.0; 3]));

    let drop = b.add(
        "cfd_liquid",
        "Droplet",
        140.0,
        120.0,
        &[
            ("source", ch("Sphere / circle")),
            ("center", v3(0.0, 0.0, 0.0)),
            ("radius", n(0.005)),
        ],
    );

    let p_in = b.add(
        "cfd_probe",
        "Center probe",
        560.0,
        100.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("ref_probe", txt("Ambient probe"))],
    );

    let p_out = b.add(
        "cfd_probe",
        "Ambient probe",
        560.0,
        220.0,
        &[("pos", v3(-0.0075, -0.0075, -0.0075))],
    );

    b.con(drop, "domain", dom, "objects");
    b.con(p_in, "domain", dom, "objects");
    b.con(p_out, "domain", dom, "objects");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 0.030;
    s.dt = 1.0e-3;
    s.out_dt = 1.0e-3;
    b.p
}
