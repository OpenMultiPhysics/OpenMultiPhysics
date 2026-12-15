#![allow(unused_imports)]
use super::*;
use omp_core::geom::convert::rect_edge_interfaces;
use omp_core::library::Domain;
use omp_core::model::{Case, CaseParam, FnSpec, Project, StudyKind, Value};

/// 2D numerical wave flume with regular Airy wave generation and hydrophilic vs. hydrophobic wall
/// wetting (VOF free surface, 2 cases).
///
/// Flume `0.60 m × 0.30 m` (`120 × 60` D2Q9 cells, `Δx = 5.0 mm`, `depth = 1.0 m`, no-slip walls),
/// filled in the lower half (`y ∈ [−0.15, 0.00] m`, still-water depth above the bottom wall
/// `d = 0.145 m`, initial liquid mass `≈ 85.6 kg`, volume `≈ 0.0856 m³`). Fluid: `ρ = 1000 kg/m³`,
/// `ν = 2.5×10⁻³ m²/s`, surface tension `σ = 0.25 N/m` (`σ_lat = 2.12×10⁻⁵`), gravity
/// `g = 9.81 m/s²` (`−y`), `u_lat = 0.05` (`u_ref = √(g·L) = 2.426 m/s`, `Δt_LBM = 1.031×10⁻⁴ s`,
/// `τ = 0.531`).
///
/// Wave maker on `face x0` (`x = −0.30 m`): regular monochromatic Airy wave with amplitude
/// `a = 0.020 m` (wave height `H = 2a = 0.040 m`), period `T = 0.55 s` (`ω = 2π/T = 11.424 rad/s`),
/// run for `t_end = 1.65 s` (3 wave periods: 1 ramp + 2 propagation cycles).
///
/// Analytic checks:
/// - Linear Airy wave dispersion `ω² = g·k·tanh(k·d)` for `d = 0.145 m`, `T = 0.55 s`:
///   wavenumber `k = 13.799 rad/m` (`k·d = 2.001`, intermediate-to-deep water), wavelength
///   `λ = 2π/k = 0.455 m` (`≈ 91` cells/wave, `≈ 1.32` waves across the flume), phase speed
///   `c_p = ω/k = 0.828 m/s`, group speed `c_g = 0.475 m/s`, steepness `k·a = 0.276`, surface
///   orbital speed `u_0 = a·ω/tanh(k·d) = 0.237 m/s`, and wave height `H = 2a = 0.040 m`.
/// - Submerged probes `0.04 m` below the still-water line (`Upwave probe` at `x = −0.14 m`,
///   `Downwave probe` at `x = +0.16 m`, spacing `Δx_p = 0.30 m`): Airy orbital amplitudes at
///   depth `z_bed = 0.105 m` are `u_x ≈ 0.141 m/s`, `u_y ≈ 0.127 m/s`, dynamic pressure
///   `p_dyn ≈ 117 Pa`, with propagation lag `Δt ≈ Δx_p / c_p ≈ 0.36 s` (`0.66 λ`) before viscous
///   attenuation (`exp(−4νk²T) ≈ 0.35`).
/// - Young wall wetting `n·n_w = cos(θ_w)`: capillary length `l_c = √(σ/(ρ·g)) = 5.05 mm`
///   (`1.01 Δx`), theoretical vertical-wall meniscus height
///   `h_m = sgn(cos θ_w)·√(2(1 − sin θ_w))·l_c = +3.86 mm` at `θ_w = 45°` (hydrophilic concave rise)
///   and `−3.86 mm` at `θ_w = 135°` (hydrophobic convex depression), giving a `7.7 mm` (`≈ 1.55 Δx`)
///   right-wall meniscus contrast (`η_wall(45°) > η_wall(135°)`).
pub fn build() -> Project {
    let mut b = B::new(
        "2D numerical wave flume - wetting contact angle (VOF free surface)",
        "2D Volume-of-Fluid (VOF) free-surface numerical wave flume (0.60 m × 0.30 m, 120 × 60 D2Q9 cells, \
         Δx = 5.0 mm, depth 1.0 m, no-slip walls, ρ = 1000 kg/m³, ν = 2.5×10⁻³ m²/s, σ = 0.25 N/m, g = 9.81 m/s² \
         along −y, u_lat = 0.05, τ = 0.531). The lower half is filled with water (still-water depth above the bottom \
         wall d = 0.145 m, initial mass ≈ 85.6 kg). 'Wave maker' on the left wall (face x0) drives a regular \
         monochromatic Airy wave of amplitude a = 0.020 m (wave height H = 2a = 0.040 m) and period T = 0.55 s \
         over t_end = 1.65 s (3 periods); raising 'JONSWAP peak factor γ' (e.g. 3.3) and 'Spectral components' \
         (e.g. 32) on 'Wave maker' switches the same flume to an irregular JONSWAP sea spectrum. \
         Two cases vary the wall wetting contact angle [theta_w] = 45° (hydrophilic) vs. 135° (hydrophobic). \
         Analytic checks: (1) linear Airy dispersion ω² = g·k·tanh(k·d) at ω = 2π/T = 11.42 rad/s and d = 0.145 m \
         gives wavenumber k = 13.80 rad/m (k·d = 2.00), wavelength λ = 2π/k = 0.455 m, phase speed c_p = ω/k = 0.828 m/s, \
         group speed c_g = 0.475 m/s, wave height H = 2a = 0.040 m, and propagation lag Δt ≈ 0.36 s between \
         'Upwave probe' (x = −0.14 m) and 'Downwave probe' (x = +0.16 m, 0.04 m below still water, inviscid orbital \
         amplitude u_x ≈ 0.14 m/s, u_y ≈ 0.13 m/s); (2) Young's wetting condition n·n_w = cos(θ_w) with capillary length \
         l_c = √(σ/(ρ·g)) = 5.05 mm yields vertical-wall meniscus height h_m = ±√(2(1 − sin 45°))·l_c = ±3.86 mm, so \
         the 45° hydrophilic case forms a concave upward meniscus along the right wall whereas the 135° hydrophobic case \
         depresses it (η_wall(45°) > η_wall(135°)). CFD view: fill fraction φ free-surface wave train and wall meniscus; \
         Plots: orbital velocity and gauge pressure at both probes, and flume liquid mass.",
    );

    let (lx, ly) = (0.60, 0.30);
    let dom = b.add(
        "cfd_domain",
        "Wave flume",
        360.0,
        220.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("depth", n(1.0)),
            ("cells", i(120)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(2.5e-3)),
            ("k", n(0.6)),
            ("cp", n(4182.0)),
            ("beta", n(2.0e-4)),
            ("gravity", yes()),
            ("u_inf", fc(0.0)),
            ("init_flow", no()),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("free_surface", yes()),
            ("surface_tension", n(0.25)),
            ("contact_angle", Value::Param("theta_w".into())),
            ("u_lat", n(0.05)),
            ("frame_px", i(240)),
        ],
    );
    let mut dom_asset = rect_asset("Wave flume", [0.0, 0.0], [lx, ly], 0.0);
    dom_asset.interfaces = rect_edge_interfaces(
        [0.0, 0.0],
        [lx, ly],
        0.0,
        ["face x0", "face x1", "face y0", "face y1"],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);

    let water = b.add(
        "cfd_liquid",
        "Water tank",
        120.0,
        120.0,
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, -0.075, 0.0)),
            ("size", v3(lx, 0.15, 1.0)),
        ],
    );

    let wave = b.add(
        "cfd_inlet",
        "Wave maker",
        120.0,
        260.0,
        &[
            ("mode", ch("Wave maker (regular / JONSWAP)")),
            ("wave_amp", n(0.020)),
            ("wave_period", n(0.55)),
            ("wave_depth", n(0.0)),
            ("jonswap_gamma", n(0.0)),
            ("wave_components", i(1)),
        ],
    );

    let p_up = b.add(
        "cfd_probe",
        "Upwave probe",
        580.0,
        140.0,
        &[("pos", v3(-0.14, -0.04, 0.0))],
    );

    let p_down = b.add(
        "cfd_probe",
        "Downwave probe",
        580.0,
        280.0,
        &[("pos", v3(0.16, -0.04, 0.0))],
    );

    b.con(water, "domain", dom, "objects");
    b.con(wave, "domain", dom, "face x0");
    b.con(p_up, "domain", dom, "objects");
    b.con(p_down, "domain", dom, "objects");

    b.p.cases.cases = vec![
        Case { name: "Hydrophilic (45 deg)".into(), active: true },
        Case { name: "Hydrophobic (135 deg)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "theta_w".into(),
        unit: "deg".into(),
        description: "wall wetting contact angle".into(),
        values: vec![45.0, 135.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0, -9.81, 0.0];
    s.t_end = 1.65;
    s.dt = 0.025;
    s.out_dt = 0.025;
    b.p
}
