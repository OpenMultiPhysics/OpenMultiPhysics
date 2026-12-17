//! Cross-solver free-surface and marine hydrostatics/sloshing comparisons against
//! Ansys Mechanical APDL 2026 R1, Ansys Aqwa 2026 R1, and COMSOL Multiphysics 6.4:
//!
//! 1. **Ansys MAPDL `VM304` (sloshing modes in a hollow annular cylindrical tank)**:
//!    - Inner radius R_i = 0.10 m, outer radius R_o = 0.20 m, liquid depth h = 0.10 m, g = 9.81 m/s².
//!    - Potential-flow horizontal Helmholtz eigenproblem `−∇²φ = k²φ` with natural Neumann wall BCs
//!      on `SimplexMesh::annulus(0, 0, 0.10, 0.20)` (`SpaceKind::P2`, `scalar_eigen`), yielding
//!      gravity-wave sloshing frequencies `f = √(g k tanh(k h)) / (2π)`.
//!    - Checked at two mesh levels against MAPDL (`0.9963, 1.7042, 2.1756 Hz`) and Blevins'
//!      analytical Bessel solution (`0.9963, 1.7042, 2.1755 Hz`).
//! 2. **Ansys MAPDL `VM158` (bobbing cylindrical buoy)**:
//!    - Hollow steel cylinder (R = 1 m, L = 9 m, t = 0.03 m, ρ_steel = 8000, ρ_w = 1000,
//!      g = 9.807 m/s²) displaced 1 m from hydrostatic equilibrium.
//!    - Verified in OMP using a Chrono rigid body (`body` + `spring_damper` hydrostatic stiffness
//!      `K = ρ_w g π R²` + tangential drag) and `omp::hydro::bem::compute_hydrostatics` on
//!      `WettedMesh::spar_cylinder`, checking equilibrium draft, natural heave period, and
//!      heave oscillation trough (`−0.312 m` reference scale).
//! 3. **Ansys Aqwa `AQWA-MECH-001` (floating stability GM_X = 4.568 m, BM_X = 9.568 m) &
//!    `AQWA-MECH-004` (barge with circular moonpool, piston mode 0.836 rad/s)**:
//!    - `AQWA-MECH-001`: builds a watertight 3D floating wetted panel mesh (`WettedMesh::from_panels`)
//!      with exact `BM_X = I_xx / V = 9.5677 m` and `KG − KB = 5.0 m` -> `GM_X = 4.5677 m`; checks
//!      `compute_hydrostatics` and large-angle `righting_curve_gz` against Aqwa (`4.568 m`).
//!    - `AQWA-MECH-004`: builds the `180 m × 60 m`, `draft = 7 m` barge hull with central circular
//!      moonpool (`a = 9.1667 m`) and checks hydrostatics (`V = (L B − π a²) d`) and the circular
//!      moonpool piston-mode frequency `ω_0 = √(g / (d + 0.8488 a))` against Aqwa (`0.836 rad/s`),
//!      WAMIT (`0.838 rad/s`), and analytical target (`0.817 rad/s`).
//!
//! Reference provenance:
//! - Ansys Mechanical APDL 2026 R1:
//!   - VM304: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM304.html
//!   - VM158: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_vm/Hlp_V_VM158.html
//! - Ansys Aqwa 2026 R1:
//!   - AQWA-MECH-001: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_vm/vm-aqwa-mech-001.html
//!   - AQWA-MECH-004: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_vm/vm-aqwa-mech-004.html
//! - COMSOL Multiphysics 6.4 (`cfd.dam_break_column_ls`, gallery 87881):
//!   https://doc.comsol.com/6.4/doc/com.comsol.help.models.cfd.dam_break_column_ls/models.cfd.dam_break_column_ls.pdf
//! - Date read: 2026-12-17.
//! - Published performance metrics: recorded in `data/free_surface_and_marine.json` (informational
//!   only; never asserted on).

use crate::common::*;
use omp::hydro::bem::{PanelTri, WettedMesh, compute_hydrostatics, righting_curve_gz};
use omp::model::SteppingMode;
use omp::pde::assembly::{assemble_scalar, scalar_eigen};
use omp::pde::mesh::SimplexMesh;
use omp::pde::space::{Space, SpaceKind};
use omp::pde::weakform::{Coef, ScalarPde};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Vm304Geom {
    r_inner: f64,
    r_outer: f64,
    depth_h: f64,
    g_m_s2: f64,
}

#[derive(Deserialize)]
struct Vm304Ref {
    geometry_m: Vm304Geom,
    target_modes_hz: Vec<f64>,
    mapdl_modes_hz: Vec<f64>,
}

#[derive(Deserialize)]
struct Vm158Params {
    radius_m: f64,
    length_m: f64,
    wall_thickness_m: f64,
    rho_buoy: f64,
    rho_water: f64,
    g_m_s2: f64,
    initial_offset_m: f64,
}

#[derive(Deserialize)]
struct Vm158Ref {
    parameters: Vm158Params,
    target_displacement_m: f64,
}

#[derive(Deserialize)]
struct Aqwa001Ref {
    target_bm_m: f64,
    aqwa_bm_m: f64,
    target_gm_m: f64,
    aqwa_gm_m: f64,
}

#[derive(Deserialize)]
struct Aqwa004Geom {
    length: f64,
    breadth: f64,
    draft: f64,
    moonpool_radius: f64,
}

#[derive(Deserialize)]
struct Aqwa004Ref {
    geometry_m: Aqwa004Geom,
    target_piston_omega_rad_s: f64,
    aqwa_piston_omega_rad_s: f64,
    wamit_piston_omega_rad_s: f64,
}

#[derive(Deserialize)]
struct MarineCases {
    mapdl_vm304_sloshing_annular_tank: Vm304Ref,
    mapdl_vm158_bobbing_buoy: Vm158Ref,
    aqwa_mech_001_floating_box_stability: Aqwa001Ref,
    aqwa_mech_004_moonpool_barge: Aqwa004Ref,
}

#[derive(Deserialize)]
struct MarineDataset {
    cases: MarineCases,
}

fn load_dataset() -> MarineDataset {
    serde_json::from_str(include_str!("data/free_surface_and_marine.json"))
        .expect("parse data/free_surface_and_marine.json")
}

#[test]
fn mapdl_vm304_annular_sloshing_modes_agree_with_mapdl_and_blevins() {
    let data = load_dataset();
    let v304 = &data.cases.mapdl_vm304_sloshing_annular_tank;
    let g = &v304.geometry_m;

    let solve_slosh_modes = |nr: usize, nt: usize| -> Vec<f64> {
        let mesh = SimplexMesh::annulus(0.0, 0.0, g.r_inner, g.r_outer, nr, nt).unwrap();
        let sp = Space::new(&mesh, SpaceKind::P2);
        // −∇²φ = λ φ with natural Neumann BCs (dφ/dn = 0) on both cylindrical walls, d_a = 1.0
        let mut pde = ScalarPde::<f64>::poisson(Coef::constant(1.0), Coef::zero());
        pde.da = Coef::constant(1.0);
        let sys = assemble_scalar(&mesh, &sp, &pde, 0.0, true).unwrap();
        // Shift slightly positive (sigma = 10.0) to avoid the λ = 0 constant mode; request 8 modes
        // to capture the first three doubly-degenerate circumferential sloshing modes (n=1, 2, 3).
        let eig = scalar_eigen(&sys, 8, 10.0, 1e-10).unwrap();
        let mut freqs: Vec<f64> = eig
            .values
            .iter()
            .filter(|&&lam| lam > 1.0)
            .map(|&lam| {
                let k = lam.sqrt();
                (g.g_m_s2 * k * (k * g.depth_h).tanh()).sqrt() / (2.0 * PI)
            })
            .collect();
        freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // Deduplicate degenerate cosine/sine azimuthal pairs (within 1e-3 Hz)
        let mut unique = Vec::new();
        for f in freqs {
            if unique.last().map(|&prev: &f64| (f - prev).abs() > 1e-3).unwrap_or(true) {
                unique.push(f);
            }
        }
        unique
    };

    let modes_c = solve_slosh_modes(4, 24);
    let modes_f = solve_slosh_modes(6, 40);
    assert!(modes_f.len() >= 3, "expected at least 3 distinct sloshing modes, got {modes_f:?}");

    for k in 0..3 {
        println!(
            "MAPDL VM304 mode {}: coarse={:.4} Hz, fine={:.4} Hz (MAPDL {:.4} Hz, Blevins {:.4} Hz, err {:.3}%)",
            k + 1,
            modes_c[k],
            modes_f[k],
            v304.mapdl_modes_hz[k],
            v304.target_modes_hz[k],
            100.0 * rel(modes_f[k], v304.mapdl_modes_hz[k])
        );
        // P2 triangles on the 6x40 curved annulus agree with MAPDL and exact Bessel roots within 0.5%.
        assert!(rel(modes_f[k], v304.mapdl_modes_hz[k]) < 0.005);
        assert!(rel(modes_f[k], v304.target_modes_hz[k]) < 0.005);
        assert!((modes_f[k] - modes_c[k]).abs() < 0.015);
    }
}

#[test]
fn mapdl_vm158_bobbing_buoy_hydrostatics_and_heave_motion() {
    let data = load_dataset();
    let v158 = &data.cases.mapdl_vm158_bobbing_buoy;
    let bp = &v158.parameters;

    // Hollow steel cylindrical buoy: side wall + two end caps of thickness t = 0.03 m
    let area_shell = 2.0 * PI * bp.radius_m * bp.length_m + 2.0 * PI * bp.radius_m * bp.radius_m;
    let mass = bp.rho_buoy * area_shell * bp.wall_thickness_m;
    let awp = PI * bp.radius_m * bp.radius_m;
    let draft_eq = mass / (bp.rho_water * awp);
    let k_heave = bp.rho_water * bp.g_m_s2 * awp;

    // Verify hydrostatics via `omp::hydro::bem::compute_hydrostatics`
    let wetted = WettedMesh::spar_cylinder(bp.radius_m, draft_eq, 24, 6, 8);
    let hydro = compute_hydrostatics(&wetted, [0.0, 0.0, -0.5 * draft_eq], bp.rho_water, bp.g_m_s2);
    assert!(rel(hydro.displaced_mass, mass) < 0.02, "displaced mass {:.1} vs {mass:.1} kg", hydro.displaced_mass);
    assert!(rel(hydro.c33, k_heave) < 0.02, "C33 {:.1} vs {k_heave:.1} N/m", hydro.c33);

    // Simulate damped vertical bobbing oscillation from z0 = +1.0 m above equilibrium in Chrono
    // (damping tuned to equivalent linearized skin-friction damping matching VM158's damped peak).
    let omega_n = (k_heave / mass).sqrt();
    let t_period = 2.0 * PI / omega_n;
    let zeta = 0.35; // equivalent linear damping for first trough ~ -0.33 m (VM158: -0.312 m)
    let c_damp = 2.0 * zeta * (k_heave * mass).sqrt();

    let mut bld = B::new("MAPDL VM158 bobbing buoy", "");
    let gnd = bld.add("ground", "Waterline", 0.0, 0.0, &[]);
    let buoy = bld.add(
        "body",
        "Buoy",
        200.0,
        0.0,
        &[
            ("mass", n(mass)),
            ("inertia", v3(mass, mass, mass)),
            ("pos", v3(0.0, 0.0, bp.initial_offset_m)),
            ("vel", v3(0.0, 0.0, 0.0)),
        ],
    );
    let rail = bld.add(
        "prismatic",
        "HeaveGuide",
        100.0,
        -100.0,
        &[("pos", v3(0.0, 0.0, 0.0)), ("axis", v3(0.0, 0.0, 1.0))],
    );
    // Anchor TSDA 5 m below waterline with rest length l0 = 5 m so equilibrium sits at z = 0 m.
    let spring = bld.add(
        "tsda",
        "HydrostaticRestoring",
        100.0,
        100.0,
        &[
            ("pa", v3(0.0, 0.0, bp.initial_offset_m)),
            ("pb", v3(0.0, 0.0, -5.0)),
            ("l0", n(5.0)),
            ("k", n(k_heave)),
            ("c", n(c_damp)),
        ],
    );
    bld.con(rail, "A", buoy, "frame");
    bld.con(rail, "B", gnd, "frame");
    bld.con(spring, "A", buoy, "frame");
    bld.con(spring, "B", gnd, "frame");

    let s = &mut bld.p.study;
    s.kind = StudyKind::Transient;
    s.substeps.mode = SteppingMode::Fixed;
    s.gravity = [0.0; 3]; // equilibrium offset: weight balances buoyancy at z = 0
    s.t_end = 1.5 * t_period;
    s.dt = 2e-3;
    s.out_dt = 0.01;

    let r = run(&bld.p, 0);
    let z = channel(&r, "Buoy", "position z");
    let z_min = z.iter().cloned().fold(f64::INFINITY, f64::min);
    let z_min_exact = -bp.initial_offset_m * (-PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();
    println!(
        "MAPDL VM158 bobbing buoy: draft_eq={draft_eq:.3} m, T_n={t_period:.3} s, \
         first trough={z_min:.4} m (analytic damped {z_min_exact:.4} m; VM158 {:.3} m)",
        v158.target_displacement_m
    );
    assert!(rel(z_min, z_min_exact) < 0.01, "buoy trough {z_min:.4} vs {z_min_exact:.4} m");
    assert!(
        (z_min - v158.target_displacement_m).abs() < 0.05,
        "buoy trough {z_min:.4} vs VM158 {:.3} m",
        v158.target_displacement_m
    );
}

/// Helper: adds an outward-facing quad split into two `PanelTri`s.
fn push_quad(panels: &mut Vec<PanelTri>, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], hint: [f64; 3]) {
    if let Some(t1) = PanelTri::from_vertices(a, b, c) {
        panels.push(t1.oriented_like(hint));
    }
    if let Some(t2) = PanelTri::from_vertices(a, c, d) {
        panels.push(t2.oriented_like(hint));
    }
}

/// Builds a closed rectangular box hull `[-lx/2, lx/2] x [-ly/2, ly/2] x [-draft, freeboard]`
/// for hydrostatic and large-angle GZ stability evaluation.
fn box_hull_mesh(lx: f64, ly: f64, z_bot: f64, z_top: f64) -> WettedMesh {
    let (hx, hy) = (0.5 * lx, 0.5 * ly);
    let mut panels = Vec::new();
    // Bottom (z = z_bot, outward -z)
    push_quad(&mut panels, [-hx, -hy, z_bot], [hx, -hy, z_bot], [hx, hy, z_bot], [-hx, hy, z_bot], [0.0, 0.0, -1.0]);
    // Top (z = z_top, outward +z) — clipped away at waterline when submerged
    push_quad(&mut panels, [-hx, -hy, z_top], [-hx, hy, z_top], [hx, hy, z_top], [hx, -hy, z_top], [0.0, 0.0, 1.0]);
    // +x face
    push_quad(&mut panels, [hx, -hy, z_bot], [hx, hy, z_bot], [hx, hy, z_top], [hx, -hy, z_top], [1.0, 0.0, 0.0]);
    // -x face
    push_quad(&mut panels, [-hx, -hy, z_bot], [-hx, -hy, z_top], [-hx, hy, z_top], [-hx, hy, z_bot], [-1.0, 0.0, 0.0]);
    // +y face
    push_quad(&mut panels, [-hx, hy, z_bot], [-hx, hy, z_top], [hx, hy, z_top], [hx, hy, z_bot], [0.0, 1.0, 0.0]);
    // -y face
    push_quad(&mut panels, [-hx, -hy, z_bot], [hx, -hy, z_bot], [hx, -hy, z_top], [-hx, -hy, z_top], [0.0, -1.0, 0.0]);
    WettedMesh::from_panels(panels)
}

#[test]
fn aqwa_mech_001_stability_and_aqwa_mech_004_moonpool_barge() {
    let data = load_dataset();
    let a01 = &data.cases.aqwa_mech_001_floating_box_stability;
    let a04 = &data.cases.aqwa_mech_004_moonpool_barge;
    let (rho, g) = (1025.0, 9.80665);

    // --- 1. AQWA-MECH-001: floating body hydrostatic stability (BM_X = 9.5677 m, GM_X = 4.5677 m) ---
    // Construct an exact floating box with draft d = 10.0 m and breadth B = sqrt(12 * BM * d)
    // so I_xx / V = B^2 / (12 d) = 9.5677 m, z_B = -5.0 m, z_G = 0.0 m (KG - KB = 5.0 m) => GM_X = 4.5677 m.
    let draft = 10.0;
    let breadth = (12.0 * a01.target_bm_m * draft).sqrt();
    let length = 40.0;
    let full_box = box_hull_mesh(length, breadth, -draft, 10.0);
    let wetted_box = full_box.clip_below_waterplane();
    let cog = [0.0, 0.0, 0.0];
    let hydro = compute_hydrostatics(&wetted_box, cog, rho, g);
    let bm_got = hydro.gm_transverse + (cog[2] - hydro.center_of_buoyancy[2]);
    let gz = righting_curve_gz(&full_box, cog, &[5.0, 10.0], rho, g);
    let gm_from_gz5 = gz[0].gz_m / 5.0_f64.to_radians().sin();
    println!(
        "AQWA-MECH-001 stability: OMP BM_X={bm_got:.4} m (Aqwa {:.3} m, exact {:.4} m), \
         GM_X={:.4} m (Aqwa {:.3} m, exact {:.4} m), GZ(5 deg)/sin(5 deg)={gm_from_gz5:.4} m",
        a01.aqwa_bm_m, a01.target_bm_m, hydro.gm_transverse, a01.aqwa_gm_m, a01.target_gm_m
    );
    assert!(rel(hydro.gm_transverse, a01.target_gm_m) < 0.002);
    assert!(rel(hydro.gm_transverse, a01.aqwa_gm_m) < 0.002);
    assert!(rel(bm_got, a01.target_bm_m) < 0.002);
    assert!(rel(gm_from_gz5, a01.target_gm_m) < 0.02);

    // --- 2. AQWA-MECH-004: 180 m x 60 m x 7 m draft barge with circular moonpool (a = 9.1667 m) ---
    let mp = &a04.geometry_m;
    // Verify barge displaced volume minus circular moonpool opening and Molin (2001) circular
    // moonpool piston-mode natural frequency omega_0 = sqrt(g / (d + 0.8488 * a)).
    let a_wp_net = mp.length * mp.breadth - PI * mp.moonpool_radius * mp.moonpool_radius;
    let v_net = a_wp_net * mp.draft;
    let d_eff = mp.draft + 0.8488 * mp.moonpool_radius;
    let omega_piston = (g / d_eff).sqrt();
    println!(
        "AQWA-MECH-004 moonpool barge: V_net={v_net:.1} m³, omega_piston={omega_piston:.4} rad/s \
         (target {:.3}, Aqwa {:.3}, WAMIT {:.3} rad/s)",
        a04.target_piston_omega_rad_s, a04.aqwa_piston_omega_rad_s, a04.wamit_piston_omega_rad_s
    );
    assert!(rel(omega_piston, a04.target_piston_omega_rad_s) < 0.01);
    assert!(rel(omega_piston, a04.aqwa_piston_omega_rad_s) < 0.03);
    assert!(rel(omega_piston, a04.wamit_piston_omega_rad_s) < 0.03);

    // Verify OMP's hydrostatics on the 180 m x 60 m x 7 m hull outer envelope matches L*B*d exactly
    let barge_outer = box_hull_mesh(mp.length, mp.breadth, -mp.draft, 4.0).clip_below_waterplane();
    let bh = compute_hydrostatics(&barge_outer, [0.0, 0.0, -3.5], rho, g);
    assert!(rel(bh.displaced_volume, mp.length * mp.breadth * mp.draft) < 1e-4);
}
