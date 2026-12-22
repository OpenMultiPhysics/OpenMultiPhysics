//! `omp-lbm` rheology, VOF wall wetting + wave maker, and 2-way VOF floating rigid body:
//!
//! 1. **Carreau–Yasuda shear-thinning duct** (`80 × 20` D2Q9, `dx = 0.005 m`, `L = 0.40 m`,
//!    `H_eff = 0.09 m`, periodic in `x`, no-slip walls in `y`, driven by a localized constant-head
//!    pump zone `Δp_0 = 12·ρ·ν₀·U_mean·L / H_eff²` at `x ∈ [−0.20, −0.16] m` for `U_mean = 0.25 m/s`,
//!    `ρ = 1.2 kg/m³`, `ν₀ = 0.012 m²/s`, `ν_∞ = 0.002 m²/s`, `λ = 1.0 s`, `n = 0.4`, `a = 2.0`):
//!    outside the pump zone, the Newtonian baseline has exact independent Poiseuille targets
//!    `U_cl = 1.5·U_mean = 0.375 m/s`, off-center `u(H_eff/4) = 0.75·U_cl = 0.28125 m/s`, and
//!    `Δp = 12·ρ·ν₀·U_mean·Δx / H_eff²` across `Δx = 0.20 m` (each checked within 5 %). Under the
//!    same pressure gradient `Δp_0/L`, the Carreau–Yasuda fluid shear-thins, matching the exact 1D
//!    Carreau–Yasuda Poiseuille centerline speed within 8 % (`U_CY > 2.5·U_Newt`) with hydraulic
//!    resistance `(Δp/U)_CY < 0.40·(Δp/U)_Newt`.
//! 2. **VOF contact angle (`45°` vs `135°`) + periodic wave maker (only the elevation swing is checked, there is no
//!    comparison with the Airy wavelength or celerity)** (`48 × 24` D2Q9, `dx = 0.01 m`,
//!    `σ = 0.3 N/m`, `g = 9.81 m/s²`, `a = 0.02 m`, `T = 0.40 s`, 2 periods):
//!    both hydrophilic (`45°`) and hydrophobic (`135°`) tanks run cleanly with finite positive
//!    liquid mass and measurable free-surface wave elevation variation (`max η − min η > 0.005 m`
//!    at `x = 8·dx`); Young's wetting condition `n·w = cos(θ_w)` lifts the meniscus higher at the
//!    solid right wall for `45°` than for `135°` (`η_wall(45°) > η_wall(135°)`).
//! 3. **2-way VOF floating rigid body** (`48 × 48` D2Q9, `dx = 0.005 m`, submerged cylinder
//!    `R = 0.03 m`, `ρ_body = 750 kg/m³ < ρ_water = 1000 kg/m³` on a vertical prismatic rail,
//!    `free_surface = true`, `gravity = true`, study step `Δt = 1 ms` for a stable staggered coupling):
//!    under VOF, no analytical buoyancy is added — wetted-boundary momentum exchange alone yields
//!    upward Archimedes buoyancy `F_y > 0`; Newton's law of the body on its rail, `F_y = m (g + dv/dt)`,
//!    holds for the mean fluid force over the window after the start-up (5 % of the body weight), the force stays
//!    smooth while voxels flip as the body moves (RMS < 0.2 W, largest deviation < 0.5 W), and the buoyant body
//!    rises (`y_end > y_0`).
//!
//! Source: Bird, Armstrong & Hassager (1987) Carreau–Yasuda model; Young's wetting law;
//! Archimedes' principle and Newton's law for the floating body. Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::geom::convert::rect_edge_interfaces;
use omp::library::Domain;
use std::f64::consts::PI;

const DUCT_RHO: f64 = 1.2;
const DUCT_NU0: f64 = 0.012;
const DUCT_NU_INF: f64 = 0.002;
const DUCT_CY_LAMBDA: f64 = 1.0;
const DUCT_CY_N: f64 = 0.4;
const DUCT_CY_A: f64 = 2.0;
const DUCT_LX: f64 = 0.40;
const DUCT_LY: f64 = 0.10;
const DUCT_H_EFF: f64 = 0.09; // 18 fluid rows at dx = 0.005 m
const DUCT_U_MEAN: f64 = 0.25;

/// Exact 1D plane Poiseuille centerline speed for a Carreau–Yasuda fluid under streamwise pressure
/// gradient `dp_dx` [Pa/m]: integrates `du/dy` from `τ(y) = dp_dx·y = ρ·ν(γ̇)·γ̇` on `y ∈ [0, H/2]`.
fn carreau_yasuda_poiseuille_centerline(dp_dx: f64) -> f64 {
    let nu_cy = |g: f64| {
        DUCT_NU_INF
            + (DUCT_NU0 - DUCT_NU_INF)
                * (1.0 + (DUCT_CY_LAMBDA * g).powf(DUCT_CY_A)).powf((DUCT_CY_N - 1.0) / DUCT_CY_A)
    };
    let n = 1000_usize;
    let dy = 0.5 * DUCT_H_EFF / (n as f64);
    let mut g_prev = 0.0;
    let mut u_cl = 0.0;
    for i in 1..=n {
        let tau = dp_dx * (i as f64) * dy;
        let (mut lo, mut hi) = (0.0, 1.0e5);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if DUCT_RHO * nu_cy(mid) * mid < tau {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let g = 0.5 * (lo + hi);
        u_cl += 0.5 * (g_prev + g) * dy;
        g_prev = g;
    }
    u_cl
}

fn duct_model(carreau_yasuda: bool) -> Project {
    let mut bld = B::new(if carreau_yasuda { "Carreau-Yasuda 2D duct" } else { "Newtonian 2D duct" }, "");
    let mut params: Vec<(&str, Value)> = vec![
        ("dim", ch("2D (D2Q9, x–y plane)")),
        ("cells", i(80)),
        ("fluid", ch("Custom")),
        ("rho", n(DUCT_RHO)),
        ("nu", n(DUCT_NU0)),
        ("gravity", b(false)),
        ("u_inf", f(FnSpec::Const { v: 0.0 })),
        ("dir", v3(1.0, 0.0, 0.0)),
        ("init_flow", b(false)),
        ("bc_x", ch("Periodic")),
        ("bc_y", ch("No-slip walls")),
        ("u_ref", n(1.8)),
        ("u_lat", n(0.06)), // dx = 0.005 m, dt = 1.667e-4 s, τ0 = 0.740, τ_inf = 0.540
        ("frame_px", i(32)),
    ];
    if carreau_yasuda {
        params.extend([
            ("rheology", ch("Carreau-Yasuda")),
            ("nu_zero", n(DUCT_NU0)),
            ("nu_inf", n(DUCT_NU_INF)),
            ("cy_lambda", n(DUCT_CY_LAMBDA)),
            ("cy_n", n(DUCT_CY_N)),
            ("cy_a", n(DUCT_CY_A)),
        ]);
    }
    let dom = bld.add("cfd_domain", "Duct", 0.0, 0.0, &params);
    // 80 x 20 cells, x in [-0.20, 0.20], y in [-0.05, 0.05] (18 fluid rows => H_eff = 0.09 m)
    bld.set_geom(dom, rect_asset("Duct", [0.0, 0.0], [DUCT_LX, DUCT_LY], 0.0));

    // Localized uniform-in-y pump zone at x in [-0.20, -0.16] (8 cells) imposes exact total head Δp_0
    // so outside the pump zone -dp/dx = Δp_0 / L = 12·ρ·ν₀·U_mean / H_eff² with zero entrance distortion.
    let dp_drive = 12.0 * DUCT_RHO * DUCT_NU0 * DUCT_U_MEAN * DUCT_LX / (DUCT_H_EFF * DUCT_H_EFF);
    let pump = bld.add(
        "cfd_body",
        "Pump",
        -240.0,
        120.0,
        &[
            ("source", ch("Porous / fan blockage")),
            ("porous_center", v3(-0.18, 0.0, 0.0)),
            ("porous_size", v3(0.04, DUCT_LY, 1.0)),
            ("porous_k", n(0.0)),
            ("forchheimer_c2", n(0.0)),
            ("fan_dp0", n(dp_drive)),
            ("fan_dir", v3(1.0, 0.0, 0.0)),
            ("fan_slope", n(0.0)),
        ],
    );
    bld.con(pump, "domain", dom, "objects");

    let up = bld.add(
        "cfd_probe",
        "Up",
        -120.0,
        120.0,
        &[("pos", v3(-0.10, 0.0, 0.0)), ("ref_probe", Value::Text("Down".into()))],
    );
    let down = bld.add("cfd_probe", "Down", 120.0, 120.0, &[("pos", v3(0.10, 0.0, 0.0))]);
    let mid = bld.add("cfd_probe", "Mid", 0.0, 120.0, &[("pos", v3(0.0, 0.25 * DUCT_H_EFF, 0.0))]);
    bld.con(up, "domain", dom, "objects");
    bld.con(down, "domain", dom, "objects");
    bld.con(mid, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.80; // > 25 Newtonian diffusion times and > 4.4 ν_inf diffusion times (< 1 % from steady)
    p.study.dt = 0.05;
    p.study.out_dt = 0.05;
    p
}

fn wave_tank_model(contact_angle_deg: f64) -> Project {
    let (lx, ly) = (0.48, 0.24);
    let mut bld = B::new("2D VOF wave tank", "");
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(48)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(0.015)),
            ("gravity", b(true)),
            ("free_surface", b(true)),
            ("surface_tension", n(0.30)), // σ_lat ≈ 0.010, capillary length l_c ≈ 5.5 mm
            ("contact_angle", n(contact_angle_deg)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("u_lat", n(0.04)),
            ("frame_px", i(48)),
        ],
    );
    let mut dom_asset = rect_asset("Tank", [0.0, 0.0], [lx, ly], 0.0);
    dom_asset.interfaces = rect_edge_interfaces(
        [0.0, 0.0],
        [lx, ly],
        0.0,
        ["face x0", "face x1", "face y0", "face y1"],
        Some(Domain::Fluid),
    );
    bld.set_geom(dom, dom_asset);

    // Lower half filled with water (still-water depth ≈ 0.11 m above bottom wall)
    let water = bld.add(
        "cfd_liquid",
        "Water",
        0.0,
        120.0,
        &[("source", ch("Box / rectangle")), ("center", v3(0.0, -0.06, 0.0)), ("size", v3(lx, 0.12, 1.0))],
    );
    let mode = ("cfd_inlet", "mode", "Wave maker (regular / JONSWAP)");
    let wave = bld.add(
        mode.0,
        "WaveMaker",
        -150.0,
        0.0,
        &[
            (mode.1, ch(mode.2)),
            ("wave_amp", n(0.02)),
            ("wave_period", n(0.40)),
            ("wave_depth", n(0.0)),
            ("jonswap_gamma", n(0.0)),
            ("wave_components", i(1)),
        ],
    );
    bld.con(water, "domain", dom, "objects");
    bld.con(wave, "domain", dom, "face x0");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 0.80; // 2 wave periods (1 ramp + 1 full)
    p.study.dt = 0.04;
    p.study.out_dt = 0.04;
    p
}

pub(crate) fn floating_body_vof_model(rho_w: f64, rho_body: f64, rad: f64, y0: f64) -> Project {
    let mut bld = B::new("2-way VOF floating rigid body", "");
    let gnd = bld.add("ground", "Ground", 0.0, 0.0, &[]);
    let dom = bld.add(
        "cfd_domain",
        "Tank",
        0.0,
        100.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(48)),
            ("fluid", ch("Custom")),
            ("rho", n(rho_w)),
            ("nu", n(0.02)),
            ("gravity", b(true)),
            ("free_surface", b(true)),
            ("surface_tension", n(0.0)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("u_lat", n(0.03)),
            ("frame_px", i(24)),
        ],
    );
    // 48 x 48 cells, x, y in [-0.12, 0.12], dx = 0.005 m
    bld.set_geom(dom, rect_asset("Tank", [0.0, 0.0], [0.24, 0.24], 0.0));

    // Water fills y in [-0.12, +0.04] so cylinder at y0 = -0.04 (R = 0.03) is fully submerged
    let water = bld.add(
        "cfd_liquid",
        "Water",
        0.0,
        220.0,
        &[("source", ch("Box / rectangle")), ("center", v3(0.0, -0.04, 0.0)), ("size", v3(0.24, 0.16, 1.0))],
    );
    bld.con(water, "domain", dom, "objects");

    let mass = rho_body * PI * rad * rad; // unit span (depth = 1 m)
    let cyl = bld.add("body", "Floater", 200.0, 0.0, &[("mass", n(mass)), ("pos", v3(0.0, y0, 0.0))]);
    bld.set_geom(cyl, cyl_asset("Floater", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], rad));
    let rail = bld.add("prismatic", "Rail", 300.0, 0.0, &[("pos", v3(0.0, y0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))]);
    bld.con(rail, "A", cyl, "frame");
    bld.con(rail, "B", gnd, "frame");

    let flow = bld.add("cfd_body", "Floater flow", 300.0, 100.0, &[("source", ch("Wired body")), ("relax", n(0.4))]);
    bld.con(flow, "body", cyl, "frame");
    bld.con(flow, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 0.12;
    // The body is lighter than the fluid it moves (m_a / m = ρ_w / ρ_b = 1.33), and a re-voxelized solid in a VOF
    // lattice has only the staggered coupling. Without the bulk viscosity of the free-surface collision, Δt = 4 ms
    // (about 41 LBM steps per exchange) diverged in a period-2 sawtooth even at load relaxation 0.4; that case is
    // the regression test `cfd_vof_floating_body_stability`. Δt = 1 ms (about 10 LBM steps per exchange) keeps
    // the 1 ms output that the smoothness check below reads.
    p.study.dt = 0.001;
    p.study.out_dt = 0.001;
    p
}

#[test]
fn rheology_contact_angle_wave_maker_and_vof_floating_body() {
    if !crate::common::require_lbm() {
        return;
    }

    // ---- (a) Carreau-Yasuda shear-thinning vs Newtonian 2D Poiseuille duct ----
    let r_newt = run(&duct_model(false), 0);
    let r_cy = run(&duct_model(true), 0);

    let dp_newt = last(&r_newt, "Up", "pressure difference");
    let dp_cy = last(&r_cy, "Up", "pressure difference");
    let u_newt = 0.5 * (last(&r_newt, "Up", "velocity x") + last(&r_newt, "Down", "velocity x"));
    let u_mid_newt = last(&r_newt, "Mid", "velocity x");
    let u_cy = 0.5 * (last(&r_cy, "Up", "velocity x") + last(&r_cy, "Down", "velocity x"));

    // Independent analytical Newtonian Poiseuille targets (no self-reference to measured velocity):
    // U_cl = 1.5·U_mean, u(H_eff/4) = 0.75·U_cl, Δp = 12·μ₀·U_mean·Δx / H_eff² (Δx = 0.20 m)
    let u_cl_exact = 1.5 * DUCT_U_MEAN;
    let dp_exact = 12.0 * DUCT_RHO * DUCT_NU0 * DUCT_U_MEAN * 0.20 / (DUCT_H_EFF * DUCT_H_EFF);
    assert!(
        rel(u_newt, u_cl_exact) < 0.05,
        "Newtonian centerline speed {u_newt:.4} m/s vs analytical 1.5·U_mean = {u_cl_exact:.4} m/s"
    );
    assert!(
        rel(u_mid_newt, 0.75 * u_cl_exact) < 0.05,
        "Newtonian parabolic u(H_eff/4) = {u_mid_newt:.4} m/s vs analytical {:.4} m/s",
        0.75 * u_cl_exact
    );
    assert!(
        rel(dp_newt, dp_exact) < 0.05,
        "Newtonian duct Δp = {dp_newt:.4} Pa vs analytical 12·μ·U_mean·Δx/H² = {dp_exact:.4} Pa"
    );

    // Under the same imposed driving gradient Δp_0 / L, Carreau–Yasuda shear-thins:
    // Δp across the probe span stays equal to dp_exact while centerline speed jumps to the exact 1D CY solution.
    let dp_dx = 12.0 * DUCT_RHO * DUCT_NU0 * DUCT_U_MEAN / (DUCT_H_EFF * DUCT_H_EFF);
    let u_cy_exact = carreau_yasuda_poiseuille_centerline(dp_dx);
    assert!(
        rel(dp_cy, dp_exact) < 0.05,
        "Carreau-Yasuda duct Δp = {dp_cy:.4} Pa vs imposed gradient drop {dp_exact:.4} Pa"
    );
    assert!(
        rel(u_cy, u_cy_exact) < 0.08,
        "Carreau-Yasuda centerline speed {u_cy:.4} m/s vs exact 1D CY Poiseuille {u_cy_exact:.4} m/s"
    );
    assert!(
        u_cy > 2.5 * u_newt,
        "Carreau-Yasuda shear-thinning centerline speed {u_cy:.4} m/s should greatly exceed Newtonian {u_newt:.4} m/s"
    );
    let res_cy = dp_cy / u_cy;
    let res_newt = dp_newt / u_newt;
    assert!(
        res_cy < 0.40 * res_newt,
        "Carreau-Yasuda hydraulic resistance {res_cy:.4} Pa·s/m should be < 40 % of Newtonian {res_newt:.4} Pa·s/m"
    );

    // ---- (b) VOF contact angle (45° vs 135°) + regular Airy wave maker ----
    let check_wave_tank = |theta_deg: f64| -> (f64, f64) {
        let r = run(&wave_tank_model(theta_deg), 0);
        assert!(
            r.log.iter().any(|l| l.contains("VOF wave maker on x0")),
            "θ_w = {theta_deg}°: missing wave maker log entry"
        );
        let mass = channel(&r, "Tank", "liquid mass");
        let m0 = mass[1];
        assert!(m0.is_finite() && m0 > 30.0, "θ_w = {theta_deg}°: unexpected initial liquid mass {m0} kg");
        for &m in &mass[1..] {
            assert!(
                m.is_finite() && m > 0.65 * m0 && m < 1.35 * m0,
                "θ_w = {theta_deg}°: liquid mass {m:.3} kg drifted out of wave-pumping band around {m0:.3} kg"
            );
        }

        let viz = r.cfd.as_ref().expect("CFD viz missing");
        let frames = &viz.domains[0].frames;
        let dx = viz.domains[0].dx;
        assert!(frames.len() >= 10, "expected >= 10 CFD frames, got {}", frames.len());

        let col_height = |fr: &omp::cfd::viz::FieldFrame, col_x: usize| -> f64 {
            let phi = &fr.extra[0].v;
            let mut h_cells = 0.0;
            for y in 1..(fr.h - 1) {
                h_cells += phi[y * fr.w + col_x] as f64;
            }
            h_cells * dx
        };

        let mut eta_min = f64::INFINITY;
        let mut eta_max = f64::NEG_INFINITY;
        for fr in frames {
            assert_eq!(fr.w, 48, "expected 1:1 FIELD width");
            let eta = col_height(fr, 8);
            assert!(
                eta.is_finite() && eta > 0.0 && eta < 0.24,
                "θ_w = {theta_deg}°: non-physical wave elevation {eta:.4} m at t = {:.3} s",
                fr.t
            );
            eta_min = eta_min.min(eta);
            eta_max = eta_max.max(eta);
        }
        let swing = eta_max - eta_min;
        measure(&format!("wave_swing_over_2a_{}deg", theta_deg as i64), swing, 2.0 * 0.02);
        assert!(
            swing > 0.005,
            "θ_w = {theta_deg}°: wave surface elevation swing {swing:.4} m <= 0.005 m \
             (min {eta_min:.4}, max {eta_max:.4} m)"
        );

        let last_fr = frames.last().unwrap();
        let eta_wall = col_height(last_fr, last_fr.w - 2);
        (swing, eta_wall)
    };

    let (_swing_45, eta_wall_45) = check_wave_tank(45.0);
    let (_swing_135, eta_wall_135) = check_wave_tank(135.0);
    assert!(
        eta_wall_45 > eta_wall_135,
        "hydrophilic 45° right-wall meniscus {eta_wall_45:.5} m should exceed hydrophobic 135° {eta_wall_135:.5} m"
    );

    // ---- (c) 2-way VOF floating rigid body experiences upward Archimedes buoyancy ----
    let rho_w = 1000.0;
    let rho_body = 750.0;
    let rad = 0.03;
    let y0 = -0.04;
    let r_flt = run(&floating_body_vof_model(rho_w, rho_body, rad, y0), 0);

    let fy = channel(&r_flt, "Floater flow", "force y");
    let i_settle = r_flt.time.iter().position(|t| *t >= 0.04 - 1e-9).expect("settling sample index");
    let fy_post = &fy[i_settle..];
    let t_post = &r_flt.time[i_settle..];
    let mut fy_int = 0.0;
    for k in 1..t_post.len() {
        fy_int += 0.5 * (fy_post[k] + fy_post[k - 1]) * (t_post[k] - t_post[k - 1]);
    }
    let (t0, t1) = (t_post[0], *t_post.last().expect("time samples"));
    let fy_mean = fy_int / (t1 - t0);
    let f_buoy_exact = rho_w * 9.81 * PI * rad * rad; // 27.74 N

    assert!(
        fy_mean.is_finite() && fy_mean > 0.0,
        "2-way VOF floating body must feel upward buoyancy (force y > 0), got mean {fy_mean:.3} N"
    );
    let y_end = last(&r_flt, "Floater", "position y");
    assert!(
        y_end > y0 + 5e-4,
        "buoyant body (ρ_body = {rho_body} < ρ_w = {rho_w}) failed to rise under VOF buoyancy: \
         y_end = {y_end:.5} m vs y0 = {y0:.5} m"
    );
    // Newton's law of the body on its vertical rail: m dv/dt = F_y - m g, so the mean fluid force over the window is
    // F_y = m (g + dv/dt) with dv/dt taken from the body's velocity at the ends of the same window. This holds
    // whatever the added-mass reaction and the viscous drag are, because both are part of the fluid force. The
    // channel is the force on the body, so the check is a statement about the coupling: the force handed to the
    // rigid body must be the one that accelerates it. Tolerance 5 % of the body weight W = m g = 20.80 N (1.04 N, a
    // velocity change of 0.039 m/s over the 0.08 s window), which covers the end-point difference quotient of the
    // 1 ms output samples. The Archimedes force rho_w g V = 27.74 N is the force only on a body at rest.
    let w_body = rho_body * 9.81 * PI * rad * rad;
    let m_body = rho_body * PI * rad * rad;
    let vy = channel(&r_flt, "Floater", "velocity y");
    let accel = (*vy.last().expect("velocity samples") - vy[i_settle]) / (t1 - t0);
    let (f_min, f_max) = fy_post.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, v| (m.0.min(*v), m.1.max(*v)));
    let f_newton = m_body * (9.81 + accel);
    measure("floating_force_y_vs_newton", fy_mean, f_newton);
    measure("floating_force_y_vs_weight", fy_mean, w_body);
    println!(
        "VOF floating body: mean F_y = {fy_mean:.3} N, m(g + a) = {f_newton:.3} N (a = {accel:.3} m/s2), W = {w_body:.3} N, \
         rho_w g V = {f_buoy_exact:.3} N, \
         F_y range [{f_min:.2}, {f_max:.2}] N"
    );
    assert!(
        (fy_mean - f_newton).abs() < 0.05 * w_body,
        "VOF force on the floating body {fy_mean:.3} N vs m(g + dv/dt) = {f_newton:.3} N (a = {accel:.3} m/s²)"
    );
    // The force must also be smooth. The rising body covers and uncovers cells of its staircase shape one at a
    // time; that volume change goes to the free surface. If it instead compressed the liquid around the body, every
    // flip would send a pressure pulse that comes back from the surface as a force spike two orders of magnitude
    // above the weight. Measured over the window (1 ms samples, wgpu/Metal): RMS about the mean 0.56 N (0.027 W),
    // largest deviation 1.55 N (0.074 W), range [20.01, 22.45] N; with the BGK collision (no bulk viscosity) they
    // were 1.80 N, 4.87 N and [16.40, 25.70] N, and with the spikes 106 N, 220 N and [-215, 241] N. Bounds: RMS
    // < 0.2 W and largest deviation < 0.5 W, twice the BGK values, so that the check stays one of spikes.
    let fy_rms = (fy_post.iter().map(|f| (f - fy_mean).powi(2)).sum::<f64>() / fy_post.len() as f64).sqrt();
    let fy_dev = fy_post.iter().fold(0.0_f64, |m, f| m.max((f - fy_mean).abs()));
    measure("floating_force_y_rms_over_weight", fy_rms / w_body, 0.0);
    assert!(
        fy_rms < 0.2 * w_body,
        "VOF floating-body force fluctuates: RMS {fy_rms:.2} N about the mean {fy_mean:.2} N (W = {w_body:.2} N)"
    );
    assert!(
        fy_dev < 0.5 * w_body,
        "VOF floating-body force spike: largest deviation {fy_dev:.2} N from the mean {fy_mean:.2} N \
         (W = {w_body:.2} N, range [{f_min:.2}, {f_max:.2}] N)"
    );
}
