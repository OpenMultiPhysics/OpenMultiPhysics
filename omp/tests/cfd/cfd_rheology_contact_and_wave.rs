//! Tier 1.3 `omp-lbm` rheology, VOF wall wetting + wave maker, and 2-way VOF floating rigid body:
//!
//! 1. **Carreau–Yasuda shear-thinning duct** (`80 × 20` D2Q9, `dx = 0.005 m`, `H_eff = 0.09 m`,
//!    `ρ = 1.2 kg/m³`, `ν₀ = 0.012 m²/s`, `ν_∞ = 0.002 m²/s`, `λ = 1.0 s`, `n = 0.4`, `a = 2.0`):
//!    at wall shear rate `γ̇_w ≈ 6·U/H_eff ≈ 30 s⁻¹`, `ν(γ̇_w) ≈ 0.28·ν₀`, so the Carreau–Yasuda duct
//!    produces a substantially lower pressure drop (`Δp_CY < 0.70·Δp_Newt`), lower hydraulic
//!    resistance (`(Δp/U)_CY < 0.65·(Δp/U)_Newt`), and higher flow velocity (`U_CY > U_Newt`) than
//!    a Newtonian duct at `ν = ν₀`, while the Newtonian baseline matches planar Poiseuille
//!    `Δp = 8·ρ·ν₀·U_cl·Δx / H_eff²` within 10 %.
//! 2. **VOF contact angle (`45°` vs `135°`) + regular Airy wave maker** (`48 × 24` D2Q9, `dx = 0.01 m`,
//!    `σ = 0.3 N/m`, `g = 9.81 m/s²`, `a = 0.02 m`, `T = 0.40 s`, 2 periods):
//!    both hydrophilic (`45°`) and hydrophobic (`135°`) tanks run cleanly with finite positive
//!    liquid mass and measurable free-surface wave elevation variation (`max η − min η > 0.005 m`
//!    at `x = 8·dx`); Young's wetting condition `n·w = cos(θ_w)` lifts the meniscus higher at the
//!    solid right wall for `45°` than for `135°` (`η_wall(45°) > η_wall(135°)`).
//! 3. **2-way VOF floating rigid body** (`48 × 48` D2Q9, `dx = 0.005 m`, submerged cylinder
//!    `R = 0.03 m`, `ρ_body = 750 kg/m³ < ρ_water = 1000 kg/m³` on a vertical prismatic rail,
//!    `free_surface = true`, `gravity = true`, study step `Δt = 1 ms` for a stable staggered coupling):
//!    under VOF, no analytical buoyancy is added — wetted-boundary momentum exchange alone yields
//!    upward Archimedes buoyancy `F_y > 0` (within `[0.4, 1.4] × ρ_w·g·πR²`, accounting for upward
//!    added-mass reaction `−m_a·a` and drag) and lifts the buoyant body upward (`y_end > y_0`).
//!
//! Source: Bird, Armstrong & Hassager (1987) Carreau–Yasuda model; Airy linear wave theory &
//! Young's wetting law; Archimedes' principle. Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::geom::convert::rect_edge_interfaces;
use omp::library::Domain;
use std::f64::consts::PI;

fn duct_model(carreau_yasuda: bool) -> Project {
    let mut bld = B::new(
        if carreau_yasuda {
            "Carreau-Yasuda 2D duct"
        } else {
            "Newtonian 2D duct"
        },
        "",
    );
    let mut params: Vec<(&str, Value)> = vec![
        ("dim", ch("2D (D2Q9, x–y plane)")),
        ("cells", i(80)),
        ("fluid", ch("Custom")),
        ("rho", n(1.2)),
        ("nu", n(0.012)),
        ("gravity", b(false)),
        ("u_inf", f(FnSpec::Const { v: 0.5 })),
        ("dir", v3(1.0, 0.0, 0.0)),
        ("init_flow", b(true)),
        ("bc_x", ch("Far field (free stream)")),
        ("bc_y", ch("No-slip walls")),
        ("u_ref", n(0.75)),
        ("u_lat", n(0.06)), // dx = 0.005 m, dt = 4e-4 s, τ0 = 1.076, τ_inf = 0.596
        ("frame_px", i(32)),
    ];
    if carreau_yasuda {
        params.extend([
            ("rheology", ch("Carreau-Yasuda")),
            ("nu_zero", n(0.012)),
            ("nu_inf", n(0.002)),
            ("cy_lambda", n(1.0)),
            ("cy_n", n(0.4)),
            ("cy_a", n(2.0)),
        ]);
    }
    let dom = bld.add("cfd_domain", "Duct", 0.0, 0.0, &params);
    // 80 x 20 cells, x in [-0.20, 0.20], y in [-0.05, 0.05] (18 fluid rows => H_eff = 0.09 m)
    bld.set_geom(dom, rect_asset("Duct", [0.0, 0.0], [0.40, 0.10], 0.0));

    let up = bld.add(
        "cfd_probe",
        "Up",
        -120.0,
        120.0,
        &[
            ("pos", v3(-0.10, 0.0, 0.0)),
            ("ref_probe", Value::Text("Down".into())),
        ],
    );
    let down = bld.add(
        "cfd_probe",
        "Down",
        120.0,
        120.0,
        &[("pos", v3(0.10, 0.0, 0.0))],
    );
    bld.con(up, "domain", dom, "objects");
    bld.con(down, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.50; // 1250 LBM steps (> 7 Newtonian viscous diffusion times)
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
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, -0.06, 0.0)),
            ("size", v3(lx, 0.12, 1.0)),
        ],
    );
    let wave = bld.add(
        "cfd_inlet",
        "WaveMaker",
        -150.0,
        0.0,
        &[
            ("mode", ch("Wave maker (regular / JONSWAP)")),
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

fn floating_body_vof_model(rho_w: f64, rho_body: f64, rad: f64, y0: f64) -> Project {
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
        &[
            ("source", ch("Box / rectangle")),
            ("center", v3(0.0, -0.04, 0.0)),
            ("size", v3(0.24, 0.16, 1.0)),
        ],
    );
    bld.con(water, "domain", dom, "objects");

    let mass = rho_body * PI * rad * rad; // unit span (depth = 1 m)
    let cyl = bld.add(
        "body",
        "Floater",
        200.0,
        0.0,
        &[("mass", n(mass)), ("pos", v3(0.0, y0, 0.0))],
    );
    bld.set_geom(cyl, cyl_asset("Floater", [0.0, 0.0, -0.5], [0.0, 0.0, 0.5], rad));
    let rail = bld.add(
        "prismatic",
        "Rail",
        300.0,
        0.0,
        &[("pos", v3(0.0, y0, 0.0)), ("axis", v3(0.0, 1.0, 0.0))],
    );
    bld.con(rail, "A", cyl, "frame");
    bld.con(rail, "B", gnd, "frame");

    let flow = bld.add(
        "cfd_body",
        "Floater flow",
        300.0,
        100.0,
        &[("source", ch("Wired body")), ("relax", n(0.4))],
    );
    bld.con(flow, "body", cyl, "frame");
    bld.con(flow, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 0.12;
    // The body is lighter than the fluid it moves (m_a / m = ρ_w / ρ_b = 1.33), and a re-voxelized solid in a VOF
    // lattice has only the staggered coupling. With Δt = 4 ms (about 41 LBM steps per exchange) the lattice's
    // one-exchange feedback makes it diverge in a period-2 sawtooth even at load relaxation 0.4; with Δt = 1 ms
    // (about 10 LBM steps per exchange) it is stable and converged (mean force 21.2 N at 1 ms and at 0.5 ms).
    p.study.dt = 0.001;
    p.study.out_dt = 0.004;
    p
}

#[test]
fn rheology_contact_angle_wave_maker_and_vof_floating_body() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    // ---- (a) Carreau-Yasuda shear-thinning vs Newtonian 2D Poiseuille duct ----
    let r_newt = run(&duct_model(false), 0);
    let r_cy = run(&duct_model(true), 0);

    let dp_newt = last(&r_newt, "Up", "pressure difference");
    let dp_cy = last(&r_cy, "Up", "pressure difference");
    let u_newt = 0.5 * (last(&r_newt, "Up", "velocity x") + last(&r_newt, "Down", "velocity x"));
    let u_cy = 0.5 * (last(&r_cy, "Up", "velocity x") + last(&r_cy, "Down", "velocity x"));

    // Newtonian centerline Poiseuille reference: Δp = 8·ρ·ν₀·U_cl·Δx / H_eff² (H_eff = 18·dx = 0.09 m)
    let h_eff = 0.09;
    let dp_pois = 8.0 * 1.2 * 0.012 * u_newt * 0.20 / (h_eff * h_eff);
    // 10 % tolerance accounts for 18-cell cross-section bounce-back wall placement at τ0 = 1.076
    assert!(
        rel(dp_newt, dp_pois) < 0.10,
        "Newtonian duct Δp = {dp_newt:.4} Pa vs Poiseuille {dp_pois:.4} Pa (U_cl = {u_newt:.4} m/s)"
    );
    assert!(
        dp_cy > 0.0 && dp_cy < 0.70 * dp_newt,
        "Carreau-Yasuda shear-thinning Δp = {dp_cy:.4} Pa should be < 70 % of Newtonian {dp_newt:.4} Pa"
    );
    assert!(
        u_cy > u_newt,
        "Carreau-Yasuda shear-thinning centerline speed {u_cy:.4} m/s should exceed Newtonian {u_newt:.4} m/s"
    );
    let res_cy = dp_cy / u_cy;
    let res_newt = dp_newt / u_newt;
    assert!(
        res_cy < 0.65 * res_newt,
        "Carreau-Yasuda hydraulic resistance {res_cy:.4} Pa·s/m should be < 65 % of Newtonian {res_newt:.4} Pa·s/m"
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
        assert!(
            m0.is_finite() && m0 > 30.0,
            "θ_w = {theta_deg}°: unexpected initial liquid mass {m0} kg"
        );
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
    let i_settle = r_flt
        .time
        .iter()
        .position(|t| *t >= 0.04 - 1e-9)
        .expect("settling sample index");
    let fy_post = &fy[i_settle..];
    let fy_mean = fy_post.iter().sum::<f64>() / (fy_post.len() as f64);
    let f_buoy_exact = rho_w * 9.81 * PI * rad * rad; // 27.74 N

    assert!(
        fy_mean.is_finite() && fy_mean > 0.0,
        "2-way VOF floating body must feel upward buoyancy (force y > 0), got mean {fy_mean:.3} N"
    );
    // The fluid force is F_y = F_B − m_a·a − F_drag = W + m·a: in this viscous fluid (ν = 0.02 m²/s) the cylinder
    // creeps up at about 0.013 m/s, so F_y ≈ W = 0.75·F_B = 20.8 N (21.2 N on the lattice); the band
    // [0.4, 1.4] × ρ_w·g·V covers the added-mass reaction, viscous drag and the 12-cell voxelization
    assert!(
        (0.4 * f_buoy_exact..=1.4 * f_buoy_exact).contains(&fy_mean),
        "VOF wetted-boundary force y = {fy_mean:.3} N outside [0.4, 1.4] × Archimedes ρgV = {f_buoy_exact:.3} N"
    );
    let y_end = last(&r_flt, "Floater", "position y");
    assert!(
        y_end > y0 + 5e-4,
        "buoyant body (ρ_body = {rho_body} < ρ_w = {rho_w}) failed to rise under VOF buoyancy: \
         y_end = {y_end:.5} m vs y0 = {y0:.5} m"
    );
}
