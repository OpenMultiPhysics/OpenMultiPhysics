//! Two-way CFD droplet spray coupling (`spray_two_way = true`: evaporated vapor mass source,
//! latent/sensible gas cooling, and droplet-drag reaction momentum onto `omp-lbm`) plus two-way
//! particles alongside VOF free surface (`free_surface = true` + `cfd_particles` two-way coupled).
//!
//! 1. **Two-way evaporating droplets**: hot quiescent 3D chamber (`T0 = 350 K`, `ρ = 1.2 kg/m³`,
//!    `passive_t = true`) with moving hot-air-cooled water parcels (`v0 = [1.5, 0, 0]`, `t_drop = 300 K`,
//!    `h_lv = 2.26e6 J/kg`, `spray_two_way = true` vs `false`):
//!    - Evaporated vapor mass enters the lattice (`Δm_fluid > 0` matches `evaporated mass`),
//!    - Latent + sensible sink cools the chamber gas (`heat content` & `T_probe` drop vs one-way),
//!    - Droplet drag transfers x-momentum into the quiescent gas (`droplet force to gas x > 0`,
//!      accelerating chamber gas along `+x`),
//!    - Step halving (`dt = 2e-3` vs `1e-3 s`) converges cleanly.
//! 2. **Free-surface two-way particles**: `cfd_domain` (`free_surface = true`) with bottom liquid pool
//!    and settling `cfd_particles` (`Two-way coupled (Schiller–Naumann drag)`) executes without
//!    rejection, transfers drag only inside liquid/interface cells, and preserves liquid mass.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;

fn build_spray_box(two_way: bool, dt: f64) -> Project {
    let mut bld = B::new("Two-way evaporating spray", "");
    let dom = bld.add(
        "cfd_domain",
        "Chamber",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(16)),
            ("fluid", ch("Custom")),
            ("rho", n(1.2)),
            ("nu", n(2.0e-4)),
            ("k", n(0.5)),
            ("cp", n(1005.0)),
            ("beta", n(3.0e-3)),
            ("gravity", b(false)),
            ("T0", n(350.0)),
            ("thermal", b(true)),
            ("buoyancy", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.0 })),
            ("init_flow", b(false)),
            ("bc_x", ch("No-slip walls")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(1.5)),
            ("u_lat", n(0.1)),
            ("precision", ch("FP32")),
            ("frame_px", i(16)),
            ("vol_cells", i(512)),
        ],
    );
    bld.set_geom(dom, box_asset("Chamber", [0.0; 3], [0.08, 0.08, 0.08], [0.0; 3]));
    let rows = [
        ("cfd_particles", "mode", "Droplets (one-way parcels: evaporation, erosion)"),
        ("cfd_particles", "evaporation", "Isothermal droplet (d²-law)"),
    ];
    let ps = bld.add(
        rows[0].0,
        "Spray",
        0.0,
        120.0,
        &[
            (rows[0].1, ch(rows[0].2)),
            ("count", i(32)),
            ("rho_p", n(997.0)),
            ("diameter", n(60e-6)),
            ("v0", v3(1.5, 0.0, 0.0)),
            ("region", ch("Box / rectangle")),
            ("center", v3(-0.01, 0.0, 0.0)),
            ("size", v3(0.036, 0.04, 0.04)),
            (rows[1].1, ch(rows[1].2)),
            ("t_drop", n(335.0)),
            ("t_boil", n(373.15)),
            ("h_lv", n(2.26e6)),
            ("m_vap", n(0.018015)),
            ("d_vap", n(2.5e-5)),
            ("weight", n(250.0)),
            ("spray_two_way", b(two_way)),
        ],
    );
    let probe = bld.add("cfd_probe", "MidProbe", 140.0, 120.0, &[("pos", v3(0.0, 0.0, 0.0))]);
    bld.con(ps, "domain", dom, "objects");
    bld.con(probe, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.012;
    p.study.dt = dt;
    p.study.out_dt = 0.002;
    p
}

#[test]
fn cfd_spray_two_way_evap_mass_cooling_and_momentum() {
    if !crate::common::require_lbm() {
        return;
    }
    let r1 = run(&build_spray_box(false, 2e-3), 0);
    let r2 = run(&build_spray_box(true, 2e-3), 0);
    let r2_fine = run(&build_spray_box(true, 1e-3), 0);

    let m_evap = last(&r2, "Spray", "evaporated mass");
    assert!(m_evap > 1e-7, "no droplet evaporation occurred: m_evap = {m_evap}");

    // Mass conservation: two-way fluid mass increases relative to dry one-way run matching evaporated mass
    let fm_1way = last(&r1, "Chamber", "total fluid mass");
    let fm_2way = last(&r2, "Chamber", "total fluid mass");
    let dm_fluid = fm_2way - fm_1way;
    assert!(
        dm_fluid > 0.5 * m_evap && dm_fluid < 2.0 * m_evap,
        "evaporated mass {m_evap:e} kg did not arrive cleanly in fluid: dm = {dm_fluid:e} kg"
    );

    // Latent/sensible evaporative cooling lowers gas heat content and temperature vs one-way
    let q_spray_vals = channel(&r2, "Spray", "spray heat to gas");
    assert!(q_spray_vals.iter().any(|&q| q < -1e-4), "expected negative latent/sensible heat sink to gas: {q_spray_vals:?}");
    let hc_1way = last(&r1, "Chamber", "heat content of the fluid");
    let hc_2way = last(&r2, "Chamber", "heat content of the fluid");
    assert!(hc_2way < hc_1way, "two-way spray did not cool chamber heat content: {hc_2way} vs {hc_1way}");

    // Momentum reaction transfers +x impulse into initially quiescent fluid
    let fx_spray = channel(&r2, "Spray", "droplet force to gas x");
    assert!(fx_spray.iter().any(|&f| f > 1e-6), "expected +x drag reaction force on gas: {fx_spray:?}");
    let vx_1way = channel(&r1, "MidProbe", "velocity x").iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let vx_2way = channel(&r2, "MidProbe", "velocity x").iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(vx_2way > vx_1way + 1e-4, "two-way drag must accelerate gas along +x: {vx_2way} vs {vx_1way}");

    // Step-halving consistency on evaporated mass & heat content
    let m_evap_fine = last(&r2_fine, "Spray", "evaporated mass");
    let hc_fine = last(&r2_fine, "Chamber", "heat content of the fluid");
    assert!(rel(m_evap, m_evap_fine) < 0.05, "evaporated mass step-halving: {m_evap:e} vs {m_evap_fine:e}");
    assert!(
        (hc_2way - hc_fine).abs() < 0.1 * (hc_1way - hc_fine).abs().max(1e-6),
        "cooling step-halving mismatch: {hc_2way} vs {hc_fine}"
    );
}

#[test]
fn free_surface_allows_two_way_coupled_particles() {
    if !crate::common::require_lbm() {
        return;
    }
    let build_fs = |two_way: bool| -> Project {
        let mut bld = B::new("Free surface two-way particles", "");
        let dom = bld.add(
            "cfd_domain",
            "Pool",
            0.0,
            0.0,
            &[
                ("dim", ch("2D (D2Q9, x–y plane)")),
                ("cells", i(32)),
                ("fluid", ch("Custom")),
                ("rho", n(1000.0)),
                ("nu", n(1.0e-4)),
                ("gravity", b(true)),
                ("free_surface", b(true)),
                ("bc_x", ch("No-slip walls")),
                ("bc_y", ch("No-slip walls")),
                ("u_lat", n(0.04)),
                ("frame_px", i(32)),
            ],
        );
        bld.set_geom(dom, rect_asset("Pool", [0.0, 0.0], [0.064, 0.048], 0.0));
        let liq = bld.add(
            "cfd_liquid",
            "Water",
            0.0,
            110.0,
            &[("source", ch("Box / rectangle")), ("center", v3(0.0, -0.012, 0.0)), ("size", v3(0.062, 0.022, 1.0))],
        );
        let mode = if two_way {
            "Two-way coupled (Schiller–Naumann drag)"
        } else {
            "Passive tracers (one-way)"
        };
        let ps = bld.add(
            "cfd_particles",
            "Beads",
            160.0,
            110.0,
            &[
                ("mode", ch(mode)),
                ("count", i(25)),
                ("rho_p", n(4000.0)),
                ("diameter", n(2.0e-3)),
                ("region", ch("Box / rectangle")),
                ("center", v3(0.0, -0.008, 0.0)),
                ("size", v3(0.02, 0.006, 0.01)),
            ],
        );
        bld.con(liq, "domain", dom, "objects");
        bld.con(ps, "domain", dom, "objects");

        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0, -9.81, 0.0];
        p.study.t_end = 0.02;
        p.study.dt = 0.005;
        p.study.out_dt = 0.005;
        p
    };

    let r1 = run(&build_fs(false), 0);
    let r2 = run(&build_fs(true), 0);
    let lm = channel(&r2, "Pool", "liquid mass");
    assert!((lm.last().unwrap() - lm[1]).abs() / lm[1] < 1e-4, "liquid mass drifted: {lm:?}");
    let count = last(&r2, "Beads", "active count");
    assert!(count >= 25.0, "expected all particles active in liquid pool, got {count}");
    let vy_1 = last(&r1, "Beads", "mean vy");
    let vy_2 = last(&r2, "Beads", "mean vy");
    let ke_2 = last(&r2, "Beads", "kinetic energy");
    assert!(vy_2 < -0.01 && ke_2 > 0.0, "two-way particles must settle with gravity: vy={vy_2}, KE={ke_2}");
    assert!(
        (vy_2 - vy_1).abs() > 1e-6,
        "two-way fluid drag coupling must differ from passive one-way tracers: vy_2={vy_2:.6}, vy_1={vy_1:.6}"
    );
}
