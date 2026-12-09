//! Frozen-flow transient CHT acceleration (`frozen_flow_after`) in a 2D forced-convection thermal
//! channel (`64 × 20` D2Q9/D2Q5 lattice, `dx = 0.005 m`, `ρ = 1.2 kg/m³`, `ν = α = 0.003 m²/s`,
//! `Pr = 1`, `τ = 0.716`, `τ_T = 0.788`, `buoyancy = false`):
//!
//! A fixed cylinder (`R = 0.015 m`, `Re_D = 1.25`) develops a steady laminar wake for `t ∈ [0, 0.6 s]`
//! at ambient `T₀ = 300 K`. At `t_freeze = 0.6 s`, `FROZEN_FLOW 1` freezes the momentum LBM and
//! the cylinder's resolved wall temperature steps from `300 K` to `350 K` (`t_end = 1.2 s`).
//!
//! Physics checks:
//! 1. The frozen-flow transition is logged (`FROZEN_FLOW 1` in `r.log`).
//! 2. Velocity stays strictly stationary after freeze (`max − min < 1e-5 m/s` on wake probe and
//!    domain `max. flow speed` for `t ≥ 0.6 s`).
//! 3. Thermal advection–diffusion advances cleanly on the frozen velocity field: wake probe stays
//!    at `T₀` before heating, warms by `> 5 K` after freeze while obeying the maximum principle
//!    `T ∈ [T₀ − 0.1, T_wall + 0.1]`, and fluid heat content & heater heat flow become positive.
//! 4. Because `buoyancy = false` decouples Navier–Stokes from energy, the frozen-flow wake
//!    temperature rise `ΔT(t_end)` matches an unfrozen (`frozen_flow_after = 0`) forced-convection
//!    reference run within 5 % (covers the residual `< 2 %` viscous wake settling after `t = 0.6 s`,
//!    channel viscous timescale `H²/(π²·ν) = 0.34 s`).
//!
//! Source: one-way decoupled forced-convection advection–diffusion equation & parabolic maximum
//! principle. Skipped without `omp-lbm` or a compute device.

use crate::common::*;

fn thermal_channel(frozen_flow_after: f64) -> Project {
    let mut bld = B::new("Frozen-flow thermal channel", "");
    let dom = bld.add(
        "cfd_domain",
        "Channel",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(64)),
            ("fluid", ch("Custom")),
            ("rho", n(1.2)),
            ("nu", n(3.0e-3)),
            ("k", n(3.6)), // α = k/(ρ·c_p) = 3.6/(1.2·1000) = 3.0e-3 m²/s (Pr = 1)
            ("cp", n(1000.0)),
            ("beta", n(3.0e-3)),
            ("gravity", b(false)),
            ("u_inf", f(FnSpec::Const { v: 0.25 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", b(true)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("No-slip walls")),
            ("thermal", b(true)),
            ("T0", n(300.0)),
            ("t_span", n(50.0)),
            ("buoyancy", b(false)),
            ("frozen_flow_after", n(frozen_flow_after)),
            ("u_ref", n(0.5)),
            ("u_lat", n(0.06)), // dx = 0.005 m, dt = 6e-4 s, τ = 0.716, τ_T = 0.788
            ("frame_px", i(32)),
        ],
    );
    // 64 x 20 cells, x in [-0.16, 0.16], y in [-0.05, 0.05]
    bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.32, 0.10], 0.0));

    let heater = bld.add(
        "cfd_body",
        "Heater",
        -100.0,
        120.0,
        &[
            ("source", ch("Geometry asset")),
            ("heat", ch("Resolved (LBM temperature field)")),
            (
                "T_wall",
                f(FnSpec::Step {
                    t0: 0.60,
                    y0: 300.0,
                    t1: 0.62,
                    y1: 350.0,
                }),
            ),
        ],
    );
    bld.set_geom(heater, circle_asset("Heater", [-0.04, 0.0], 0.015));

    let wake = bld.add(
        "cfd_probe",
        "Wake",
        100.0,
        120.0,
        &[("pos", v3(0.025, 0.0, 0.0))],
    );
    bld.con(heater, "domain", dom, "objects");
    bld.con(wake, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.20; // 2000 LBM steps (1000 coupled + 1000 frozen)
    p.study.dt = 0.02;
    p.study.out_dt = 0.02;
    p
}

#[test]
fn frozen_flow_keeps_velocity_stationary_and_advances_thermal_field() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let t_freeze = 0.60;
    let r_fr = run(&thermal_channel(t_freeze), 0);

    // 1. Frozen-flow transition logged
    assert!(
        r_fr.log.iter().any(|line| line.contains("FROZEN_FLOW 1")),
        "missing FROZEN_FLOW 1 transition log entry: {:?}",
        r_fr.log
    );

    // 2. Fluid speed strictly stationary after t_freeze
    let i_freeze = r_fr
        .time
        .iter()
        .position(|t| *t >= t_freeze - 1e-9)
        .expect("freeze sample index");
    let vx = channel(&r_fr, "Wake", "velocity x");
    let vy = channel(&r_fr, "Wake", "velocity y");
    let umax = channel(&r_fr, "Channel", "max. flow speed");
    let vx_post = &vx[i_freeze..];
    let vy_post = &vy[i_freeze..];
    let umax_post = &umax[i_freeze..];

    assert!(
        vx_post[0] > 0.05,
        "expected established downstream wake flow before freeze, got vx = {:.4} m/s",
        vx_post[0]
    );
    let span_of = |s: &[f64]| {
        let lo = s.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        hi - lo
    };
    let dvx = span_of(vx_post);
    let dvy = span_of(vy_post);
    let dumax = span_of(umax_post);
    assert!(
        dvx < 1e-5 && dvy < 1e-5 && dumax < 1e-5,
        "velocity drifted after FROZEN_FLOW 1: span(vx)={dvx:.3e}, span(vy)={dvy:.3e}, span(umax)={dumax:.3e} m/s"
    );

    // 3. Thermal field advances cleanly after freeze and obeys the maximum principle
    let temp = channel(&r_fr, "Wake", "temperature");
    let t_before = temp[i_freeze];
    let t_end = *temp.last().unwrap();
    assert!(
        (t_before - 300.0).abs() < 1e-2,
        "wake temperature before heating should be T0 = 300 K, got {t_before:.4} K"
    );
    assert!(
        t_end > 305.0,
        "thermal wake did not advance under frozen flow: T(t_end) = {t_end:.3} K"
    );
    for (ti, &tv) in r_fr.time.iter().zip(&temp) {
        assert!(
            tv.is_finite() && (299.9..=350.1).contains(&tv),
            "wake temperature violated maximum principle [300, 350] K at t = {ti:.3} s: {tv:.4} K"
        );
    }
    let q_fluid_end = last(&r_fr, "Channel", "heat content of the fluid");
    let q_wall_end = last(&r_fr, "Heater", "heat flow");
    assert!(
        q_fluid_end.is_finite() && q_fluid_end > 0.0,
        "fluid heat content should be positive after heating, got {q_fluid_end:.4} J"
    );
    assert!(
        q_wall_end.is_finite() && q_wall_end > 0.0,
        "heater wall heat flow should be positive, got {q_wall_end:.4} W"
    );

    // 4. Frozen-flow thermal transport matches the unfrozen forced-convection reference
    let r_full = run(&thermal_channel(0.0), 0);
    let dt_fr = t_end - 300.0;
    let dt_full = last(&r_full, "Wake", "temperature") - 300.0;
    // 5 % tolerance covers the small residual velocity relaxation after t_freeze = 0.6 s (~1.8·t_visc)
    assert!(
        rel(dt_fr, dt_full) < 0.05,
        "frozen-flow wake warming ΔT = {dt_fr:.3} K vs unfrozen reference {dt_full:.3} K"
    );
}
