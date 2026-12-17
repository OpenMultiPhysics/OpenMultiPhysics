//! Two-way CFD–DEM momentum conservation for `particle_cloud` with `cfd_two_way = true` (J25).
//!
//! A closed, periodic 3D CFD box (`16 × 16 × 16` cells, `0.08 × 0.08 × 0.08 m`, `Δx = 5 mm`,
//! `ρ = 1000 kg/m³`, `ν = 5×10⁻⁴ m²/s`, zero gravity, `t_ramp = 0`) is initialized with uniform
//! fluid velocity `u0 = (0.5, 0, 0) m/s` (`P_fluid(0) = ρ V u0 = 0.256 N·s`). A `particle_cloud`
//! of `N = 16` rigid spheres (`r = 4 mm`, `ρ_p = 10 000 kg/m³`, `M_cloud = 0.04289 kg`) starts at
//! rest inside the box with `cfd_two_way = true` and `cfd_buoyancy = false`.
//!
//! With zero external forces (all 6 box faces periodic, zero gravity), fluid drag accelerates the
//! particle cloud in `+x` while the equal-and-opposite `VFORCE` reaction decelerates the fluid in
//! `−x`:
//!
//!   ΔP_cloud,x(t) = ∫ F_drag,x dt > 0
//!   ΔP_fluid,x(t) = P_fluid,x(t) − P_fluid,x(0) ≈ −ΔP_cloud,x(t)
//!   P_fluid,x(t) + P_cloud,x(t) = P_fluid,x(0)
//!
//! Per-cell reaction force in lattice units stays well below `MAX_CELL_FORCE_LAT = 0.05`
//! (`|f_lat| ≈ 0.012`), and the staggered 1-step coupling lag over 40 study steps (`dt = 1 ms`,
//! `2` LBM steps per study step) is `< 2 %` of the transferred impulse.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use std::f64::consts::PI;

fn fluid_x_momentum_3d(r: &CaseResult, rho: f64, frame_idx: usize) -> f64 {
    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let d_viz = &viz.domains[0];
    let vol = d_viz.frames[frame_idx].vol.as_ref().expect("missing 3D VolFrame");
    let [nx, ny, nz] = vol.n;
    assert_eq!([nx, ny, nz], [16, 16, 16], "expected full-resolution 16x16x16 VolFrame");
    let ux = vol.ux.decode();
    let p_g = vol.p.decode();
    let us = d_viz.dx / d_viz.dt;
    let cell_vol = d_viz.dx.powi(3);
    let mut px = 0.0;
    for (&u, &pg) in ux.iter().zip(p_g.iter()) {
        let rho_cell = rho + 3.0 * (pg as f64) / (us * us);
        px += rho_cell * cell_vol * (u as f64);
    }
    px
}

fn build_cloud_two_way_case(two_way: bool) -> Project {
    let mut bld = B::new("Particle cloud two-way momentum", "");
    let dom = bld.add(
        "cfd_domain",
        "Box",
        0.0,
        0.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("precision", ch("FP32")),
            ("cells", i(16)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(5.0e-4)),
            ("gravity", b(false)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("Periodic")),
            ("bc_z", ch("Periodic")),
            ("u_inf", f(FnSpec::Const { v: 0.5 })),
            ("init_flow", b(true)),
            ("t_ramp", n(0.0)),
            ("u_ref", n(0.5)),
            ("u_lat", n(0.05)),
            ("frame_px", i(16)),
            ("vol_cells", i(50_000)),
        ],
    );
    bld.set_geom(dom, box_asset("Box", [0.0; 3], [0.08, 0.08, 0.08], [0.0; 3]));

    let cloud = bld.add(
        "particle_cloud",
        "Cloud",
        0.0,
        150.0,
        &[
            ("n", i(16)),
            ("radius", n(0.004)),
            ("density", n(10_000.0)),
            ("friction", n(0.0)),
            ("young", n(1.0e6)),
            ("seed", i(7)),
            ("cfd_buoyancy", b(false)),
            ("cfd_two_way", b(two_way)),
        ],
    );
    // Offset slightly toward -x so particles stay well inside [-0.04, 0.04] while drifting +x
    bld.set_geom(cloud, box_asset("CloudFill", [-0.006, 0.0, 0.0], [0.048, 0.056, 0.056], [0.0; 3]));
    bld.con(cloud, "domain", dom, "objects");
    bld.add("energy_probe", "Energy", 200.0, 150.0, &[]);

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.04;
    p.study.dt = 0.001;
    p.study.out_dt = 0.001;
    p
}

#[test]
fn particle_cloud_two_way_conserves_fluid_and_particle_momentum() {
    if !crate::common::require_lbm() {
        return;
    }

    let rho = 1000.0_f64;
    let r_p = 0.004_f64;
    let rho_p = 10_000.0_f64;
    let n_p = 16usize;
    let m_p = rho_p * (4.0 / 3.0) * PI * r_p.powi(3);
    let m_cloud = n_p as f64 * m_p;
    let p_fluid_init = rho * 0.08_f64.powi(3) * 0.5;

    let r = run(&build_cloud_two_way_case(true), 0);

    // Every particle stayed inside the CFD domain on every CFD step (index 0 is t = 0 before
    // the first CFD exchange step populates `cl.in_domain`).
    let in_dom = channel(&r, "Cloud", "particles in domain");
    assert!(in_dom.len() > 2, "expected multiple output samples");
    assert!(
        in_dom[1..].iter().all(|&c| (c - n_p as f64).abs() < 0.5),
        "particles left the periodic CFD box: min count (t > 0) = {}",
        in_dom[1..].iter().cloned().fold(f64::INFINITY, f64::min)
    );

    // Integrate drag impulse applied to the particle cloud: on step k (t_{k-1} -> t_k), CFD
    // computes `fx[k]` and applies it to Chrono across that step (`out_dt == dt == 1 ms`).
    let fx = channel(&r, "Cloud", "fluid drag force x");
    let mut j_drag = 0.0;
    for k in 1..r.time.len() {
        j_drag += fx[k] * (r.time[k] - r.time[k - 1]);
    }
    assert!(j_drag > 5.0e-3, "drag impulse too small to test two-way balance: {j_drag:.4e} N·s");

    // Particle cloud momentum at t_end from particle positions (final frame finite difference)
    // and cross-checked with total body kinetic energy.
    let n_fr = r.frames.len();
    assert!(n_fr >= 3, "expected >= 3 animation frames");
    let dt_last = r.frames[n_fr - 1].t - r.frames[n_fr - 2].t;
    let pts_prev = &r.frames[n_fr - 2].particles[0];
    let pts_last = &r.frames[n_fr - 1].particles[0];
    assert_eq!(pts_last.len(), n_p);
    let p_cloud_end: f64 = pts_last
        .iter()
        .zip(pts_prev.iter())
        .map(|(a, b)| m_p * ((a[0] - b[0]) as f64) / dt_last)
        .sum();
    let ke_end = last(&r, "Energy", "kinetic energy (bodies)");
    let p_cloud_ke = (2.0 * m_cloud * ke_end).sqrt();
    assert!(
        rel(p_cloud_end, j_drag) < 0.05 && rel(p_cloud_ke, j_drag) < 0.05,
        "particle cloud momentum P_pos={p_cloud_end:.6e}, P_ke={p_cloud_ke:.6e} vs drag impulse J={j_drag:.6e} N·s"
    );

    // Fluid x-momentum lost equals the drag impulse gained by the particle cloud.
    let n_cfd_fr = r.cfd.as_ref().unwrap().domains[0].frames.len();
    let p_fluid_end = fluid_x_momentum_3d(&r, rho, n_cfd_fr - 1);
    let dp_fluid = p_fluid_end - p_fluid_init;
    assert!(dp_fluid < -5.0e-3, "fluid failed to decelerate under two-way reaction: dP_fluid = {dp_fluid:.4e} N·s");
    assert!(
        rel(-dp_fluid, j_drag) < 0.05,
        "fluid momentum loss {:.6e} N·s vs drag impulse {j_drag:.6e} N·s",
        -dp_fluid
    );

    // Closed-system total momentum conservation: P_fluid(end) + P_cloud(end) == P_fluid(0).
    let p_tot_end = p_fluid_end + p_cloud_end;
    assert!(
        (p_tot_end - p_fluid_init).abs() < 0.05 * j_drag,
        "total momentum residual {:.6e} N·s exceeds 5% of transferred impulse {j_drag:.6e} N·s (P_f={p_fluid_end:.6e}, P_c={p_cloud_end:.6e}, P_0={p_fluid_init:.6e})",
        p_tot_end - p_fluid_init
    );
}
