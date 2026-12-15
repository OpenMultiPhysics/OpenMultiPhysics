//! Two-way SPH rigid-body stability of a metacentrically stable 2:1 free-floating barge.
//!
//! Source: Archimedes' principle and naval hydrostatics (e.g., Newman, *Marine Hydrodynamics*, ch. 6).
//! A homogeneous rectangular barge of beam `B = 0.12 m`, height `H = 0.06 m`, out-of-plane depth
//! `D = 0.05 m`, and density `rho_s = 500 kg/m^3` floats in water (`rho_f = 998.2 kg/m^3`, depth
//! `H_w = 0.16 m`) with exact Archimedes equilibrium draft:
//!   `T_eq = (rho_s / rho_f) * H = 0.03005 m` (half-draft, centre at `y_eq = H_w = 0.160 m`).
//! Its metacentric height is strictly positive:
//!   `KB = T_eq / 2 = 0.0150 m`, `BM = B^2 / (12 * T_eq) = 0.0399 m`, `KG = H / 2 = 0.0300 m`,
//!   `GM = KB + BM - KG = +0.0249 m > 0`.
//!
//! Released at equilibrium waterline with a 4 deg initial roll perturbation (`t_end = 1.5 s`), the
//! barge must:
//! 1. Float near half-draft (`mean y` within `8 mm = 1 * dx` of `y_eq = 0.160 m`, never sinking),
//! 2. Remain upright without unbounded roll ringing (`max |yaw| < 15 deg`, late-time `mean |yaw| < 6 deg`,
//!    bounded angular velocity `|omega_z|`), and
//! 3. Conserve liquid mass identically.

use crate::common::*;
use omp::sph::defs::{
    BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, SOLVERS, WALL_MODES,
};

fn mean_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn max_abs_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    t.iter()
        .zip(y)
        .filter(|(t, _)| **t >= t0)
        .map(|(_, y)| y.abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn sph_free_floating_barge_floats_upright_at_half_draft() {
    const H_WATER: f64 = 0.16;
    const DX: f64 = 0.008;

    let mut bld = B::new(
        "SPH 2D free-floating barge stability",
        "Metacentrically stable 2:1 rectangular barge (0.12 x 0.06 m, density 500 kg/m^3, GM > 0) \
         floating freely in an open-top 2D DFSPH water tank.",
    );

    let water = bld.add(
        "sph_liquid",
        "Water",
        120.0,
        140.0,
        &[
            ("source", ch(LIQUID_SOURCES[0])),
            ("center", v3(0.20, 0.5 * H_WATER, 0.0)),
            ("size", v3(0.40, H_WATER, 0.05)),
        ],
    );

    let barge = bld.add(
        "body",
        "Barge",
        120.0,
        320.0,
        &[
            ("density", n(500.0)),
            ("pos", v3(0.20, H_WATER, 0.0)),
            ("rot", v3(0.0, 0.0, 4.0)),
            ("fixed", b(false)),
        ],
    );
    bld.set_geom(barge, box_asset("Barge", [0.0; 3], [0.12, 0.06, 0.05], [0.0; 3]));

    let fsi = bld.add(
        "sph_body",
        "Barge FSI",
        340.0,
        320.0,
        &[("source", ch(BODY_SOURCES[0])), ("loads", b(true))],
    );

    let dom = bld.add(
        "sph_domain",
        "Tank",
        340.0,
        180.0,
        &[
            ("dim", ch(DIMS[0])),
            ("solver", ch(SOLVERS[0])),
            ("fluid", ch(FLUIDS[0])),
            ("wall_mode", ch(WALL_MODES[1])), // Open top
            ("center", v3(0.20, 0.12, 0.0)),
            ("size", v3(0.40, 0.24, 0.05)),
            ("detail", ch(DETAIL_LEVELS[5])),
            ("dx", n(DX)),
            ("cfl", n(0.2)),
            ("surface_tension", n(0.0)),
            ("output_detail", ch(OUTPUT_DETAILS[1])),
            ("frame_px", i(80)),
            ("gravity", b(true)),
        ],
    );

    bld.con(water, "domain", dom, "objects");
    bld.con(fsi, "body", barge, "frame");
    bld.con(fsi, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0, -9.81, 0.0];
    p.study.t_end = 1.5;
    p.study.dt = 0.005;
    p.study.out_dt = 0.005;

    let r = run(&p, 0);

    // 1. Exact liquid mass conservation
    let mass = channel(&r, "Tank", "liquid mass");
    assert_rel_close(*mass.last().unwrap(), mass[0], 1e-9, "liquid mass conservation");

    // 2. Barge floats stably at half-draft without sinking
    let y = channel(&r, "Barge", "position y");
    let vy = channel(&r, "Barge", "velocity y");
    assert!(
        y.iter().all(|v| v.is_finite()) && vy.iter().all(|v| v.is_finite()),
        "non-finite barge heave kinematics"
    );
    let y_min = y.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        y_min > 0.12,
        "barge sank excessively: min centre y = {y_min:.4} m (equilibrium {H_WATER:.4} m)"
    );
    let y_mean = mean_after(&r.time, &y, 0.6);
    assert!(
        (y_mean - H_WATER).abs() < DX,
        "mean floating height {y_mean:.4} m deviates from half-draft equilibrium {H_WATER:.4} m by more than dx = {DX:.4} m"
    );

    // 3. Metacentric roll stability (no roll blowup / unbounded ringing)
    let yaw = channel(&r, "Barge", "orientation yaw (Z)");
    let wz = channel(&r, "Barge", "angular velocity z");
    assert!(
        yaw.iter().all(|v| v.is_finite()) && wz.iter().all(|v| v.is_finite()),
        "non-finite barge roll kinematics"
    );
    let max_yaw = yaw.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_yaw < 15.0,
        "barge roll exceeded stability bound: peak |yaw| = {max_yaw:.2} deg"
    );
    let late_yaw_abs: Vec<f64> = yaw.iter().map(|v| v.abs()).collect();
    let mean_late_yaw = mean_after(&r.time, &late_yaw_abs, 0.8);
    assert!(
        mean_late_yaw < 6.0,
        "barge failed to remain upright: mean |yaw| (t >= 0.8 s) = {mean_late_yaw:.2} deg"
    );
    let late_wz = max_abs_after(&r.time, &wz, 0.8);
    assert!(
        late_wz < 2.0,
        "late-time roll angular velocity too large: max |omega_z| = {late_wz:.3} rad/s"
    );
}
