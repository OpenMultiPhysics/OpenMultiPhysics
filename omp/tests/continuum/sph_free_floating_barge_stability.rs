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
//! 1. Float at half-draft (`mean y` within `0.4 mm` of `y_eq = 0.160 m`, never sinking). The free surface
//!    stays at `H_w = 0.160 m` because the barge replaces its own submerged volume (`B T_eq` per unit
//!    depth) in the initial water column,
//! 2. Roll about the upright position as a metacentrically stable body, not merely stay bounded: the roll
//!    crosses zero at least three times (a restoring moment), never grows beyond its initial amplitude, and its
//!    period lies between the dry-body period and the period with the added inertia of the flat-plate limit:
//!      `C = rho_f g (D B T_eq) GM = 0.04406 N m/rad`, `I_zz = m (B^2 + H^2)/12 = 2.70e-4 kg m^2`
//!      (`m = rho_s B H D = 0.18 kg`), so `T_dry = 2 pi sqrt(I_zz / C) = 0.492 s`; the added inertia of a plate of
//!      width `B` rotating in a fluid is `rho pi (B/2)^4 D / 8 = 2.5e-4 kg m^2` (a free surface halves it), which
//!      bounds the wet period by `T_dry <= T <= T_dry sqrt(1 + 2.5e-4/2.7e-4) = 1.39 T_dry`; with the halved added
//!      inertia `T = T_dry sqrt(1 + 1.25e-4/2.7e-4) = 1.21 T_dry = 0.595 s`, which the run reproduces (0.603 s), and
//! 3. Conserve liquid mass identically.

use crate::common::*;
use omp::sph::defs::{BODY_SOURCES, DETAIL_LEVELS, DIMS, FLUIDS, LIQUID_SOURCES, OUTPUT_DETAILS, SOLVERS, WALL_MODES};

fn mean_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    let v: Vec<f64> = t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| *y).collect();
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn max_abs_after(t: &[f64], y: &[f64], t0: f64) -> f64 {
    t.iter().zip(y).filter(|(t, _)| **t >= t0).map(|(_, y)| y.abs()).fold(0.0_f64, f64::max)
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
        &[("density", n(500.0)), ("pos", v3(0.20, H_WATER, 0.0)), ("rot", v3(0.0, 0.0, 4.0)), ("fixed", b(false))],
    );
    bld.set_geom(barge, box_asset("Barge", [0.0; 3], [0.12, 0.06, 0.05], [0.0; 3]));

    let fsi = bld.add("sph_body", "Barge FSI", 340.0, 320.0, &[("source", ch(BODY_SOURCES[0])), ("loads", b(true))]);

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
    assert!(y.iter().all(|v| v.is_finite()) && vy.iter().all(|v| v.is_finite()), "non-finite barge heave kinematics");
    let y_min = y.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(y_min > 0.12, "barge sank excessively: min centre y = {y_min:.4} m (equilibrium {H_WATER:.4} m)");
    let y_mean = mean_after(&r.time, &y, 0.6);
    crate::common::measure("heave_mean", y_mean, H_WATER);
    // measured deviation 0.17 mm (0.02 dx); 0.4 mm is 2.4 times that. The draft (30 mm) is resolved by 3.75 particles,
    // so a bias of the boundary treatment would show up at the millimetre level.
    assert!(
        (y_mean - H_WATER).abs() < 0.0004,
        "mean floating height {y_mean:.4} m deviates from half-draft equilibrium {H_WATER:.4} m by more than 0.4 mm (dx = {DX:.4} m)"
    );

    // 3. Metacentric roll stability (no roll blowup / unbounded ringing)
    let yaw = channel(&r, "Barge", "orientation yaw (Z)");
    let wz = channel(&r, "Barge", "angular velocity z");
    assert!(yaw.iter().all(|v| v.is_finite()) && wz.iter().all(|v| v.is_finite()), "non-finite barge roll kinematics");
    let max_yaw = yaw.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(max_yaw < 15.0, "barge roll exceeded stability bound: peak |yaw| = {max_yaw:.2} deg");
    let late_yaw_abs: Vec<f64> = yaw.iter().map(|v| v.abs()).collect();
    let mean_late_yaw = mean_after(&r.time, &late_yaw_abs, 0.8);
    crate::common::measure("late_mean_abs_yaw_deg", mean_late_yaw, 0.0);
    // measured 0.80 deg (the roll has decayed from the 4 deg release); 1.5 deg is 1.9 times that
    assert!(mean_late_yaw < 1.5, "barge failed to remain upright: mean |yaw| (t >= 0.8 s) = {mean_late_yaw:.2} deg");
    let late_wz = max_abs_after(&r.time, &wz, 0.8);
    assert!(late_wz < 2.0, "late-time roll angular velocity too large: max |omega_z| = {late_wz:.3} rad/s");

    // Restoring moment: the roll swings through zero and returns, with the period of the hydrostatic oscillator.
    // Zero crossings of the roll angle by linear interpolation.
    let mut crossings: Vec<f64> = Vec::new();
    for k in 1..yaw.len() {
        if yaw[k - 1] * yaw[k] < 0.0 {
            let w = yaw[k - 1] / (yaw[k - 1] - yaw[k]);
            crossings.push(r.time[k - 1] + w * (r.time[k] - r.time[k - 1]));
        }
    }
    let (rho_f, g, b_w, h_b, d_b, rho_s) = (998.2_f64, 9.81_f64, 0.12_f64, 0.06_f64, 0.05_f64, 500.0_f64);
    let draft = rho_s / rho_f * h_b;
    let gm = 0.5 * draft + b_w * b_w / (12.0 * draft) - 0.5 * h_b;
    let c_rest = rho_f * g * (d_b * b_w * draft) * gm;
    let i_zz = rho_s * b_w * h_b * d_b * (b_w * b_w + h_b * h_b) / 12.0;
    let t_dry = 2.0 * std::f64::consts::PI * (i_zz / c_rest).sqrt();
    crate::common::measure("roll_crossings", crossings.len() as f64, f64::NAN);
    assert!(
        crossings.len() >= 3,
        "barge roll crossed zero {} times in 1.5 s: no restoring moment (GM = {gm:.4} m, T_dry = {t_dry:.3} s)",
        crossings.len()
    );
    // consecutive zero crossings are half a period apart
    let t_roll = 2.0 * (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
    crate::common::measure("roll_period", t_roll, t_dry);
    // period with half the flat-plate added inertia (free surface), 10 %: the added inertia is itself an estimate
    // (measured 1.3 % above it)
    let i_add = 0.5 * rho_f * std::f64::consts::PI * (0.5 * b_w).powi(4) * d_b / 8.0;
    let t_wet = t_dry * (1.0 + i_add / i_zz).sqrt();
    assert!(
        (t_roll - t_wet).abs() <= 0.10 * t_wet,
        "roll period {t_roll:.3} s vs wet hydrostatic period {t_wet:.3} s (dry {t_dry:.3} s, added inertia {i_add:.2e} kg m^2)"
    );
    // no energy gain: the amplitude after the first half period does not exceed the 4 deg release angle (measured 2.6 deg)
    let max_after = max_abs_after(&r.time, &yaw, 0.3);
    crate::common::measure("roll_amp_after_0p3s", max_after, 4.0);
    assert!(max_after < 4.0, "roll amplitude grew to {max_after:.2} deg after t = 0.3 s (released at 4 deg)");
}
