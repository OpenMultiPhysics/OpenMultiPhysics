//! Regression tests of the two-way coupling of a rigid body that is re-voxelized at every exchange in a free-surface
//! (VOF) tank: the staggered fluid–structure loop and the pressure (sound) modes of the weakly compressible liquid.
//!
//! The lattice's sound speed sets the frequency of standing pressure waves between the free surface and the walls;
//! with the BGK collision they decay only at ν k² (Γ = ν (π / 2H)² for the quarter-wave mode). A body moved by the
//! lattice forces closes a delayed loop around them (the force of one exchange moves the body during the next): the
//! loop grew a period-2 sawtooth at a 4 ms step, an oscillation of several exchanges' period at low viscosity and
//! short steps, and amplified the waterline flicker of a floating body five-fold. The free-surface lattice now relaxes
//! the trace of the momentum flux at its own rate (bulk viscosity ν_b = 2 lattice units by default; Dellar 2001,
//! Phys. Rev. E 64:031203), which damps sound (ν + ν_b)/(2ν) times faster than BGK (20 times at ν = 0.05 lattice
//! units) and leaves incompressible flow alone, and a body whose one-exchange feedback is beyond the plain scheme's
//! range is coupled by added-mass partitioning (Banks, Henshaw, Schwendeman & Tang 2017, J. Comput. Phys. 330:432).
//!
//! Before / after numbers: wgpu / Metal (Apple M-series), the numbers before are those of the BGK collision without
//! the partitioning.
//!
//! Tolerances (Δx = 5 mm, span L = 1 m, ρ = 1000 kg/m³):
//! - Conversion floor: an interface cell that fills or empties at the waterline changes the displaced volume by up to
//!   one cell, ρ g Δx² L = 0.245 N. The waterline of a 2D body crosses the lattice at two points, each with a column of
//!   interface cells next to the body, and the pressure the converting cells radiate reaches the whole wetted
//!   surface: the force RMS about its mean stays below four cells, 0.98 N.
//! - Growth: the RMS of the force about its 9-sample moving average in the second half of the window must not exceed
//!   1.25 times that of the first half: a growth of 1 % per exchange gives 1.24 over the 22 exchanges between the half
//!   centres of the shortest window (test 1) and far more in the others (450 to 950 exchanges).
//! - Newton's law of the body on its rail, F_y = m (g + dv/dt) + c v (c: the heave damper of the buoy), for the mean
//!   fluid force over the window: 5 % of the weight, the end-point difference quotient of the sampled velocity
//!   (as in `cfd_rheology_contact_and_wave.rs`).
//!
//! Skipped without `omp-lbm` or a compute device.

use crate::cfd_rheology_contact_and_wave::floating_body_vof_model;
use crate::common::*;
use std::f64::consts::PI;

const G: f64 = 9.81;
const RHO_W: f64 = 1000.0;
const DX: f64 = 0.005;
/// One interface cell of displaced liquid at the waterline [N] (span 1 m).
const CELL_FORCE: f64 = RHO_W * G * DX * DX;

/// RMS of `f` about its centred moving average over 9 samples, for the first and the second half of the samples.
fn detrended_rms_halves(f: &[f64]) -> (f64, f64) {
    let w = 9;
    let d: Vec<f64> = (w..f.len() - w)
        .map(|k| f[k] - f[k - w / 2..=k + w / 2].iter().sum::<f64>() / w as f64)
        .collect();
    let h = d.len() / 2;
    let rms = |s: &[f64]| (s.iter().map(|x| x * x).sum::<f64>() / s.len() as f64).sqrt();
    (rms(&d[..h]), rms(&d[h..]))
}

/// Time average of `f` over the samples `t` (trapezoids).
fn time_mean(t: &[f64], f: &[f64]) -> f64 {
    let s: f64 = (1..t.len()).map(|k| 0.5 * (f[k] + f[k - 1]) * (t[k] - t[k - 1])).sum();
    s / (t[t.len() - 1] - t[0])
}

/// Samples of `ch` of `comp` from time `t0` on, with their times.
fn window(r: &CaseResult, comp: &str, ch: &str, t0: f64) -> (Vec<f64>, Vec<f64>) {
    let i0 = r.time.iter().position(|t| *t >= t0 - 1e-9).expect("window start");
    (r.time[i0..].to_vec(), channel(r, comp, ch)[i0..].to_vec())
}

/// The example `cfd_floating_buoy_2d` (R = 35 mm, m = 2.886 kg, heave damper c = 60 N·s/m, 80 × 64 cells) with
/// viscosity `nu`, study step `dt` and end time `t_end`; `y0`: start height of the buoy (None: the example's −0.040 m,
/// fully submerged); `fixed`: held in place.
fn buoy(nu: f64, dt: f64, t_end: f64, y0: Option<f64>, fixed: bool) -> Project {
    let mut p = demo_id("cfd_floating_buoy_2d");
    let id = |p: &Project, name: &str| p.components.iter().find(|c| c.name == name).expect(name).id;
    let (dom, body, rail, pto) = (id(&p, "Water tank"), id(&p, "Buoy"), id(&p, "Heave rail"), id(&p, "PTO damper"));
    p.set(dom, "nu", n(nu));
    if let Some(y) = y0 {
        p.set(body, "pos", v3(0.0, y, 0.0));
        p.set(rail, "pos", v3(0.0, y, 0.0));
        p.set(pto, "pb", v3(0.0, y, 0.0));
    }
    p.set(body, "fixed", b(fixed));
    p.study.dt = dt;
    p.study.out_dt = dt;
    p.study.t_end = t_end;
    p
}

const BUOY_M: f64 = 750.0 * PI * 0.035 * 0.035;
const BUOY_C: f64 = 60.0;

/// Fluid force on the buoy over the window from `t0`: (times, force y, velocity y).
fn buoy_window(r: &CaseResult, t0: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (t, f) = window(r, "Buoy FSI", "force y", t0);
    let (_, v) = window(r, "Buoy", "velocity y", t0);
    (t, f, v)
}

/// Mean fluid force over the window against Newton's law with the heave damper, m (g + dv/dt) + c v̄ [N].
fn buoy_newton(t: &[f64], f: &[f64], v: &[f64]) -> (f64, f64) {
    let dvdt = (v[v.len() - 1] - v[0]) / (t[t.len() - 1] - t[0]);
    (time_mean(t, f), BUOY_M * (G + dvdt) + BUOY_C * time_mean(t, v))
}

/// Period-2 added-mass loop of the staggered coupling: the light floater of `cfd_rheology_contact_and_wave.rs`
/// part (c) (R = 30 mm, ρ_b = 750 kg/m³, m = 2.12 kg, m_a/m = 1.33, 48 × 48 cells, ν = 0.02 m²/s) at a study step of
/// 4 ms (41 LBM steps per exchange, feedback ratio r₀ = 2.4) and load relaxation 0.4.
///
/// Before: the force grew by 1.19 per exchange in a period-2 sawtooth, range [−1586, 2248] N, largest period-2
/// amplitude over 8 exchanges 2257 N (108 W). After: range [18.5, 22.6] N, detrended RMS 0.45 N (first half) and
/// 0.25 N (second half), largest period-2 amplitude 0.29 N (0.014 W), mean force 20.794 N against m (g + dv/dt) =
/// 20.796 N.
///
/// Period-2 content: the amplitude |mean((−1)^n (F_n − F̄))|·2 over blocks of 8 exchanges must stay below four
/// conversion cells (0.98 N, 0.047 W).
#[test]
fn vof_floating_body_period_two_loop_is_damped() {
    if !require_lbm() {
        return;
    }
    let (rad, rho_b, y0) = (0.03, 750.0, -0.04);
    let mut p = floating_body_vof_model(RHO_W, rho_b, rad, y0);
    p.study.dt = 0.004;
    p.study.out_dt = 0.004;
    p.study.t_end = 0.3;
    let r = run(&p, 0);
    let m = rho_b * PI * rad * rad;
    let w = m * G;
    let (t, f) = window(&r, "Floater flow", "force y", 0.05);
    let (_, v) = window(&r, "Floater", "velocity y", 0.05);
    assert!(f.iter().all(|x| x.is_finite()), "non-finite force on the floater");
    let mean = time_mean(&t, &f);
    let newton = m * (G + (v[v.len() - 1] - v[0]) / (t[t.len() - 1] - t[0]));
    let (rms_early, rms_late) = detrended_rms_halves(&f);
    let fbar = f.iter().sum::<f64>() / f.len() as f64;
    let p2 = (0..f.len().saturating_sub(8))
        .step_by(8)
        .map(|i| {
            2.0 * ((i..i + 8).map(|k| if k % 2 == 0 { f[k] - fbar } else { fbar - f[k] }).sum::<f64>() / 8.0).abs()
        })
        .fold(0.0_f64, f64::max);
    let (f_min, f_max) = f.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, x| (a.0.min(*x), a.1.max(*x)));
    println!(
        "4 ms floater: F_y in [{f_min:.2}, {f_max:.2}] N, mean {mean:.3} N vs m(g + dv/dt) = {newton:.3} N, \
         detrended RMS {rms_early:.3} -> {rms_late:.3} N, period-2 amplitude {p2:.3} N (W = {w:.2} N)"
    );
    measure("vof_body_4ms_force_vs_newton", mean, newton);
    measure("vof_body_4ms_period2_over_weight", p2 / w, 0.0);
    measure("vof_body_4ms_rms_late_over_early", rms_late / rms_early.max(1e-12), 1.0);
    assert!(
        rms_late <= 1.25 * rms_early,
        "4 ms floater: the force oscillation grows (detrended RMS {rms_early:.3} N -> {rms_late:.3} N)"
    );
    assert!(p2 < 4.0 * CELL_FORCE, "4 ms floater: period-2 force amplitude {p2:.3} N (W = {w:.2} N)");
    assert!(
        (mean - newton).abs() < 0.05 * w,
        "4 ms floater: mean force {mean:.3} N vs m(g + dv/dt) = {newton:.3} N"
    );
}

/// Pressure modes at low viscosity and short steps: the buoy of `cfd_floating_buoy_2d` released fully submerged,
/// (a) at ν = 0.003 m²/s and Δt = 1 ms until it floats (2 s), (b) at the example's ν = 0.015 m²/s and Δt = 0.5 ms
/// during the ascent (0.6 s).
///
/// Before: the force oscillated with growing amplitude, (a) to [−248, 297] N, (b) to [−423, 415] N. After: (a) the
/// force stays in [27.7, 33.4] N, detrended RMS 0.65 → 0.58 N, and the buoy is at y = +0.0020 m at 2 s with the mean
/// force 28.533 N = W + c v̄ + m dv/dt over the last second; (b) [26.1, 34.0] N, largest deviation 4.8 N, mean force
/// 29.697 N against 29.698 N.
///
/// Bound: the largest deviation of the force from its moving average stays below a quarter of the weight (7 N, the
/// unstable runs exceeded 400 N), and no growth (module header).
///
/// Draft: the floating equilibrium at ρ_b/ρ_w = 0.75 is the submerged circular segment (α − sin α cos α)/π = 0.75,
/// the closed tank's waterline dropping as the buoy emerges: y_eq = +0.0084 m. Tolerance 1.6 Δx = 8 mm: the
/// staircase voxelization places the waterline on the body within half a cell, and the lattice keeps a liquid film
/// of about one cell on the emerged top that it does not drain (3 mm of liquid above the top at 1–3 s: about
/// ρ g Δx 2R L = 3.4 N on the buoy, 5.5 mm of draft). Measured: y = +0.0020 m at 2 s, 6.4 mm (1.28 Δx) below y_eq.
#[test]
fn vof_floating_body_pressure_modes_stay_damped() {
    if !require_lbm() {
        return;
    }
    let w = BUOY_M * G;
    // (a) nu = 0.003, 1 ms, floats
    let r = run(&buoy(0.003, 0.001, 2.0, None, false), 0);
    let (t, f, v) = buoy_window(&r, 0.1);
    assert!(f.iter().all(|x| x.is_finite()), "nu = 0.003: non-finite force on the buoy");
    let (rms_early, rms_late) = detrended_rms_halves(&f);
    let dev = (4..f.len() - 4)
        .map(|k| (f[k] - f[k - 4..=k + 4].iter().sum::<f64>() / 9.0).abs())
        .fold(0.0_f64, f64::max);
    let i_end = t.iter().position(|x| *x >= 1.0 - 1e-9).expect("last second");
    let (mean_end, newton_end) = buoy_newton(&t[i_end..], &f[i_end..], &v[i_end..]);
    let y_end = last(&r, "Buoy", "position y");
    // floating equilibrium in the closed tank (inner width 0.39 m, waterline +0.025 m with the buoy submerged)
    let (rad, width, y_s0) = (0.035, 0.39, 0.025);
    let ratio = BUOY_M / (RHO_W * PI * rad * rad);
    let (mut lo, mut hi) = (0.0, PI);
    for _ in 0..60 {
        let a = 0.5 * (lo + hi);
        if (a - a.sin() * a.cos()) / PI < ratio { lo = a } else { hi = a }
    }
    let alpha = 0.5 * (lo + hi);
    let y_surf = y_s0 - (PI * rad * rad - BUOY_M / RHO_W) / width;
    let y_eq = y_surf + rad * alpha.cos();
    println!(
        "nu = 0.003, 1 ms: detrended RMS {rms_early:.3} -> {rms_late:.3} N, largest deviation {dev:.2} N; last second \
         mean F {mean_end:.3} N vs W + c v + m a = {newton_end:.3} N; y_end = {y_end:+.5} m vs y_eq = {y_eq:+.5} m"
    );
    measure("vof_buoy_nu003_force_balance", mean_end, newton_end);
    measure("vof_buoy_nu003_y_end_minus_y_eq_cells", (y_end - y_eq) / DX, 0.0);
    assert!(rms_late <= 1.25 * rms_early, "nu = 0.003: the force oscillation grows ({rms_early:.3} -> {rms_late:.3} N)");
    assert!(dev < 0.25 * w, "nu = 0.003: force deviation {dev:.2} N (W = {w:.2} N)");
    assert!(
        (mean_end - newton_end).abs() < 0.05 * w,
        "nu = 0.003: force balance at the end {mean_end:.3} N vs {newton_end:.3} N"
    );
    assert!(
        (y_end - y_eq).abs() < 1.6 * DX,
        "nu = 0.003: the buoy floats at y = {y_end:+.5} m, Archimedes gives {y_eq:+.5} m"
    );

    // (b) the example's nu = 0.015 at 0.5 ms, rising
    let r = run(&buoy(0.015, 0.0005, 0.6, None, false), 0);
    let (t, f, v) = buoy_window(&r, 0.1);
    assert!(f.iter().all(|x| x.is_finite()), "0.5 ms: non-finite force on the buoy");
    let (rms_early, rms_late) = detrended_rms_halves(&f);
    let dev = (4..f.len() - 4)
        .map(|k| (f[k] - f[k - 4..=k + 4].iter().sum::<f64>() / 9.0).abs())
        .fold(0.0_f64, f64::max);
    let (mean, newton) = buoy_newton(&t, &f, &v);
    println!(
        "nu = 0.015, 0.5 ms: detrended RMS {rms_early:.3} -> {rms_late:.3} N, largest deviation {dev:.2} N, mean F \
         {mean:.3} N vs W + c v + m a = {newton:.3} N"
    );
    measure("vof_buoy_05ms_force_balance", mean, newton);
    measure("vof_buoy_05ms_deviation_over_weight", dev / w, 0.0);
    assert!(rms_late <= 1.25 * rms_early, "0.5 ms: the force oscillation grows ({rms_early:.3} -> {rms_late:.3} N)");
    assert!(dev < 0.25 * w, "0.5 ms: force deviation {dev:.2} N (W = {w:.2} N)");
    assert!((mean - newton).abs() < 0.05 * w, "0.5 ms: mean force {mean:.3} N vs {newton:.3} N");
}

/// Waterline flicker: the buoy of `cfd_floating_buoy_2d` (ν = 0.015 m²/s, Δt = 1 ms) piercing the surface at
/// y = +0.01086 m, held (0.5–1.0 s) and free from rest (0.5–2.0 s).
///
/// Before: RMS about the mean 0.62 N held, 3.09 N free (4.97 times: the coupling fed the tank's pressure modes).
/// After: 0.58 N held, 0.59 N free (1.01 times).
///
/// Bounds: both below four conversion cells (0.98 N, module header); the free body at most 1.5 times the held one
/// (the flicker excites frequencies far above the heave mode at 1.5 Hz, where a free body passes the force on as a
/// held one; the margin is the staggered loop's own mode at about three exchanges' period, damped by the load
/// relaxation 0.5).
#[test]
fn vof_floating_body_waterline_flicker_is_not_amplified() {
    if !require_lbm() {
        return;
    }
    let y = 0.01086;
    let rms = |r: &CaseResult, t0: f64| -> f64 {
        let (_, f) = window(r, "Buoy FSI", "force y", t0);
        let m = f.iter().sum::<f64>() / f.len() as f64;
        (f.iter().map(|x| (x - m).powi(2)).sum::<f64>() / f.len() as f64).sqrt()
    };
    let held = run(&buoy(0.015, 0.001, 1.0, Some(y), true), 0);
    let free = run(&buoy(0.015, 0.001, 2.0, Some(y), false), 0);
    let (rms_held, rms_free) = (rms(&held, 0.5), rms(&free, 0.5));
    println!(
        "waterline flicker: RMS held {rms_held:.3} N, free {rms_free:.3} N (x{:.2}), floor 4 cells = {:.3} N",
        rms_free / rms_held,
        4.0 * CELL_FORCE
    );
    measure("vof_buoy_waterline_rms_held", rms_held, 4.0 * CELL_FORCE);
    measure("vof_buoy_waterline_free_over_held", rms_free / rms_held, 1.0);
    assert!(rms_held < 4.0 * CELL_FORCE, "held buoy: waterline force RMS {rms_held:.3} N");
    assert!(rms_free < 4.0 * CELL_FORCE, "free buoy: waterline force RMS {rms_free:.3} N");
    assert!(
        rms_free < 1.5 * rms_held,
        "free buoy amplifies the waterline flicker: RMS {rms_free:.3} N vs {rms_held:.3} N held"
    );
}
