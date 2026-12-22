//! Bulk viscosity of the isothermal collision (`INIT bulk=`): sound attenuation against linear acoustics, shear decay
//! unchanged, and the damped pressure mode of a free-surface tank (the default of `fs=1`).
//!
//! Reference: the linearized Navier–Stokes equations with shear viscosity nu and bulk viscosity nu_b give a standing
//! sound wave of wavenumber k the amplitude decay rate Gamma = (1/2) k^2 ((2 (D - 1) / D) nu + nu_b) (Landau and
//! Lifshitz, Fluid Mechanics, section 79). The lattice-Boltzmann BGK collision has nu_b = (2/D) nu, so
//! Gamma = nu k^2 in 2D; relaxing the trace of the non-equilibrium momentum flux at its own rate 1/tau_b sets
//! nu_b = (2/D) c_s^2 (tau_b - 1/2) (Dellar 2001, Phys. Rev. E 64:031203; Lallemand and Luo 2000, Phys. Rev. E
//! 61:6546) and leaves the shear stress, so the decay of a Taylor–Green vortex (2 nu k^2), alone.
//!
//! The modes are excited by gravity acting on a liquid that starts at uniform density (no `STARTUP hydro=1`): the
//! column oscillates about its hydrostatic state. The amplitude of the fundamental is the projection of the density
//! along the column on its shape (cos(pi y / H) between two walls, cos(pi y / (2H)) between the floor and a free
//! surface; the walls of halfway bounce-back lie half a cell inside the wall cells, so H is the number of fluid rows),
//! sampled every 4 steps and fitted with exp(-Gamma t) (A cos(omega t) + B sin(omega t)) + C.
//!
//! Tolerances:
//! - Closed column, BGK: Gamma / (nu k^2) within 4 %. The wall of halfway bounce-back is at the half cell only up to
//!   O(tau) for a pressure wave; half a cell on 62 rows moves k^2 by 3.2 %. (Measured: 0.979.)
//! - Rates with bulk viscosity are compared with the BGK rate of the same column, which removes the wall position:
//!   Gamma(nu_b) / Gamma(BGK) = (nu + nu_b) / (2 nu) within 1 % + (omega (tau_b - 1/2))^2, the leading correction
//!   when the trace relaxes over a part of the period (Maxwell relaxation). (Measured at nu = 0.05: 5.500 for
//!   nu_b = 0.5, 20.47 for nu_b = 2 against 5.5 and 20.5.)
//! - Free-surface tank: BGK Gamma / (nu k^2) within 3 % (measured 1.000), the default (tau_b = 6.5, nu_b = 2 in 2D)
//!   against (1/2)(nu + 2) k^2 within 1 % + (omega (tau_b - 1/2))^2 (measured: 1.1455e-3 against 1.1449e-3 per
//!   step), at least ten times the BGK rate (measured 20.5).
//! - Taylor–Green vortex (the procedure of `taylor_green_decay.rs`, N = 32 and 64, nu = 0.3): the decay rate with
//!   nu_b = 2 equals the BGK rate within 1e-3 (the bulk stress acts only on the density harmonics of order Ma^2 =
//!   1.2e-3; measured 3.6e-5 and 6.0e-6) and stays within (2 pi / N)^2 of 2 nu k^2.
//!
//! - Body heaving through the free surface (radius 6 cells, amplitude 2 cells, period 6000 steps, nu = 0.02,
//!   g = 2e-5 per step^2): the force on it changes by up to one cell of displaced liquid, rho g dx^2 = g in lattice
//!   units, whenever an interface cell next to it fills or empties, and the pressure the conversion radiates reaches
//!   the whole wetted surface. With the default bulk viscosity the force RMS about its moving average over 9
//!   exchanges (90 steps; the heave changes the force on a 6000-step scale) stays below four cells, 4 g (measured
//!   1.39 g), and below the BGK value (measured 1.81 g); the liquid mass deviates from its start value by less than one
//!   cell (measured 0.47 cells, returning to 1e-5 of it after each period).
//!
//! Skipped visibly (`OMP-SKIP` line) when no compute device is present; `OMP_REQUIRE_LBM=1` turns the skip into a
//! failure. Run: about 45 s in release mode.

mod common;

use common::*;
use std::f64::consts::PI;

const CS: f64 = 0.577_350_269_189_625_8; // 1 / sqrt(3)

/// Least-squares fit of `a(t) = exp(-g t) (A cos(w t) + B sin(w t)) + C`: the amplitudes are linear (3 x 3 normal
/// equations), the rate `g` and the angular frequency `w` are refined on nested grids around the frequency of the
/// zero crossings. Returns `(g, w)` per step.
fn fit_damped(t: &[f64], a: &[f64]) -> (f64, f64) {
    let mean = a.iter().sum::<f64>() / a.len() as f64;
    let crossings: Vec<f64> =
        (1..a.len()).filter(|&i| (a[i] - mean).signum() != (a[i - 1] - mean).signum()).map(|i| t[i]).collect();
    assert!(crossings.len() > 3, "the mode does not oscillate ({} zero crossings)", crossings.len());
    let half_period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64;
    let w0 = PI / half_period;
    let residual = |g: f64, w: f64| -> f64 {
        let cols = |k: usize| -> Vec<f64> {
            t.iter()
                .map(|&tt| match k {
                    0 => (-g * tt).exp() * (w * tt).cos(),
                    1 => (-g * tt).exp() * (w * tt).sin(),
                    _ => 1.0,
                })
                .collect()
        };
        let m: Vec<Vec<f64>> = (0..3).map(cols).collect();
        let mut n = [[0.0; 4]; 3];
        for r in 0..3 {
            for c in 0..3 {
                n[r][c] = m[r].iter().zip(&m[c]).map(|(x, y)| x * y).sum();
            }
            n[r][3] = m[r].iter().zip(a).map(|(x, y)| x * y).sum();
        }
        // Gaussian elimination with partial pivoting
        for p in 0..3 {
            let piv = (p..3).max_by(|&i, &j| n[i][p].abs().total_cmp(&n[j][p].abs())).unwrap_or(p);
            n.swap(p, piv);
            for r in p + 1..3 {
                let f = n[r][p] / n[p][p];
                for c in p..4 {
                    n[r][c] -= f * n[p][c];
                }
            }
        }
        let mut x = [0.0; 3];
        for r in (0..3).rev() {
            x[r] = (n[r][3] - (r + 1..3).map(|c| n[r][c] * x[c]).sum::<f64>()) / n[r][r];
        }
        (0..t.len()).map(|i| (x[0] * m[0][i] + x[1] * m[1][i] + x[2] - a[i]).powi(2)).sum()
    };
    let (mut w_lo, mut w_hi, mut g_lo, mut g_hi) = (0.8 * w0, 1.2 * w0, 0.0, w0);
    let (mut g_best, mut w_best) = (0.0, w0);
    for _ in 0..6 {
        let mut best = f64::INFINITY;
        for iw in 0..=40 {
            let w = w_lo + (w_hi - w_lo) * iw as f64 / 40.0;
            for ig in 0..=40 {
                let g = g_lo + (g_hi - g_lo) * ig as f64 / 40.0;
                let r = residual(g, w);
                if r < best {
                    (best, g_best, w_best) = (r, g, w);
                }
            }
        }
        let (dw, dg) = ((w_hi - w_lo) / 10.0, (g_hi - g_lo) / 10.0);
        (w_lo, w_hi, g_lo, g_hi) = (w_best - dw, w_best + dw, (g_best - dg).max(0.0), g_best + dg);
    }
    (g_best, w_best)
}

/// Fundamental pressure mode of a 2D liquid column (4 cells wide, periodic in x) released at uniform density under
/// gravity: between two walls (`free_surface = false`, `rows` fluid rows) or between the floor and a free surface
/// (`rows` liquid rows under 12 gas rows; the wall cells are row 0 and, closed, row `rows + 1`). `bulk`: the INIT
/// option (`None`: the default). Returns `(Gamma, omega, k)` per step and per cell.
fn column_mode(nu: f64, bulk: Option<&str>, rows: usize, free_surface: bool) -> (f64, f64, f64) {
    let (g, every, n_samples) = (1.0e-5, 4_usize, 600_usize);
    let opt = bulk.map(|b| format!(" bulk={b}")).unwrap_or_default();
    let ny = if free_surface { rows + 13 } else { rows + 2 };
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT 4 {ny} 1 {nu} 0 {} 0 0 0 0 fs={}{opt}", -g, u8::from(free_surface)));
    cli.send("BOUNDARY x0 periodic 0 0 0 1 1");
    cli.send("BOUNDARY x1 periodic 0 0 0 1 1");
    cli.send("BOUNDARY y0 wall 0 0 0 1 1");
    cli.send("BOUNDARY y1 wall 0 0 0 1 1");
    // fluid rows j = 1 .. rows, the wall at y = 1 (half a cell above the centre of wall row 0)
    if free_surface {
        cli.send("SURFTENS 0");
        cli.send(&format!("FILL box 0 0 0 4 {} 1", rows + 1));
    }
    let h = rows as f64;
    // pressure node at the free surface (quarter wave) or a half wave between the two walls
    let shape = |y: f64| if free_surface { (PI * y / (2.0 * h)).cos() } else { (PI * y / h).cos() };
    // free surface: the top liquid row holds the interface cells, the probes stay below it
    let probe_rows: Vec<usize> = if free_surface { (1..rows).collect() } else { (1..=rows).collect() };
    let mut pos = Vec::with_capacity(3 * probe_rows.len());
    for &j in &probe_rows {
        pos.extend_from_slice(&[2.0, j as f32 + 0.5, 0.5]);
    }
    cli.send_payload(&format!("PROBES {}", probe_rows.len()), &pos);
    cli.send("START");
    let basis: Vec<f64> = probe_rows.iter().map(|&j| shape(j as f64 + 0.5 - 1.0)).collect();
    let norm: f64 = basis.iter().map(|b| b * b).sum();
    let mut t = Vec::with_capacity(n_samples);
    let mut amp = Vec::with_capacity(n_samples);
    for s in 1..=n_samples {
        let reply = cli.send(&format!("STEP {every} 1 0"));
        let a: f64 = (0..probe_rows.len()).map(|i| probe(&reply, i)[0] * basis[i]).sum::<f64>() / norm;
        t.push((s * every) as f64);
        amp.push(a);
    }
    cli.quit();
    let (gamma, omega) = fit_damped(&t, &amp);
    let k = if free_surface { PI / (2.0 * h) } else { PI / h };
    (gamma, omega, k)
}

/// Relaxation time of the trace for a lattice bulk viscosity `nu_b` in 2D (`INIT bulk=`).
fn tau_b_2d(nu_b: f64) -> f64 {
    3.0 * nu_b + 0.5
}

#[test]
fn sound_attenuation_follows_bulk_viscosity() {
    if !require_device("sound_attenuation_follows_bulk_viscosity") {
        return;
    }
    let (nu, rows) = (0.05, 62);
    let (g_bgk, w_bgk, k) = column_mode(nu, Some("bgk"), rows, false);
    let ratio = g_bgk / (nu * k * k);
    println!("closed column, BGK: Gamma = {g_bgk:.4e}/step, nu k^2 = {:.4e} (ratio {ratio:.4}), omega = {w_bgk:.4e}, c_s k = {:.4e}", nu * k * k, CS * k);
    assert!((ratio - 1.0).abs() < 0.04, "BGK sound decay {g_bgk:.4e}/step vs nu k^2 = {:.4e} (ratio {ratio:.4})", nu * k * k);
    for nu_b in [0.5, 2.0] {
        let (g, w, _) = column_mode(nu, Some(&format!("{nu_b}")), rows, false);
        let want = (nu + nu_b) / (2.0 * nu);
        let got = g / g_bgk;
        let tol = 0.01 + (w * (tau_b_2d(nu_b) - 0.5)).powi(2);
        println!("closed column, nu_b = {nu_b}: Gamma = {g:.4e}/step, Gamma/Gamma_BGK = {got:.4} vs (nu + nu_b)/(2 nu) = {want:.4} (tol {tol:.4})");
        assert!(
            (got / want - 1.0).abs() < tol,
            "sound decay with nu_b = {nu_b}: Gamma/Gamma_BGK = {got:.4} vs {want:.4} (relative tolerance {tol:.4})"
        );
    }
}

#[test]
fn free_surface_default_bulk_damps_tank_pressure_mode() {
    if !require_device("free_surface_default_bulk_damps_tank_pressure_mode") {
        return;
    }
    let mut cli = Lbm::spawn();
    let hello = cli.send("HELLO");
    cli.quit();
    assert!(hello.iter().any(|l| l.split_whitespace().any(|t| t == "bulk=1")), "HELLO lacks bulk=1: {hello:?}");

    let (nu, rows) = (0.05, 47);
    let (g_bgk, _, k) = column_mode(nu, Some("bgk"), rows, true);
    let (g_def, w_def, _) = column_mode(nu, None, rows, true);
    let nu_b = 2.0; // tau_b = 6.5 in 2D
    let want = 0.5 * (nu + nu_b) * k * k;
    let tol = 0.01 + (w_def * (tau_b_2d(nu_b) - 0.5)).powi(2);
    println!(
        "free-surface tank: BGK Gamma = {g_bgk:.4e}/step (nu k^2 = {:.4e}); default Gamma = {g_def:.4e}/step vs (nu + nu_b) k^2 / 2 = {want:.4e} (tol {tol:.4}); x{:.1}",
        nu * k * k,
        g_def / g_bgk
    );
    assert!(
        (g_bgk / (nu * k * k) - 1.0).abs() < 0.03,
        "free-surface tank, BGK: pressure mode decays at {g_bgk:.4e}/step vs nu k^2 = {:.4e}",
        nu * k * k
    );
    assert!(
        (g_def / want - 1.0).abs() < tol,
        "free-surface tank, default bulk viscosity: pressure mode decays at {g_def:.4e}/step vs {want:.4e} (relative tolerance {tol:.4})"
    );
    assert!(g_def > 10.0 * g_bgk, "default free-surface damping {g_def:.4e}/step is not ten times BGK's {g_bgk:.4e}");
}

/// Relative error of the Taylor–Green decay rate on an `n x n` periodic grid with the INIT option `opt` (procedure
/// and constants of `taylor_green_decay.rs`) and the measured rate.
fn taylor_green_rate(n: usize, opt: &str) -> (f64, f64) {
    let nu = 0.3;
    let k = 2.0 * PI / n as f64;
    let u0 = 0.02 * 32.0 / n as f64;
    let rate = 2.0 * nu * k * k;
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} 1 {nu} 0 0 0 0 0 0{opt}"));
    for face in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {face} periodic 0 0 0 1 1"));
    }
    let mut forces = Vec::with_capacity(6 * n * n);
    for j in 0..n {
        for i in 0..n {
            let (x, y) = (i as f64, j as f64);
            let ux = u0 * (k * x).cos() * (k * y).sin();
            let uy = -u0 * (k * x).sin() * (k * y).cos();
            forces.extend_from_slice(&[i as f32 + 0.5, j as f32 + 0.5, 0.5, (rate * ux) as f32, (rate * uy) as f32, 0.0]);
        }
    }
    cli.send_payload(&format!("VFORCE 0 {}", n * n), &forces);
    let q = n as f32 / 4.0;
    cli.send_payload("PROBES 2", &[0.5, q + 0.5, 0.5, q + 0.5, 0.5, 0.5]);
    cli.send("START");
    let td = 1.0 / rate;
    cli.send(&format!("STEP {} 1 0", (1.5 * td).round() as u64));
    cli.send("VFORCE 0 0");
    let n2 = (1.0 * td).round() as u64;
    let r1 = cli.send(&format!("STEP {} 1 0", (0.25 * td).round() as u64));
    let r2 = cli.send(&format!("STEP {n2} 1 0"));
    cli.quit();
    let mx = (probe(&r1, 0)[1] / probe(&r2, 0)[1]).ln() / n2 as f64;
    let my = (probe(&r1, 1)[2] / probe(&r2, 1)[2]).ln() / n2 as f64;
    let measured = 0.5 * (mx + my);
    (measured / rate - 1.0, measured)
}

#[test]
fn bulk_viscosity_leaves_shear_decay_unchanged() {
    if !require_device("bulk_viscosity_leaves_shear_decay_unchanged") {
        return;
    }
    for n in [32_usize, 64] {
        let (e_bgk, r_bgk) = taylor_green_rate(n, "");
        let (e_bulk, r_bulk) = taylor_green_rate(n, " bulk=2");
        let lattice_err = (2.0 * PI / n as f64).powi(2);
        let diff = (r_bulk / r_bgk - 1.0).abs();
        println!("Taylor-Green N = {n}: rate error BGK {e_bgk:+.3e}, nu_b = 2 {e_bulk:+.3e}, relative difference {diff:.2e}");
        assert!(diff < 1.0e-3, "N = {n}: decay rate with nu_b = 2 differs from BGK by {diff:.2e} (relative)");
        assert!(e_bulk.abs() < lattice_err, "N = {n}: rate error with nu_b = 2 {e_bulk:.3e} above (2 pi / N)^2 = {lattice_err:.3e}");
    }
}

/// Body of radius 6 cells heaving through the free surface of a 48 x 48 tank (liquid up to y = 30, the body centred
/// on it, amplitude 2 cells, period 6000 steps) with the INIT option `opt`: the RMS of the vertical force about its
/// moving average over 9 exchanges of 10 steps (from step 6000 on) and the largest deviation of the liquid mass from
/// its start value, in cells.
fn heaving_body_flicker(nu: f64, g: f64, opt: &str) -> (f64, f64) {
    let (n, h, r, yc, a, period) = (48_usize, 30.0_f32, 6.0_f32, 30.0_f64, 2.0_f64, 6000.0_f64);
    let (every, n_ex) = (10_usize, 3000_usize);
    let mut cli = Lbm::spawn();
    cli.send(&format!("INIT {n} {n} 1 {nu} 0 {} 0 0 0 -1 fs=1{opt}", -g));
    for face in ["x0", "x1", "y0", "y1"] {
        cli.send(&format!("BOUNDARY {face} wall 0 0 0 1 1"));
    }
    cli.send("STARTUP hydro=1");
    cli.send("SURFTENS 0");
    cli.send(&format!("FILL box 0 0 0 {n} {h} 1"));
    let poly: Vec<f32> = (0..48)
        .flat_map(|k| {
            let th = 2.0 * PI * k as f64 / 48.0;
            [r * th.cos() as f32, r * th.sin() as f32]
        })
        .collect();
    cli.send_payload("OBJECT 0 poly 0\nPOLY 48", &poly);
    let w = 2.0 * PI / period;
    let xc = n as f64 / 2.0;
    cli.send(&format!("POSE 0 {xc} {yc} 0.5 1 0 0 0 0 {} 0 0 0 0", a * w));
    cli.send("START");
    let (mut fy, mut mass) = (Vec::with_capacity(n_ex), Vec::with_capacity(n_ex));
    for k in 0..n_ex {
        let t = (k as f64 + 0.5) * every as f64;
        cli.send(&format!("POSE 0 {xc} {} 0.5 1 0 0 0 0 {} 0 0 0 0", yc + a * (w * t).sin(), a * w * (w * t).cos()));
        let reply = cli.send(&format!("STEP {every} {every} 0"));
        let field = |prefix: &str, i: usize| -> f64 {
            let l = reply.iter().find(|l| l.starts_with(prefix)).unwrap_or_else(|| panic!("no `{prefix}` line: {reply:?}"));
            l.split_whitespace().nth(i).and_then(|v| v.parse().ok()).expect("reply value")
        };
        fy.push(field("F 0 ", 3));
        mass.push(field("FS ", 2));
    }
    cli.quit();
    assert!(fy.iter().all(|f| f.is_finite()), "non-finite force on the heaving body");
    let dev: Vec<f64> = (n_ex / 5..n_ex - 4).map(|k| fy[k] - fy[k - 4..=k + 4].iter().sum::<f64>() / 9.0).collect();
    let rms = (dev.iter().map(|d| d * d).sum::<f64>() / dev.len() as f64).sqrt();
    let dm = mass.iter().fold(0.0_f64, |m, x| m.max((x - mass[0]).abs()));
    (rms, dm)
}

#[test]
fn fs_heaving_body_waterline_force_flicker_is_bounded() {
    if !require_device("fs_heaving_body_waterline_force_flicker_is_bounded") {
        return;
    }
    let (nu, g) = (0.02, 2.0e-5);
    let (rms_bgk, _) = heaving_body_flicker(nu, g, " bulk=bgk");
    let (rms_def, dm) = heaving_body_flicker(nu, g, "");
    println!(
        "heaving body: force RMS about its moving average {:.3} g (default) vs {:.3} g (BGK); liquid mass deviation {dm:.3} cells",
        rms_def / g,
        rms_bgk / g
    );
    assert!(rms_def < 4.0 * g, "waterline force flicker {:.3} g above four cells of displaced liquid", rms_def / g);
    assert!(rms_def < rms_bgk, "default bulk viscosity does not reduce the waterline flicker ({rms_def:.3e} vs BGK {rms_bgk:.3e})");
    assert!(dm < 1.0, "liquid mass of the heaving-body tank deviates by {dm:.3} cells");
}
