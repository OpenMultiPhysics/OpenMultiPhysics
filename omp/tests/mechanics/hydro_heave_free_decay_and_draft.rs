//! Heave free decay of a floating hemisphere in still water (potential-flow radiation, time-domain Cummins model on
//! Chrono::FSI-TDPF): resting draft, natural period and decay ratio against linear potential-flow theory.
//!
//! Setup: hemisphere of radius R = 5 m, flat side up at the waterline, the body mass equal to the displaced water mass,
//! rho = 1000 kg/m^3. The frequency-domain panel solution (`solve_bem`, 8 x 16 panels, 36 frequencies) gives the added
//! mass A33(w) and the radiation damping B33(w); the same solution is exported as the hydrodynamic data file the body
//! component reads, so test and simulation share one set of coefficients. The body is released at rest 0.5 m above its
//! equilibrium and left to oscillate on a vertical guide.
//!
//! * Draft (equilibrium): with m = rho V the body floats at the draft where weight equals buoyancy, i.e. its centre of
//!   gravity returns to z = -2 m; the residual after 45 s (decay 0.55 per 4.4 s cycle, i.e. about 3e-4 of the release
//!   height) is below 1 cm. The panel hydrostatics also agree with the closed forms V = 2 pi R^3 / 3 and
//!   A_wp = pi R^2 (the 8 x 16 panel mesh is an inscribed polyhedron: its 16-sided waterline is 2.5 % short and
//!   its volume a few percent, so 6 %).
//! * Natural period of the damped oscillation (Newman, Marine Hydrodynamics, ch. 6 / Cummins 1962):
//!   w_n^2 (m + A33(w_n)) = rho g A_wp, solved on the BEM added-mass table (linear interpolation between the
//!   frequencies). The measured period (interval between upward crossings of the equilibrium) is T_d = 2 pi / (w_n sqrt(1 - zeta^2))
//!   with zeta = B33 / (2 (m + A33) w_n). Tolerance 3 %: the interpolation of A33(w) between the 0.15 rad/s grid and the
//!   frequency shift by the memory term are below 1 %, the time step 0.01 s is 0.2 % of the period.
//! * Decay ratio: the peak height after one cycle is exp(-2 pi zeta / sqrt(1 - zeta^2)) of the previous one (narrow-band
//!   approximation: B33 is taken at w_n although the free decay excites a band around it). Measured over two cycles from
//!   the release peak (0.5 m) to the second peak, tolerance 8 % of the ratio.
//!
//! Skipped when Chrono was built without Chrono::FSI-TDPF.

use crate::common::*;
use omp::hydro::bem::{BemConfig, WettedMesh, compute_hydrostatics, solve_bem};
use omp::hydro::bem_h5::{BemioExportOptions, export_bem_to_bemio_h5_with_options};
use std::f64::consts::PI;

const R: f64 = 5.0;
const RHO: f64 = 1000.0;
const G: f64 = 9.80665;
const Z_EQ: f64 = -2.0;
const RELEASE: f64 = 0.5;

struct TempH5(std::path::PathBuf);
impl Drop for TempH5 {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Linear interpolation of a table `(x_k, y_k)`.
fn interp(x: &[f64], y: &[f64], at: f64) -> f64 {
    let k = x.windows(2).position(|w| at >= w[0] && at <= w[1]).expect("frequency inside the table");
    y[k] + (y[k + 1] - y[k]) * (at - x[k]) / (x[k + 1] - x[k])
}

#[test]
fn hemisphere_heave_free_decay_matches_potential_flow_theory() {
    if !crate::common::require_or_skip("OMP_REQUIRE_TDPF", omp::chrono::tdpf_available(), "Chrono::FSI-TDPF") {
        return;
    }
    let cg = [0.0, 0.0, Z_EQ];
    let hemi = WettedMesh::hemisphere(R, 8, 16);
    let hydro = compute_hydrostatics(&hemi, cg, RHO, G);
    // panel hydrostatics against the closed forms (hemisphere: V = 2 pi R^3 / 3, waterplane pi R^2)
    let (v_exact, awp_exact) = (2.0 * PI * R.powi(3) / 3.0, PI * R * R);
    assert!(
        (hydro.displaced_volume / v_exact - 1.0).abs() < 0.06,
        "panel volume {} vs {v_exact}",
        hydro.displaced_volume
    );
    assert!(
        (hydro.waterplane_area / awp_exact - 1.0).abs() < 0.06,
        "panel waterplane {} vs {awp_exact}",
        hydro.waterplane_area
    );
    let (m, k) = (hydro.displaced_mass, hydro.c33);
    assert!((k / (RHO * G * hydro.waterplane_area) - 1.0).abs() < 1e-9, "C33 = rho g A_wp");

    let mut omegas: Vec<f64> = (1..=36).map(|k| k as f64 * 0.15).collect();
    omegas.push(f64::INFINITY);
    let bem = solve_bem(
        &hemi,
        &BemConfig {
            rho: RHO,
            g: G,
            free_surface: true,
            ref_point: cg,
            wave_heading_rad: 0.0,
            omegas,
            ..Default::default()
        },
    );
    let pts: Vec<_> = bem.points.iter().filter(|p| p.omega.is_finite()).collect();
    let w: Vec<f64> = pts.iter().map(|p| p.omega).collect();
    let a33: Vec<f64> = pts.iter().map(|p| p.added_mass[2][2]).collect();
    let b33: Vec<f64> = pts.iter().map(|p| p.damping[2][2]).collect();

    // natural frequency: w^2 (m + A33(w)) = K, bisection on [0.3, 3] rad/s (the left side rises with w)
    let f = |wn: f64| wn * wn * (m + interp(&w, &a33, wn)) - k;
    let (mut lo, mut hi) = (0.3, 3.0);
    assert!(f(lo) < 0.0 && f(hi) > 0.0, "natural frequency not bracketed");
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let wn = 0.5 * (lo + hi);
    let m_tot = m + interp(&w, &a33, wn);
    let zeta = interp(&w, &b33, wn) / (2.0 * m_tot * wn);
    let t_d = 2.0 * PI / (wn * (1.0 - zeta * zeta).sqrt());
    let ratio = (-2.0 * PI * zeta / (1.0 - zeta * zeta).sqrt()).exp();
    assert!(zeta > 0.02 && zeta < 0.3, "damping ratio {zeta} outside the expected range");

    // the same panel solution as the hydrodynamic data file of the body
    let h5 = TempH5(std::env::temp_dir().join(format!("omp_test_hemi_decay_{}.h5", std::process::id())));
    let opts = BemioExportOptions {
        cg: Some(cg),
        rirf_t_end: 25.0,
        rirf_dt: 0.025,
        exc_irf_t_end: 25.0,
        exc_irf_dt: 0.05,
        ..Default::default()
    };
    export_bem_to_bemio_h5_with_options(&hemi, &bem, &hydro, &h5.0, &opts).expect("export the hemisphere data file");

    let mut b = B::new("Hemisphere heave free decay", "");
    let gnd = b.add("ground", "SeaBed", 0.0, 0.0, &[]);
    let body = b.add(
        "body",
        "Hemisphere",
        100.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(m)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2.618e6, 2.618e6, 2.618e6)),
            ("pos", v3(0.0, 0.0, Z_EQ + RELEASE)),
        ],
    );
    b.set_geom(body, sphere_asset("Hemisphere", [0.0, 0.0, -Z_EQ], R));
    let guide = b.add("prismatic", "HeaveGuide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let hyd = b.add(
        "hydro_body",
        "Waves",
        220.0,
        0.0,
        &[
            ("h5", Value::Text(h5.0.to_string_lossy().into_owned())),
            ("hydro_name", Value::Text("body1".into())),
            ("wave", ch("Still water")),
            ("ramp", n(0.0)),
        ],
    );
    b.con(guide, "A", body, "frame");
    b.con(guide, "B", gnd, "frame");
    b.con(hyd, "body", body, "frame");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.t_end = 45.0;
    p.study.dt = 0.01;
    p.study.out_dt = 0.05;
    let r = run(&p, 0);
    let t = &r.time;
    let z = channel(&r, "Hemisphere", "position z");
    let h: Vec<f64> = z.iter().map(|v| v - Z_EQ).collect();
    assert!((h[0] - RELEASE).abs() < 1e-6, "released at {} m above equilibrium", h[0]);

    // draft: the body comes to rest at its equilibrium
    let tail = h.iter().rev().take(40).fold(0.0_f64, |a, v| a.max(v.abs()));
    assert!(tail < 0.01, "residual heave {tail:.4} m after 45 s: the equilibrium draft is not z = {Z_EQ} m");

    // damped period from the upward crossings of the equilibrium, and peaks of the decay
    let mut cross = vec![];
    for k in 1..h.len() {
        if h[k - 1] < 0.0 && h[k] >= 0.0 {
            cross.push(t[k - 1] + (t[k] - t[k - 1]) * (-h[k - 1]) / (h[k] - h[k - 1]));
        }
    }
    assert!(cross.len() >= 4, "too few oscillations: {} upward crossings", cross.len());
    let t_meas = (cross[3] - cross[0]) / 3.0;
    assert!(
        (t_meas / t_d - 1.0).abs() < 0.03,
        "damped period {t_meas:.3} s vs theory {t_d:.3} s (w_n = {wn:.4} rad/s, zeta = {zeta:.4})"
    );
    let peaks: Vec<f64> =
        (1..h.len() - 1).filter(|&k| h[k] > h[k - 1] && h[k] >= h[k + 1] && h[k] > 0.0).map(|k| h[k]).collect();
    assert!(peaks.len() >= 2, "expected at least two positive peaks");
    let ratio_meas = (peaks[1] / RELEASE).sqrt();
    assert!(
        (ratio_meas / ratio - 1.0).abs() < 0.08,
        "decay ratio per cycle {ratio_meas:.4} vs {ratio:.4} (zeta = {zeta:.4})"
    );
}
