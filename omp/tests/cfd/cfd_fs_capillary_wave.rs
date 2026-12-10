//! 2D standing capillary wave dispersion (`128 × 96` cells, wavelength `L = 0.064 m`, mean depth
//! `H = 0.0235 m`, amplitude `A = 0.0025 m`, `σ = 1.0 N/m`, `ρ = 1000 kg/m³`, `ν = 1.5e-4 m²/s`,
//! zero gravity). Source: Lamb (1932) finite-depth inviscid dispersion
//! `ω₀ = √((σ/ρ)·k³·tanh(k·H)) = 30.458 rad/s` and Prosperetti (1981) exact viscous capillary
//! dispersion relation `(s + 2νk²)² + ω₀² = 4ν²k⁴·√(1 + s/(νk²))` (`Im(s) = 30.023 rad/s`; cf.
//! Lamb's weak-damping approximation `ω_d = ω₀·√(1 − ζ²) = 30.320 rad/s` with `ζ = 2νk²/ω₀`).
//! Fundamental cosine mode `a₁(t)` from the VOF `φ` field matches `Im(s)` within 4 % (budget:
//! 128-cell/λ VOF curvature discretization, finite-amplitude nonlinearity `−(kA)²/16 ≈ −0.38 %`
//! at `kA = 0.245`, and `out_dt = 2.5 ms` linear zero-crossing interpolation) and conserves mass
//! to `< 1e-5`.

use crate::common::*;
use std::f64::consts::PI;

/// Imaginary part `ω_p = Im(s)` of the exact Prosperetti (1981) viscous capillary dispersion root
/// `(s + 2·ν·k²)² + ω₀² = 4·ν²·k⁴·√(1 + s/(ν·k²))`, solved via complex Newton iteration.
fn prosperetti_omega(omega_0: f64, nu: f64, k: f64) -> f64 {
    let nu_k2 = nu * k * k;
    let c2 = 2.0 * nu_k2;
    let zeta = c2 / omega_0;
    let mut sr = -c2;
    let mut si = omega_0 * (1.0 - zeta * zeta).sqrt();
    let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| (ar * br - ai * bi, ar * bi + ai * br);
    let cdiv = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
        let d = br * br + bi * bi;
        ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
    };
    let csqrt = |(xr, xi): (f64, f64)| {
        let m = xr.hypot(xi);
        let r = (0.5 * (m + xr)).max(0.0).sqrt();
        let i = (0.5 * (m - xr)).max(0.0).sqrt().copysign(xi);
        (r, i)
    };
    for _ in 0..30 {
        let q = (sr + c2, si);
        let q2 = cmul(q, q);
        let r = csqrt((1.0 + sr / nu_k2, si / nu_k2));
        let k4 = 4.0 * nu_k2 * nu_k2;
        let f = (q2.0 + omega_0 * omega_0 - k4 * r.0, q2.1 - k4 * r.1);
        let inv_r = cdiv((1.0, 0.0), r);
        let df = (2.0 * q.0 - 2.0 * nu_k2 * inv_r.0, 2.0 * q.1 - 2.0 * nu_k2 * inv_r.1);
        let step = cdiv(f, df);
        sr -= step.0;
        si -= step.1;
    }
    si
}

#[test]
fn fs_capillary_wave() {
    if omp::cfd::helper::locate_lbm().is_none()
        || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true)
    {
        eprintln!("skipped: no omp-lbm helper or no compute device");
        return;
    }

    let lx = 0.064;
    let ly = 0.048;
    let nx = 128_usize;
    let dx = lx / (nx as f64); // 5e-4 m (128 cells per wavelength, amp = 5 cells)
    let rho = 1000.0;
    let nu = 1.5e-4;
    let sigma = 1.0;
    let amp = 0.0025;
    let h_depth = 0.5 * ly - dx; // y = 0 solid wall occupies 1 cell => liquid depth = 0.0235 m

    let mut pts = Vec::with_capacity(260);
    pts.push([-0.5 * lx, -0.5 * ly]);
    pts.push([0.5 * lx, -0.5 * ly]);
    let n_top = 256_usize;
    for i in (0..=n_top).rev() {
        let s = (i as f64) / (n_top as f64);
        let x = -0.5 * lx + lx * s;
        let y = amp * (2.0 * PI * s).cos();
        pts.push([x, y]);
    }

    let mut bld = B::new("2D Capillary Wave", "");
    let dom = bld.add(
        "cfd_domain",
        "WaveTank",
        0.0,
        0.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(nx as i64)),
            ("fluid", ch("Custom")),
            ("rho", n(rho)),
            ("nu", n(nu)),
            ("gravity", b(false)),
            ("free_surface", b(true)),
            ("surface_tension", n(sigma)),
            ("bc_x", ch("Periodic")),
            ("bc_y", ch("No-slip walls")),
            ("u_ref", n(1.0)),
            ("u_lat", n(0.07)), // dt = 3.5e-5 s, ν_lat = 0.021 (τ = 0.563), σ_lat = 0.0098
            ("frame_px", i(nx as i64)),
        ],
    );
    bld.set_geom(dom, rect_asset("WaveTank", [0.0, 0.0], [lx, ly], 0.0));
    let liq = bld.add("cfd_liquid", "LiquidWave", 0.0, 120.0, &[("source", ch("Geometry asset"))]);
    bld.set_geom(liq, poly_asset("LiquidWave", pts));
    bld.con(liq, "domain", dom, "objects");

    let mut p = bld.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 0.25;
    p.study.dt = 0.0025;
    p.study.out_dt = 0.0025;

    let r = run(&p, 0);
    let mass = channel(&r, "WaveTank", "liquid mass");
    let m0 = mass[1];
    let mass_err = (mass.last().unwrap() - m0).abs() / m0;
    assert!(mass_err < 1.0e-5, "capillary wave mass error = {mass_err:.3e}");

    let viz = r.cfd.as_ref().expect("CFD viz missing");
    let frames = &viz.domains[0].frames;
    assert!(frames.len() >= 60, "expected >= 60 frames, got {}", frames.len());

    let mut series = Vec::with_capacity(frames.len());
    for fr in frames {
        assert_eq!(fr.w, nx, "expected 1:1 FIELD width");
        let phi = &fr.extra[0].v;
        let mut a1 = 0.0;
        for x in 0..fr.w {
            let mut h_col = 0.0;
            for y in 1..(fr.h - 1) {
                h_col += phi[y * fr.w + x] as f64;
            }
            let theta = 2.0 * PI * ((x as f64) + 0.5) / (fr.w as f64);
            a1 += h_col * theta.cos();
        }
        series.push((fr.t, 2.0 * a1 / (fr.w as f64)));
    }

    let mut t1 = None;
    let mut t2 = None;
    for w in series.windows(2) {
        let (ta, va) = w[0];
        let (tb, vb) = w[1];
        if t1.is_none() && va > 0.0 && vb <= 0.0 {
            t1 = Some(ta + (tb - ta) * va / (va - vb));
        } else if t1.is_some() && t2.is_none() && va < 0.0 && vb >= 0.0 {
            t2 = Some(ta + (tb - ta) * (-va) / (vb - va));
        }
    }
    let t_down = t1.expect("capillary wave did not cross zero downward");
    let t_up = t2.expect("capillary wave did not cross zero upward");
    let omega_meas = PI / (t_up - t_down);

    let k_wave = 2.0 * PI / lx;
    let omega_0 = ((sigma / rho) * k_wave.powi(3) * (k_wave * h_depth).tanh()).sqrt();
    let zeta = 2.0 * nu * k_wave * k_wave / omega_0;
    let omega_d = omega_0 * (1.0 - zeta * zeta).sqrt();
    let omega_p = prosperetti_omega(omega_0, nu, k_wave);
    assert!(
        rel(omega_meas, omega_p) < 0.04,
        "capillary wave ω = {omega_meas:.4} rad/s vs Prosperetti viscous ω_p = {omega_p:.4} rad/s (Lamb ω_d = {omega_d:.4}, ω₀ = {omega_0:.4}, ζ = {zeta:.4})"
    );
}
