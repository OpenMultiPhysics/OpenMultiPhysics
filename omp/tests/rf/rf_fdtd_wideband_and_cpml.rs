//! Explicit 1D/3D Yee-grid FDTD validation: CFS-CPML absorption, ADE dispersive media
//! (Debye, Drude, Lorentz) against exact analytical Fresnel slab theory, 3D PEC cavity FFT
//! resonance, wideband single-pulse WR-90 Fabry–Pérot S-parameters, and a 2.45 GHz probe-fed
//! microstrip patch antenna with 3D NTFF directivity.
//!
//! # Independent References
//! - CFS-CPML absorbing boundary reflection: J. A. Roden & S. D. Gedney,
//!   *Microw. Opt. Technol. Lett.* 27(5):334–339, 2000; A. Taflove & S. C. Hagness,
//!   *Computational Electrodynamics*, 3rd ed., Artech House, 2005, Ch. 7 & 9.
//! - Normal-incidence dispersive slab Fresnel reflection/transmission:
//!   $R = \frac{j(z - 1/z)\sin(nk_0 d)}{2\cos(nk_0 d) + j(z + 1/z)\sin(nk_0 d)}$,
//!   $T = \frac{2}{2\cos(nk_0 d) + j(z + 1/z)\sin(nk_0 d)}$, $z = 1/\sqrt{\tilde{\varepsilon}_r(\omega)}$
//!   (D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 2).
//! - Rectangular PEC cavity fundamental mode:
//!   $f_{101} = \frac{c_0}{2}\sqrt{a^{-2} + d^{-2}}$ (Pozar 2011, Eq. 6.38).
//! - Rectangular waveguide full-height dielectric slab Fabry–Pérot TE10 transmission/reflection:
//!   $\Gamma = (\beta_0 - \beta_d)/(\beta_0 + \beta_d)$,
//!   $|S_{11}| = \left|\frac{\Gamma(1 - e^{-2j\beta_d d})}{1 - \Gamma^2 e^{-2j\beta_d d}}\right|$,
//!   $|S_{21}| = \left|\frac{(1 - \Gamma^2)e^{-j\beta_d d}}{1 - \Gamma^2 e^{-2j\beta_d d}}\right|$
//!   (Pozar 2011, Ch. 3).
//! - Probe-fed rectangular microstrip patch antenna at 2.45 GHz on FR-4 ($\varepsilon_r = 4.4$,
//!   $h = 1.6\text{ mm}$, $W = 37.2\text{ mm}$, $L = 28.5\text{ mm}$): resonant match
//!   $|S_{11}| < -10\text{ dB}$ and broadside directivity $D \in [4.5, 9.0]\text{ dBi}$
//!   (C. A. Balanis, *Antenna Theory*, 3rd ed., Wiley, 2005, Ch. 14).

use crate::common::*;
use num_complex::Complex64 as C64;
use omp_core::rf::fdtd::{
    AdePole, Fdtd1dSlabConfig, Fdtd3dConfig, Fdtd3dGrid, FdtdAxis, FdtdBoundaries, FdtdBoundary,
    FdtdMaterial, Waveform, run_fdtd_1d_dispersive_slab, run_fdtd_cavity_resonance,
    run_fdtd_patch_antenna, run_fdtd_waveguide_wideband,
};
use omp_core::rf::materials::C0;
use std::f64::consts::PI;

#[test]
fn cpml_1d_free_space_reflection_below_minus_45_db() {
    // 1D TEM parallel-plate channel along x (PMC on y, PEC on z, 10-cell CFS-CPML on x_min/x_max).
    let nx = 80usize;
    let dx = 1.0e-3;
    let cpml = FdtdBoundary::Cpml {
        cells: 10,
        m: 3.0,
        kappa_max: 7.0,
        alpha_max: 0.05,
    };
    let mut cfg = Fdtd3dConfig::new(nx, 1, 1, dx, dx, dx, 360);
    cfg.cfl = 0.95;
    cfg.boundaries = FdtdBoundaries {
        x_min: cpml,
        x_max: cpml,
        y_min: FdtdBoundary::Pmc,
        y_max: FdtdBoundary::Pmc,
        z_min: FdtdBoundary::Pec,
        z_max: FdtdBoundary::Pec,
    };
    let dt = cfg.dt_s();
    let tau = 12.0 * dt;
    let t0 = 4.5 * tau;
    let wf = Waveform::Gaussian { t0_s: t0, tau_s: tau, amp: 1.0 };

    let mut grid = Fdtd3dGrid::new(cfg);
    // Uniform Ez excitation across both PMC y-edges launches a pure 1D TEM wave along +/-x.
    grid.add_soft_point_source(FdtdAxis::Z, nx / 2, 0, 0, wf, 1.0);
    grid.add_soft_point_source(FdtdAxis::Z, nx / 2, 1, 0, wf, 1.0);
    grid.prepare();

    let mut peak_e = 0.0_f64;
    let mut tail_max_e = 0.0_f64;
    for step in 0..360 {
        grid.step_with_circuit(|_, _, _, _| (0.0, 0.0));
        let e = grid.e_field_energy_sq();
        if e > peak_e {
            peak_e = e;
        }
        // After step 260 (~2.2x full one-way transit + 6*tau pulse decay), all remaining energy is CPML reflection.
        if step >= 260 && e > tail_max_e {
            tail_max_e = e;
        }
    }
    assert!(peak_e > 0.0, "1D FDTD pulse must inject nonzero field energy");
    let refl_db = 10.0 * (tail_max_e / peak_e).max(1e-30).log10();
    assert!(
        refl_db < -45.0,
        "10-cell CFS-CPML reflection {refl_db:.2} dB >= -45 dB (tail_e={tail_max_e:.3e}, peak_e={peak_e:.3e})"
    );
}

#[test]
fn ade_1d_debye_drude_lorentz_slabs_match_exact_fresnel() {
    let freqs: Vec<f64> = (0..11).map(|k| 4.0e9 + 0.6e9 * k as f64).collect(); // 4..10 GHz
    let dx = 0.5e-3; // lambda_min / dx >= 25 in vacuum, >= 10 in dispersive media
    let d_slab = 6.0e-3;

    // 1. Single-pole Debye dielectric slab: eps_inf = 2.0, delta_eps = 3.0, tau = 25 ps.
    let debye = FdtdMaterial {
        name: "DebyeSlab".into(),
        eps_r: 2.0,
        mu_r: 1.0,
        sigma_e: 0.0,
        sigma_m: 0.0,
        ade_poles: vec![AdePole::Debye { delta_eps: 3.0, tau_s: 25.0e-12 }],
        is_pec: false,
    };
    let r_deb = run_fdtd_1d_dispersive_slab(&Fdtd1dSlabConfig {
        slab_material: debye,
        slab_thickness_m: d_slab,
        freqs_hz: freqs.clone(),
        dx_m: dx,
        cfl: 0.95,
        n_steps: 2400,
        cpml_cells: 10,
    });
    // Second-order Yee spatial/temporal dispersion + half-cell interface averaging: tolerance 0.03 in |R|, |T|.
    assert!(
        r_deb.max_r_err < 0.03 && r_deb.max_t_err < 0.03,
        "Debye ADE slab Fresnel error: max_r_err={:.4}, max_t_err={:.4}",
        r_deb.max_r_err,
        r_deb.max_t_err
    );

    // 2. Drude plasma slab: eps_inf = 1.0, f_p = 5 GHz, gamma = 0.25 * omega_p.
    let wp = 2.0 * PI * 5.0e9;
    let drude = FdtdMaterial {
        name: "DrudeSlab".into(),
        eps_r: 1.0,
        mu_r: 1.0,
        sigma_e: 0.0,
        sigma_m: 0.0,
        ade_poles: vec![AdePole::Drude { omega_p_rad_s: wp, gamma_rad_s: 0.25 * wp }],
        is_pec: false,
    };
    let r_dru = run_fdtd_1d_dispersive_slab(&Fdtd1dSlabConfig {
        slab_material: drude,
        slab_thickness_m: d_slab,
        freqs_hz: freqs.clone(),
        dx_m: dx,
        cfl: 0.95,
        n_steps: 2400,
        cpml_cells: 10,
    });
    assert!(
        r_dru.max_r_err < 0.03 && r_dru.max_t_err < 0.03,
        "Drude ADE slab Fresnel error: max_r_err={:.4}, max_t_err={:.4}",
        r_dru.max_r_err,
        r_dru.max_t_err
    );

    // 3. Lorentz resonant slab: eps_inf = 1.5, delta_eps = 1.0, f0 = 7 GHz, gamma = 0.3 * omega0.
    let w0 = 2.0 * PI * 7.0e9;
    let lorentz = FdtdMaterial {
        name: "LorentzSlab".into(),
        eps_r: 1.5,
        mu_r: 1.0,
        sigma_e: 0.0,
        sigma_m: 0.0,
        ade_poles: vec![AdePole::Lorentz {
            delta_eps: 1.0,
            omega0_rad_s: w0,
            gamma_rad_s: 0.3 * w0,
        }],
        is_pec: false,
    };
    let r_lor = run_fdtd_1d_dispersive_slab(&Fdtd1dSlabConfig {
        slab_material: lorentz,
        slab_thickness_m: d_slab,
        freqs_hz: freqs,
        dx_m: dx,
        cfl: 0.95,
        n_steps: 2800,
        cpml_cells: 10,
    });
    assert!(
        r_lor.max_r_err < 0.04 && r_lor.max_t_err < 0.04,
        "Lorentz ADE slab Fresnel error: max_r_err={:.4}, max_t_err={:.4}",
        r_lor.max_r_err,
        r_lor.max_t_err
    );
}

#[test]
fn fdtd_3d_pec_cavity_fft_resonance_matches_analytic() {
    // Rectangular PEC cavity with lx = 24 mm, ly = 24 mm, lz = 12 mm:
    // fundamental TM110 mode (E along z, shortest dimension) has f_110 = (c0/2)*sqrt(1/lx^2 + 1/ly^2).
    let (lx, ly, lz): (f64, f64, f64) = (0.024, 0.024, 0.012);
    let f_exact = 0.5 * C0 * (1.0 / (lx * lx) + 1.0 / (ly * ly)).sqrt(); // 8.8326 GHz
    let res = run_fdtd_cavity_resonance(lx, ly, lz, 12, 12, 6, 1200);
    assert!(res.f_peak_hz > 0.0, "FDTD cavity FFT must detect a resonant peak");
    // 12 cells per half-wavelength (24 cells/lambda) gives ~0.4% Yee grid numerical dispersion; allow 1.5%.
    assert_rel_below(res.f_peak_hz, f_exact, 0.015, "3D FDTD PEC cavity TM110 FFT peak vs analytic");
}

#[test]
fn fdtd_3d_wr90_wideband_dielectric_slab_matches_fabry_perot() {
    let (a, b, len) = (0.02286, 0.01016, 0.045);
    let (x0, x1, eps_r) = (0.018, 0.027, 4.0);
    let d_slab = x1 - x0;
    let freqs: Vec<f64> = (0..9).map(|k| 8.5e9 + 0.45e9 * k as f64).collect(); // 8.5..12.1 GHz

    let res = run_fdtd_waveguide_wideband(a, b, len, Some((x0, x1, eps_r, 0.0)), &freqs, 14.0);
    assert_eq!(res.s11.len(), freqs.len());

    let kc = PI / a;
    let mut max_s11_err = 0.0_f64;
    let mut max_s21_err = 0.0_f64;
    for (idx, &f) in freqs.iter().enumerate() {
        let k0 = 2.0 * PI * f / C0;
        let beta0 = (k0 * k0 - kc * kc).sqrt();
        let betad = (eps_r * k0 * k0 - kc * kc).sqrt();
        let gamma = (beta0 - betad) / (beta0 + betad);
        let ph = C64::from_polar(1.0, -betad * d_slab);
        let ph2 = ph * ph;
        let denom = C64::new(1.0, 0.0) - ph2 * (gamma * gamma);
        let r_exact = (C64::new(1.0, 0.0) - ph2) * gamma / denom;
        let t_exact = ph * (1.0 - gamma * gamma) / denom;

        let s11_m = res.s11[idx].norm();
        let s21_m = res.s21[idx].norm();
        max_s11_err = max_s11_err.max((s11_m - r_exact.norm()).abs());
        max_s21_err = max_s21_err.max((s21_m - t_exact.norm()).abs());

        let power = s11_m * s11_m + s21_m * s21_m;
        close(power, 1.0, 0.05, &format!("WR-90 FDTD passivity at {:.2} GHz", f * 1e-9));
    }
    // 14 cells/lambda_d Yee discretization + integer-cell slab snap: 0.08 magnitude tolerance across X-band.
    assert!(
        max_s11_err < 0.08 && max_s21_err < 0.08,
        "WR-90 Fabry-Perot slab S-param mismatch: max |S11| err = {max_s11_err:.4}, max |S21| err = {max_s21_err:.4}"
    );
}

#[test]
fn fdtd_3d_patch_antenna_2p45ghz_match_and_directivity() {
    // Classic 2.45 GHz probe-fed FR-4 microstrip patch (Balanis Ch. 14).
    let res = run_fdtd_patch_antenna(0.0372, 0.0265, 0.0016, 4.4, 0.02, 0.0090, 50.0, &[]);
    assert!(
        (res.f_res_hz * 1e-9 - 2.45).abs() < 0.25,
        "patch resonance {:.3} GHz outside 2.45 +/- 0.25 GHz",
        res.f_res_hz * 1e-9
    );
    assert!(
        res.s11_min_db < -10.0,
        "patch resonant return loss min |S11| = {:.2} dB >= -10 dB",
        res.s11_min_db
    );
    assert!(
        (4.5..=9.0).contains(&res.peak_directivity_dbi),
        "patch peak directivity {:.2} dBi outside [4.5, 9.0] dBi",
        res.peak_directivity_dbi
    );
    assert!(
        res.radiation_efficiency > 0.2 && res.radiation_efficiency <= 1.05,
        "patch radiation efficiency {:.3} out of physical range",
        res.radiation_efficiency
    );
}
