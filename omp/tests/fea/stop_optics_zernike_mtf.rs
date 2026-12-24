//! STOP (Structural-Thermal-Optical Performance): Sellmeier dn/dT, paraxial thin-lens focal length,
//! thermal focus shift & athermalization, Zernike Z_0..Z_15 exact defocus Z_4 recovery,
//! Marechal Strehl, and 2D FFT diffraction-limited MTF verification.

use crate::common::{assert_abs_below, assert_rel_below};
use omp::optics::mtf::{MtfOptions, athermalize_defocus, compute_mtf, diffraction_limited_mtf};
use omp::optics::raytrace::{OpticalMaterial, OpticalSurface, OpticalSystem, PupilSample, thin_lens_focal_length};
use omp::optics::zernike::{ZernikeConvention, eval_zernike, fit_zernike, marechal_strehl};

#[test]
fn thin_lens_paraxial_focus_and_thermal_shift() {
    let lam = 587.6e-9; // d-line
    let t_nom = 293.15;
    let n_nom = OpticalMaterial::Bk7.refractive_index(lam, t_nom);
    let r1 = 0.200;
    let r2 = -0.200;
    let f_thin = thin_lens_focal_length(n_nom, r1, r2);

    // Build nearly-thin biconvex BK7 lens (1 mm center thickness)
    let sys = OpticalSystem::new(
        OpticalMaterial::Air,
        vec![
            OpticalSurface::aperture_stop("Stop", 0.0, 0.015),
            OpticalSurface::spherical_refract("S1", 0.0, r1, 0.016, OpticalMaterial::Bk7),
            OpticalSurface::spherical_refract("S2", 0.001, r2, 0.016, OpticalMaterial::Air),
            OpticalSurface::image_plane("Image", f_thin, 0.020),
        ],
    );

    let (efl_nom, _bfl_nom) = sys.paraxial_efl_bfl(lam, t_nom).expect("ABCD paraxial");
    assert_rel_below(efl_nom, f_thin, 2e-3, "thin lens formula: efl vs thin");

    // Check ZnSe LWIR refractive index literature value at 10.6 um
    let n_znse = OpticalMaterial::ZnSe.refractive_index(10.6e-6, 293.15);
    assert_abs_below(n_znse, 2.4028, 5e-4, "ZnSe index at 10.6 um");

    // Heated housing + thermo-optic glass shift (+50 K)
    let zeros = [0.0; 4];
    let no_fe = [None, None, None, None];
    let sys_hot = sys.with_thermal_structural(50.0, &zeros, &no_fe, 23.1e-6);
    let (efl_hot, _) = sys_hot.paraxial_efl_bfl(lam, t_nom + 50.0).expect("hot ABCD");
    assert!((efl_hot - efl_nom).abs() > 1e-6, "thermal focal shift should be nonzero");

    // Athermalization defocus reduction across temperature excursion
    let atherm =
        athermalize_defocus(&sys, lam, t_nom, &[253.15, 293.15, 343.15], 23.1e-6, 0.005, 11).expect("athermalize");
    assert!(
        atherm.compensated_wfe_waves[2] <= atherm.uncompensated_wfe_waves[2] + 1e-9,
        "athermalization should not worsen hot WFE: comp={}, uncomp={}",
        atherm.compensated_wfe_waves[2],
        atherm.uncompensated_wfe_waves[2]
    );
}

#[test]
fn zernike_defocus_z4_exact_recovery_and_strehl() {
    let mut samples = Vec::new();
    let n = 15;
    let c4_true = 0.065; // waves
    let c7_true = -0.025; // coma
    let c12_true = 0.015; // spherical (OSA Z12)

    for iy in 0..n {
        let py = -1.0 + 2.0 * (iy as f64 + 0.5) / n as f64;
        for ix in 0..n {
            let px = -1.0 + 2.0 * (ix as f64 + 0.5) / n as f64;
            if px * px + py * py <= 1.0 {
                let z4 = eval_zernike(ZernikeConvention::OsaAnsi, 4, px, py).unwrap();
                let z7 = eval_zernike(ZernikeConvention::OsaAnsi, 7, px, py).unwrap();
                let z12 = eval_zernike(ZernikeConvention::OsaAnsi, 12, px, py).unwrap();
                let w = c4_true * z4 + c7_true * z7 + c12_true * z12;
                samples.push(PupilSample { px, py, image_hit: [0.0; 3], opd_m: w * 632.8e-9, opd_waves: w });
            }
        }
    }

    let fit = fit_zernike(&samples, 16, ZernikeConvention::OsaAnsi, true).expect("OSA fit");
    assert_abs_below(fit.coeff(4).unwrap(), c4_true, 1e-12, "fit.coeff(4).unwrap() vs c4_true");
    assert_abs_below(fit.coeff(7).unwrap(), c7_true, 1e-12, "fit.coeff(7).unwrap() vs c7_true");
    assert_abs_below(fit.coeff(12).unwrap(), c12_true, 1e-12, "fit.coeff(12).unwrap() vs c12_true");
    assert!(fit.residual_rms < 1e-12);

    // Verify Noll Z_4 also matches Defocus coefficient identically
    let fit_noll = fit_zernike(&samples, 15, ZernikeConvention::Noll, true).expect("Noll fit");
    assert_abs_below(fit_noll.coeff(4).unwrap(), c4_true, 1e-12, "fit_noll.coeff(4).unwrap() vs c4_true");
    assert_abs_below(fit_noll.coeff(11).unwrap(), c12_true, 1e-12, "fit_noll.coeff(11).unwrap() vs c12_true");

    let s_mar = marechal_strehl(fit.rms_wfe_fit);
    let wfe_true_waves = (c4_true * c4_true + c7_true * c7_true + c12_true * c12_true).sqrt();
    let expected_s = (-(2.0 * std::f64::consts::PI * wfe_true_waves).powi(2)).exp();
    assert_abs_below(s_mar, expected_s, 1e-12, "Strehl vs analytical");
}

#[test]
fn fft_mtf_matches_diffraction_limit_and_cutoff() {
    let opts = MtfOptions {
        grid_size: 128,
        pupil_diameter_px: 48,
        wavelength_m: 550.0e-9,
        f_number: 4.0,
        num_freq_samples: 33,
    };
    let res = compute_mtf(opts, |_, _| 0.0).expect("DL MTF");
    let expected_cutoff = 1.0 / (opts.wavelength_m * opts.f_number);
    assert_rel_below(res.cutoff_cycles_per_m, expected_cutoff, 1e-12, "diffraction cutoff frequency");
    assert_abs_below(res.strehl_psf, 1.0, 1e-10, "res.strehl_psf");

    let mut max_err = 0.0_f64;
    for (u, (ms, mt)) in
        res.curve.freq_normalized.iter().zip(res.curve.mtf_sagittal.iter().zip(res.curve.mtf_tangential.iter()))
    {
        let dl = diffraction_limited_mtf(*u);
        max_err = max_err.max((ms - dl).abs()).max((mt - dl).abs());
    }
    assert!(max_err < 0.015, "diffraction-limited MTF max err={max_err}");
}
