//! Far-field radiation, polarization, exact Mie scattering, 3D Gordon Physical Optics,
//! 2D open-region CFIE BEM, and 3D thin-wire Method of Moments (MoM) validation benchmarks.
//!
//! # Independent References
//! - 3D PEC sphere Mie series: Rayleigh limit $\sigma/(\pi a^2) \to 9(ka)^4$, first Mie resonance
//!   peak at $a/\lambda \approx 0.16364$ ($\sigma/(\pi a^2) \approx 3.655$), optical limit
//!   $\sigma/(\pi a^2) \to 1$ as $ka \to \infty$ (C. A. Balanis, *Advanced Engineering
//!   Electromagnetics*, 2nd ed., Wiley, 2012, Ch. 11; C. F. Bohren & D. R. Huffman,
//!   *Absorption and Scattering of Light by Small Particles*, Wiley, 1983, Ch. 4).
//! - 3D Physical Optics flat rectangular PEC plate at normal incidence:
//!   $\sigma_{\text{mono}} = 4\pi A^2 / \lambda^2$ exact under Gordon facet integration
//!   (W. B. Gordon, *IEEE Trans. Antennas Propag.* 23(4):590–592, 1975; Knott et al., *Radar Cross
//!   Section*, 2nd ed., 2004).
//! - 2D open-region CFIE BEM on PEC circular cylinder including the internal $\text{TM}_{01}$
//!   Dirichlet cavity resonance $ka = x_{01} = 2.4048255577$ (J. R. Mautz & R. F. Harrington,
//!   *AEÜ* 32:157–164, 1978; Balanis 2012, §11.2).
//! - 3D thin-wire resonant half-wave dipole ($L \approx 0.475\lambda$, $Z_{\text{in}} \approx 73\,\Omega$,
//!   $D \approx 2.15\text{ dBi}$), quarter-wave monopole image theory ($Z_{\text{mono}} = Z_{\text{dip}}/2$,
//!   $D_{\text{mono}} = D_{\text{dip}} + 3.01\text{ dB}$), and array reciprocity $S_{12} = S_{21}$
//!   (C. A. Balanis, *Antenna Theory*, 3rd ed., Wiley, 2005, Ch. 4 & 8).
//! - Jones vector, IEEE RHCP/LHCP axial ratio, and coherent Stokes invariant
//!   $S_0^2 = S_1^2 + S_2^2 + S_3^2$ (IEEE Std 145-2013).

use crate::common::*;
use num_complex::Complex64 as C64;
use omp_core::rf::farfield_bem::{
    Bem2dConfig, JonesPolarization, bem_contour_circle, mie_pec_cylinder_2d,
    mie_pec_sphere_monostatic_rcs, mie_pec_sphere_rcs, po_flat_plate, solve_bem_2d_pec_cylinder,
    solve_po_scattering, solve_wire_mom, wire_dipole_config, wire_linear_array_config,
    wire_monopole_config,
};
use omp_core::rf::materials::C0;
use std::f64::consts::PI;

#[test]
fn mie_3d_pec_sphere_rayleigh_resonance_and_optical_limits() {
    let radius = 0.05;

    // 1. Rayleigh limit (ka = 0.1): sigma / (pi a^2) -> 9 * (ka)^4.
    let ka_ray = 0.1;
    let f_ray = ka_ray * C0 / (2.0 * PI * radius);
    let rcs_ray = mie_pec_sphere_monostatic_rcs(radius, f_ray);
    let exact_ray = 9.0 * ka_ray.powi(4);
    // Leading O((ka)^2) correction at ka = 0.1 is ~1%; 3% tolerance verifies the exact Rayleigh scaling.
    assert_rel_below(rcs_ray, exact_ray, 0.03, "Mie sphere Rayleigh limit 9*(ka)^4");

    // 2. First Mie resonance peak near a / lambda = 0.16364: sigma / (pi a^2) ~ 3.655.
    let f_peak = 0.16364 * C0 / radius;
    let rcs_peak = mie_pec_sphere_monostatic_rcs(radius, f_peak);
    let rcs_lo = mie_pec_sphere_monostatic_rcs(radius, 0.12 * C0 / radius);
    let rcs_hi = mie_pec_sphere_monostatic_rcs(radius, 0.22 * C0 / radius);
    assert_rel_below(rcs_peak, 3.655, 0.015, "Mie sphere first resonance peak at a/lambda=0.16364");
    assert!(
        rcs_peak > rcs_lo && rcs_peak > rcs_hi,
        "a/lambda=0.16364 ({rcs_peak:.3}) must exceed neighbors ({rcs_lo:.3}, {rcs_hi:.3})"
    );

    // 3. Optical limit (ka >> 1): monostatic sigma / (pi a^2) oscillates tightly around 1.0
    //    and extinction efficiency Q_ext -> 2.0 (extinction paradox).
    let mut sum_opt = 0.0;
    let kas = [24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0];
    for &ka in &kas {
        let f = ka * C0 / (2.0 * PI * radius);
        let r_norm = mie_pec_sphere_monostatic_rcs(radius, f);
        assert!(
            (0.80..=1.22).contains(&r_norm),
            "Mie optical-regime sigma/(pi a^2) at ka={ka} = {r_norm:.4} out of [0.80, 1.22]"
        );
        sum_opt += r_norm;
    }
    let mean_opt = sum_opt / kas.len() as f64;
    close(mean_opt, 1.0, 0.05, "Mie sphere optical-regime mean sigma/(pi a^2)");

    let mie_hi = mie_pec_sphere_rcs(radius, 35.0 * C0 / (2.0 * PI * radius), PI, 0.0);
    assert_rel_below(mie_hi.q_ext, 2.0, 0.08, "Mie sphere optical extinction efficiency Q_ext -> 2");
}

#[test]
fn gordon_po_3d_flat_pec_plate_normal_incidence_exact() {
    let freq = 10.0e9;
    let lambda = C0 / freq;
    let w = 0.30;
    let area = w * w;
    let exact_rcs = 4.0 * PI * area * area / (lambda * lambda);

    // Normal incidence along -z, E polarized along +x, monostatic backscatter along +z.
    let facets = po_flat_plate(w, w, 4, 4);
    let res = solve_po_scattering(&facets, freq, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], &[[0.0, 0.0, 1.0]]);
    assert_eq!(res.lit_facets, facets.len());
    assert_rel_below(
        res.rcs_m2[0],
        exact_rcs,
        1e-6,
        "Gordon PO flat PEC square plate normal-incidence monostatic RCS vs 4*pi*A^2/lambda^2",
    );
}

#[test]
fn bem_2d_cfie_pec_cylinder_matches_mie_including_internal_resonance() {
    let radius = 0.05;
    let contour = bem_contour_circle(radius, 64);
    let obs = vec![0.0, 0.5 * PI, PI];

    // Check both generic frequency (ka = 1.6) and exact internal TM01 cavity resonance (ka = 2.4048255577).
    for &(label, ka) in &[("generic ka=1.6", 1.6), ("internal resonance ka=2.40483", 2.404_825_557_695_772_8)] {
        let freq = ka * C0 / (2.0 * PI * radius);
        let res = solve_bem_2d_pec_cylinder(
            &contour,
            &Bem2dConfig {
                freq_hz: freq,
                inc_angle_rad: 0.0,
                is_tm: true,
                alpha_cfie: 0.5,
                is_closed: true,
                obs_angles_rad: obs.clone(),
            },
        )
        .expect("2D CFIE BEM cylinder solve");

        let exact_mono = mie_pec_cylinder_2d(radius, freq, PI, true);
        let exact_fwd = mie_pec_cylinder_2d(radius, freq, 0.0, true);
        // 64-panel polygonal contour approximation of circle: 2.5% tolerance including right at internal resonance.
        assert_rel_below(
            res.monostatic_echo_width_m,
            exact_mono,
            0.025,
            &format!("2D CFIE BEM monostatic echo width ({label}) vs Mie"),
        );
        assert_rel_below(
            res.echo_width_m[0],
            exact_fwd,
            0.025,
            &format!("2D CFIE BEM forward echo width ({label}) vs Mie"),
        );
    }
}

#[test]
fn wire_mom_3d_dipole_monopole_image_and_array_reciprocity() {
    let freq = 1.0e9;
    let lambda = C0 / freq;
    let length = 0.475 * lambda;
    let wire_r = 0.001 * lambda;

    // 1. Resonant half-wave dipole: R_in in [66, 78] Ohm, |X_in| < 10 Ohm, D ~ 2.15 dBi.
    let dip_cfg = wire_dipole_config(freq, length, wire_r, 30);
    let dip = solve_wire_mom(&dip_cfg).expect("3D Wire MoM dipole");
    let z_dip = dip.active_z_in[0];
    assert!(
        (66.0..=78.0).contains(&z_dip.re),
        "0.475-lambda dipole R_in = {:.2} Ohm outside [66, 78] Ohm",
        z_dip.re
    );
    assert!(
        z_dip.im.abs() < 10.0,
        "0.475-lambda dipole |X_in| = {:.2} Ohm >= 10 Ohm",
        z_dip.im.abs()
    );
    assert_abs_below(
        dip.pattern.max_directivity_dbi,
        2.15,
        0.25,
        "half-wave dipole peak directivity vs 2.15 dBi",
    );

    // 2. Quarter-wave monopole over infinite PEC ground: exact image theory Z_mono = Z_dip / 2, D_mono = D_dip + 3.01 dB.
    let mono_cfg = wire_monopole_config(freq, 0.5 * length, wire_r, 15);
    let mono = solve_wire_mom(&mono_cfg).expect("3D Wire MoM monopole");
    let z_mono = mono.active_z_in[0];
    let z_mono_ref = 0.5 * z_dip;
    let z_mono_rel_err = (z_mono - z_mono_ref).norm() / z_mono_ref.norm();
    assert!(
        z_mono_rel_err < 0.06,
        "quarter-wave monopole Z_in = {z_mono:.2} Ohm vs Z_dipole/2 = {z_mono_ref:.2} Ohm (rel err {z_mono_rel_err:.4} >= 0.06)"
    );
    assert_abs_below(
        mono.pattern.max_directivity_dbi - dip.pattern.max_directivity_dbi,
        3.0103,
        0.20,
        "monopole vs dipole image directivity doubling (+3.01 dB)",
    );

    // 3. 2-element dipole linear array: multi-port reciprocity |S12 - S21| < 1e-6 and |Z12 - Z21| < 1e-6.
    let arr_cfg = wire_linear_array_config(freq, 2, 0.5 * lambda, length, wire_r, 20, 0.25 * PI);
    let arr = solve_wire_mom(&arr_cfg).expect("3D Wire MoM 2-element array");
    let s_recip = (arr.s_matrix[0][1] - arr.s_matrix[1][0]).norm();
    let z_recip = (arr.z_port[0][1] - arr.z_port[1][0]).norm();
    assert!(s_recip < 1e-6, "array S-matrix reciprocity |S12 - S21| = {s_recip:.3e} >= 1e-6");
    assert!(z_recip < 1e-6, "array Z-matrix reciprocity |Z12 - Z21| = {z_recip:.3e} >= 1e-6");
}

#[test]
fn jones_polarization_axial_ratio_and_stokes_invariants() {
    // Pure RHCP under e^{+jwt} convention: E_theta = 1, E_phi = -j => AR = 1 (0 dB), chi = +45 deg.
    let rhcp = JonesPolarization::from_components(C64::new(1.0, 0.0), C64::new(0.0, -1.0));
    close(rhcp.axial_ratio, 1.0, 1e-12, "RHCP linear axial ratio");
    close(rhcp.axial_ratio_db, 0.0, 1e-12, "RHCP axial ratio [dB]");
    close(rhcp.ellipticity_deg, 45.0, 1e-12, "RHCP ellipticity [deg]");
    assert!(rhcp.e_lhcp.norm() < 1e-12);

    // Pure LHCP: E_theta = 1, E_phi = +j => AR = 1 (0 dB), chi = -45 deg.
    let lhcp = JonesPolarization::from_components(C64::new(1.0, 0.0), C64::new(0.0, 1.0));
    close(lhcp.axial_ratio, 1.0, 1e-12, "LHCP linear axial ratio");
    close(lhcp.axial_ratio_db, 0.0, 1e-12, "LHCP axial ratio [dB]");
    close(lhcp.ellipticity_deg, -45.0, 1e-12, "LHCP ellipticity [deg]");
    assert!(lhcp.e_rhcp.norm() < 1e-12);

    // Linear polarization: AR -> inf (> 100), chi = 0 deg.
    let lin = JonesPolarization::from_components(C64::new(1.0, 0.0), C64::new(1.0, 0.0));
    assert!(lin.axial_ratio > 100.0, "linear AR = {} <= 100", lin.axial_ratio);
    close(lin.ellipticity_deg, 0.0, 1e-12, "linear ellipticity [deg]");

    // General elliptical polarization: coherent Stokes invariant S0^2 = S1^2 + S2^2 + S3^2.
    let ell = JonesPolarization::from_components(C64::new(2.1, -0.7), C64::new(-0.4, 1.6));
    let [s0, s1, s2, s3] = ell.stokes;
    let rhs = s1 * s1 + s2 * s2 + s3 * s3;
    assert_rel_close(rhs, s0 * s0, 1e-12, "coherent Stokes identity S0^2 = S1^2 + S2^2 + S3^2");
}
