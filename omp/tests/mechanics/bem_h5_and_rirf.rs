//! Verification of Cummins radiation IRF Filon cosine-transform quadrature (< 1% forward/inverse
//! identity), pure-Rust BEMIO `.h5` export schema via `omp::hdf5::Hdf5Reader`, and end-to-end
//! HydroChrono `hydro_body` transient simulation driven by a freshly exported hemisphere BEMIO `.h5`.

use crate::common::*;
use num_complex::Complex64;
use omp::hdf5::{DType, Hdf5Reader};
use omp::hydro::bem::{BemConfig, WettedMesh, compute_hydrostatics, solve_bem};
use omp::hydro::bem_h5::{
    BemioExportOptions, compute_cummins_rirf, export_bem_to_bemio_h5_with_options, extend_damping_high_freq_tail,
    invert_cummins_rirf,
};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_H5_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempH5File(PathBuf);

impl TempH5File {
    fn new(tag: &str) -> Self {
        let id = TEST_H5_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("omp_test_{tag}_{}_{id}.h5", std::process::id()));
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempH5File {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn cummins_rirf_forward_and_inverse_cosine_transform_under_1pct() {
    // 1. Exact closed-form Fourier cosine transform pair (non-zero starting frequency tests B(0) = 0 extension):
    //      B(w) = C * w^2 * exp(-a * w)
    //      K(t) = (2/pi) * int_0^inf B(w) cos(w*t) dw = (4*C/pi) * (a^3 - 3*a*t^2) / (a^2 + t^2)^3
    let a = 0.75_f64;
    let c = 4.2e4_f64;
    let omegas: Vec<f64> = (1..=400).map(|k| k as f64 * 0.05).collect(); // [0.05 .. 20.0] rad/s
    let b_analytic: Vec<[[f64; 6]; 6]> = omegas
        .iter()
        .map(|&w| {
            let mut m = [[0.0_f64; 6]; 6];
            m[2][2] = c * w * w * (-a * w).exp();
            m
        })
        .collect();
    let times: Vec<f64> = (0..=1600).map(|k| k as f64 * 0.025).collect(); // [0 .. 40] s

    let rirf = compute_cummins_rirf(&omegas, &b_analytic, &times).expect("forward analytical RIRF");
    let mut k_err_sq = 0.0_f64;
    let mut k_ref_sq = 0.0_f64;
    for (ti, &t) in times.iter().enumerate() {
        let denom = (a * a + t * t).powi(3);
        let k_exact = (4.0 * c / PI) * (a.powi(3) - 3.0 * a * t * t) / denom;
        let d = rirf[ti][2][2] - k_exact;
        k_err_sq += d * d;
        k_ref_sq += k_exact * k_exact;
    }
    let rel_forward_analytic = (k_err_sq / k_ref_sq).sqrt();
    assert!(rel_forward_analytic < 1e-3, "analytical RIRF forward L2 error {rel_forward_analytic:.4e} >= 1e-3");

    let b_rec_analytic = invert_cummins_rirf(&times, &rirf, &omegas).expect("inverse analytical RIRF");
    let mut b_err_sq = 0.0_f64;
    let mut b_ref_sq = 0.0_f64;
    for (wi, b_true) in b_analytic.iter().enumerate() {
        let d = b_rec_analytic[wi][2][2] - b_true[2][2];
        b_err_sq += d * d;
        b_ref_sq += b_true[2][2] * b_true[2][2];
    }
    let rel_inverse_analytic = (b_err_sq / b_ref_sq).sqrt();
    assert!(rel_inverse_analytic < 5e-3, "analytical RIRF inverse L2 error {rel_inverse_analytic:.4e} >= 5e-3");

    // 2. Physical 3D Panel BEM sweep on a floating R = 5 m hemisphere within the quadrature-valid
    //    band (omega <= 5.6 rad/s, nu*d_max <= 32), completed with a smooth C1 omega^-4 high-frequency
    //    decay tail and integrated over T_max = 300 s to resolve both surge and heave RIRF tails.
    let hemi = WettedMesh::hemisphere(5.0, 8, 16);
    let bem_omegas: Vec<f64> = (1..=56).map(|k| k as f64 * 0.1).collect(); // 0.1 .. 5.6 rad/s
    let bem_res = solve_bem(
        &hemi,
        &BemConfig {
            rho: 1025.0,
            g: 9.80665,
            free_surface: true,
            ref_point: [0.0, 0.0, 0.0],
            omegas: bem_omegas.clone(),
            ..Default::default()
        },
    );
    let b_bem: Vec<[[f64; 6]; 6]> = bem_res.points.iter().map(|p| p.damping).collect();
    let (omegas_ext, b_ext) = extend_damping_high_freq_tail(&bem_omegas, &b_bem, 18.0, 80).expect("high-freq tail");
    let times_bem: Vec<f64> = (0..=6000).map(|k| k as f64 * 0.05).collect(); // [0 .. 300] s
    let rirf_bem = compute_cummins_rirf(&omegas_ext, &b_ext, &times_bem).expect("hemisphere BEM forward RIRF");
    assert!(
        rirf_bem[0][2][2] > 0.0 && rirf_bem[0][0][0] > 0.0,
        "initial RIRF K(0) must be strictly positive for heave and surge"
    );

    let b_bem_rec = invert_cummins_rirf(&times_bem, &rirf_bem, &bem_omegas).expect("hemisphere BEM inverse RIRF");
    for &(dof, label) in &[(0usize, "surge B11"), (2usize, "heave B33")] {
        let mut e2 = 0.0_f64;
        let mut r2 = 0.0_f64;
        for (wi, b_m) in b_bem.iter().enumerate() {
            let diff = b_bem_rec[wi][dof][dof] - b_m[dof][dof];
            e2 += diff * diff;
            r2 += b_m[dof][dof] * b_m[dof][dof];
        }
        let rel_l2 = (e2 / r2).sqrt();
        assert!(rel_l2 < 0.01, "hemisphere {label} cosine-transform round-trip L2 error {rel_l2:.4e} >= 1%");
    }
}

#[test]
fn bemio_h5_exporter_schema_and_hdf5_reader_verification() {
    let radius = 5.0;
    let rho = 1025.0;
    let g = 9.80665;
    let cg = [0.0, 0.0, -2.0];
    let hemi = WettedMesh::hemisphere(radius, 8, 16);
    let hydro = compute_hydrostatics(&hemi, cg, rho, g);

    let mut omegas: Vec<f64> = (1..=20).map(|k| k as f64 * 0.15).collect();
    omegas.push(f64::INFINITY);
    let n_finite = omegas.len() - 1;

    let bem_res = solve_bem(
        &hemi,
        &BemConfig { rho, g, free_surface: true, ref_point: cg, wave_heading_rad: 0.0, omegas, ..Default::default() },
    );

    let tmp = TempH5File::new("bemio_schema");
    let opts = BemioExportOptions {
        cg: Some(cg),
        rirf_t_end: 25.0,
        rirf_dt: 0.025,
        exc_irf_t_end: 20.0,
        exc_irf_dt: 0.05,
        ..Default::default()
    };
    let summary =
        export_bem_to_bemio_h5_with_options(&hemi, &bem_res, &hydro, tmp.path(), &opts).expect("export BEMIO h5");
    assert_eq!(summary.n_freqs, n_finite);
    assert_abs_below(summary.rho, rho, 1e-9, "summary.rho vs rho");
    assert_abs_below(summary.g, g, 1e-9, "summary.g vs g");

    let raw = std::fs::read(tmp.path()).expect("read generated h5 bytes");
    assert!(omp::hdf5::is_hdf5_bytes(&raw), "output lacks HDF5 signature");
    let reader = Hdf5Reader::open(&raw).expect("open HDF5Reader on generated BEMIO file");

    // Simulation parameters
    assert_eq!(reader.read_f64_vec("/simulation_parameters/rho").unwrap(), vec![rho]);
    assert_abs_below(
        reader.read_f64_vec("/simulation_parameters/g").unwrap()[0],
        g,
        1e-13,
        "gravity read from the file",
    );
    assert_eq!(reader.read_f64_vec("/simulation_parameters/wave_dir").unwrap(), vec![0.0]);
    let (wd_dtype, _, wd_bytes, _) = reader.read_dataset_raw("/simulation_parameters/water_depth").unwrap();
    assert!(matches!(wd_dtype, DType::FixedStr { .. }));
    let wd_str = std::str::from_utf8(&wd_bytes).unwrap().trim_end_matches('\0');
    assert_eq!(wd_str, "infinite");

    let w_vec = reader.read_f64_vec("/simulation_parameters/w").unwrap();
    let t_vec = reader.read_f64_vec("/simulation_parameters/T").unwrap();
    assert_eq!(w_vec.len(), n_finite);
    assert_eq!(t_vec.len(), n_finite);
    for (&w, &p) in w_vec.iter().zip(t_vec.iter()) {
        assert_abs_below(w * p, 2.0 * PI, 1e-12, "w * p vs 2π");
    }

    // Body properties
    assert_eq!(reader.read_f64_vec("/body1/properties/disp_vol").unwrap(), vec![hydro.displaced_volume]);
    assert_eq!(reader.read_f64_vec("/body1/properties/cg").unwrap(), cg.to_vec());
    assert_eq!(reader.read_f64_vec("/body1/properties/cb").unwrap(), hydro.center_of_buoyancy.to_vec());
    assert_eq!(reader.read_f64_vec("/body1/properties/dof").unwrap(), vec![6.0]);

    // Hydrostatic stiffness C / (rho * g)
    let (_, c_dims, _, _) = reader.read_dataset_raw("/body1/hydro_coeffs/linear_restoring_stiffness").unwrap();
    assert_eq!(c_dims, vec![6, 6]);
    let c_hs = reader.read_f64_vec("/body1/hydro_coeffs/linear_restoring_stiffness").unwrap();
    let c33_dim = c_hs[2 * 6 + 2] * rho * g;
    assert_rel_below(c33_dim, hydro.c33, 1e-12, "dimensional c33 vs hydro.c33");

    // Infinite-frequency and finite-frequency added mass A / rho & radiation damping B / rho
    let (_, ainf_dims, _, _) = reader.read_dataset_raw("/body1/hydro_coeffs/added_mass/inf_freq").unwrap();
    assert_eq!(ainf_dims, vec![6, 6]);
    let a_inf = reader.read_f64_vec("/body1/hydro_coeffs/added_mass/inf_freq").unwrap();
    let a33_inf_expected = bem_res.points.last().unwrap().added_mass[2][2] / rho;
    assert_abs_below(a_inf[2 * 6 + 2], a33_inf_expected, 1e-12, "a_inf[2 * 6 + 2] vs a33_inf_expected");
    // Analytic infinite-frequency hemisphere heave added mass ratio A33(inf) / (rho * V) = 0.5
    let a33_ratio = a_inf[2 * 6 + 2] / hydro.displaced_volume;
    assert_abs_below(a33_ratio, 0.5, 0.04, "A33_inf/(rho*V) vs Hulme 0.5");

    let (_, aall_dims, _, _) = reader.read_dataset_raw("/body1/hydro_coeffs/added_mass/all").unwrap();
    assert_eq!(aall_dims, vec![6, 6, n_finite as u64]);
    let a_all = reader.read_f64_vec("/body1/hydro_coeffs/added_mass/all").unwrap();
    assert_abs_below(
        a_all[(2 * 6 + 2) * n_finite],
        bem_res.points[0].added_mass[2][2] / rho,
        1e-12,
        "a_all[(2 * 6 + 2) * n_finite] vs bem_res.points[0].added_mass[2][2] / rho",
    );

    let (_, ball_dims, _, _) = reader.read_dataset_raw("/body1/hydro_coeffs/radiation_damping/all").unwrap();
    assert_eq!(ball_dims, vec![6, 6, n_finite as u64]);

    let rirf_t = reader.read_f64_vec("/body1/hydro_coeffs/radiation_damping/impulse_response_fun/t").unwrap();
    assert_eq!(rirf_t.len(), summary.n_rirf_times);
    let (_, k_dims, _, _) =
        reader.read_dataset_raw("/body1/hydro_coeffs/radiation_damping/impulse_response_fun/K").unwrap();
    assert_eq!(k_dims, vec![6, 6, summary.n_rirf_times as u64]);

    // Excitation mag / phase / re / im + IRF
    let (_, mag_dims, _, _) = reader.read_dataset_raw("/body1/hydro_coeffs/excitation/mag").unwrap();
    assert_eq!(mag_dims, vec![6, 1, n_finite as u64]);
    let exc_mag = reader.read_f64_vec("/body1/hydro_coeffs/excitation/mag").unwrap();
    let exc_phase = reader.read_f64_vec("/body1/hydro_coeffs/excitation/phase").unwrap();
    let exc_re = reader.read_f64_vec("/body1/hydro_coeffs/excitation/re").unwrap();
    let exc_im = reader.read_f64_vec("/body1/hydro_coeffs/excitation/im").unwrap();
    for wi in 0..n_finite {
        let idx = 2 * n_finite + wi; // heave DOF 2
        let z_expected = bem_res.points[wi].excitation_haskind[2] / (rho * g);
        let z_got = Complex64::new(exc_re[idx], exc_im[idx]);
        assert!((z_got - z_expected).norm() < 1e-12);
        assert_abs_below(exc_mag[idx], z_expected.norm(), 1e-12, "exc_mag[idx] vs z_expected.norm()");
        assert_abs_below(exc_phase[idx], z_expected.arg(), 1e-12, "exc_phase[idx] vs z_expected.arg()");
    }

    let (_, firf_dims, _, _) =
        reader.read_dataset_raw("/body1/hydro_coeffs/excitation/impulse_response_fun/f").unwrap();
    assert_eq!(firf_dims, vec![6, 1, summary.n_exc_times as u64]);
    let exc_irf = reader.read_f64_vec("/body1/hydro_coeffs/excitation/impulse_response_fun/f").unwrap();
    assert!(exc_irf.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn exported_hemisphere_bemio_h5_simulates_end_to_end_in_hydro_body_tdpf() {
    if !crate::common::require_or_skip("OMP_REQUIRE_TDPF", omp::chrono::tdpf_available(), "Chrono::FSI-TDPF") {
        return;
    }

    let radius = 5.0;
    let rho = 1000.0;
    let g = 9.80665;
    let cg = [0.0, 0.0, -2.0];
    let hemi = WettedMesh::hemisphere(radius, 8, 16);
    let hydro = compute_hydrostatics(&hemi, cg, rho, g);

    // Dense spectrum covering the T = 5 s wave (omega = 1.2566 rad/s) plus radiation roll-off + A_inf.
    let mut omegas: Vec<f64> = (1..=36).map(|k| k as f64 * 0.15).collect(); // 0.15 .. 5.4 rad/s
    omegas.push(f64::INFINITY);

    let bem_res = solve_bem(
        &hemi,
        &BemConfig { rho, g, free_surface: true, ref_point: cg, wave_heading_rad: 0.0, omegas, ..Default::default() },
    );

    let tmp = TempH5File::new("hemi_tdpf_e2e");
    let opts = BemioExportOptions {
        cg: Some(cg),
        rirf_t_end: 25.0,
        rirf_dt: 0.025,
        exc_irf_t_end: 25.0,
        exc_irf_dt: 0.05,
        ..Default::default()
    };
    export_bem_to_bemio_h5_with_options(&hemi, &bem_res, &hydro, tmp.path(), &opts)
        .expect("export hemisphere BEMIO h5 for TDPF");

    let mut bld = B::new("Exported Hemisphere TDPF", "");
    let gnd = bld.add("ground", "SeaBed", 0.0, 0.0, &[]);
    let sphere = bld.add(
        "body",
        "Sphere",
        100.0,
        0.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(hydro.displaced_mass)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(2.618e6, 2.618e6, 2.618e6)),
            ("pos", v3(0.0, 0.0, cg[2])),
        ],
    );
    bld.set_geom(sphere, sphere_asset("Sphere", [0.0, 0.0, 2.0], radius));
    let guide = bld.add("prismatic", "HeaveGuide", 100.0, 100.0, &[("axis", v3(0.0, 0.0, 1.0))]);
    let pto = bld.add(
        "tsda",
        "PowerTakeOff",
        100.0,
        200.0,
        &[("pa", v3(0.0, 0.0, -5.0)), ("pb", v3(0.0, 0.0, cg[2])), ("k", n(0.0)), ("c", n(1.0e5)), ("l0", n(3.0))],
    );
    let h5_str = tmp.path().to_string_lossy().into_owned();
    let hydro_comp = bld.add(
        "hydro_body",
        "Waves",
        220.0,
        0.0,
        &[
            ("h5", Value::Text(h5_str)),
            ("hydro_name", Value::Text("body1".into())),
            ("wave", ch("Regular (Airy)")),
            ("height", n(5.0)),
            ("period", n(5.0)),
            ("direction", n(0.0)),
            ("ramp", n(10.0)),
        ],
    );
    bld.con(guide, "A", sphere, "frame");
    bld.con(guide, "B", gnd, "frame");
    bld.con(pto, "A", gnd, "frame");
    bld.con(pto, "B", sphere, "frame");
    bld.con(hydro_comp, "body", sphere, "frame");

    let mut proj = bld.p;
    proj.study.kind = StudyKind::Transient;
    proj.study.t_end = 35.0;
    proj.study.dt = 0.01;
    proj.study.out_dt = 0.05;

    let res = run(&proj, 0);
    let t = &res.time;
    let eta = channel(&res, "Waves", "wave elevation");
    let heave = channel(&res, "Waves", "heave");
    let fz = channel(&res, "Waves", "hydro force z");

    let late_eta: Vec<f64> = t.iter().zip(&eta).filter(|(ti, _)| **ti > 20.0).map(|(_, v)| *v).collect();
    let wave_amp = late_eta.iter().fold(0.0_f64, |a, &e| a.max(e.abs()));
    assert_abs_below(wave_amp, 2.5, 0.08, "regular wave elevation amplitude");
    let p_wave = period(t, &eta, 20.0);
    assert_abs_below(p_wave, 5.0, 0.1, "regular wave period");

    let p_heave = period(t, &heave, 20.0);
    assert_abs_below(p_heave, 5.0, 0.2, "heave period vs 5.0 s on BEM-exported BEMIO h5");
    let late_heave_amp =
        t.iter().zip(&heave).filter(|(ti, _)| **ti > 20.0).map(|(_, v)| v.abs()).fold(0.0_f64, f64::max);
    // Closed-form heave response of the body to the regular wave: single-degree-of-freedom frequency-domain balance
    //   xi = A F3(w) / (C33 + k_pto - w^2 (m + A33(w)) + i w (B33(w) + c_pto)),
    // with the BEM coefficients solved at the wave frequency itself (no interpolation), the body mass equal to the
    // displaced mass, hydrostatic stiffness C33 = rho g A_wp, the vertical power-take-off damper c_pto = 1e5 N s/m
    // and the wave amplitude 2.5 m. Measured +0.67 %, so 1.5 % (2.2 times) covers the remainder of the start-up
    // transient (ramp 10 s, decay rate (B33 + c_pto) / (2 (m + A33)) = 0.1-0.15 1/s) and the 0.05 s output sampling.
    let w_wave = 2.0 * PI / 5.0;
    let bem_w = solve_bem(
        &hemi,
        &BemConfig {
            rho,
            g,
            free_surface: true,
            ref_point: cg,
            wave_heading_rad: 0.0,
            omegas: vec![w_wave],
            ..Default::default()
        },
    );
    let pt = &bem_w.points[0];
    let (a33, b33, f3) = (pt.added_mass[2][2], pt.damping[2][2], pt.excitation_haskind[2]);
    let den = Complex64::new(hydro.c33 - w_wave * w_wave * (hydro.displaced_mass + a33), w_wave * (b33 + 1.0e5));
    let rao_amp = 2.5 * f3.norm() / den.norm();
    crate::common::measure("heave_amp", late_heave_amp, rao_amp);
    crate::common::measure("a33_over_m", a33 / hydro.displaced_mass, f64::NAN);
    crate::common::measure("b33", b33, f64::NAN);
    assert_rel_close(late_heave_amp, rao_amp, 0.015, "steady heave amplitude vs closed-form RAO from the BEM coefficients");
    assert!(late_heave_amp > 0.5 && late_heave_amp < 5.0, "unphysical steady heave amplitude {late_heave_amp} m");
    assert!(fz.iter().any(|&f| f.abs() > 1e5), "hydrodynamic heave force must be active");
}
