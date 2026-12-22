//! Verification of live Chrono thermo-elastic `fe_solid` -> STOP optical ray-tracing bridge:
//! 1. Analytical parabolic displacement field projected from scattered/curved/stacked 3D FE nodes
//!    onto `FeSagGrid`, recovering exact OSA/ANSI Zernike defocus `Z_4` and focal shift `< 1e-4`.
//! 2. End-to-end `lidar_telescope_stop_athermalization` thermo-elastic FE run -> `evaluate_stop_from_fe_result`
//!    verifying thermal/FE optical performance degradation and active refocusing recovery.

use crate::common::*;
use omp::assemble::{NodeSrc, Visual};
use omp::optics::fe_bridge::{
    FeSurfaceFrame, StopFeOptions, evaluate_stop_from_fe_result, evaluate_stop_from_fe_result_with_options,
    extract_part_nodes_and_displacements, extract_surface_sag_grid_from_fe,
};
use omp::optics::raytrace::{OpticalMaterial, OpticalSurface, OpticalSystem, SurfaceInteraction, SurfaceShape};
use omp::optics::zernike::ZernikeConvention;
use omp::run::Snapshot;
use std::sync::Arc;

#[test]
fn parabolic_fe_projection_recovers_exact_z4_defocus_and_focal_shift() {
    // Frame-invariance test on a 3D stacked face rotated into an oblique 3D frame:
    // optical surface face sits at w = 0 while interior nodes behind w = -0.008 m carry zero displacement.
    // TPS + Poly2 must isolate the front optical face cleanly and recover exact quadratic + tilt sag.
    let n_hat = [0.24_f64, -0.18, 0.9539392014169457]; // unit vector
    let u_seed = [0.95_f64, 0.20, -0.20];
    let u_dot_n = u_seed[0] * n_hat[0] + u_seed[1] * n_hat[1] + u_seed[2] * n_hat[2];
    let u_raw = [u_seed[0] - u_dot_n * n_hat[0], u_seed[1] - u_dot_n * n_hat[1], u_seed[2] - u_dot_n * n_hat[2]];
    let u_norm = (u_raw[0] * u_raw[0] + u_raw[1] * u_raw[1] + u_raw[2] * u_raw[2]).sqrt();
    let u_hat = [u_raw[0] / u_norm, u_raw[1] / u_norm, u_raw[2] / u_norm];
    let v_hat = [
        n_hat[1] * u_hat[2] - n_hat[2] * u_hat[1],
        n_hat[2] * u_hat[0] - n_hat[0] * u_hat[2],
        n_hat[0] * u_hat[1] - n_hat[1] * u_hat[0],
    ];
    let origin = [0.12_f64, -0.05, 0.34];
    let r_ap = 0.015_f64;
    let a0 = 1.2e-5_f64;
    let tu = 3.5e-4_f64;
    let tv = -2.0e-4_f64;
    let a2 = 5.0e-4_f64; // m^-1 quadratic curvature perturbation

    let mut nodes = Vec::new();
    let mut disps = Vec::new();
    for j in 0..7 {
        let v = -r_ap * 1.15 + 2.3 * r_ap * (j as f64) / 6.0;
        for i in 0..7 {
            let u = -r_ap * 1.15 + 2.3 * r_ap * (i as f64) / 6.0;
            let p_front = [
                origin[0] + u * u_hat[0] + v * v_hat[0],
                origin[1] + u * u_hat[1] + v * v_hat[1],
                origin[2] + u * u_hat[2] + v * v_hat[2],
            ];
            let un = a0 + tu * u + tv * v + a2 * (u * u + v * v);
            nodes.push(p_front);
            disps.push([un * n_hat[0], un * n_hat[1], un * n_hat[2]]);

            let w_back = -0.008;
            nodes.push([
                p_front[0] + w_back * n_hat[0],
                p_front[1] + w_back * n_hat[1],
                p_front[2] + w_back * n_hat[2],
            ]);
            disps.push([0.0, 0.0, 0.0]);
        }
    }

    let grid = extract_surface_sag_grid_from_fe(&nodes, &disps, origin, n_hat, u_hat, v_hat, r_ap, 65)
        .expect("3D stacked rotated FE surface extraction");
    // At FeSagGrid vertices, TPS + Poly2 reproduces the oblique quadratic field to ~1e-13 m;
    // at arbitrary off-grid points, FeSagGrid bilinear evaluation has exact theoretical error <= 0.5*a2*h^2.
    let step = (2.0 * r_ap) / (grid.nx - 1) as f64;
    for j in 0..grid.ny {
        let v = -r_ap + step * j as f64;
        for i in 0..grid.nx {
            let u = -r_ap + step * i as f64;
            let exact = a0 + tu * u + tv * v + a2 * (u * u + v * v);
            let got = grid.dz[j * grid.nx + i];
            assert!((got - exact).abs() < 1e-13, "TPS+Poly2 vertex sag error at ({u}, {v}): got {got}, exact {exact}");
        }
    }
    let bilinear_bound = 0.5 * a2 * step * step + 1e-13;
    for &(u, v) in &[(0.0, 0.0), (0.007, -0.005), (-0.011, 0.008), (0.014, 0.0)] {
        let exact = a0 + tu * u + tv * v + a2 * (u * u + v * v);
        let (got, _, _) = grid.eval_with_grad(u, v);
        assert!(
            (got - exact).abs() <= bilinear_bound,
            "FeSagGrid bilinear sag error at ({u}, {v}): got {got}, exact {exact}, bound {bilinear_bound}"
        );
    }

    // Parabolic mirror f = 1.0 m (R = -2.0 m, conic = -1) with axisymmetric parabolic FE sag u_z = a2 * r^2.
    let f_nom = 1.0_f64;
    let r_mirror = -2.0 * f_nom;
    let lam = 632.8e-9_f64;
    let mirror_sys = OpticalSystem::new(
        OpticalMaterial::Vacuum,
        vec![
            // Place Stop 5 mm upstream of the concave parabolic mirror vertex (sag z(r) = -r^2/(4f) < 0)
            // so all forward (+z) pupil rays intersect the mirror at t > 0; on-axis collimated wavefront
            // Z4 and focal shift are invariant to axial stop position.
            OpticalSurface::aperture_stop("Stop", -0.005, r_ap),
            OpticalSurface {
                name: "ParabolicMirror".into(),
                z_vertex: 0.0,
                semi_diameter: 0.020,
                shape: SurfaceShape::ConicAsphere { curvature: 1.0 / r_mirror, conic: -1.0, a4: 0.0, a6: 0.0, a8: 0.0 },
                interaction: SurfaceInteraction::Reflect,
                material_after: OpticalMaterial::Vacuum,
                cte: 0.0,
            },
            OpticalSurface::image_plane("Image", -f_nom, 0.010),
        ],
    );

    let mut ref_nodes_f32 = Vec::new();
    let mut def_nodes_f32 = Vec::new();
    let mut node_ids = Vec::new();
    let mut idx = 0i32;
    for j in 0..9 {
        let y = -0.020 + 0.040 * (j as f64) / 8.0;
        for i in 0..9 {
            let x = -0.020 + 0.040 * (i as f64) / 8.0;
            let z0 = -(x * x + y * y) / (4.0 * f_nom);
            let dz = a2 * (x * x + y * y);
            ref_nodes_f32.push([x as f32, y as f32, z0 as f32]);
            def_nodes_f32.push([x as f32, y as f32, (z0 + dz) as f32]);
            node_ids.push(idx);
            idx += 1;
        }
    }

    let fake_case = CaseResult {
        case: 0,
        case_name: "AnalyticParabolicMirrorFE".into(),
        kind: StudyKind::Static,
        channels: vec![],
        time: vec![0.0, 1.0],
        data: vec![],
        frames: vec![
            Snapshot { t: 0.0, nodes: ref_nodes_f32, ..Default::default() },
            Snapshot { t: 1.0, nodes: def_nodes_f32, ..Default::default() },
        ],
        modes: vec![],
        spectra: vec![],
        visuals: vec![Visual::Mesh {
            comp: 0,
            src: NodeSrc::Global,
            nodes: Arc::new(node_ids),
            tris: Arc::new(vec![]),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(vec![]),
            color: [180, 180, 200],
            name: "PrimaryMirror".into(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        }],
        arrows: vec![],
        fields: vec![],
        metrics: vec![],
        size: 0.04,
        log: vec![],
        error: None,
        wall_time: 0.0,
        simulated_time: None,
        solver_wall_time: None,
        n_coords: (0, 0, 0),
        field_name: String::new(),
        harmonics: vec![],
        flow: None,
        flow_frames: vec![],
        audio: vec![],
        curves: vec![],
        pathways: vec![],
        circ: None,
        mech: None,
        therm: None,
        vehicles: vec![],
        cfd: None,
        nozzle_fields: vec![],
        pde_fields: vec![],
        mag: None,
        mag_3d: None,
        sensor_raw: vec![],
        audit: None,
        topopt: None,
        store: None,
        store_key: omp::run::StoreKey::fresh(),
        sections: Default::default(),
        stress_tensors: vec![],
        fe_volumes: vec![],
        fatigue_maps: vec![],
    };

    let mut opts = StopFeOptions::default();
    opts.wavelength_m = lam;
    opts.surface_grid_n = 129;
    opts.pupil_grid_n = 31;
    opts.zernike_convention = ZernikeConvention::OsaAnsi;
    opts.surface_frame = Some(FeSurfaceFrame {
        origin: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        u_axis: [1.0, 0.0, 0.0],
        v_axis: [0.0, 1.0, 0.0],
        aperture_radius: 0.020,
    });

    let report = evaluate_stop_from_fe_result_with_options(&fake_case, "PrimaryMirror", &mirror_sys, 1, 0.0, &opts)
        .expect("FE->STOP analytic parabolic evaluation");

    // Exact OSA/ANSI defocus: |Delta W| = 2*a2*R_ap^2*rho^2 => c_4 = +(a2 * R_ap^2) / (sqrt(3) * lambda).
    // Effective mirror curvature changes from 1/R to 1/R + 2*a2 => df = 4*f^2*a2 / (1 - 4*f*a2).
    let z4_exact = (a2 * r_ap * r_ap) / (3.0_f64.sqrt() * lam);
    let df_exact = (4.0 * f_nom * f_nom * a2) / (1.0 - 4.0 * f_nom * a2);

    let z4_rel_err = (report.deformed.defocus_z4_waves - z4_exact).abs() / z4_exact.abs();
    let df_rel_err = (report.focal_shift_m - df_exact).abs() / df_exact.abs();

    assert!(
        z4_rel_err < 1e-4,
        "Zernike Z4 rel err = {z4_rel_err:.4e} (got {} vs exact {} waves)",
        report.deformed.defocus_z4_waves,
        z4_exact
    );
    assert!(
        df_rel_err < 1e-4,
        "focal shift rel err = {df_rel_err:.4e} (got {} vs exact {} m)",
        report.focal_shift_m,
        df_exact
    );
    assert!(
        report.nominal.rms_wfe_waves < 1e-6 && report.deformed.rms_wfe_waves > 0.05,
        "expected pure parabolic FE perturbation to introduce measurable WFE"
    );
    assert!(
        report.athermalized.rms_wfe_waves < 0.01
            && report.athermalized.rms_wfe_waves < 0.06 * report.deformed.rms_wfe_waves
            && report.athermalized.strehl_psf > 0.999
            && report.athermalized.mtf_at_half_cutoff_avg > report.deformed.mtf_at_half_cutoff_avg,
        "active refocusing should cancel pure defocus completely (rms_wfe={:.4e} vs deformed={:.4e} waves, strehl={:.6}, mtf_ath={:.4} vs mtf_def={:.4})",
        report.athermalized.rms_wfe_waves,
        report.deformed.rms_wfe_waves,
        report.athermalized.strehl_psf,
        report.athermalized.mtf_at_half_cutoff_avg,
        report.deformed.mtf_at_half_cutoff_avg
    );
}

#[test]
fn lidar_telescope_stop_athermalization_live_fe_to_stop_pipeline() {
    let proj = demo_id("lidar_telescope_stop_athermalization");
    let res = run(&proj, 0);

    // Exact Descartes-Fermat aberration-free plano-convex hyperbolic N-BK7 objective singlet
    // matched to the 32 mm OpticalBarrel front cell (clear semi-diameter 12 mm, BFL = 60 mm, ~F/2.5).
    let lam = 632.8e-9_f64;
    let t_nom = 293.15_f64;
    let n_bk7 = OpticalMaterial::Bk7.refractive_index(lam, t_nom);
    let n_air = OpticalMaterial::Air.refractive_index(lam, t_nom);
    // Relative glass-to-air index required for exact Descartes-Fermat zero-spherical hyperbolic rear surface.
    let n_rel = n_bk7 / n_air;
    let d_f = 0.060_f64;
    let lens_t = 0.006_f64;
    let r_ap = 0.012_f64;

    let optical_sys = OpticalSystem::new(
        OpticalMaterial::Air,
        vec![
            OpticalSurface::aperture_stop("Stop", 0.0, r_ap),
            OpticalSurface {
                name: "FrontPlano".into(),
                z_vertex: 0.0,
                semi_diameter: 0.014,
                shape: SurfaceShape::Plane,
                interaction: SurfaceInteraction::Refract,
                material_after: OpticalMaterial::Bk7,
                cte: OpticalMaterial::Bk7.cte(),
            },
            OpticalSurface {
                name: "RearHyperbolic".into(),
                z_vertex: lens_t,
                semi_diameter: 0.014,
                shape: SurfaceShape::ConicAsphere {
                    curvature: -1.0 / (d_f * (n_rel - 1.0)),
                    conic: -n_rel * n_rel,
                    a4: 0.0,
                    a6: 0.0,
                    a8: 0.0,
                },
                interaction: SurfaceInteraction::Refract,
                material_after: OpticalMaterial::Air,
                cte: OpticalMaterial::Bk7.cte(),
            },
            OpticalSurface::image_plane("Image", lens_t + d_f, 0.015),
        ],
    );

    // Couple live Chrono Hex8 thermo-elastic OpticalBarrel front_cell deformation & temperature rise
    // onto the powered exit optical surface (surface_idx = 2, RearHyperbolic).
    let report = evaluate_stop_from_fe_result(&res, "OpticalBarrel", &optical_sys, 2, f64::NAN)
        .expect("live OpticalBarrel FE->STOP evaluation");

    let dt_fe = report.fe_surface_temp_delta_k.expect("OpticalBarrel must report thermo-elastic nodal temperatures");
    measure("dt_fe_k", dt_fe, f64::NAN);
    measure("axial_despace_m", report.axial_despace_m, f64::NAN);
    // Smoke bound (observed 22.7 K): the quantitative thermal check is the despace against alpha * int(dT_mean) dx below,
    // which uses the same nodal temperatures.
    assert!(dt_fe > 2.0, "expected OpticalBarrel front cell warming > 2 K, got {dt_fe} K");
    assert!(
        report.axial_despace_m > 2.0e-6,
        "expected positive axial thermal growth along +x barrel axis, got {} m",
        report.axial_despace_m
    );
    assert!(
        report.fe_surface_pv_sag_m > 1.0e-8,
        "expected non-zero asymmetric thermo-elastic bending sag from top bezel heat flux"
    );

    // Closed form for the coupling itself. The barrel is clamped at x = 0 and free at the front cell, so the axial
    // displacement of the front-face centre (a point on the section centroid) is the integral of the free thermal
    // strain along the axis, u_x(L) = alpha * int_0^L dT_mean(x) dx, where dT_mean(x) is the cross-section mean
    // temperature rise (Euler-Bernoulli thermo-elasticity: a transverse gradient bends the bar but leaves the
    // centroid axial displacement unchanged). dT_mean is built from the FE nodal temperatures with trapezoid weights
    // on the structured node lattice; alpha = 23.1 ppm/K is the Al 6061-T6 value of case 0. A 10x error in the
    // expansion, or a wrong sign, fails; the 0.7 % tolerance (observed +0.37 %) covers the clamp-end constraint, the
    // fit of the sag surface over the 12 mm aperture and the lattice quadrature.
    let (fe_nodes, _fe_disp, t_ref, t_cur) = extract_part_nodes_and_displacements(&res, "OpticalBarrel", None)
        .expect("OpticalBarrel nodal reference and final state");
    let (t_ref, t_cur) = (t_ref.expect("reference temperatures"), t_cur.expect("final temperatures"));
    let uniq = |axis: usize| -> Vec<f64> {
        let mut v: Vec<f64> = fe_nodes.iter().map(|p| p[axis]).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v.dedup_by(|a, b| (*a - *b).abs() < 1e-6); // snapshot nodes are f32
        v
    };
    let (xs, ys, zs) = (uniq(0), uniq(1), uniq(2));
    let trap = |c: &[f64], i: usize| -> f64 {
        let lo = if i == 0 { c[0] } else { 0.5 * (c[i - 1] + c[i]) };
        let hi = if i + 1 == c.len() { c[i] } else { 0.5 * (c[i] + c[i + 1]) };
        hi - lo
    };
    let idx = |c: &[f64], v: f64| c.iter().position(|&q| (q - v).abs() < 1e-6).expect("coordinate on lattice");
    let mut layer_sum = vec![0.0_f64; xs.len()];
    let mut layer_w = vec![0.0_f64; xs.len()];
    let mut layer_cnt = vec![0usize; xs.len()];
    for (k, p) in fe_nodes.iter().enumerate() {
        let (ix, iy, iz) = (idx(&xs, p[0]), idx(&ys, p[1]), idx(&zs, p[2]));
        let w = trap(&ys, iy) * trap(&zs, iz);
        layer_sum[ix] += w * (t_cur[k] - t_ref[k]);
        layer_w[ix] += w;
        layer_cnt[ix] += 1;
    }
    assert!(
        layer_cnt.iter().all(|&c| c == ys.len() * zs.len()),
        "OpticalBarrel nodes do not form a structured lattice ({} x {} x {}), the section mean is not defined",
        xs.len(),
        ys.len(),
        zs.len()
    );
    let dt_mean: Vec<f64> = layer_sum.iter().zip(&layer_w).map(|(s, w)| s / w).collect();
    let alpha_al = 23.1e-6_f64;
    let u_closed: f64 =
        (1..xs.len()).map(|i| 0.5 * (dt_mean[i] + dt_mean[i - 1]) * (xs[i] - xs[i - 1])).sum::<f64>() * alpha_al;
    measure("despace_vs_alpha_int_dT", report.axial_despace_m, u_closed);
    assert_rel_close(report.axial_despace_m, u_closed, 0.007, "FE axial despace vs alpha * int(dT_mean) dx");

    // The refocus search must undo the despace: the shift that restores focus has the size of the focal shift, and a
    // rigid lens translation d moves the focus by d (thin-lens, no power change), so |focal_shift| ~ |despace|
    // within the dn/dT and glass-expansion contribution of the lens temperature rise (observed -8.9 %: the index rise
    // of about 22 K shortens the focal length by f dT (dn/dT) / (n - 1) of the order of 3 um against a 35 um despace).
    // Asserted within 15 %, and with the sign of the despace.
    let focal_ratio = report.focal_shift_m / report.axial_despace_m;
    measure("focal_shift_over_despace", focal_ratio, 1.0);
    assert!(
        (focal_ratio - 1.0).abs() < 0.15,
        "focal shift {:.4e} m vs axial despace {:.4e} m (ratio {focal_ratio:.3})",
        report.focal_shift_m,
        report.axial_despace_m
    );
    // The deformed system is evaluated with the image plane left at its nominal place, so its dominant aberration is
    // the defocus equal to the focal shift f_s. Wavefront error of a defocus f_s at working F-number N:
    // W020 = f_s / (8 N^2) at the pupil edge, rms = W020 / (2 sqrt 3) (variance of rho^2 over the unit disc is 1/12),
    // in waves of 632.8 nm. The sag-surface asymmetry adds a small residual on top, which the measured deviation shows.
    let n_work = report.nominal.trace.f_number.expect("working F-number of the nominal trace");
    let wfe_closed = report.focal_shift_m.abs() / (8.0 * n_work * n_work)
        / (2.0 * 3.0_f64.sqrt())
        / 632.8e-9;
    measure("wfe_def_vs_defocus_closed", report.deformed.rms_wfe_waves, wfe_closed);
    // Observed -7.9 % (the ray-traced rms is evaluated at the best Zernike fit of the whole pupil, the closed form
    // is the pure paraxial defocus); asserted within 15 %.
    assert_rel_close(report.deformed.rms_wfe_waves, wfe_closed, 0.15, "deformed rms WFE vs defocus closed form");

    assert!(
        report.nominal.rms_wfe_waves < 1e-3 && report.nominal.strehl_psf > 0.99,
        "nominal hyperbolic singlet should be diffraction-limited (wfe={}, strehl={})",
        report.nominal.rms_wfe_waves,
        report.nominal.strehl_psf
    );
    assert!(
        report.deformed.rms_wfe_waves > 5.0 * report.nominal.rms_wfe_waves && report.deformed.rms_wfe_waves > 0.05,
        "thermo-elastic FE despace + dn/dT should degrade WFE significantly (got {} waves)",
        report.deformed.rms_wfe_waves
    );
    assert!(
        report.deformed.strehl_psf < report.nominal.strehl_psf - 0.02,
        "Strehl ratio should drop under thermal/FE loading (nom={}, def={})",
        report.nominal.strehl_psf,
        report.deformed.strehl_psf
    );
    assert!(
        report.athermalized.rms_wfe_waves < report.deformed.rms_wfe_waves * 0.5,
        "active refocusing should cut FE+thermal WFE by >2x (def={}, ath={})",
        report.deformed.rms_wfe_waves,
        report.athermalized.rms_wfe_waves
    );
    assert!(
        report.athermalized.strehl_psf > report.deformed.strehl_psf,
        "active refocusing must improve PSF Strehl (def={}, ath={})",
        report.deformed.strehl_psf,
        report.athermalized.strehl_psf
    );
    assert!(
        report.athermalized.mtf_at_half_cutoff_avg > report.deformed.mtf_at_half_cutoff_avg,
        "active refocusing must recover half-cutoff MTF (def={}, ath={})",
        report.deformed.mtf_at_half_cutoff_avg,
        report.athermalized.mtf_at_half_cutoff_avg
    );
}
