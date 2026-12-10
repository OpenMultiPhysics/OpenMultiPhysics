//! Verification of `omp::cfd::pd_flutter`:
//! 1. Conjugate cycloidal Roots rotor & orbiting involute scroll IBM geometry: gap-free meshing,
//!    prescribed flank clearance preservation, 3D extruded volume vs 2D polygon area * depth,
//!    and IBM marker total surface area conservation (`fsi::Markers`).
//! 2. Flood-fill chamber `p-V` indicator diagram extraction from LBM [`FieldFrame`] snapshots
//!    against exact Roots external compression work $(p_2 - p_1) V_p$ and isentropic polytropic
//!    internal compression work $\frac{\gamma}{\gamma - 1} p_1 V_1 [(p_2/p_1)^{(\gamma-1)/\gamma} - 1]$.
//! 3. Aero-elastic flutter damping ratio extraction (`LogDecrement` and `HilbertEnvelope`) on
//!    offset modal/wing deflection series and interpolated critical flutter airspeed $U_f$.

use crate::common::rel;
use omp::cfd::geom;
use omp::cfd::pd_flutter::*;
use omp::cfd::viz::FieldFrame;
use std::f64::consts::PI;

#[test]
fn roots_and_scroll_ibm_geometry_volume_and_clearance() {
    let roots = RootsLobeConfig {
        z_lobes: 3,
        pitch_radius_m: 0.05,
        depth_m: 0.08,
        clearance_m: 0.001,
    };
    let poly = roots_lobe_polygon(&roots, 24).unwrap();
    let (area_2d, perim) = geom::poly_area_perimeter(&poly);
    let mesh = roots_lobe_mesh(&roots, 24).unwrap();
    let (vol_3d, _) = geom::volume_centroid(&mesh);
    assert!(
        rel(vol_3d, area_2d * roots.depth_m) < 1e-10,
        "3D mesh volume {vol_3d} vs extruded area {}",
        area_2d * roots.depth_m
    );

    let mk2 = roots_lobe_markers_2d(&roots, 24, 0.002).unwrap();
    let len_sum: f64 = mk2.area.iter().sum();
    assert!(rel(len_sum, perim) < 1e-10, "marker perimeter {len_sum} vs {perim}");

    let mk3 = roots_lobe_markers_3d(&roots, 24, 0.005).unwrap();
    let area_sum: f64 = mk3.area.iter().sum();
    assert!(
        rel(area_sum, geom::area(&mesh)) < 1e-10,
        "3D marker area {area_sum} vs mesh area {}",
        geom::area(&mesh)
    );

    // Check conjugate clearance around a full 360° revolution
    for k in 0..16 {
        let t = (k as f64) / 16.0;
        let (pa, pb) = roots_paired_kinematics(&roots, 2.0 * PI, t, 0.25, 0.0);
        let gap = poly_min_distance_2d(&transform_poly_2d(&poly, &pa), &transform_poly_2d(&poly, &pb));
        assert!(
            (0.0008..=0.0011).contains(&gap),
            "Roots clearance {gap} out of bounds at step {k}"
        );
    }

    // Orbiting involute scroll wrap conjugation + 3D mesh volume check
    let scroll = OrbitingScrollConfig {
        base_radius_m: 0.005,
        wall_thickness_m: 0.004,
        n_turns: 2.25,
        start_angle_rad: 0.5 * PI,
        depth_m: 0.025,
        clearance_m: 0.0004,
    };
    let spoly = scroll_vane_polygon(&scroll, 120).unwrap();
    let (s_area, _) = geom::poly_area_perimeter(&spoly);
    let smesh = scroll_vane_mesh(&scroll, 120).unwrap();
    let (s_vol, _) = geom::volume_centroid(&smesh);
    assert!(
        rel(s_vol, s_area * scroll.depth_m) < 1e-6,
        "scroll 3D volume {s_vol} vs {}",
        s_area * scroll.depth_m
    );
    let smk3 = scroll_markers_3d(&scroll, 120, 0.003).unwrap();
    assert!(rel(smk3.area.iter().sum::<f64>(), geom::area(&smesh)) < 1e-10);

    for k in 0..12 {
        let t = (k as f64) / 12.0;
        let (pf, po) = scroll_kinematics(&scroll, 2.0 * PI, t, 0.0, 0.0);
        let gap = poly_min_distance_2d(&transform_poly_2d(&spoly, &pf), &transform_poly_2d(&spoly, &po));
        assert!(
            (0.00038..=0.00042).contains(&gap),
            "scroll flank clearance {gap} out of bounds at step {k}"
        );
    }
}

#[test]
fn flood_fill_pocket_pv_roots_and_polytropic_fieldframe() {
    let (w, h) = (80, 64);
    let dx = 1.0e-3;
    let depth = 0.04;
    let p_ref = 100_000.0;
    let gamma = 1.4;
    let p1 = 100_000.0;
    let p2 = 220_000.0;
    let ix0 = 16usize;
    let ix1 = 64usize; // 48 columns
    let iy_bot = 8usize;
    let iy_top_max = 56usize; // 48 fluid rows max
    let v_max_cells = (ix1 - ix0) * (iy_top_max - iy_bot);
    let v_min_cells = (ix1 - ix0) * 20;
    let cell_vol = dx * dx * depth;
    let v_max = v_max_cells as f64 * cell_vol;
    let v_min = v_min_cells as f64 * cell_vol;

    // 1. Closed polytropic compressor loop simulated via FieldFrame conversion
    let n_pts = 48;
    let mut frames_poly = Vec::new();
    let v_cr_rat = (p2 / p1 as f64).powf(1.0 / gamma);
    let mut cycle_pv = Vec::new();
    // 4 segments: expansion/re-expansion (v_min..v_exp at p), suction (v_exp..v_max at p1), compression (p1 (V1/V)^gamma to p2), discharge (v_c..v_min at p2)
    let v_c = v_max / v_cr_rat; // volume when pressure hits p2 along compression
    for s in 0..16 {
        let f = (s as f64) / 16.0;
        cycle_pv.push((v_min + f * (v_max - v_min), p1));
    }
    for s in 0..16 {
        let f = (s as f64) / 16.0;
        let v = v_max - f * (v_max - v_c);
        let p = p1 * (v_max / v).powf(gamma);
        cycle_pv.push((v, p));
    }
    for s in 0..=16 {
        let f = (s as f64) / 16.0;
        cycle_pv.push((v_c - f * (v_c - v_min), p2));
    }
    let _ = n_pts;

    let mut snaps = Vec::new();
    for (idx, &(v_target, p_target)) in cycle_pv.iter().enumerate() {
        let nrows = ((v_target / ((ix1 - ix0) as f64 * cell_vol)).round() as usize).clamp(4, iy_top_max - iy_bot);
        let mut solid = vec![0_u8; w * h];
        let mut p_gauge = vec![0.0_f32; w * h];
        for iy in 0..h {
            for ix in 0..w {
                let wall = ix < ix0 || ix >= ix1 || iy < iy_bot || iy >= iy_bot + nrows;
                let c = iy * w + ix;
                if wall {
                    solid[c] = 255;
                } else {
                    p_gauge[c] = (p_target - p_ref) as f32;
                }
            }
        }
        let mut ff = FieldFrame::default();
        ff.t = idx as f64 * 0.001;
        ff.w = w;
        ff.h = h;
        ff.p = p_gauge;
        ff.solid = solid;
        frames_poly.push(ff);
        snaps.push(PocketSnapshot::from_field_frame(
            frames_poly.last().unwrap(),
            [w as f64 * dx, h as f64 * dx],
            depth,
            p_ref,
            127,
        ));
    }
    let diag = extract_indicator_diagram(&snaps, None, true).unwrap();
    // Analytic polytropic cycle work with clearance v_min -> W_poly(V_max) - W_rect(v_min) adjusted:
    // Exact work of path (v_min->v_max @ p1, v_max->v_c @ p*V^g=const, v_c->v_min @ p2):
    let w_exact = ideal_polytropic_pv_work_j(v_max, p1, p2, gamma) - (p2 - p1) * v_min;
    assert!(
        rel(diag.indicated_work_j, w_exact) < 0.025,
        "polytropic p-V indicated={} vs exact {w_exact}",
        diag.indicated_work_j
    );
}

#[test]
fn flutter_damping_ratio_and_critical_airspeed_extraction() {
    let dt = 0.001;
    let n = 1000;
    let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    let f_mode = 9.5;
    let wn = 2.0 * PI * f_mode;
    let x_static = 0.038; // representative static wing deflection offset

    let mut sweep = Vec::new();
    for &(u_air, zeta_true) in &[
        (15.0_f64, 0.085_f64),
        (22.0_f64, 0.035_f64),
        (28.0_f64, -0.025_f64),
        (34.0_f64, -0.075_f64),
    ] {
        let wd = wn * (1.0 - zeta_true * zeta_true).sqrt();
        let sig = zeta_true * wn;
        let a0 = if zeta_true >= 0.0 { 0.015 } else { 0.0015 };
        let x: Vec<f64> = t
            .iter()
            .map(|&ti| x_static + a0 * (-sig * ti).exp() * (wd * ti + 0.35).cos())
            .collect();
        let res = extract_flutter_damping(&t, &x, FlutterMethod::AutoBest).unwrap();
        assert!(
            (res.equilibrium_offset - x_static).abs() < 1e-5,
            "U={u_air}: x_eq={} vs {x_static}",
            res.equilibrium_offset
        );
        assert!(
            (res.damping_ratio_log - zeta_true).abs() < 5e-4,
            "U={u_air}: zeta_log={} vs {zeta_true}",
            res.damping_ratio_log
        );
        assert!(
            (res.damping_ratio_hilbert - zeta_true).abs() < 2e-3,
            "U={u_air}: zeta_hilb={} vs {zeta_true}",
            res.damping_ratio_hilbert
        );
        assert_eq!(res.is_fluttering, zeta_true < 0.0);
        sweep.push(FlutterSweepPoint {
            speed_m_s: u_air,
            damping_ratio: res.damping_ratio,
            frequency_hz: res.frequency_hz,
        });
    }

    // Critical airspeed between (22, +0.035) and (28, -0.025) = 22 + 6 * 0.035 / 0.060 = 25.50 m/s
    let u_crit = critical_flutter_speed(&sweep).expect("flutter crossing expected");
    assert!((u_crit - 25.50).abs() < 0.05, "critical flutter speed {u_crit} vs 25.50 m/s");
}
