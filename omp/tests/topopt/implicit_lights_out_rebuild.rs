//! Implicit SDF differentiation, analytical DFM recovery, CAD/AM export, and lights-out rebuilds.
//!
//! Validates four foundations of the implicit geometry engine (`omp::geom::implicit`, `dfm`,
//! `export_implicit`) and 3D lights-out assembly benchmark (`omp::topopt::eval_assembly`):
//! 1. **Forward-mode `Dual64` SDF gradients:** exact partial derivatives of 2D/3D capsules,
//!    rounded boxes, and Quilez $C^2$ cubic smooth booleans (`smin_dual`, `smax_dual`) verified
//!    against centered finite differences ($h = 10^{-7}$, relative error $< 10^{-8}$), plus the
//!    boundary normal shape velocity identity $V_n = -(\partial\phi/\partial R)/\|\nabla\phi\| = +1$
//!    for a circle of radius $R$.
//! 2. **Analytical annulus DFM recovery:** concentric annulus $r_{\text{in}} = 30\text{ mm}$,
//!    $r_{\text{out}} = 42\text{ mm}$ has exact wall thickness $t = r_{\text{out}} - r_{\text{in}} = 12\text{ mm}$
//!    and minimum boundary radius of curvature $R_{\min} = r_{\text{in}} = 30\text{ mm}$; verified
//!    via `evaluate_dfm_2d` within grid-discretization tolerance ($h \approx 1.05\text{ mm}$).
//! 3. **2D DXF & 3D watertight STL / 3MF export:** Marching Squares contours of the annulus match
//!    $\pi(r_{\text{out}}^2 - r_{\text{in}}^2)$ within 1% and export valid `LWPOLYLINE` DXF;
//!    Kuhn Marching Tetrahedra on a sphere ($R = 25\text{ mm}$) produces a closed watertight
//!    2-manifold matching exact volume $\frac{4}{3}\pi R^3$ and surface area $4\pi R^2$ within
//!    1.5% ($O(h^2)$ on a $24^3$ grid with Newton projection) and valid binary STL / 3MF XML.
//! 4. **24-sample lights-out rebuild benchmark:** `run_lights_out_rebuild_benchmark(24)` asserts
//!    24/24 (100%) exact 3D ribbed gearbox housing SDF builds, watertight manifold surfaces, and
//!    zero-inverted `Tet4` meshes, alongside 24/24 valid Sobol-perturbed 8-pole IPM implicit
//!    rotor sector builds (`ipm_rotor_sector_implicit`).
//!
//! # References
//! * S. Osher, R. Fedkiw, *Level Set Methods and Dynamic Implicit Surfaces*, Springer, 2003.
//! * J. R. Bronson, J. A. Levine, R. T. Whitaker, "Lattice cleaving: A multimaterial tetrahedral
//!   meshing algorithm with guarantees", *IEEE TVCG* 20(2):223–237, 2014.

use std::f64::consts::PI;

use crate::common::measure;
use omp::geom::dfm::{DfmSpec, evaluate_dfm_2d};
use omp::geom::export_implicit::{
    ThreeMfUnit, export_3mf_model_xml, export_dxf_2d, export_stl_3d, extract_contours_2d, extract_surface_3d,
};
use omp::geom::implicit::{
    Implicit2D, Implicit3D, IpmBarrierMode, IpmMagnetSpec, IpmRotorParams, MmvCapsule2D, ipm_rotor_sector_implicit,
    sd_capsule_3d_dual, sd_capsule_dual, sd_rounded_box_3d_dual, sd_rounded_box_dual, shape_velocity_2d, smax_dual,
    smin_dual,
};
use omp::opt::ad::Dual64;
use omp::opt::samplers::SobolSeq;
use omp::topopt::run_lights_out_rebuild_benchmark;

#[test]
fn dual64_sdf_gradients_match_centered_fd() {
    // 2D differentiable composition: smooth union of a capsule and rounded box, smoothly
    // subtracting a second capsule, differentiated wrt 6 parameters:
    // [px, py, cap_bx, cap_r, box_hx, box_rad]
    let eval_2d = |v: [f64; 6]| -> Dual64<6> {
        let d = Dual64::<6>::vars(v);
        let p = [d[0], d[1]];
        let cap1 = sd_capsule_dual(
            p,
            [Dual64::constant(-0.020), Dual64::constant(-0.005)],
            [d[2], Dual64::constant(0.018)],
            d[3],
        );
        let rbox = sd_rounded_box_dual(
            p,
            [Dual64::constant(0.010), Dual64::constant(0.004)],
            [d[4], Dual64::constant(0.014)],
            d[5],
        );
        let cap_cut = sd_capsule_dual(
            p,
            [Dual64::constant(-0.004), Dual64::constant(-0.012)],
            [Dual64::constant(0.006), Dual64::constant(0.012)],
            Dual64::constant(0.004),
        );
        let uni = smin_dual(cap1, rbox, 0.008);
        smax_dual(uni, -cap_cut, 0.006)
    };

    // Choose point inside the smooth blending band away from medial-axis kinks.
    let v0 = [0.005, 0.009, 0.016, 0.006, 0.018, 0.004];
    let ad = eval_2d(v0);
    // Use h = 1e-7 so O(h^2) truncation from k = 0.009 cubic smin stays < 1e-9 while f64
    // rounding error stays ~1e-11.
    let h = 1e-7;
    for k in 0..6 {
        let mut vp = v0;
        let mut vm = v0;
        vp[k] += h;
        vm[k] -= h;
        let fd = (eval_2d(vp).val - eval_2d(vm).val) / (2.0 * h);
        let err = (ad.grad[k] - fd).abs();
        let denom = fd.abs().max(ad.grad[k].abs());
        let rel_err = if denom > 0.0 { err / denom } else { 0.0 };
        assert!(
            err <= 1e-10 || rel_err < 1e-8,
            "2D Dual64 SDF grad[{k}] mismatch: ad={:.12e}, fd={:.12e}, rel={:.3e}",
            ad.grad[k],
            fd,
            rel_err
        );
    }

    // 3D differentiable composition: smooth union of a 3D capsule and 3D rounded box
    // wrt 5 parameters: [px, py, pz, cap_r, box_rad]
    let eval_3d = |v: [f64; 5]| -> Dual64<5> {
        let d = Dual64::<5>::vars(v);
        let p = [d[0], d[1], d[2]];
        let cap = sd_capsule_3d_dual(
            p,
            [Dual64::constant(-0.015), Dual64::constant(-0.010), Dual64::constant(-0.008)],
            [Dual64::constant(0.018), Dual64::constant(0.012), Dual64::constant(0.010)],
            d[3],
        );
        let rbox = sd_rounded_box_3d_dual(
            p,
            [Dual64::constant(0.008), Dual64::constant(0.005), Dual64::constant(0.003)],
            [Dual64::constant(0.016), Dual64::constant(0.014), Dual64::constant(0.012)],
            d[4],
        );
        smin_dual(cap, rbox, 0.009)
    };

    let w0 = [0.007, 0.011, 0.009, 0.0055, 0.0035];
    let ad3 = eval_3d(w0);
    for k in 0..5 {
        let mut wp = w0;
        let mut wm = w0;
        wp[k] += h;
        wm[k] -= h;
        let fd = (eval_3d(wp).val - eval_3d(wm).val) / (2.0 * h);
        let err = (ad3.grad[k] - fd).abs();
        let denom = fd.abs().max(ad3.grad[k].abs());
        let rel_err = if denom > 0.0 { err / denom } else { 0.0 };
        assert!(
            err <= 1e-10 || rel_err < 1e-8,
            "3D Dual64 SDF grad[{k}] mismatch: ad={:.12e}, fd={:.12e}, rel={:.3e}",
            ad3.grad[k],
            fd,
            rel_err
        );
    }

    // Analytic shape velocity check: circle phi(p; R) = ||p|| - R => dphi/dR = -1, |grad|=1 => V_n = +1.
    let circle = Implicit2D::Circle { center: [0.0, 0.0], radius: 0.04 };
    let grad_c = circle.grad([0.04, 0.0], 1e-7);
    let vn = shape_velocity_2d(-1.0, grad_c);
    assert!((vn - 1.0).abs() < 1e-9, "circle normal shape velocity expected 1.0, got {vn}");
}

#[test]
fn analytic_annulus_dfm_and_dxf_stl_3mf_exports() {
    let r_in = 0.030_f64;
    let r_out = 0.042_f64;
    let exact_wall = r_out - r_in; // 0.012 m
    let exact_r_min = r_in; // 0.030 m (inner circle has highest curvature 1/r_in)
    let exact_area = PI * (r_out * r_out - r_in * r_in);

    let annulus = Implicit2D::Annulus { center: [0.0, 0.0], inner_radius: r_in, outer_radius: r_out };
    let bbox2 = [[-0.050, -0.050], [0.050, 0.050]];

    // 1. Feasible DFM check (trapped_voids disabled because a 2D annulus encloses its bore hole).
    let mut spec = DfmSpec::default();
    spec.min_wall_m = Some(0.010);
    spec.max_wall_m = Some(0.015);
    spec.min_curvature_radius_m = Some(0.025);
    spec.check_islands = true;
    spec.check_trapped_voids = false;
    spec.grid_res_2d = [96, 96];

    let rep = evaluate_dfm_2d(&annulus, bbox2, &spec);
    assert!(rep.passed, "annulus DFM should be feasible: violations={:?}", rep.violations);
    assert_eq!(rep.disconnected_islands, 0);
    // Tolerance 3% justified by 96x96 grid spacing h ~ 1.05 mm (~8.8% of wall, bisected in 6 steps).
    let wall_err = (rep.min_wall_m - exact_wall).abs() / exact_wall;
    assert!(
        wall_err < 0.03,
        "annulus min_wall_m={:.6} vs exact {:.6} (rel={:.3e})",
        rep.min_wall_m,
        exact_wall,
        wall_err
    );
    let max_wall_err = (rep.max_wall_m - exact_wall).abs() / exact_wall;
    assert!(
        max_wall_err < 0.05,
        "annulus max_wall_m={:.6} vs exact {:.6} (rel={:.3e})",
        rep.max_wall_m,
        exact_wall,
        max_wall_err
    );
    let curv_err = (rep.min_curvature_radius_m - exact_r_min).abs() / exact_r_min;
    assert!(
        curv_err < 0.03,
        "annulus min_curvature_radius_m={:.6} vs exact {:.6} (rel={:.3e})",
        rep.min_curvature_radius_m,
        exact_r_min,
        curv_err
    );

    // Tightening min_wall_m above 12 mm must yield a continuous positive signed violation ~3 mm.
    spec.min_wall_m = Some(0.015);
    let rep_viol = evaluate_dfm_2d(&annulus, bbox2, &spec);
    assert!(!rep_viol.passed, "15 mm wall limit on 12 mm annulus must be violated");
    assert!(
        (rep_viol.max_violation - 0.003).abs() < 0.0005,
        "expected signed wall violation ~0.003 m, got {:.6}",
        rep_viol.max_violation
    );

    // 2. 2D Marching Squares contour extraction & DXF export.
    let contours = extract_contours_2d(&annulus, bbox2, 80, 80, 0.0, 3);
    assert_eq!(contours.len(), 2, "annulus must extract exactly 2 closed contours (outer + bore)");
    assert!(contours.iter().all(|c| c.closed));
    let net_area: f64 = contours.iter().map(|c| c.signed_area()).sum();
    let area_err = (net_area - exact_area).abs() / exact_area;
    assert!(area_err < 0.01, "annulus contour area={net_area:.8e} vs exact={exact_area:.8e} (rel={area_err:.3e})");
    let dxf = export_dxf_2d(&contours, "ANNULUS");
    assert!(dxf.contains("$INSUNITS"));
    assert!(dxf.contains("LWPOLYLINE"));
    assert!(dxf.contains("ANNULUS"));
    assert!(dxf.contains("EOF"));

    // 3. 3D Kuhn Marching Tetrahedra watertight surface + binary STL & 3MF XML export.
    let r_sph = 0.025_f64;
    let sphere = Implicit3D::Sphere { center: [0.0, 0.0, 0.0], radius: r_sph };
    let bbox3 = [[-0.035; 3], [0.035; 3]];
    let surf = extract_surface_3d(&sphere, bbox3, 24, 24, 24, 0.0, 2);
    assert!(surf.is_watertight_manifold(), "extracted 3D sphere mesh must be a closed watertight 2-manifold");
    let exact_vol = (4.0 / 3.0) * PI * r_sph.powi(3);
    let exact_surf = 4.0 * PI * r_sph * r_sph;
    // 1.5% tolerance justified by O(h^2) facet approximation on a 24^3 grid with 2 Newton steps.
    let vol_err = (surf.volume() - exact_vol).abs() / exact_vol;
    let surf_err = (surf.surface_area() - exact_surf).abs() / exact_surf;
    assert!(vol_err < 0.015, "sphere volume={:.6e} vs exact={:.6e} (rel={:.3e})", surf.volume(), exact_vol, vol_err);
    assert!(
        surf_err < 0.015,
        "sphere area={:.6e} vs exact={:.6e} (rel={:.3e})",
        surf.surface_area(),
        exact_surf,
        surf_err
    );

    let stl_bin = export_stl_3d(&surf, "unit_sphere", true);
    assert_eq!(stl_bin.len(), 84 + 50 * surf.tris.len(), "binary STL byte length must equal 84 + 50 * n_tris");
    let threemf = export_3mf_model_xml(&surf, "unit_sphere", ThreeMfUnit::Millimeter);
    assert!(threemf.contains("unit=\"millimeter\""));
    assert!(threemf.contains("<vertices>"));
    assert!(threemf.contains("<triangles>"));
    assert!(threemf.contains("</model>"));
}

#[test]
fn lights_out_rebuild_24_gearbox_and_24_ipm_rotors() {
    // 1. 24-sample 3D ribbed cast gearbox lights-out rebuild benchmark: 24/24 (100%)
    //    exact SDF builds, watertight closed surfaces, and zero-inverted Tet4 meshes.
    let report = run_lights_out_rebuild_benchmark(24);
    assert_eq!(report.n_samples, 24);
    assert_eq!(report.exact_builds, 24, "expected 24/24 exact 3D gearbox SDF builds, got {}", report.exact_builds);
    assert_eq!(
        report.watertight_surfaces, 24,
        "expected 24/24 watertight 3D gearbox surfaces, got {}",
        report.watertight_surfaces
    );
    assert_eq!(
        report.zero_inverted_tet_meshes, 24,
        "expected 24/24 zero-inverted 3D gearbox Tet4 meshes, got {}",
        report.zero_inverted_tet_meshes
    );
    assert!(
        report.min_volume_cm3 > 100.0 && report.max_volume_cm3 > report.min_volume_cm3,
        "unexpected gearbox volume span: [{:.1}, {:.1}] cm^3",
        report.min_volume_cm3,
        report.max_volume_cm3
    );

    // 2. 24-sample Sobol sweep of 8-pole IPM implicit rotor sectors: 24/24 valid builds.
    let mut sobol = SobolSeq::new(8, true, 0x24C0_7A19_55B3_1041);
    let samples = sobol.draw(24);
    let half_sector = PI / 8.0;
    let mut valid_rotors = 0usize;

    for u in &samples {
        let center_r = 0.054 + 0.012 * u[0];
        let center_theta = (0.30 + 0.30 * u[1]) * half_sector;
        let length = 0.015 + 0.008 * u[2];
        let thickness = 0.0045 + 0.0030 * u[3];
        let tilt_rad = 0.90 + 0.40 * u[4];
        let cap_r = 0.0018 + 0.0020 * u[5];
        let blend_k = 0.0008 + 0.0018 * u[6];
        let outer_bridge = 0.0012 + 0.0012 * u[7];

        let params = IpmRotorParams {
            n_poles: 8,
            r_inner: 0.026,
            r_outer: 0.080,
            outer_bridge_min: outer_bridge,
            inner_bridge_min: 0.006,
            magnets: vec![IpmMagnetSpec {
                center_r,
                center_theta_rad: center_theta,
                length,
                thickness,
                tilt_rad,
                clearance: 0.0002,
            }],
            barrier_mode: IpmBarrierMode::MmvCapsules {
                capsules: vec![MmvCapsule2D {
                    a: [center_r - 0.004, 0.004],
                    b: [center_r + 0.009, 0.019],
                    radius: cap_r,
                }],
                blend_k,
            },
            full_rotor: false,
        };

        let multi = ipm_rotor_sector_implicit(&params);
        let Some(eff) = multi.to_effective_implicit(0.0) else {
            continue;
        };
        let Some(bbox) = multi.bbox() else {
            continue;
        };
        let areas = multi.region_areas_grid(bbox, 48, 48);
        let iron_area = areas.get(&1).copied().unwrap_or(0.0);
        let mag_area = areas.get(&3).copied().unwrap_or(0.0);
        let contours = extract_contours_2d(&eff, bbox, 40, 40, 0.0, 1);
        // Closed-form areas. The magnet region is the union of the rectangle length x thickness and its mirror image
        // about the d-axis (the fold keeps two magnets per pole), so it covers 2 x length x thickness when the pair does
        // not overlap; the rectangular grid window also catches part of the neighbouring poles' magnets near the outer
        // corners, so the ratio can exceed 2 (measured 1.73 .. 3.37 on the 48 x 48 grid, cell about 1.2 mm; the grid
        // error of a 15-23 mm x 4.5-7.5 mm rectangle is about 13 %). The iron region lies inside the pole sector of the
        // annulus r_inner..r_outer, area pi (r_o^2 - r_i^2) / n_poles, minus the barriers, pockets and magnets
        // (measured 0.77 .. 0.88 of the sector).
        let sector_area = std::f64::consts::PI * (0.080_f64.powi(2) - 0.026_f64.powi(2)) / 8.0;
        measure(&format!("rotor_mag_area_ratio_{valid_rotors}"), mag_area / (length * thickness), 2.0);
        measure(&format!("rotor_iron_area_over_sector_{valid_rotors}"), iron_area / sector_area, f64::NAN);
        assert!(
            mag_area > 1.5 * length * thickness,
            "rotor {valid_rotors}: magnet area {mag_area:.3e} m^2 below 1.5 x (length x thickness) {:.3e} m^2",
            length * thickness
        );
        assert!(
            (0.6 * sector_area..1.05 * sector_area).contains(&iron_area),
            "rotor {valid_rotors}: iron area {iron_area:.3e} m^2 outside [0.6, 1.05] x the pole sector {sector_area:.3e} m^2"
        );

        if multi.regions.len() == 3
            && iron_area > 1e-4
            && mag_area > 1e-5
            && !contours.is_empty()
            && eff.eval([0.0, 0.0]).is_finite()
        {
            valid_rotors += 1;
        }
    }

    assert_eq!(valid_rotors, 24, "expected 24/24 valid 8-pole IPM implicit rotor sector builds, got {valid_rotors}/24");
}
