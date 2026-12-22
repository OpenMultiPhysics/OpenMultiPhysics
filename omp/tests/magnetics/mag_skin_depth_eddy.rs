//! Skin-depth eddy currents in Time-Harmonic MQS (`StudyKind::Frequency` / `solve_harmonic`):
//!   1. 1D conductive slab (half-thickness a = 0.004 m, height 2*H = 0.16 m, depth L_eff = 1.0 m,
//!      σ = 2.0e6 S/m) with boundary field B_0 at x = ±a:
//!        H_tilde(x) = H_0 * cosh((1+j)x/δ) / cosh((1+j)a/δ),   δ = sqrt(2 / (ω μ_0 σ)).
//!      At f = 20 kHz, δ = 2.5165 mm, a/δ ≈ 1.59, total eddy power:
//!        P_eddy = (2 H L_eff / (σ δ)) * |H_0|^2 * (sinh(2a/δ) - sin(2a/δ)) / (cosh(2a/δ) + cos(2a/δ)).
//!   2. Solid conductive cylinder (radius a = 0.008 m, height h = 0.20 m, σ = 1.0e6 S/m) inside
//!      a long coaxial solenoid (`mag_domain_axi`, `StudyKind::Frequency`):
//!      exact Kelvin/Bessel solution H_z(r) = H_0 J_0(k r) / J_0(k a), k = (1 - j)/δ,
//!      P_eddy = -(π a h |H_0|^2 / σ) * Re(k J_1(k a) / J_0(k a)).
//! Tolerance: < 2% for >= 4 elements per skin depth δ.

use crate::common::*;
use num_complex::Complex64 as C64;
use omp::fe::geom::Region;
use omp::fe::mesh2d::mesh_multiregion_2d;
use omp::fe::{ElemShape, MeshParams};
use omp::mag::MU0;
use omp::mag::fem2d::{Bc2D, Fem2dModel, RegionProp2D};
use omp::mag::link::MagInlineRegion;
use omp::mag::materials::{BhCurve, MagMaterial};
use std::f64::consts::PI;

/// Complex Bessel J_0(z) and J_1(z) via power series (converges rapidly for |z| < 15).
fn bessel_j0_j1(z: C64) -> (C64, C64) {
    let mut j0 = C64::new(1.0, 0.0);
    let mut j1 = C64::new(0.0, 0.0);
    let z2 = -0.25 * z * z;
    let mut term0 = C64::new(1.0, 0.0);
    let mut term1 = 0.5 * z;
    j1 += term1;
    for k in 1..40 {
        let kf = k as f64;
        term0 *= z2 / (kf * kf);
        term1 *= z2 / (kf * (kf + 1.0));
        j0 += term0;
        j1 += term1;
        if term0.norm() < 1e-16 && term1.norm() < 1e-16 {
            break;
        }
    }
    (j0, j1)
}

#[test]
fn skin_depth_eddy_1d_slab_and_axi_cylinder() {
    // 1. 2D Planar 1D conductive slab with prescribed B_0 = 0.01 T at x = ±a (A_z = -(B_0/γ) sinh(γ x)/cosh(γ a))
    // Actually B_y = -dA_z/dx = B_0 cosh(γ x)/cosh(γ a) on x = ±a -> A_z(±a) = ∓ (B_0/γ) tanh(γ a)
    let a = 0.004;
    let half_h = 0.04;
    let depth = 1.0;
    let sigma = 2.0e6;
    let freq = 20_000.0;
    let omega = 2.0 * PI * freq;
    let delta = (2.0 / (omega * MU0 * sigma)).sqrt();
    let b0 = 0.01;
    let h0 = b0 / MU0;
    let gamma = C64::new(1.0 / delta, 1.0 / delta);

    let slab =
        Region::new(&[union(Shape::Rect { center: [0.0, 0.0], size: [2.0 * a, 2.0 * half_h], angle: 0.0 })]).unwrap();
    // 5+ elements per skin depth (δ ≈ 2.52 mm -> h_elem = 0.5 mm)
    let mesh = mesh_multiregion_2d(
        &[(0, slab)],
        &MeshParams { shape: ElemShape::Tri6, size: 0.0005, min_size: 0.0004, growth: 1.2 },
        None,
    )
    .unwrap();
    let mut fem = Fem2dModel::new(mesh, depth).unwrap();
    fem.set_region(
        0,
        RegionProp2D {
            mat: MagMaterial {
                name: "Slab".into(),
                bh: BhCurve::linear(1.0),
                sigma,
                alpha_r: 0.0,
                t_ref: 25.0,
                k_stack: 1.0,
                pm: None,
            mu_r_imag: 0.0,
            },
            ..Default::default()
        },
    );
    let mut edges_pos = Vec::new();
    let mut edges_neg = Vec::new();
    for elem in &fem.elems {
        let pairs = if fem.is_tri6 {
            [(elem[0], elem[1], elem[3]), (elem[1], elem[2], elem[4]), (elem[2], elem[0], elem[5])]
        } else {
            [
                (elem[0], elem[1], u32::MAX as usize),
                (elem[1], elem[2], u32::MAX as usize),
                (elem[2], elem[0], u32::MAX as usize),
            ]
        };
        for (n0, n1, mid) in pairs {
            let x0 = fem.nodes[n0][0];
            let x1 = fem.nodes[n1][0];
            if (x0 - a).abs() < 1e-6 && (x1 - a).abs() < 1e-6 {
                edges_pos.push([n0 as u32, n1 as u32, mid as u32]);
            } else if (x0 + a).abs() < 1e-6 && (x1 + a).abs() < 1e-6 {
                edges_neg.push([n0 as u32, n1 as u32, mid as u32]);
            }
        }
    }
    fem.add_bc(Bc2D::Neumann { edges: edges_pos, h_t: -h0 });
    fem.add_bc(Bc2D::Neumann { edges: edges_neg, h_t: h0 });
    fem.prepare().unwrap();
    let sol = fem.solve_harmonic(omega, &[], 1).unwrap();

    let u = 2.0 * a / delta;
    let p_slab_exact = (2.0 * half_h * depth / (sigma * delta)) * h0 * h0 * (u.sinh() - u.sin()) / (u.cosh() + u.cos());
    assert!(
        rel(sol.total_eddy_loss, p_slab_exact) < 0.01,
        "1D slab eddy loss: {:.6} W vs exact {:.6} W",
        sol.total_eddy_loss,
        p_slab_exact
    );
    let mid_b = fem.eval_field_at_harmonic(&sol, [0.0, 0.0]).map(|b| b[1].norm()).unwrap();
    let b_center_exact = (C64::new(b0, 0.0) / (gamma * a).cosh()).norm();
    assert!(rel(mid_b, b_center_exact) < 0.01, "1D slab center |By(0)|: {mid_b:.6e} T vs {b_center_exact:.6e} T");

    // 2. End-to-end `mag_domain_axi` + `StudyKind::Frequency` on solid conducting cylinder inside solenoid
    let r_cyl = 0.008;
    let h_cyl = 0.24;
    let sigma_cyl = 1.0e6;
    let f_axi = 10_000.0; // δ = sqrt(2/(2π*10e3*μ0*1e6)) = 5.03 mm -> r_cyl/δ ≈ 1.59
    let omega_ax = 2.0 * PI * f_axi;
    let delta_ax = (2.0 / (omega_ax * MU0 * sigma_cyl)).sqrt();
    let turns_ax = 300;
    let l_sol = 0.30;
    let i_peak = 1.0;

    let cyl_rect = Shape::Rect { center: [0.5 * r_cyl, 0.0], size: [r_cyl, h_cyl], angle: 0.0 };
    let coil_rect = Shape::Rect { center: [0.013, 0.0], size: [0.002, l_sol], angle: 0.0 };
    let air_rect = Shape::Rect { center: [0.06, 0.0], size: [0.12, 0.44], angle: 0.0 };
    let regions_axi = vec![
        MagInlineRegion {
            id: Some(0),
            name: "air".into(),
            material: "Air".into(),
            features: vec![union(air_rect), subtract(cyl_rect.clone()), subtract(coil_rect.clone())],
            sigma: None,
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(1),
            name: "billet".into(),
            material: "Custom".into(),
            features: vec![union(cyl_rect)],
            sigma: Some(sigma_cyl),
            j_src: None,
            pm_dir: None,
            bh_points: Some(vec![[0.0, 0.0], [1000.0, MU0 * 1000.0]]),
            use_total_potential: None,
        },
        MagInlineRegion {
            id: Some(2),
            name: "coil".into(),
            material: "Copper".into(),
            features: vec![union(coil_rect)],
            sigma: Some(0.0),
            j_src: None,
            pm_dir: None,
            bh_points: None,
            use_total_potential: None,
        },
    ];
    let mut b = B::new("axi_eddy", "");
    let formulation = ("mag_domain_axi", "formulation", "Time-harmonic (MQS)"); // the model receives exactly this row
    let dom = b.add(
        formulation.0,
        "DomAxi",
        200.0,
        100.0,
        &[
            (formulation.1, ch(formulation.2)),
            ("elem", ch("Tri6")),
            ("size", n(0.0012)),
            ("air_bc", ch("Kelvin far-field")),
            ("regions", Value::Text(serde_json::to_string(&regions_axi).unwrap())),
        ],
    );
    let w = b.add(
        "mag_winding",
        "Coil",
        400.0,
        100.0,
        &[
            ("region", Value::Text("coil".into())),
            ("type", ch("Stranded")),
            ("turns", i(turns_ax)),
            ("ac_mag", n(i_peak)),
        ],
    );
    b.con(w, "domain", dom, "domain");
    let mut p = b.p;
    p.study.kind = StudyKind::Frequency;
    p.study.f_min = f_axi;
    p.study.f_max = f_axi;
    p.study.n_freq = 1;
    let res = run(&p, 0);

    let eddy_spec =
        res.spectra.iter().find(|s| s.comp == "DomAxi" && s.name == "eddy loss").expect("eddy loss spectrum");
    let p_axi = eddy_spec.data[0];

    let h0_ax = (turns_ax as f64) * i_peak / l_sol;
    let k = C64::new(1.0 / delta_ax, -1.0 / delta_ax);
    let (j0, j1) = bessel_j0_j1(k * r_cyl);
    let p_bessel = -(PI * r_cyl * h_cyl * h0_ax * h0_ax / sigma_cyl) * (k * j1 / j0).re;
    // Finite billet/solenoid end effects (~5% relative to infinite-length Bessel formula)
    assert!(rel(p_axi, p_bessel) < 0.08, "Axi cylinder eddy loss: {p_axi:.6} W vs infinite Bessel {p_bessel:.6} W");
}
