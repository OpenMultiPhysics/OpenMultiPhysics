//! 3D H(curl) Nédélec (Whitney 1-form) RF cavity eigenmodes, lossy IBC quality factors,
//! Slater thermo-elastic cavity detuning, and driven WR-90 waveguide / UPML absorption benchmarks.
//!
//! # Independent References
//! - Rectangular air-filled copper cavity TE101 ($a = 22.86\text{ mm}$, $b = 10.16\text{ mm}$,
//!   $d = 22.86\text{ mm}$, $\sigma = 5.7\times 10^7\text{ S/m}$):
//!   $f_{101} = \frac{c_0}{2}\sqrt{a^{-2} + d^{-2}} = 9.2735\text{ GHz}$,
//!   $Q_c = \frac{\pi \eta_0}{2 R_s}\frac{b(a^2+d^2)^{3/2}}{2b(a^3+d^3) + ad(a^2+d^2)} = 7770$
//!   (D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Eq. 6.45).
//! - Circular cylindrical copper cavity TM010 ($R = 12.192\text{ mm}$, $h = 10.16\text{ mm}$,
//!   $\sigma = 5.7\times 10^7\text{ S/m}$):
//!   $f_{010} = \frac{c_0 x_{01}}{2\pi R} = 9.4124\text{ GHz}$ ($x_{01} = 2.4048255577$),
//!   $Q_c = \frac{x_{01}\eta_0}{2 R_s (1 + R/h)} = 8065$
//!   (Pozar 2011, Eq. 6.53).
//! - Spherical copper cavity TM011 ($R = 13.5\text{ mm}$, $\sigma = 5.7\times 10^7\text{ S/m}$):
//!   $f_{011} = \frac{c_0 x'_{11}}{2\pi R} = 9.6977\text{ GHz}$ ($x'_{11} = 2.7437072700$),
//!   $Q_c = (R/\delta_s)(1 - 2/{x'_{11}}^2) \approx 14645$
//!   (R. F. Harrington, *Time-Harmonic Electromagnetic Fields*, Wiley-IEEE, 2001, §6-6).
//! - Uniform isotropic thermal expansion Slater detuning:
//!   $\Delta f / f_0 = -\alpha_{\text{CTE}} \Delta T$
//!   (J. C. Slater, *Rev. Mod. Phys.* 18(4):441–512, 1946).
//! - Driven WR-90 TE10 waveguide ($f = 10\text{ GHz} > f_c = 6.557\text{ GHz}$):
//!   lossless passivity $|S_{11}|^2 + |S_{21}|^2 = 1$, reciprocity $S_{21} = S_{12}$,
//!   transmission phase $-\beta L$, and UPML absorbing termination low reflection
//!   (J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014, Ch. 8–9;
//!   S. D. Gedney, *IEEE Trans. Antennas Propag.* 44(12):1630–1639, 1996).

use crate::common::*;
use num_complex::Complex64 as C64;
use omp_core::rf::fem3d::{
    CavityDeformation, CavityOptions, DrivenOptions, FACE_CYL_BOTTOM, FACE_CYL_TOP, FACE_CYL_WALL,
    FACE_SPHERE_SHELL, FACE_X_MAX, FACE_X_MIN, FACE_Y_MAX, FACE_Y_MIN, FACE_Z_MAX, FACE_Z_MIN,
    RfBoundaryBc, RfRegionSpec, RfTetMesh, analytic_cyl_cavity_tm010, analytic_rect_cavity_te101,
    analytic_sphere_cavity_tm011, slater_cavity_detuning, solve_cavity_eigenmodes, solve_driven_3d,
    upml_sigma_max_optimal, upml_stretch_factor,
};
use omp_core::rf::materials::{C0, ETA0, MU0, RfMaterial};
use std::collections::BTreeMap;
use std::f64::consts::PI;

fn copper_57() -> RfMaterial {
    RfMaterial::metal("Copper57", 5.7e7, 0.00393, 16.5e-6, 8960.0, 385.0, 401.0)
}

#[test]
fn rect_copper_cavity_te101_eigenmode_q_and_complex_ibc() {
    let (a, b, d) = (0.02286, 0.01016, 0.02286);
    let sigma = 5.7e7;
    let (f_ref, q_ref) = analytic_rect_cavity_te101(a, b, d, sigma);
    // Independent closed-form verification of benchmark numbers (~9.273 GHz, Q ~ 7770).
    let f_indep = 0.5 * C0 * (1.0 / (a * a) + 1.0 / (d * d)).sqrt();
    let rs = (PI * f_indep * MU0 / sigma).sqrt();
    let a2d2 = a * a + d * d;
    let q_indep = (PI * ETA0 / (2.0 * rs)) * (b * a2d2.powf(1.5))
        / (2.0 * b * (a.powi(3) + d.powi(3)) + a * d * a2d2);
    assert_rel_close(f_ref, f_indep, 1e-12, "analytic rect TE101 f0");
    assert_rel_close(q_ref, q_indep, 1e-12, "analytic rect TE101 Q");
    assert!((f_ref * 1e-9 - 9.2732).abs() < 0.0005, "f_ref = {:.4} GHz", f_ref * 1e-9);
    assert!((q_ref - 7770.0).abs() < 2.0, "q_ref = {q_ref:.2}");

    // 5x3x5 structured Tet4 Nédélec mesh: O(h^2) eigenfrequency error < 1.5%, surface-H Q error < 8%.
    let mesh = RfTetMesh::rectangular_box(a, b, d, 5, 3, 5).expect("rect cavity mesh");
    let cu = copper_57();
    let mut wall_tags = BTreeMap::new();
    for tag in [FACE_X_MIN, FACE_X_MAX, FACE_Y_MIN, FACE_Y_MAX, FACE_Z_MIN, FACE_Z_MAX] {
        wall_tags.insert(tag, cu.clone());
    }
    let opts = CavityOptions {
        n_modes: 1,
        wall_tags,
        refine_complex_q: true,
        ..Default::default()
    };
    let regions = BTreeMap::new();
    let res = solve_cavity_eigenmodes(&mesh, &regions, &opts).expect("rect cavity eigenmode solve");
    assert_eq!(res.modes.len(), 1);
    let m = &res.modes[0];

    // First-order Whitney 1-form on 5x3x5 grid gives O(h^2) ~1% frequency accuracy and ~5% piecewise-constant H wall-loss Q accuracy.
    assert_rel_below(m.freq_hz, f_ref, 0.015, "rect TE101 FEM f0 vs Pozar");
    assert_rel_below(m.q_c, q_ref, 0.08, "rect TE101 perturbative Q_c vs Pozar");

    let fc = m.complex_freq_hz.expect("complex IBC frequency");
    let qc = m.q_complex.expect("complex IBC Q_complex");
    let cres = m.complex_residual.expect("complex IBC residual");
    assert!(fc.re < m.freq_hz, "inductive skin-depth penetration must shift f_r downward: {} vs {}", fc.re, m.freq_hz);
    assert!(fc.im > 0.0, "lossy cavity must have Im(f) > 0 under e^(+jwt): {}", fc.im);
    assert_rel_below(qc, q_ref, 0.08, "rect TE101 complex IBC Q_complex vs Pozar");
    // Perturbative Q_c and complex Newton IBC Q_complex agree closely at high Q (~7770).
    assert_rel_below(qc, m.q_c, 0.03, "rect TE101 Q_complex vs perturbative Q_c");
    assert!(cres < 1e-9, "complex IBC Newton residual {cres:.3e} >= 1e-9");
}

#[test]
fn cyl_copper_cavity_tm010_and_sphere_tm011_eigenmodes_and_q() {
    let sigma = 5.7e7;
    let cu = copper_57();

    // 1. Cylindrical copper cavity TM010: R = 12.192 mm, h = 10.16 mm -> f0 = 9.4113 GHz, Q = 8065.
    let (r_cyl, h_cyl) = (0.012192, 0.01016);
    let (f_cyl_ref, q_cyl_ref) = analytic_cyl_cavity_tm010(r_cyl, h_cyl, sigma);
    assert!((f_cyl_ref * 1e-9 - 9.4113).abs() < 0.0005, "f_cyl_ref = {:.4} GHz", f_cyl_ref * 1e-9);
    assert!((q_cyl_ref - 8065.0).abs() < 2.0, "q_cyl_ref = {q_cyl_ref:.2}");

    let cyl_mesh = RfTetMesh::cylinder(r_cyl, h_cyl, 4, 16, 2).expect("cyl cavity mesh");
    let mut cyl_walls = BTreeMap::new();
    for tag in [FACE_CYL_WALL, FACE_CYL_BOTTOM, FACE_CYL_TOP] {
        cyl_walls.insert(tag, cu.clone());
    }
    let cyl_opts = CavityOptions {
        n_modes: 1,
        wall_tags: cyl_walls,
        refine_complex_q: true,
        ..Default::default()
    };
    let cyl_res = solve_cavity_eigenmodes(&cyl_mesh, &BTreeMap::new(), &cyl_opts).expect("cyl TM010 solve");
    let mc = &cyl_res.modes[0];
    // Equal-area 16-sector cylinder Tet4 mesh: O(h^2) frequency tolerance 3%, piecewise-constant H wall Q tolerance 12%.
    assert_rel_below(mc.freq_hz, f_cyl_ref, 0.03, "cyl TM010 FEM f0 vs Pozar");
    assert_rel_below(mc.q_c, q_cyl_ref, 0.12, "cyl TM010 perturbative Q_c vs Pozar");
    let qc_cyl = mc.q_complex.expect("cyl complex Q");
    assert_rel_below(qc_cyl, q_cyl_ref, 0.12, "cyl TM010 complex IBC Q vs Pozar");

    // 2. Spherical copper cavity TM011: R = 13.5 mm -> f0 = 9.6972 GHz, Q ~ 14645 (Harrington §6-6).
    let r_sph = 0.0135;
    let (f_sph_ref, q_sph_ref) = analytic_sphere_cavity_tm011(r_sph, sigma);
    assert!((f_sph_ref * 1e-9 - 9.6972).abs() < 0.0005, "f_sph_ref = {:.4} GHz", f_sph_ref * 1e-9);
    assert!((q_sph_ref - 14645.0).abs() < 60.0, "q_sph_ref = {q_sph_ref:.1}");

    let sph_mesh = RfTetMesh::sphere(r_sph, 1).expect("sphere cavity mesh");
    let mut sph_walls = BTreeMap::new();
    sph_walls.insert(FACE_SPHERE_SHELL, cu);
    let sph_opts = CavityOptions {
        n_modes: 3,
        wall_tags: sph_walls,
        refine_complex_q: false,
        ..Default::default()
    };
    let sph_res = solve_cavity_eigenmodes(&sph_mesh, &BTreeMap::new(), &sph_opts).expect("sphere TM011 solve");
    assert_eq!(sph_res.modes.len(), 3, "TM011 dipole triplet must have 3 degenerate modes");
    // Volume-matched 1-subdivision icosphere (80 surface triangles): 2.5% frequency, 15% wall-loss Q tolerance.
    for (idx, ms) in sph_res.modes.iter().enumerate() {
        assert_rel_below(ms.freq_hz, f_sph_ref, 0.025, &format!("sphere TM011 mode {idx} f0 vs Harrington"));
        assert_rel_below(ms.q_c, q_sph_ref, 0.15, &format!("sphere TM011 mode {idx} Q_c vs Harrington"));
    }
}

#[test]
fn slater_thermal_expansion_detuning_matches_cte_law() {
    // Under uniform isotropic thermal expansion of a metallic cavity, every linear dimension scales
    // by (1 + alpha_CTE * dT), so the exact electromagnetic scaling law is df / f0 = -alpha_CTE * dT.
    let (a, b, d) = (0.02286, 0.01016, 0.02286);
    let mesh = RfTetMesh::rectangular_box(a, b, d, 5, 3, 5).expect("slater rect mesh");
    let cu = copper_57();
    let mut wall_tags = BTreeMap::new();
    for tag in [FACE_X_MIN, FACE_X_MAX, FACE_Y_MIN, FACE_Y_MAX, FACE_Z_MIN, FACE_Z_MAX] {
        wall_tags.insert(tag, cu.clone());
    }
    let regions = BTreeMap::new();
    let eig = solve_cavity_eigenmodes(&mesh, &regions, &CavityOptions { n_modes: 1, wall_tags, ..Default::default() })
        .expect("slater eigenmode");
    let mode = &eig.modes[0];

    let alpha_cte = cu.temp_law.cte_1_k;
    let delta_t = 50.0;
    let t_ref = 293.15;
    let det = slater_cavity_detuning(
        &mesh,
        mode,
        &regions,
        Some(&cu),
        CavityDeformation::UniformThermalExpansion {
            alpha_cte_1_k: alpha_cte,
            delta_t_k: delta_t,
            center: [0.5 * a, 0.5 * b, 0.5 * d],
        },
        t_ref + delta_t,
        t_ref,
    )
    .expect("slater thermal detuning");

    let exact_frac = -alpha_cte * delta_t;
    // Discrete boundary-integral evaluation of piecewise-constant H on 5x3x5 Tet4 mesh matches
    // the continuum -alpha_CTE * dT identity within 8%.
    assert_rel_below(det.frac_shift, exact_frac, 0.08, "Slater uniform thermal expansion df/f0");
    assert!(det.delta_f_hz < 0.0, "expanding cavity must shift frequency downward: {}", det.delta_f_hz);
    assert!(det.q_new < det.q0, "heating copper increases resistivity and lowers Q: {} vs {}", det.q_new, det.q0);
}

#[test]
fn driven_wr90_waveguide_passivity_and_upml_absorption() {
    let (a, b, len) = (0.02286, 0.01016, 0.030);
    let freq = 10.0e9;

    // 1. Two-port WR-90 air-filled waveguide: lossless passivity |S11|^2 + |S21|^2 = 1 and reciprocity.
    let mesh = RfTetMesh::rectangular_box(a, b, len, 4, 2, 6).expect("WR-90 mesh");
    let mut bcs = BTreeMap::new();
    bcs.insert(
        FACE_Z_MIN,
        RfBoundaryBc::WaveguideTe10Port {
            port_id: 0,
            origin: [0.5 * a, 0.5 * b, 0.0],
            u_dir: [1.0, 0.0, 0.0],
            v_dir: [0.0, 1.0, 0.0],
            width_a: a,
            height_b: b,
            eps_r: C64::new(1.0, 0.0),
            mu_r: C64::new(1.0, 0.0),
            incident_amp: C64::new(1.0, 0.0),
        },
    );
    bcs.insert(
        FACE_Z_MAX,
        RfBoundaryBc::WaveguideTe10Port {
            port_id: 1,
            origin: [0.5 * a, 0.5 * b, len],
            u_dir: [1.0, 0.0, 0.0],
            v_dir: [0.0, 1.0, 0.0],
            width_a: a,
            height_b: b,
            eps_r: C64::new(1.0, 0.0),
            mu_r: C64::new(1.0, 0.0),
            incident_amp: C64::new(0.0, 0.0),
        },
    );
    let res = solve_driven_3d(
        &mesh,
        &DrivenOptions {
            freq_hz: freq,
            regions: BTreeMap::new(),
            bcs,
            interior_tbcs: Vec::new(),
            vol_source: None,
            extract_full_s_matrix: true,
        },
    )
    .expect("WR-90 driven solve");

    assert!(res.residual < 1e-11, "linear solve residual {:.3e}", res.residual);
    let s11 = res.s_matrix[0][0];
    let s21 = res.s_matrix[1][0];
    let s12 = res.s_matrix[0][1];
    let power_sum = s11.norm_sqr() + s21.norm_sqr();
    close(power_sum, 1.0, 1e-3, "WR-90 lossless power balance |S11|^2 + |S21|^2");
    assert!(s11.norm() < 0.08, "matched WR-90 |S11| = {:.4} should be small", s11.norm());
    assert!(s21.norm() > 0.98, "matched WR-90 |S21| = {:.4} should be near unity", s21.norm());
    assert!((s21 - s12).norm() < 1e-6, "reciprocity |S21 - S12| = {:.3e}", (s21 - s12).norm());

    // Exact TE10 propagation phase: beta = sqrt(k0^2 - (pi/a)^2).
    let k0 = 2.0 * PI * freq / C0;
    let beta = (k0 * k0 - (PI / a).powi(2)).sqrt();
    let s21_exact = C64::from_polar(1.0, -beta * len);
    // Coarse Tet4 mesh numerical dispersion along z (6 slices over ~0.75 guide wavelengths): phase tolerance 0.1 rad.
    let phase_err = (s21 / s21_exact).arg().abs();
    assert!(phase_err < 0.10, "WR-90 S21 phase error {phase_err:.4} rad >= 0.10 rad");

    // 2. Single-port WR-90 terminated in a graded 3D UPML slab backed by PEC: strong absorption (|S11| < -16 dB).
    let l_air = 0.025;
    let l_pml = 0.020;
    let omega = 2.0 * PI * freq;
    let mut upml_mesh = RfTetMesh::rectangular_box(a, b, l_air + l_pml, 4, 2, 10).expect("UPML mesh");
    let sig_max = upml_sigma_max_optimal(l_pml, 2, 1e-4, 1.0);
    let mut regions = BTreeMap::new();
    regions.insert(0, RfRegionSpec::vacuum());
    upml_mesh.set_region_by_fn(|ei, c| if c[2] > l_air { 1 + ei as u32 } else { 0 });
    for (ei, &rid) in upml_mesh.region_id.iter().enumerate() {
        if rid == 0 {
            continue;
        }
        let t = upml_mesh.tets[ei];
        let cz = 0.25
            * (upml_mesh.nodes[t[0] as usize][2]
                + upml_mesh.nodes[t[1] as usize][2]
                + upml_mesh.nodes[t[2] as usize][2]
                + upml_mesh.nodes[t[3] as usize][2]);
        let sz = upml_stretch_factor(cz, l_air, l_pml, 2, 1.0, sig_max, omega);
        regions.insert(
            rid,
            RfRegionSpec {
                material: RfMaterial::vacuum(),
                temp_k: 293.15,
                upml: Some([C64::new(1.0, 0.0), C64::new(1.0, 0.0), sz]),
            },
        );
    }
    let mut upml_bcs = BTreeMap::new();
    upml_bcs.insert(
        FACE_Z_MIN,
        RfBoundaryBc::WaveguideTe10Port {
            port_id: 0,
            origin: [0.5 * a, 0.5 * b, 0.0],
            u_dir: [1.0, 0.0, 0.0],
            v_dir: [0.0, 1.0, 0.0],
            width_a: a,
            height_b: b,
            eps_r: C64::new(1.0, 0.0),
            mu_r: C64::new(1.0, 0.0),
            incident_amp: C64::new(1.0, 0.0),
        },
    );
    let upml_res = solve_driven_3d(
        &upml_mesh,
        &DrivenOptions {
            freq_hz: freq,
            regions,
            bcs: upml_bcs,
            interior_tbcs: Vec::new(),
            vol_source: None,
            extract_full_s_matrix: true,
        },
    )
    .expect("UPML driven solve");
    let s11_upml = upml_res.s_matrix[0][0].norm();
    assert!(s11_upml < 0.15, "3D UPML reflection |S11| = {s11_upml:.4} >= 0.15");
}
