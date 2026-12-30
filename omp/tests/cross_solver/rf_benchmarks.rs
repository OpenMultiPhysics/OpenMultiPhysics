//! Cross-solver agreement comparison of OpenMultiPhysics's RF electromagnetics solvers
//! (`omp::rf::{fem3d, fdtd, farfield_bem, network, tline}`) against publicly accessible
//! verification benchmarks from COMSOL Multiphysics RF Module 6.4 and openEMS FDTD.
//!
//! Agreement with another solver shows consistent solution of the same model and is reported
//! separately from standalone analytic or experimental validation.
//!
//! Reference provenance (date read: 2026-12-29; published performance: none published for all four
//! pages):
//! 1. **`comsol_cavity_resonators`** — COMSOL Multiphysics RF Module 6.4, Application ID 14527:
//!    - Source: https://www.comsol.com/model/computing-q-factors-and-resonant-frequencies-of-cavity-resonators-14527
//!    - Copper walls ($\sigma = 5.7\times 10^7\text{ S/m}$, $\varepsilon_r = \mu_r = 1$):
//!      - Rectangular $\text{TE}_{101}$ ($22.86\times 10.16\times 22.86\text{ mm}$):
//!        analytic $f_0 = 9.273\text{ GHz}$, $Q = 7770$.
//!      - Cylindrical $\text{TM}_{010}$ ($R = 12.192\text{ mm}$, $h = 10.16\text{ mm}$):
//!        COMSOL finest mesh $f_0 = 9.411\text{ GHz}$, $Q = 8065$
//!        (analytic $9.412\text{ GHz}$, $Q = 8065$).
//!      - Spherical $\text{TM}_{011}$ ($R = 13.5\text{ mm}$):
//!        COMSOL fine mesh $f_0 = 9.697\text{ GHz}$, $Q = 14641$
//!        (analytic $9.698\text{ GHz}$, $Q = 14594$).
//! 2. **`comsol_rcs_pec_sphere`** — COMSOL Multiphysics RF Module 6.4, Application ID 10332:
//!    - Source: https://www.comsol.com/model/computing-the-radar-cross-section-of-a-perfectly-conducting-sphere-10332
//!    - PEC sphere normalized monostatic RCS $\sigma / (\pi r_0^2)$ in the Mie resonance region
//!      $r_0 / \lambda_0 \in [0.1, 0.8]$ (first Mie resonance peak at $r_0 / \lambda_0 = 0.16364$,
//!      $\sigma / (\pi r_0^2) \approx 3.655$) and high-frequency optical limit
//!      $\sigma / (\pi r_0^2) \to 1.0$ compared against 3D Physical Optics (`solve_po_scattering`).
//! 3. **`openems_wr42_waveguide`** — openEMS FDTD Tutorial `python/Tutorials/Rect_Waveguide.py`:
//!    - Source: https://github.com/thliebig/openEMS-Project
//!    - Standard K-band WR-42 waveguide ($a = 10.7\text{ mm}$, $b = 4.3\text{ mm}$), $20$–$26\text{ GHz}$
//!      ($f_c = 14.009\text{ GHz}$, center $f_0 = 24.0\text{ GHz}$, exact
//!      $\beta(24\text{ GHz}) = \sqrt{k_0^2 - (\pi / a)^2} = 408.42\text{ rad/m}$).
//!    - Compares both 3D Yee FDTD wideband pulse (`run_fdtd_waveguide_wideband`) and 3D Nédélec
//!      FEM + Loewner-AAA AFS (`solve_driven_3d` + `adaptive_frequency_sweep`) for matched
//!      transmission ($|S_{11}| < -20\text{ dB}$, $|S_{21}| \approx 0\text{ dB}$), phase constant,
//!      and passivity.
//! 4. **`comsol_coax_tlp`** — COMSOL Multiphysics RF Module 6.4, Application ID 14533:
//!    - Source: https://www.comsol.com/model/characteristic-parameters-of-a-coaxial-cable-14533
//!    - Coaxial cable ($r_{\text{in}} = 0.65\text{ mm}$, $r_{\text{out}} = 2.20\text{ mm}$,
//!      $\varepsilon_r = 2.2$, $\sigma = 5.8\times 10^7\text{ S/m}$): compares 2D Laplace FEM +
//!      skin-effect extraction (`TlineCrossSection::CoaxialFem2d`) against exact TEM analytic
//!      $Z_0 = 49.2866\,\Omega$, $C = 100.3834\text{ pF/m}$, $L = 243.8481\text{ nH/m}$.

use crate::common::*;
use num_complex::Complex64 as C64;
use omp::rf::farfield_bem::{
    mie_pec_sphere_monostatic_rcs, mie_pec_sphere_rcs, po_sphere, solve_po_scattering,
};
use omp::rf::fdtd::run_fdtd_waveguide_wideband;
use omp::rf::fem3d::{
    CavityOptions, DrivenOptions, FACE_CYL_BOTTOM, FACE_CYL_TOP, FACE_CYL_WALL, FACE_SPHERE_SHELL,
    FACE_X_MAX, FACE_X_MIN, FACE_Y_MAX, FACE_Y_MIN, FACE_Z_MAX, FACE_Z_MIN, RfBoundaryBc,
    RfTetMesh, analytic_cyl_cavity_tm010, analytic_rect_cavity_te101, analytic_sphere_cavity_tm011,
    solve_cavity_eigenmodes, solve_driven_3d,
};
use omp::rf::materials::{C0, RfMaterial};
use omp::rf::network::{AfsConfig, adaptive_frequency_sweep};
use omp::rf::tline::{TlineCrossSection, extract_tline_params};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct CavityModel {
    sigma_wall_s_m: f64,
    rect_a_m: f64,
    rect_b_m: f64,
    rect_d_m: f64,
    cyl_radius_m: f64,
    cyl_height_m: f64,
    sphere_radius_m: f64,
}

#[derive(Deserialize)]
struct RectCavityRef {
    analytic_f0_ghz: f64,
    analytic_q: f64,
}

#[derive(Deserialize)]
struct ComsolAndAnalyticCavityRef {
    comsol_f0_ghz: f64,
    comsol_q: f64,
    analytic_f0_ghz: f64,
    analytic_q: f64,
}

#[derive(Deserialize)]
struct CavityRef {
    rect_te101: RectCavityRef,
    cyl_tm010: ComsolAndAnalyticCavityRef,
    sphere_tm011: ComsolAndAnalyticCavityRef,
}

#[derive(Deserialize)]
struct CavityCase {
    model: CavityModel,
    reference: CavityRef,
}

#[derive(Deserialize)]
struct RcsModel {
    radius_m: f64,
    mie_r_over_lambda_min: f64,
    mie_r_over_lambda_max: f64,
    optical_r_over_lambda: Vec<f64>,
}

#[derive(Deserialize)]
struct MieCheckpoint {
    r_over_lambda: f64,
    sigma_norm: f64,
}

#[derive(Deserialize)]
struct RcsRef {
    first_mie_peak_r_over_lambda: f64,
    first_mie_peak_sigma_norm: f64,
    mie_checkpoints: Vec<MieCheckpoint>,
    optical_limit_sigma_norm: f64,
}

#[derive(Deserialize)]
struct RcsCase {
    model: RcsModel,
    reference: RcsRef,
}

#[derive(Deserialize)]
struct Wr42Model {
    width_a_m: f64,
    height_b_m: f64,
    f_min_hz: f64,
    f_center_hz: f64,
    f_max_hz: f64,
}

#[derive(Deserialize)]
struct Wr42Ref {
    fc_ghz: f64,
    beta_24ghz_rad_m: f64,
    matched_s11_max_db: f64,
    matched_s21_target_db: f64,
}

#[derive(Deserialize)]
struct Wr42Case {
    model: Wr42Model,
    reference: Wr42Ref,
}

#[derive(Deserialize)]
struct CoaxModel {
    r_inner_m: f64,
    r_outer_m: f64,
    eps_r: f64,
    tan_d: f64,
    sigma_cond_s_m: f64,
    freq_hz: f64,
}

#[derive(Deserialize)]
struct CoaxRef {
    z0_ohm: f64,
    c_pf_m: f64,
    l_nh_m: f64,
    eps_eff: f64,
}

#[derive(Deserialize)]
struct CoaxCase {
    model: CoaxModel,
    reference: CoaxRef,
}

#[derive(Deserialize)]
struct Dataset {
    comsol_cavity_resonators: CavityCase,
    comsol_rcs_pec_sphere: RcsCase,
    openems_wr42_waveguide: Wr42Case,
    comsol_coax_tlp: CoaxCase,
}

fn load_dataset() -> Dataset {
    cross_solver::parse_typed_checked("rf_benchmarks", include_str!("data/rf_benchmarks.json"))
}

#[test]
fn comsol_cavity_resonators_rect_cyl_sphere() {
    let ds = load_dataset();
    let m = &ds.comsol_cavity_resonators.model;
    let r = &ds.comsol_cavity_resonators.reference;

    // Benchmark copper wall material with exact sigma = 5.7e7 S/m from Application ID 14527.
    let copper_wall = RfMaterial::metal("Copper_57MS", m.sigma_wall_s_m, 0.0, 0.0, 8960.0, 385.0, 401.0);
    let regions = BTreeMap::new();

    // 1. Rectangular TE101 cavity (0.9 x 0.4 x 0.9 in = 22.86 x 10.16 x 22.86 mm, E along y).
    let (f_rect_an, q_rect_an) =
        analytic_rect_cavity_te101(m.rect_a_m, m.rect_b_m, m.rect_d_m, m.sigma_wall_s_m);
    assert_rel_close(f_rect_an * 1e-9, r.rect_te101.analytic_f0_ghz, 5e-4, "rect TE101 analytic f0");
    assert_rel_close(q_rect_an, r.rect_te101.analytic_q, 5e-4, "rect TE101 analytic Q");

    let rect_mesh = RfTetMesh::rectangular_box(m.rect_a_m, m.rect_b_m, m.rect_d_m, 6, 3, 6)
        .expect("rectangular cavity mesh");
    let mut rect_walls = BTreeMap::new();
    for tag in [FACE_X_MIN, FACE_X_MAX, FACE_Y_MIN, FACE_Y_MAX, FACE_Z_MIN, FACE_Z_MAX] {
        rect_walls.insert(tag, copper_wall.clone());
    }
    let rect_opts = CavityOptions {
        n_modes: 1,
        wall_tags: rect_walls,
        refine_complex_q: true,
        ..Default::default()
    };
    let rect_res = solve_cavity_eigenmodes(&rect_mesh, &regions, &rect_opts)
        .expect("rectangular cavity eigenmode solve");
    assert_eq!(rect_res.modes.len(), 1);
    let rect_mode = &rect_res.modes[0];
    let rect_f_ghz = rect_mode.freq_hz * 1e-9;
    // Coarse 6x3x6 Tet4 Nedelec mesh: O(h^2) dispersion error <= 2.5% on f0, and piecewise-constant
    // Tet4 H_t on walls gives O(h) surface-loss error <= 12% on Q_c.
    assert_rel_close(rect_f_ghz, r.rect_te101.analytic_f0_ghz, 0.025, "rect TE101 FEM f0 vs ref");
    assert_rel_close(rect_mode.q_c, r.rect_te101.analytic_q, 0.12, "rect TE101 FEM Q_c vs ref");
    let rect_qc_complex = rect_mode.q_complex.expect("complex Newton IBC Q refinement");
    assert_rel_close(rect_qc_complex, r.rect_te101.analytic_q, 0.12, "rect TE101 complex IBC Q vs ref");
    assert!(
        rect_mode.complex_residual.unwrap_or(1.0) < 1e-9,
        "rect TE101 complex IBC Newton residual should converge below 1e-9"
    );

    // 2. Cylindrical TM010 cavity (R = 0.48 in = 12.192 mm, h = 0.4 in = 10.16 mm).
    let (f_cyl_an, q_cyl_an) = analytic_cyl_cavity_tm010(m.cyl_radius_m, m.cyl_height_m, m.sigma_wall_s_m);
    assert_rel_close(f_cyl_an * 1e-9, r.cyl_tm010.analytic_f0_ghz, 1e-3, "cyl TM010 analytic f0");
    assert_rel_close(q_cyl_an, r.cyl_tm010.analytic_q, 1e-3, "cyl TM010 analytic Q");

    let cyl_mesh = RfTetMesh::cylinder(m.cyl_radius_m, m.cyl_height_m, 4, 18, 2)
        .expect("cylindrical cavity mesh");
    let mut cyl_walls = BTreeMap::new();
    for tag in [FACE_CYL_WALL, FACE_CYL_BOTTOM, FACE_CYL_TOP] {
        cyl_walls.insert(tag, copper_wall.clone());
    }
    let cyl_opts = CavityOptions {
        n_modes: 1,
        wall_tags: cyl_walls,
        ..Default::default()
    };
    let cyl_res = solve_cavity_eigenmodes(&cyl_mesh, &regions, &cyl_opts)
        .expect("cylindrical cavity eigenmode solve");
    assert_eq!(cyl_res.modes.len(), 1);
    let cyl_mode = &cyl_res.modes[0];
    let cyl_f_ghz = cyl_mode.freq_hz * 1e-9;
    // Coarse (nr=4, ntheta=18, nz=2) Tet4 cylinder: polygonal wall and piecewise-constant H_t give
    // <= 3% error on f0 and <= 15% error on wall-loss Q_c.
    assert_rel_close(cyl_f_ghz, r.cyl_tm010.comsol_f0_ghz, 0.03, "cyl TM010 FEM f0 vs COMSOL");
    assert_rel_close(cyl_f_ghz, r.cyl_tm010.analytic_f0_ghz, 0.03, "cyl TM010 FEM f0 vs analytic");
    assert_rel_close(cyl_mode.q_c, r.cyl_tm010.comsol_q, 0.15, "cyl TM010 FEM Q_c vs COMSOL");

    // 3. Spherical TM011 cavity (R = 13.5 mm; 3-fold degenerate dipole triplet).
    let (f_sph_an, q_sph_an) = analytic_sphere_cavity_tm011(m.sphere_radius_m, m.sigma_wall_s_m);
    assert_rel_close(f_sph_an * 1e-9, r.sphere_tm011.analytic_f0_ghz, 1e-3, "sphere TM011 analytic f0");
    assert_rel_close(q_sph_an, r.sphere_tm011.comsol_q, 5e-3, "sphere TM011 exact SI Q vs COMSOL");

    let sph_mesh = RfTetMesh::sphere_with_shells(m.sphere_radius_m, 1, 4)
        .expect("spherical cavity mesh");
    let mut sph_walls = BTreeMap::new();
    sph_walls.insert(FACE_SPHERE_SHELL, copper_wall);
    let sph_opts = CavityOptions {
        n_modes: 3,
        wall_tags: sph_walls,
        ..Default::default()
    };
    let sph_res = solve_cavity_eigenmodes(&sph_mesh, &regions, &sph_opts)
        .expect("spherical cavity eigenmode solve");
    assert_eq!(sph_res.modes.len(), 3);
    // Coarse n_subdiv=1, nr=4 icosphere (80 surface triangles, 800 tets): <= 3% on f0 across the
    // 3-fold degenerate TM011 triplet and <= 18% on piecewise-constant Tet4 surface-loss Q_c.
    for (idx, mode) in sph_res.modes.iter().enumerate() {
        let f_ghz = mode.freq_hz * 1e-9;
        assert_rel_close(f_ghz, r.sphere_tm011.comsol_f0_ghz, 0.03, &format!("sphere TM011 mode {idx} f0 vs COMSOL"));
        assert_rel_close(f_ghz, r.sphere_tm011.analytic_f0_ghz, 0.03, &format!("sphere TM011 mode {idx} f0 vs analytic"));
        assert_rel_close(mode.q_c, r.sphere_tm011.comsol_q, 0.18, &format!("sphere TM011 mode {idx} Q_c vs COMSOL"));
        assert_rel_close(mode.q_c, r.sphere_tm011.analytic_q, 0.18, &format!("sphere TM011 mode {idx} Q_c vs analytic"));
    }
}

#[test]
fn comsol_rcs_pec_sphere_mie_and_po_optical_limit() {
    let ds = load_dataset();
    let m = &ds.comsol_rcs_pec_sphere.model;
    let r = &ds.comsol_rcs_pec_sphere.reference;

    let r0 = m.radius_m;
    let geom_area = PI * r0 * r0;

    // 1. Scan Mie resonance region r0/lambda0 in [0.1, 0.8] and locate the first Mie peak.
    let n_scan = 701usize;
    let mut peak_rl = 0.0_f64;
    let mut peak_sigma_norm = -1.0_f64;
    for i in 0..n_scan {
        let rl = m.mie_r_over_lambda_min
            + (m.mie_r_over_lambda_max - m.mie_r_over_lambda_min) * (i as f64) / ((n_scan - 1) as f64);
        let freq_hz = rl * C0 / r0;
        let s_norm = mie_pec_sphere_monostatic_rcs(r0, freq_hz);
        if s_norm > peak_sigma_norm {
            peak_sigma_norm = s_norm;
            peak_rl = rl;
        }
    }
    close(
        peak_rl,
        r.first_mie_peak_r_over_lambda,
        0.002,
        "PEC sphere first Mie peak location r0/lambda0",
    );
    assert_rel_close(
        peak_sigma_norm,
        r.first_mie_peak_sigma_norm,
        0.002,
        "PEC sphere first Mie peak sigma/(pi*r0^2)",
    );

    // 2. Verify exact Mie series checkpoints across r0/lambda0 in [0.1, 0.8] and consistency with
    // full bistatic Mie evaluation at backscatter (theta = pi, phi = 0).
    for cp in &r.mie_checkpoints {
        let freq_hz = cp.r_over_lambda * C0 / r0;
        let mono = mie_pec_sphere_monostatic_rcs(r0, freq_hz);
        let bistatic = mie_pec_sphere_rcs(r0, freq_hz, PI, 0.0);
        assert_rel_close(
            mono,
            cp.sigma_norm,
            1e-3,
            &format!("Mie backscatter sigma/(pi*r0^2) at r0/lambda={}", cp.r_over_lambda),
        );
        assert_rel_close(
            bistatic.rcs_norm,
            mono,
            1e-10,
            &format!("bistatic(theta=pi) vs monostatic Mie at r0/lambda={}", cp.r_over_lambda),
        );
    }

    // 3. Compare high-frequency optical limit (sigma / (pi*r0^2) -> 1.0) against 3D Physical Optics
    // (`solve_po_scattering` on triangulated `po_sphere` with Gordon exact facet integration).
    // 48x96 lat/lon triangulation keeps chord phase error well below lambda/8 up to r0/lambda = 5.
    let facets = po_sphere(r0, 48, 96);
    for &rl in &m.optical_r_over_lambda {
        let freq_hz = rl * C0 / r0;
        let po = solve_po_scattering(
            &facets,
            freq_hz,
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            &[[0.0, 0.0, 1.0]],
        );
        assert!(po.lit_facets > 0, "upper hemisphere must have illuminated facets");
        let po_sigma_norm = po.rcs_m2[0] / geom_area;
        // Faceted 48x96 PO sphere converges within 2% of the optical limit sigma/(pi*r0^2) = 1.0.
        assert_rel_close(
            po_sigma_norm,
            r.optical_limit_sigma_norm,
            0.02,
            &format!("3D PO sphere optical limit sigma/(pi*r0^2) at r0/lambda={rl}"),
        );
    }
}

#[test]
fn openems_wr42_waveguide_fdtd_and_fem_afs() {
    let ds = load_dataset();
    let m = &ds.openems_wr42_waveguide.model;
    let r = &ds.openems_wr42_waveguide.reference;

    let a = m.width_a_m;
    let b = m.height_b_m;
    let f0 = m.f_center_hz;
    let k0_24 = 2.0 * PI * f0 / C0;
    let kc = PI / a;
    let beta_24_exact = (k0_24 * k0_24 - kc * kc).sqrt();
    assert_rel_close(beta_24_exact, r.beta_24ghz_rad_m, 1e-4, "WR-42 exact beta at 24 GHz");

    // 1. 3D Yee FDTD wideband single-pulse simulation across 20..=26 GHz (13 frequencies, 0.5 GHz step).
    let fdtd_len_m = 0.015;
    let fdtd_freqs: Vec<f64> = (0..=12).map(|i| m.f_min_hz + 0.5e9 * (i as f64)).collect();
    let fdtd = run_fdtd_waveguide_wideband(a, b, fdtd_len_m, None, &fdtd_freqs, 14.0);
    assert_rel_close(fdtd.cutoff_hz * 1e-9, r.fc_ghz, 5e-4, "WR-42 FDTD TE10 cutoff frequency");

    for (fi, &freq_hz) in fdtd.freqs_hz.iter().enumerate() {
        let s11_mag = fdtd.s11[fi].norm();
        let s21_mag = fdtd.s21[fi].norm();
        let s11_db = 20.0 * s11_mag.max(1e-12).log10();
        let s21_db = 20.0 * s21_mag.max(1e-12).log10();
        assert!(
            s11_db < r.matched_s11_max_db,
            "WR-42 FDTD |S11| at {:.2} GHz: {s11_db:.2} dB >= {:.1} dB",
            freq_hz * 1e-9,
            r.matched_s11_max_db
        );
        // 14 cells/lambda Yee FDTD with 10-cell CPML keeps |S21| within 0.5 dB of 0 dB across 20-26 GHz.
        close(
            s21_db,
            r.matched_s21_target_db,
            0.5,
            &format!("WR-42 FDTD |S21| [dB] at {:.2} GHz", freq_hz * 1e-9),
        );
        // Note: for slab = None, `run_fdtd_waveguide_wideband` sets reference-subtracted S11 = 0 by
        // definition; CPML/port matching is verified via |S21| here and via the 3D FEM-AFS sweep below.
        let power_sum = s11_mag * s11_mag + s21_mag * s21_mag;
        assert!(
            power_sum <= 1.02,
            "WR-42 FDTD passivity at {:.2} GHz: |S11|^2 + |S21|^2 = {power_sum:.4} > 1.02",
            freq_hz * 1e-9
        );
    }

    // Check FDTD TE10 propagation phase at 24 GHz (index 8 of 20.0..=26.0 GHz at 0.5 GHz step).
    let idx_24 = 8usize;
    assert!((fdtd.freqs_hz[idx_24] - f0).abs() < 1.0);
    let s21_24_exact = C64::from_polar(1.0, -beta_24_exact * fdtd_len_m);
    let phase_err_fdtd = (fdtd.s21[idx_24] / s21_24_exact).arg().abs();
    // 2nd-order Yee dispersion at 14 cells/lambda gives ~0.8% delta_beta/beta (~0.05 rad over 15 mm);
    // allow 0.18 rad (~3% on beta) to cover spatial/temporal staggering across the band.
    assert!(
        phase_err_fdtd < 0.18,
        "WR-42 FDTD phase error at 24 GHz: {phase_err_fdtd:.4} rad >= 0.18 rad"
    );

    // 2. 3D Nedelec FEM (`solve_driven_3d`) + Loewner-AAA Adaptive Frequency Sweep (20..=26 GHz).
    let fem_len_m = 0.012;
    let mesh = RfTetMesh::rectangular_box(a, b, fem_len_m, 6, 2, 8).expect("WR-42 Tet4 mesh");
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
            origin: [0.5 * a, 0.5 * b, fem_len_m],
            u_dir: [1.0, 0.0, 0.0],
            v_dir: [0.0, 1.0, 0.0],
            width_a: a,
            height_b: b,
            eps_r: C64::new(1.0, 0.0),
            mu_r: C64::new(1.0, 0.0),
            incident_amp: C64::new(0.0, 0.0),
        },
    );

    let afs_cfg = AfsConfig {
        f_start_hz: m.f_min_hz,
        f_stop_hz: m.f_max_hz,
        n_dense: 61, // 0.1 GHz spacing => index 40 is 24.0 GHz
        log_spacing: false,
        min_samples: 5,
        max_samples: 15,
        tol: 1e-3,
        max_order: 12,
    };
    let afs = adaptive_frequency_sweep(&afs_cfg, |freq_hz| {
        let opts = DrivenOptions {
            freq_hz,
            regions: BTreeMap::new(),
            bcs: bcs.clone(),
            interior_tbcs: Vec::new(),
            vol_source: None,
            extract_full_s_matrix: true,
        };
        let res = solve_driven_3d(&mesh, &opts)?;
        Ok(vec![res.s_matrix[0][0], res.s_matrix[1][0], res.s_matrix[0][1]])
    })
    .expect("WR-42 3D FEM + Loewner-AAA AFS");

    assert!(afs.converged, "WR-42 Loewner-AAA AFS should converge within 15 samples");
    assert!(
        afs.n_evals < afs.freqs_hz.len(),
        "AFS should require fewer full-wave solves ({}) than dense points ({})",
        afs.n_evals,
        afs.freqs_hz.len()
    );

    for (fi, (&freq_hz, resp)) in afs.freqs_hz.iter().zip(&afs.responses).enumerate() {
        let s11 = resp[0];
        let s21 = resp[1];
        let s12 = resp[2];
        let s11_mag = s11.norm();
        let s21_mag = s21.norm();
        let s11_db = 20.0 * s11_mag.max(1e-12).log10();
        let s21_db = 20.0 * s21_mag.max(1e-12).log10();
        assert!(
            s11_db < r.matched_s11_max_db,
            "WR-42 FEM-AFS |S11| at {:.2} GHz (idx {fi}): {s11_db:.2} dB >= {:.1} dB",
            freq_hz * 1e-9,
            r.matched_s11_max_db
        );
        close(
            s21_db,
            r.matched_s21_target_db,
            0.5,
            &format!("WR-42 FEM-AFS |S21| [dB] at {:.2} GHz", freq_hz * 1e-9),
        );
        // Note: for slab = None, `run_fdtd_waveguide_wideband` sets reference-subtracted S11 = 0 by
        // definition; CPML/port matching is verified via |S21| here and via the 3D FEM-AFS sweep below.
        let power_sum = s11_mag * s11_mag + s21_mag * s21_mag;
        assert!(
            power_sum <= 1.005,
            "WR-42 FEM-AFS passivity at {:.2} GHz: |S11|^2 + |S21|^2 = {power_sum:.6} > 1.005",
            freq_hz * 1e-9
        );
        assert!(
            (s21 - s12).norm() < 1e-4,
            "WR-42 FEM-AFS reciprocity at {:.2} GHz: |S21 - S12| = {:.3e}",
            freq_hz * 1e-9,
            (s21 - s12).norm()
        );
    }

    // Check FEM-AFS propagation phase at 24.0 GHz (index 40 on 61-point 20..=26 GHz grid).
    let fem_idx_24 = 40usize;
    assert!((afs.freqs_hz[fem_idx_24] - f0).abs() < 1.0);
    let s21_fem_exact = C64::from_polar(1.0, -beta_24_exact * fem_len_m);
    let phase_err_fem = (afs.responses[fem_idx_24][1] / s21_fem_exact).arg().abs();
    // 6x2x8 Tet4 Nedelec mesh (~10 cells/lambda_g at 24 GHz) gives <= 0.12 rad phase error over 12 mm.
    assert!(
        phase_err_fem < 0.12,
        "WR-42 FEM-AFS phase error at 24 GHz: {phase_err_fem:.4} rad >= 0.12 rad"
    );
}

#[test]
fn comsol_coax_tlp_fem2d_and_analytic() {
    let ds = load_dataset();
    let m = &ds.comsol_coax_tlp.model;
    let r = &ds.comsol_coax_tlp.reference;

    let fem = extract_tline_params(
        &TlineCrossSection::CoaxialFem2d {
            r_inner: m.r_inner_m,
            r_outer: m.r_outer_m,
            eps_r: m.eps_r,
            tan_d: m.tan_d,
            sigma_cond: m.sigma_cond_s_m,
            n_radial: 24,
            n_theta: 72,
        },
        m.freq_hz,
    )
    .expect("2D coaxial FEM parameter extraction");

    let analytic = extract_tline_params(
        &TlineCrossSection::Coaxial {
            r_inner: m.r_inner_m,
            r_outer: m.r_outer_m,
            eps_r: m.eps_r,
            tan_d: m.tan_d,
            sigma_cond: m.sigma_cond_s_m,
        },
        m.freq_hz,
    )
    .expect("analytic coaxial parameter extraction");

    // 24x72 log-spaced P1 annular mesh has ~0.15% discretization error; at 1 GHz copper skin-depth
    // internal inductance adds ~0.17% to L_ext, so 0.5% covers both against lossless TEM targets.
    assert_rel_close(fem.z0.re, r.z0_ohm, 0.005, "coax 2D FEM Re(Z0) vs analytic TEM");
    assert_rel_close(fem.c_f_m * 1e12, r.c_pf_m, 0.005, "coax 2D FEM C [pF/m] vs analytic TEM");
    assert_rel_close(fem.l_h_m * 1e9, r.l_nh_m, 0.005, "coax 2D FEM L [nH/m] vs analytic TEM");
    assert_rel_close(fem.eps_eff, r.eps_eff, 0.005, "coax 2D FEM eps_eff vs eps_r");

    // Direct FEM vs analytic coaxial (including identical skin-effect R_hf and L_int): pure P1 mesh error <= 0.4%.
    assert_rel_close(fem.z0.re, analytic.z0.re, 0.004, "coax 2D FEM vs analytic Re(Z0)");
    assert_rel_close(fem.c_f_m, analytic.c_f_m, 0.004, "coax 2D FEM vs analytic C");
    assert_rel_close(fem.l_h_m, analytic.l_h_m, 0.004, "coax 2D FEM vs analytic L");
    assert_rel_close(fem.r_ohm_m, analytic.r_ohm_m, 1e-12, "coax 2D FEM vs analytic skin-effect R");
    assert!(fem.alpha_np_m > 0.0, "copper skin-effect attenuation must be positive");
}
