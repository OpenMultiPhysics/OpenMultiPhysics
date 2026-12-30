//! 2D Bloch–Floquet periodic FEM, Salisbury resistive-sheet TBC absorber, 2D scattered-field FEM
//! echo width, 2.5D Lee–Sun–Cendes boundary-mode eigensolver, and 2D Nodal DG-TD (P2, LSERK4)
//! validation benchmarks.
//!
//! # Independent References
//! - Oblique TE/TM dielectric slab Fresnel reflection/transmission & TM Brewster angle
//!   $\theta_B = \arctan(\sqrt{\varepsilon_r}) = \arctan(2) = 63.4349^\circ$ for $\varepsilon_r = 4$:
//!   $R_{\text{TM}}(\theta_B) = 0$ identically (D. M. Pozar, *Microwave Engineering*, 4th ed., 2011, Ch. 1).
//! - Salisbury screen absorber ($R_s = \eta_0 = 376.73\,\Omega/\text{sq}$ at $d = \lambda/4$ in front
//!   of PEC backing): input admittance $Y_{\text{in}} = 1/R_s + 0 = 1/\eta_0 \Rightarrow R_0 = 0$,
//!   absorption $A = 1$ (W. W. Salisbury, U.S. Patent 2,599,944, 1952; Knott, Shaeffer & Tuley,
//!   *Radar Cross Section*, 2nd ed., 2004).
//! - 2D infinite PEC circular cylinder bistatic/monostatic echo width Mie series:
//!   C. A. Balanis, *Advanced Engineering Electromagnetics*, 2nd ed., Wiley, 2012, §11.2.
//! - 2.5D Lee–Sun–Cendes mixed Nédélec + P1 cross-section boundary modes:
//!   WR-90 TE10 cutoff $f_c = c_0 / (2a) = 6.5571\text{ GHz}$ and coaxial TEM $n_{\text{eff}} = \sqrt{\varepsilon_r}$
//!   (J.-F. Lee, D.-K. Sun & Z. J. Cendes, *IEEE Trans. Microw. Theory Tech.* 39(8):1262–1271, 1991;
//!   J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., 2014, §8.2).
//! - 2D Nodal DG-TD (P2 triangles, Rankine–Hugoniot upwind flux, 5-stage LSERK4):
//!   PEC rectangular cavity TM11 resonance $f_{11} = \frac{c_0}{2}\sqrt{L_x^{-2} + L_y^{-2}}$ and
//!   long-time energy conservation (J. S. Hesthaven & T. Warburton, *Nodal Discontinuous Galerkin
//!   Methods*, Springer, 2008, Ch. 6).

use crate::common::*;
use num_complex::Complex64 as C64;
use omp::pde::mesh::SimplexMesh;
use omp_core::rf::dgtd::run_dgtd_cavity_mode;
use omp_core::rf::fem2d::{
    BoundaryModeConfig, FloquetBacking, FloquetConfig, FloquetInclusion, ModeKind,
    Scattered2dConfig, Scatterer2d, ScattererMaterial, TbcSheetKind, TbcSheetSpec,
    fresnel_slab_oblique, pec_cylinder_echo_width, solve_boundary_modes_2d, solve_floquet_2d,
    solve_scattered_2d,
};
use omp_core::rf::materials::{C0, ETA0, RfMaterial};
use std::f64::consts::PI;

#[test]
fn floquet_2d_oblique_slab_te_tm_and_brewster_angle() {
    let freq = 10.0e9;
    let eps_r = 4.0;
    let thick = 0.0075; // lambda_0 / 4 = lambda_d / 2 -> at normal incidence |R|=0; oblique tests nontrivial R, T.
    let lx = 0.030;
    let x0 = 0.5 * (lx - thick);
    let x1 = x0 + thick;
    let mat = RfMaterial::dielectric("Slab4", eps_r, 0.0, 1000.0, 1000.0, 1.0);

    // 1. Oblique TE and TM at theta = 35 deg against exact fresnel_slab_oblique.
    for is_tm in [false, true] {
        let theta = 35.0;
        let cfg = FloquetConfig {
            length_x: lx,
            period_y: 0.010,
            nx_phys: 48,
            ny: 8,
            pml_cells: 10,
            theta_inc_deg: theta,
            is_tm,
            inclusions: vec![FloquetInclusion::Rect {
                x_min: x0,
                x_max: x1,
                y_min: 0.0,
                y_max: 0.010,
                material: mat.clone(),
            }],
            ..Default::default()
        };
        let res = solve_floquet_2d(&cfg, freq).expect("Floquet oblique slab solve");
        let (r_ex, t_ex) = fresnel_slab_oblique(
            freq,
            theta,
            thick,
            C64::new(eps_r, 0.0),
            C64::new(1.0, 0.0),
            is_tm,
        );
        let label = if is_tm { "TM" } else { "TE" };
        // Q4 bilinear mesh (~24 cells/lambda_d): 0.02 magnitude tolerance on |R0| and |T0|.
        assert_abs_below(res.r_0.norm(), r_ex.norm(), 0.02, &format!("Floquet {label} 35deg |R0|"));
        assert_abs_below(res.t_0.norm(), t_ex.norm(), 0.02, &format!("Floquet {label} 35deg |T0|"));
        assert!(
            res.power_balance_err < 1e-3,
            "Floquet {label} power balance err {:.3e} >= 1e-3",
            res.power_balance_err
        );
    }

    // 2. TM Brewster angle for eps_r = 4: theta_B = atan(2) = 63.4349 deg => |R0| = 0 identically.
    let theta_b = 2.0_f64.atan().to_degrees();
    let cfg_b = FloquetConfig {
        length_x: lx,
        period_y: 0.010,
        nx_phys: 60,
        ny: 8,
        pml_cells: 12,
        theta_inc_deg: theta_b,
        is_tm: true,
        inclusions: vec![FloquetInclusion::Rect {
            x_min: x0,
            x_max: x1,
            y_min: 0.0,
            y_max: 0.010,
            material: mat,
        }],
        ..Default::default()
    };
    let res_b = solve_floquet_2d(&cfg_b, freq).expect("Floquet Brewster solve");
    let (r_b_ex, _) = fresnel_slab_oblique(
        freq,
        theta_b,
        thick,
        C64::new(eps_r, 0.0),
        C64::new(1.0, 0.0),
        true,
    );
    assert!(r_b_ex.norm() < 1e-12, "exact Brewster reflection must vanish");
    assert!(
        res_b.r_0.norm() < 0.02,
        "Floquet TM Brewster |R0| = {:.4} >= 0.02 at theta_B = {theta_b:.3} deg",
        res_b.r_0.norm()
    );
}

#[test]
fn floquet_2d_salisbury_screen_perfect_absorption() {
    // Salisbury screen at 10 GHz (lambda = 30 mm): resistive sheet R_s = eta_0 placed lambda/4 = 7.5 mm
    // ahead of a PEC backing wall at x = L_x.
    let freq = 10.0e9;
    let lambda = C0 / freq;
    let spacer = 0.25 * lambda;
    let lx = 0.030;
    let cfg = FloquetConfig {
        length_x: lx,
        period_y: 0.010,
        nx_phys: 60,
        ny: 6,
        pml_cells: 10,
        theta_inc_deg: 0.0,
        is_tm: false,
        tbc_sheets: vec![TbcSheetSpec {
            x_pos: lx - spacer,
            kind: TbcSheetKind::resistive(ETA0),
        }],
        backing: Some(FloquetBacking::Pec),
        ..Default::default()
    };
    let res = solve_floquet_2d(&cfg, freq).expect("Salisbury screen solve");
    assert!(res.r_0.norm() < 0.02, "Salisbury |R0| = {:.4} >= 0.02", res.r_0.norm());
    assert!(res.absorption > 0.98, "Salisbury absorption = {:.4} <= 0.98", res.absorption);
    assert!(
        res.power_balance_err < 1e-3,
        "Salisbury power balance error = {:.3e} >= 1e-3",
        res.power_balance_err
    );
}

#[test]
fn scattered_2d_fem_pec_cylinder_matches_mie_echo_width() {
    // 2D PEC cylinder of radius a = 0.03 m at f = 3 GHz (lambda = 0.10 m, ka = 1.885).
    let freq = 3.0e9;
    let radius = 0.03;
    let cfg = Scattered2dConfig {
        lx: 0.24,
        ly: 0.24,
        nx_phys: 48,
        ny_phys: 48,
        pml_cells: 8,
        pml_order: 3,
        pml_kappa: 1.0,
        phi_inc_deg: 0.0,
        is_tm: false, // TE (Ez)
        n_far_angles: 72,
        nff_inset_cells: 3,
        temp_k: 293.15,
        scatterers: vec![Scatterer2d::Circle {
            cx: 0.0,
            cy: 0.0,
            radius,
            kind: ScattererMaterial::Pec,
        }],
    };
    let res = solve_scattered_2d(&cfg, freq).expect("2D scattered-field PEC cylinder solve");
    // Monostatic backscatter (phi = pi) and forward scatter (phi = 0).
    let exact_back = pec_cylinder_echo_width(freq, radius, PI, false);
    let exact_fwd = pec_cylinder_echo_width(freq, radius, 0.0, false);
    // Staircased Cartesian Q4 representation of circular cylinder (h = 5 mm = a/6): 12% tolerance.
    assert_rel_below(
        res.monostatic_sigma_2d_m,
        exact_back,
        0.12,
        "2D scattered-field FEM PEC cylinder monostatic echo width vs Mie",
    );
    assert_rel_below(
        res.sigma_2d_m[0],
        exact_fwd,
        0.12,
        "2D scattered-field FEM PEC cylinder forward echo width vs Mie",
    );
}

#[test]
fn boundary_modes_2p5d_wr90_te10_and_coax_tem() {
    // 1. WR-90 rectangular waveguide cross-section (a = 22.86 mm, b = 10.16 mm) at 10 GHz:
    //    dominant TE10 cutoff f_c = c0 / (2a) = 6.5571 GHz.
    let (a, b) = (0.02286, 0.01016);
    let freq = 10.0e9;
    let fc_exact = C0 / (2.0 * a);
    let neff_exact = (1.0 - (fc_exact / freq).powi(2)).sqrt();
    let rect_mesh = SimplexMesh::rectangle(0.0, 0.0, a, b, 12, 6).expect("WR-90 2D mesh");
    let modes_wr90 = solve_boundary_modes_2d(
        &rect_mesh,
        freq,
        &BoundaryModeConfig {
            num_modes: 3,
            region_materials: vec![RfMaterial::vacuum()],
            ..Default::default()
        },
    )
    .expect("WR-90 2.5D modes");
    let m0 = &modes_wr90[0];
    assert_eq!(m0.kind, ModeKind::Te, "WR-90 dominant mode must be TE");
    assert_rel_below(m0.cutoff_hz, fc_exact, 0.01, "WR-90 2.5D TE10 cutoff vs c0/(2a)");
    assert_rel_below(m0.n_eff.re, neff_exact, 0.01, "WR-90 2.5D TE10 n_eff");

    // 2. Dielectric-filled coaxial cable (eps_r = 2.25 => TEM n_eff = 1.5 exactly, f_c = 0).
    let eps_r: f64 = 2.25;
    let n_tem_exact = eps_r.sqrt();
    let coax_mesh = SimplexMesh::annulus(0.0, 0.0, 0.001, 0.0035, 5, 24).expect("coax annulus mesh");
    let modes_coax = solve_boundary_modes_2d(
        &coax_mesh,
        5.0e9,
        &BoundaryModeConfig {
            num_modes: 2,
            region_materials: vec![RfMaterial::dielectric("PTFE225", eps_r, 0.0, 2200.0, 1000.0, 0.25)],
            ..Default::default()
        },
    )
    .expect("coax 2.5D modes");
    let mc = &modes_coax[0];
    assert_eq!(mc.kind, ModeKind::Tem, "coaxial dominant mode must be TEM");
    assert_abs_below(mc.n_eff.re, n_tem_exact, 1e-3, "coax TEM n_eff vs sqrt(eps_r)");
}

#[test]
fn dgtd_2d_p2_lserk4_cavity_resonance_and_energy_conservation() {
    // 2D rectangular PEC cavity (Lx = 0.03 m, Ly = 0.02 m) excited in exact TM11 mode:
    // f_11 = (c0/2)*sqrt(1/Lx^2 + 1/Ly^2) = 9.0076 GHz.
    let (lx, ly): (f64, f64) = (0.03, 0.02);
    let f11_exact = 0.5 * C0 * (1.0 / (lx * lx) + 1.0 / (ly * ly)).sqrt();
    let res = run_dgtd_cavity_mode(lx, ly, 6, 4, 2, 10).expect("DG-TD P2 cavity mode");
    let f_peak = res.peak_freq_hz.expect("DG-TD FFT peak frequency");
    // P2 nodal DG + 5-stage LSERK4 over 10 periods: < 1% frequency error and < 1% upwind energy drift.
    assert_rel_below(f_peak, f11_exact, 0.01, "DG-TD P2 TM11 resonance frequency vs analytic");
    assert!(
        res.energy_drift_rel < 0.01,
        "DG-TD P2 LSERK4 relative energy drift {:.4e} >= 0.01",
        res.energy_drift_rel
    );
}
