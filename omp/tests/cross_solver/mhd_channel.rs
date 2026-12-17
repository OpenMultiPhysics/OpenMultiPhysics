//! Cross-solver comparison of OpenMultiPhysics's magnetohydrodynamics solvers (`omp::mhd::MhdDuctSolver2d`
//! coupled $(u, b_x)$ sparse FVM and optional 2D D2Q9 `omp-lbm` MHD) against COMSOL Multiphysics 6.4
//! (`acdc.hartmann_boundary_layer`: Hartmann Boundary Layer).
//!
//! Reference provenance:
//! - Solver: COMSOL Multiphysics 6.4 (6.4.0.257).
//! - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.acdc.hartmann_boundary_layer/models.acdc.hartmann_boundary_layer.pdf
//! - Gallery page: https://www.comsol.com/model/hartmann-boundary-layer-73451
//! - Date read: 2026-12-17.
//! - Published performance (informational only, never asserted on): Intel 12th-gen Core (Alder Lake,
//!   inferred), 1 socket, 4 cores, 32.46 GB RAM; 28,655 unknowns (+ 1 internal DOF); 4.708 s wall
//!   (4 s stationary solver); 3.12 GB peak memory.
//!
//! Model definition:
//! - Parallel plates of half-width $d = 1\text{ cm}$ ($2d = 2\text{ cm}$), length $L = 80d = 0.80\text{ m}$.
//! - Conducting fluid: $\rho = 1000\text{ kg/m}^3$, $\sigma = 10^7\text{ S/m}$, $\mu = 10^{-3}\text{ Pa}\cdot\text{s}$,
//!   mean speed $U_0 = 0.05\text{ m/s}$ ($Re = \rho U_0 (2d) / \mu = 1000$).
//! - Imposed transverse magnetic field $B_0 = \text{Ha} / (d \sqrt{\sigma / \mu})$ at three Hartmann
//!   numbers $\text{Ha} \in \{1, 10, 50\}$.
//! - Analytic velocity profile verified by COMSOL 6.4:
//!   $U(Y) / U_0 = (\cosh \text{Ha} - \cosh(\text{Ha}\,Y)) / (\cosh \text{Ha} - \sinh \text{Ha} / \text{Ha})$
//!   for $Y = y / d \in [-1, 1]$.

use crate::common::*;
use omp::mhd::{MhdDuctSolver2d, MhdFluidProps, hartmann_channel_exact, hartmann_number};
use serde::Deserialize;

#[derive(Deserialize)]
struct CenterlineEntry {
    ha: f64,
    ratio: f64,
}

#[derive(Deserialize)]
struct MhdModel {
    half_width_m: f64,
    rho_kg_m3: f64,
    sigma_s_m: f64,
    mu_pa_s: f64,
    u_mean_m_s: f64,
    hartmann_numbers: Vec<f64>,
}

#[derive(Deserialize)]
struct MhdRef {
    centerline_ratio_u0_over_umean: Vec<CenterlineEntry>,
}

#[derive(Deserialize)]
struct MhdDataset {
    model: MhdModel,
    reference: MhdRef,
}

fn load_dataset() -> MhdDataset {
    serde_json::from_str(include_str!("data/mhd_channel.json")).expect("parse data/mhd_channel.json")
}

#[test]
fn comsol_hartmann_boundary_layer_coupled_2d_fvm() {
    let ds = load_dataset();
    let m = &ds.model;
    let props = MhdFluidProps {
        rho_kg_m3: m.rho_kg_m3,
        mu_pa_s: m.mu_pa_s,
        cp_j_kg_k: 4180.0,
        k_w_m_k: 10.0,
        sigma_s_m: m.sigma_s_m,
        prandtl: m.mu_pa_s * 4180.0 / 10.0,
    };

    // High aspect-ratio insulating duct (b / a = 25) recovers the infinite parallel-plate Hartmann
    // profile along the symmetry plane z = 0 (side-wall Shercliff layer thickness delta_S ~ a / sqrt(Ha)).
    for (idx, &ha) in m.hartmann_numbers.iter().enumerate() {
        let b0 = ha / (m.half_width_m * (m.sigma_s_m / m.mu_pa_s).sqrt());
        assert_rel_close(hartmann_number(b0, m.half_width_m, m.sigma_s_m, m.mu_pa_s), ha, 1e-12, "Ha identity");

        let mut errs = Vec::new();
        for &(ny, nz) in &[(32usize, 16usize), (96usize, 24usize)] {
            let solver = MhdDuctSolver2d {
                half_height_a_m: m.half_width_m,
                half_width_b_m: 25.0 * m.half_width_m,
                ny,
                nz,
                c_hartmann: 0.0,
                c_side: 0.0,
            };
            let res = solver.solve(b0, m.u_mean_m_s, props).expect("MhdDuctSolver2d solve");

            // Extract centerline slice z = z_centers[0] and normalize by its own cross-stream mean
            // (eliminating the small O(a/b) side-wall displacement on the duct mean velocity).
            let slice: Vec<f64> = (0..ny).map(|iy| res.u_m_s[iy * nz]).collect();
            let u_bar_slice = slice.iter().sum::<f64>() / ny as f64;

            let mut l2_num = 0.0;
            let mut l2_den = 0.0;
            for (iy, &u_num) in slice.iter().enumerate() {
                let y = res.y_centers[iy];
                let (u_exact, _) = hartmann_channel_exact(y, m.half_width_m, ha, u_bar_slice, m.mu_pa_s);
                l2_num += (u_num - u_exact).powi(2);
                l2_den += u_exact * u_exact;
            }
            let l2_rel = (l2_num / l2_den).sqrt();
            errs.push(l2_rel);

            if ny == 96 {
                let ratio_got = slice[0] / u_bar_slice;
                let ratio_ref = ds.reference.centerline_ratio_u0_over_umean[idx].ratio;
                assert_rel_close(
                    ratio_got,
                    ratio_ref,
                    0.015,
                    &format!("Hartmann Ha={ha} centerline flatness u(0)/u_mean"),
                );
            }
        }
        // Fine grid (96 cells across half-width, ~2 cells per Hartmann layer even at Ha = 50)
        // agrees with COMSOL/analytic profile within 2.5% L2 and improves upon the coarse grid.
        assert!(
            errs[1] < 0.025,
            "Hartmann Ha={ha}: fine L2 error {:.4} >= 0.025 (coarse {:.4})",
            errs[1],
            errs[0]
        );
        assert!(
            errs[1] <= errs[0] + 1e-3,
            "Hartmann Ha={ha}: fine error {:.4} did not improve over coarse {:.4}",
            errs[1],
            errs[0]
        );
    }
}

#[test]
fn comsol_hartmann_boundary_layer_lbm_2d() {
    if !require_lbm() {
        return;
    }
    let ds = load_dataset();
    let m = &ds.model;

    // 2D periodic D2Q9 LBM Hartmann channel at Ha = 1 and Ha = 10 (insulated side walls, wall_c = 0).
    // Uses kinematic viscosity nu_eff = 1e-4 m^2/s (tau = 0.80) at matching dimensionless Ha so LBM
    // reaches steady state in < 2 s wall time while reproducing the exact same dimensionless profile.
    let rho = m.rho_kg_m3;
    let nu = 1.0e-4;
    let mu = rho * nu;
    let sigma = 1000.0;
    let l_half = 0.016;
    let lx = 0.016;
    let ly = 0.034; // 34 rows, 32 active fluid rows -> half-width = 16 mm

    for &(ha, t_end) in &[(1.0_f64, 4.0_f64), (10.0_f64, 2.0_f64)] {
        let b_y = ha / (l_half * (sigma / mu).sqrt());
        let (_, dpdx) = hartmann_channel_exact(0.0, l_half, ha, 0.02, mu);

        let mut bld = B::new(&format!("COMSOL Hartmann LBM Ha={ha}"), "");
        let dom = bld.add(
            "cfd_domain",
            "Channel",
            0.0,
            0.0,
            &[
                ("dim", ch("2D (D2Q9, x–y plane)")),
                ("cells", i(34)),
                ("fluid", ch("Custom")),
                ("rho", n(rho)),
                ("nu", n(nu)),
                ("gravity", b(false)),
                ("u_inf", f(FnSpec::Const { v: 0.0 })),
                ("dir", v3(1.0, 0.0, 0.0)),
                ("init_flow", b(false)),
                ("bc_x", ch("Periodic")),
                ("bc_y", ch("No-slip walls")),
                ("u_ref", n(0.05)),
                ("u_lat", n(0.05)),
                ("t_ramp", n(0.0)),
                ("frame_px", i(34)),
                ("mhd_b_vec", v3(0.0, b_y, 0.0)),
                ("mhd_sigma", n(sigma)),
                ("mhd_e_vec", v3(0.0, 0.0, 0.0)),
                ("mhd_wall_c", n(0.0)),
            ],
        );
        bld.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [lx, ly], 0.0));
        let drive = bld.add(
            "cfd_body",
            "Drive",
            -120.0,
            120.0,
            &[
                ("source", ch("Porous / fan blockage")),
                ("porous_center", v3(0.0, 0.0, 0.0)),
                ("porous_size", v3(lx, ly, 1.0)),
                ("porous_k", n(0.0)),
                ("forchheimer_c2", n(0.0)),
                ("fan_dp0", n(dpdx * lx)),
                ("fan_dir", v3(1.0, 0.0, 0.0)),
                ("fan_slope", n(0.0)),
            ],
        );
        bld.con(drive, "domain", dom, "objects");

        let mut p = bld.p;
        p.study.kind = StudyKind::Transient;
        p.study.gravity = [0.0; 3];
        p.study.t_end = t_end;
        p.study.dt = 0.1;
        p.study.out_dt = t_end;

        let r = run(&p, 0);
        assert_run_finite("hartmann_lbm", &r);
        let d_viz = &r.cfd.as_ref().expect("CFD viz").domains[0];
        let frame = d_viz.frames.last().expect("final frame");
        let (nx, ny, dx) = (frame.w, frame.h, d_viz.dx);

        let mut rows = Vec::new();
        for iy in 1..(ny - 1) {
            let y_rel = ((iy as f64 + 0.5) - 0.5 * ny as f64) * dx;
            let u_row = (0..nx).map(|ix| frame.ua[iy * nx + ix] as f64).sum::<f64>() / nx as f64;
            rows.push((y_rel, u_row));
        }
        let u_mean = rows.iter().map(|&(_, u)| u).sum::<f64>() / rows.len() as f64;
        let mut l2_num = 0.0;
        let mut l2_den = 0.0;
        for &(y_rel, u_num) in &rows {
            let (u_ex, _) = hartmann_channel_exact(y_rel, l_half, ha, u_mean, mu);
            l2_num += (u_num - u_ex).powi(2);
            l2_den += u_ex * u_ex;
        }
        let l2_rel = (l2_num / l2_den).sqrt();
        assert!(l2_rel < 0.03, "LBM Hartmann Ha={ha}: L2 error {l2_rel:.4} >= 0.03");
    }
}
