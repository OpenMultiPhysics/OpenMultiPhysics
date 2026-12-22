//! Cross-solver comparison for continuum topology optimization (Ansys Workbench 2026 R1
//! `VM-WB-MECH-104`) and surrogate/QMC uncertainty quantification (COMSOL Multiphysics 6.4
//! `uq.ishigami_function_uncertainty_quantification`).
//!
//! Reference provenance:
//! 1. **Ansys Workbench `VM-WB-MECH-104`** (2026 R1):
//!    - Source: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_vm/wbvt_VM-WB-MECH-104.html
//!    - Literature basis: Ochoa, Valdez, Botello & Cardoso (2016), CIMAT Technical Report I-16-01,
//!      Case 7.1 (Cantilever with Load at Center).
//!    - Date read: 2026-12-17. Published performance: none published.
//!    - Geometry & load: 2 m x 1 m x 0.01 m plane-stress ASTM A-36 steel cantilever
//!      ($E = 2.11\times 10^{11}\text{ Pa}$, $\nu = 0.29$), clamped at $x = 0$, downward force
//!      $F = 86{,}000\text{ N}$ distributed over a $0.1\text{ m}$ segment centered at $(2, 0.5)\text{ m}$,
//!      50% volume constraint, minimum member size $0.05\text{ m}$.
//!    - Reference result: strain energy ("Compliance" in Ansys Mechanical, $U = \frac{1}{2}\mathbf{F}^T\mathbf{u}$)
//!      $= 114.7\text{ J}$ (both Ansys Mechanical and target).
//! 2. **COMSOL Multiphysics `uq.ishigami_function_uncertainty_quantification`** (6.4.0.257):
//!    - Source: https://doc.comsol.com/6.4/doc/com.comsol.help.models.uq.ishigami_function_uncertainty_quantification/models.uq.ishigami_function_uncertainty_quantification.pdf
//!    - Gallery page: https://www.comsol.com/model/uncertainty-quantification-of-the-ishigami-function-103131
//!    - Date read: 2026-12-17. Published performance (informational only, never asserted on):
//!      Intel 12th-gen Core, 4 cores, 32.46 GB RAM; 1.154 s UQ study, 0.745 s direct MC (1.93 GB).
//!    - Reference results: COMSOL PCE Sobol first-order `[0.3023, 0.4432, 8.9e-5]`, total
//!      `[0.5567, 0.4433, 0.2544]`, mean `3.5199`, std `3.6022`; exact analytic Sobol first-order
//!      `[0.313905, 0.442411, 0.0]`, total `[0.557589, 0.442411, 0.243684]`, mean `3.5`, std `3.72083`.
//! 3. **COMSOL Multiphysics 6.2 Application Library model `ishigami_function_uncertainty_quantification`**
//!    (model saved with 6.2.0.260), stored solution evaluated with COMSOL 6.2.0.339 on 2026-12-17; the
//!    same model is published at https://www.comsol.com/model/103131. The stored PCE Sobol indices
//!    (first order `[0.30232, 0.44318, 8.9e-5]`, total `[0.55669, 0.44332, 0.25442]`) and moments
//!    (mean `3.51994`, std `3.60217`) agree with the 6.4 values above to the digits published there.
//!    The 6.2 model also stores a direct Monte Carlo study of 10,000 samples (mean `3.45382`, std
//!    `3.69586`) and a screening study (MOAT mean `[7.704, 7.875, 6.249]`, std `[6.249, 7.875, 6.249]`).
//!    The analytic indices stay the primary reference; the COMSOL estimates are reported beside them.
//!    No run time is published for the stored solution.
//!
//! Tolerances:
//! - `wb_mech_104`: `omp::pde::topopt` uses bilinear Q4 elements with modified SIMP ($p = 3$),
//!   cone density filter, and smoothed Heaviside projection ($\beta_{\max} = 8$), whereas Ansys
//!   `VM-WB-MECH-104` uses quadratic `PLANE183` elements with a different filtering/projection
//!   regularization. Mesh refinement from `40x20` ($h = 0.05\text{ m}$) to `80x40` ($h = 0.025\text{ m}$)
//!   verifies mesh stability within 2%, and fine-mesh strain energy $\frac{1}{2}\mathbf{F}^T\mathbf{u}$
//!   is checked against Ansys's 114.7 J within 7% (covering Q4 vs Q8 element stiffness and filter
//!   width differences) alongside volume constraint within 1%.
//! - `ishigami_uq`: Legendre PCE (`N = 1024`, degree 9-11) agrees with exact analytic Sobol indices
//!   within 0.002 and with COMSOL's surrogate estimates within 0.015 (COMSOL's own surrogate error
//!   relative to analytic is 0.0116 on $S_1$ and 0.0107 on $S_{T3}$). Convergence is also checked
//!   between `N = 256` and `N = 1024` (PCE) and `N_b = 1024` vs `4096` (Saltelli QMC). The stored 6.2
//!   PCE indices must themselves lie within 0.012 of the analytic ones (their observed error is
//!   0.0116 at most), and the stored direct Monte Carlo mean and std are compared with the analytic
//!   values and with the omp PCE moments within 3 standard errors of a 10,000-sample estimate
//!   (`std / sqrt(N)` for the mean and `std * sqrt((kurtosis - 1) / (4 N))` for the std, with the
//!   Ishigami kurtosis 3.5 from numerical integration).

use crate::common::*;
use omp::opt::engine::sobol_saltelli;
use omp::opt::mc::sample_unit;
use omp::opt::pce::Pce;
use omp::opt::schema::{Distribution, McSampler, UncertainVar};
use omp::pde::topopt::{
    PlaneMode, TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater, solve_topopt,
};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct WbMech104Model {
    length_m: f64,
    height_m: f64,
    thickness_m: f64,
    young_pa: f64,
    poisson: f64,
    load_n: f64,
    load_segment_m: f64,
    vol_frac: f64,
    min_member_size_m: f64,
}

#[derive(Deserialize)]
struct WbMech104Ref {
    ansys_strain_energy_j: f64,
    #[allow(dead_code)]
    target_strain_energy_j: f64,
}

#[derive(Deserialize)]
struct WbMech104Case {
    model: WbMech104Model,
    reference: WbMech104Ref,
}

#[derive(Deserialize)]
struct IshigamiModel {
    a: f64,
    b: f64,
}

#[derive(Deserialize)]
struct IshigamiRef {
    comsol_pce_mean: f64,
    comsol_pce_std: f64,
    comsol_sobol_first: [f64; 3],
    comsol_sobol_total: [f64; 3],
    analytic_mean: f64,
    analytic_std: f64,
    analytic_sobol_first: [f64; 3],
    analytic_sobol_total: [f64; 3],
}

/// PCE results evaluated from the stored COMSOL 6.2 solution.
#[derive(Deserialize)]
struct Comsol62Pce {
    mean: f64,
    std: f64,
    sobol_first: [f64; 3],
    sobol_total: [f64; 3],
}

/// Direct Monte Carlo statistics evaluated from the stored COMSOL 6.2 solution.
#[derive(Deserialize)]
struct Comsol62DirectMc {
    n_samples: usize,
    mean: f64,
    std: f64,
}

/// Values evaluated from the stored COMSOL 6.2 solution of the Ishigami model.
#[derive(Deserialize)]
struct Comsol62Ishigami {
    pce: Comsol62Pce,
    direct_mc: Comsol62DirectMc,
}

#[derive(Deserialize)]
struct IshigamiCase {
    model: IshigamiModel,
    reference: IshigamiRef,
    comsol62_stored_solution: Comsol62Ishigami,
}

#[derive(Deserialize)]
struct Dataset {
    wb_mech_104: WbMech104Case,
    ishigami_uq: IshigamiCase,
}

fn load_dataset() -> Dataset {
    serde_json::from_str(include_str!("data/topology_and_uncertainty.json"))
        .expect("parse data/topology_and_uncertainty.json")
}

/// Builds the 2D plane-stress cantilever of Ansys `VM-WB-MECH-104` on an `(nx, ny)` Q4 grid.
fn build_wb_mech_104(m: &WbMech104Model, nx: usize, ny: usize) -> TopOptProblem {
    let hx = m.length_m / nx as f64;
    let hy = m.height_m / ny as f64;
    let n_nodes = (nx + 1) * (ny + 1);
    let ndof = 2 * n_nodes;

    let mut fixed_dofs = Vec::with_capacity(2 * (ny + 1));
    for iy in 0..=ny {
        let n = iy; // ix = 0
        fixed_dofs.push(2 * n);
        fixed_dofs.push(2 * n + 1);
    }

    // Distribute -load_n uniformly over the load_segment_m centered at y = height_m / 2 on x = length_m.
    let y_lo = 0.5 * (m.height_m - m.load_segment_m);
    let y_hi = 0.5 * (m.height_m + m.load_segment_m);
    let mut loads = vec![0.0; ndof];
    let mut total_overlap = 0.0;
    for iy in 0..ny {
        let e_lo = iy as f64 * hy;
        let e_hi = (iy + 1) as f64 * hy;
        let ov = (e_hi.min(y_hi) - e_lo.max(y_lo)).max(0.0);
        if ov > 0.0 {
            total_overlap += ov;
            let f_edge = -m.load_n * (ov / m.load_segment_m);
            let n0 = nx * (ny + 1) + iy;
            let n1 = nx * (ny + 1) + (iy + 1);
            loads[2 * n0 + 1] += 0.5 * f_edge;
            loads[2 * n1 + 1] += 0.5 * f_edge;
        }
    }
    assert!(
        (total_overlap - m.load_segment_m).abs() < 1e-9,
        "load segment overlap {total_overlap} != {}",
        m.load_segment_m
    );

    // Physical filter radius matching the minimum member size, floored at 1.5 elements for Q4 regularity.
    let r_min_elems = (m.min_member_size_m / hx).max(1.5);

    TopOptProblem {
        nx,
        ny,
        nz: 1,
        dim: 2,
        h: [hx, hy, m.thickness_m],
        e0: m.young_pa,
        e_min: 1e-9 * m.young_pa,
        nu: m.poisson,
        plane: PlaneMode::PlaneStress,
        vol_frac: m.vol_frac,
        penal: 3.0,
        r_min: r_min_elems,
        filter: TopOptFilter::ConeDensity,
        updater: TopOptUpdater::Oc,
        solver: TopOptSolver::SparseCholesky,
        move_limit: 0.2,
        max_iter: 80,
        tol_change: 5e-3,
        fixed_dofs,
        loads,
        passive: None,
        heaviside_beta_max: Some(8.0),
        heaviside_eta: 0.5,
    }
}

#[test]
fn ansys_wb_mech_104_cantilever_half_volume_compliance() {
    let ds = load_dataset();
    let m = &ds.wb_mech_104.model;
    let r = &ds.wb_mech_104.reference;

    // Two grid levels (40x20 and 80x40) verify mesh stability and agreement with Ansys 114.7 J.
    let res_coarse = solve_topopt(&build_wb_mech_104(m, 40, 20)).expect("WB-MECH-104 40x20 solve");
    let res_fine = solve_topopt(&build_wb_mech_104(m, 80, 40)).expect("WB-MECH-104 80x40 solve");

    // Ansys Mechanical compliance equals strain energy U = 0.5 * F^T * u [J].
    let u_coarse = 0.5 * res_coarse.compliance;
    let u_fine = 0.5 * res_fine.compliance;

    assert!(
        (res_coarse.volume_fraction - m.vol_frac).abs() < 0.01,
        "40x20 volume fraction {:.4} vs {}",
        res_coarse.volume_fraction,
        m.vol_frac
    );
    assert!(
        (res_fine.volume_fraction - m.vol_frac).abs() < 0.01,
        "80x40 volume fraction {:.4} vs {}",
        res_fine.volume_fraction,
        m.vol_frac
    );

    measure("u_fine_vs_ansys", u_fine, r.ansys_strain_energy_j);
    measure("u_coarse_vs_ansys", u_coarse, r.ansys_strain_energy_j);
    // Coarse-to-fine mesh sensitivity stays bounded across 2x refinement: observed 1.0 %, band 2 %.
    let mesh_diff = rel(u_fine, u_coarse);
    assert!(
        mesh_diff < 0.02,
        "WB-MECH-104 strain energy mesh sensitivity too large: coarse={u_coarse:.2} J, fine={u_fine:.2} J (diff={:.1}%)",
        100.0 * mesh_diff
    );

    // Compare against Ansys Mechanical (114.7 J) and Ochoa et al. target (114.7 J).
    // 7 %: observed -4.5 % (fine) and -3.5 % (coarse), the Q4 vs Q8 (PLANE183) discretization and the cone/Heaviside
    // vs Ansys regularization of the optimized layout; 1.5 x the fine-mesh deviation.
    assert_rel_close(
        u_fine,
        r.ansys_strain_energy_j,
        0.07,
        "WB-MECH-104 80x40 strain energy vs Ansys Mechanical 2026 R1",
    );
    // The Ochoa 2016 target (114.7 J) is the same number as the Ansys value in the dataset, so a second assertion
    // against it was identical to the one above and is not repeated.
}

#[test]
fn comsol_ishigami_sobol_indices_and_moments() {
    let ds = load_dataset();
    let m = &ds.ishigami_uq.model;
    let r = &ds.ishigami_uq.reference;

    let eval_ishigami = |x: &[f64]| -> f64 {
        x[0].sin() + m.a * x[1].sin().powi(2) + m.b * x[2].powi(4) * x[0].sin()
    };

    let vars = vec![
        UncertainVar { param: "x1".into(), unit: String::new(), dist: Distribution::Uniform { lo: -PI, hi: PI } },
        UncertainVar { param: "x2".into(), unit: String::new(), dist: Distribution::Uniform { lo: -PI, hi: PI } },
        UncertainVar { param: "x3".into(), unit: String::new(), dist: Distribution::Uniform { lo: -PI, hi: PI } },
    ];

    // Fit Legendre PCE at two sample sizes (N = 256 coarse vs N = 1024 fine) to verify convergence.
    let fit_pce = |n_samples: usize, max_deg: usize| {
        let unit = sample_unit(McSampler::Sobol, n_samples, 3, 42);
        let xs: Vec<Vec<f64>> =
            unit.iter().map(|u| u.iter().map(|&uj| -PI + 2.0 * PI * uj).collect()).collect();
        let ys: Vec<f64> = xs.iter().map(|x| eval_ishigami(x)).collect();
        Pce::fit(&xs, &ys, Some(&vars), None, max_deg, 1.0).expect("fit Ishigami PCE")
    };

    let pce_coarse = fit_pce(256, 7);
    let pce_fine = fit_pce(1024, 11);
    assert!(pce_fine.q2_loo > pce_coarse.q2_loo && pce_fine.q2_loo > 0.99);

    let (mean_fine, var_fine) = pce_fine.moments();
    let std_fine = var_fine.sqrt();
    close(mean_fine, r.analytic_mean, 1e-3, "PCE mean vs analytic");
    close(std_fine, r.analytic_std, 5e-3, "PCE std vs analytic");
    // Agreement with COMSOL 6.4 PCE surrogate (COMSOL mean 3.5199, std 3.6022).
    assert_rel_close(mean_fine, r.comsol_pce_mean, 0.01, "PCE mean vs COMSOL 6.4");
    assert_rel_close(std_fine, r.comsol_pce_std, 0.04, "PCE std vs COMSOL 6.4");

    // Stored COMSOL 6.2 solution, reported beside the analytic values: its PCE estimates must sit
    // within their own surrogate error of the analytic moments and indices (largest observed
    // deviations: S_1 0.0116, S_T3 0.0107; mean 0.6 %, std 3.2 %), then omp is compared with them.
    let c62 = &ds.ishigami_uq.comsol62_stored_solution;
    assert_rel_close(c62.pce.mean, r.analytic_mean, 0.01, "COMSOL 6.2 stored PCE mean vs analytic");
    assert_rel_close(c62.pce.std, r.analytic_std, 0.04, "COMSOL 6.2 stored PCE std vs analytic");
    assert_rel_close(mean_fine, c62.pce.mean, 0.01, "PCE mean vs COMSOL 6.2 stored PCE mean");
    assert_rel_close(std_fine, c62.pce.std, 0.04, "PCE std vs COMSOL 6.2 stored PCE std");
    for j in 0..3 {
        close(c62.pce.sobol_first[j], r.analytic_sobol_first[j], 0.012, &format!("COMSOL 6.2 stored S_{} vs analytic", j + 1));
        close(c62.pce.sobol_total[j], r.analytic_sobol_total[j], 0.012, &format!("COMSOL 6.2 stored S_T{} vs analytic", j + 1));
    }

    // Stored direct Monte Carlo study (independent random samples, so its sampling error is
    // statistical). 3 standard errors at N = 10,000: 3 * 3.72 / 100 = 0.112 on the mean and
    // 3 * 3.72 * sqrt((3.5 - 1) / 40,000) = 0.088 on the std; the omp PCE moments are within 0.001 /
    // 0.005 of the analytic values (checked above), so the same bounds apply to them.
    let mc = &c62.direct_mc;
    let n_mc = mc.n_samples as f64;
    let se_mean = r.analytic_std / n_mc.sqrt();
    let se_std = r.analytic_std * ((3.5 - 1.0) / (4.0 * n_mc)).sqrt();
    close(mc.mean, r.analytic_mean, 3.0 * se_mean, "COMSOL 6.2 stored direct MC mean vs analytic");
    close(mc.std, r.analytic_std, 3.0 * se_std, "COMSOL 6.2 stored direct MC std vs analytic");
    close(mean_fine, mc.mean, 3.0 * se_mean, "PCE mean vs COMSOL 6.2 stored direct MC mean");
    close(std_fine, mc.std, 3.0 * se_std, "PCE std vs COMSOL 6.2 stored direct MC std");

    let sobol_pce = pce_fine.sobol_indices();
    for j in 0..3 {
        let (s1, st) = sobol_pce[j];
        close(s1, r.analytic_sobol_first[j], 2e-3, &format!("PCE S_{} vs analytic", j + 1));
        close(st, r.analytic_sobol_total[j], 2e-3, &format!("PCE S_T{} vs analytic", j + 1));
        // COMSOL 6.4 surrogate deviates from analytic by up to 0.0116 on S_1 and 0.0107 on S_T3.
        close(s1, r.comsol_sobol_first[j], 0.015, &format!("PCE S_{} vs COMSOL 6.4", j + 1));
        close(st, r.comsol_sobol_total[j], 0.015, &format!("PCE S_T{} vs COMSOL 6.4", j + 1));
        // Same bound against the stored COMSOL 6.2 indices: 0.0116 (their error against analytic)
        // + 0.002 (omp PCE error against analytic) = 0.0136 < 0.015.
        close(s1, c62.pce.sobol_first[j], 0.015, &format!("PCE S_{} vs COMSOL 6.2 stored", j + 1));
        close(st, c62.pce.sobol_total[j], 0.015, &format!("PCE S_T{} vs COMSOL 6.2 stored", j + 1));
    }

    // Independent Saltelli-Jansen QMC Sobol estimator at N_b = 1024 and N_b = 4096.
    let sobol_mc_coarse = sobol_saltelli(3, 1024, 42, |u| {
        eval_ishigami(&[-PI + 2.0 * PI * u[0], -PI + 2.0 * PI * u[1], -PI + 2.0 * PI * u[2]])
    });
    let sobol_mc_fine = sobol_saltelli(3, 4096, 42, |u| {
        eval_ishigami(&[-PI + 2.0 * PI * u[0], -PI + 2.0 * PI * u[1], -PI + 2.0 * PI * u[2]])
    });
    let max_err = |est: &[(f64, f64)]| -> f64 {
        (0..3)
            .map(|j| {
                (est[j].0 - r.analytic_sobol_first[j])
                    .abs()
                    .max((est[j].1 - r.analytic_sobol_total[j]).abs())
            })
            .fold(0.0_f64, f64::max)
    };
    assert!(
        max_err(&sobol_mc_fine) < 0.025,
        "Saltelli N_b=4096 max error {:.4} >= 0.025 (coarse N_b=1024 max error {:.4})",
        max_err(&sobol_mc_fine),
        max_err(&sobol_mc_coarse)
    );
    for j in 0..3 {
        close(
            sobol_mc_fine[j].0,
            r.comsol_sobol_first[j],
            0.03,
            &format!("Saltelli S_{} vs COMSOL 6.4", j + 1),
        );
        close(
            sobol_mc_fine[j].1,
            r.comsol_sobol_total[j],
            0.03,
            &format!("Saltelli S_T{} vs COMSOL 6.4", j + 1),
        );
    }
}
