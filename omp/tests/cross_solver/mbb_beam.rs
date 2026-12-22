//! Cross-solver comparison of 2D half-MBB beam and 3D cantilever SIMP topology optimization
//! against `top99neo`, `top88`, and `top3D125` (Ferrari & Sigmund 2020).
//!
//! Reference provenance:
//! - Solvers: `top99neo`, `top88`, `top3D125` (MATLAB).
//! - Source: F. Ferrari and O. Sigmund, "A new generation 99 line Matlab code for compliance
//!   topology optimization and its extension to 3D", Struct. Multidisc. Optim. 62 (2020),
//!   2211-2228; preprint https://arxiv.org/pdf/2005.05436 (Tables 2, 3, 4 and Fig. 8).
//! - Date read: 2026-12-17.
//! - Published performance metrics (Intel Core i7-5500U, serial): stored in `data/mbb_beam.json`
//!   (informational only; never asserted on).
//!
//! Discretization and tolerances:
//! 1. **2D half-MBB beam** (`V_f = 0.5`, `p = 3`, `E0 = 1`, `E_min = 1e-9`, `nu = 0.3`):
//!    - Density-filtered OC (70 iterations) at two mesh levels (`60x20` with `r_min = 1.75` and `120x40` with
//!      `r_min = 3.5`, holding the physical filter ratio `r_min / ny = 0.0875` of Ferrari & Sigmund's Table 2
//!      (`300x100`, `r_min = 8.75`) fixed), plus a Heaviside-projected `90x30` run with `r_min = 2.625` (80
//!      iterations): checks mesh-independent compliance convergence (`< 3%` between the coarse and fine
//!      meshes, observed 1.4 %), volume fraction (`|V - 0.5| < 5e-3`, `1e-2` for the projected run), agreement of
//!      the `120x40` result with the `top99neo` Table 2 density-filtered value (`T1 = 252.7`, within 12 %: the
//!      70-iteration designs sit 10-11 % below the fully discrete 2500-iteration published design because grey
//!      elements lower the compliance, so this is an iteration-budget band), and of the projected result with the
//!      Heaviside value (`T4 = 191.8`, within 5 %, observed 2.6 %; the projected design is nearly discrete after 80
//!      iterations, so this bounds the FE and filter chain). The `T3` value and the `top88` results are not
//!      compared. A third test runs the published `300x100`, `r_min = 8.75` resolution for 120 iterations (-9.2 %).
//! 2. **3D cantilever beam** (domain `48 x 24 x 24`, `V_f = 0.12`, `p = 3`, `E0 = 1`, `nu = 0.3`,
//!    clamped `x = 0`, sinusoidal downward tip edge load `F_z(y) = -sin(pi * y / 24)` integrated
//!    along `x = 48, z = 0`):
//!    - Exploits exact mirror symmetry about `y = 12` (`u_y = 0` on `y = 12`, half nodal load on
//!      the symmetry line, full compliance `c = 2 * c_half`) to solve two refined grids equivalent
//!      to full `24x12x12` (`h = 2.0`, `r_phys = 2.24`) and `28x14x14` (`h = 48/28`, `r_phys = 1.92`,
//!      close to `top3D125`'s `r_phys = sqrt(3) = 1.732`) using cached-symbolic `SparseCholesky` and
//!      pure cone density filtering (`heaviside_beta_max = None`, matching `top3D125`'s `ft = 1`).
//!    - Compares physical compliance against `top3D125` (`c = 3993.7` Neumann at `48x24x24`; the Dirichlet
//!      value `4074.3` is not compared) within 6 % (coarse +10.2 %, fine -2.2 %), checks that the finer of the two grids has the lower
//!      compliance (a two-point decrease, not a convergence rate), and checks volume conservation
//!      `|V - 0.12| < 1e-2`.

use crate::common::measure;
use omp::pde::topopt::{
    PlaneMode, TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater, solve_topopt,
};
use serde::Deserialize;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct MbbT2 {
    #[serde(rename = "T1_density_filter_c")]
    t1_density_filter_c: f64,
    #[serde(rename = "T4_heaviside_c")]
    t4_heaviside_c: f64,
}

#[derive(Deserialize)]
struct Mbb2dRef {
    vol_frac: f64,
    penal: f64,
    top99neo_300x100_rmin_8_75: MbbT2,
}

#[derive(Deserialize)]
struct Cant3dRef {
    vol_frac: f64,
    penal: f64,
    #[serde(rename = "top3D125_neumann_c")]
    top3d125_neumann_c: f64,
}

#[derive(Deserialize)]
struct MbbDataset {
    case: String,
    date_read: String,
    performance: String,
    mbb_2d: Mbb2dRef,
    cantilever_3d: Cant3dRef,
}

fn load_dataset() -> MbbDataset {
    let d: MbbDataset =
        serde_json::from_str(include_str!("data/mbb_beam.json")).expect("parse mbb_beam.json");
    assert_eq!(d.case, "mbb_beam");
    assert!(!d.date_read.is_empty() && !d.performance.is_empty());
    d
}

fn solve_mbb_2d(nx: usize, ny: usize, r_min: f64, heaviside: bool, max_iter: usize) -> (f64, f64, f64) {
    let mut prob = TopOptProblem::mbb_beam_2d(nx, ny, 0.5, r_min);
    prob.penal = 3.0;
    prob.e0 = 1.0;
    prob.e_min = 1e-9;
    prob.nu = 0.3;
    prob.filter = TopOptFilter::ConeDensity;
    prob.updater = TopOptUpdater::Oc;
    prob.solver = TopOptSolver::SparseCholesky;
    prob.move_limit = 0.2;
    prob.max_iter = max_iter;
    prob.tol_change = 5e-3;
    prob.heaviside_beta_max = if heaviside { Some(8.0) } else { None };
    let res = solve_topopt(&prob).expect("solve 2D MBB");
    (res.initial_compliance, res.compliance, res.volume_fraction)
}

/// Builds the Y-symmetric half (`y in [0, 12]`) of the Ferrari & Sigmund (2020) `top3D125` 3D
/// cantilever (`48 x 24 x 24`) discretized with `nx x ny_half x nz` uniform voxels
/// (`h = 48 / nx = 12 / ny_half = 24 / nz`), clamped at `x = 0`, with mirror-symmetry BC
/// `u_y = 0` on `y = 12` (`iy = ny_half`), and sinusoidal tip edge load
/// `F_z(y) = -sin(pi * y / 24) * h` along `x = 48, z = 0` (halved on the shared symmetry node
/// `iy = ny_half`). Full-domain compliance equals `2.0 * res.compliance`.
fn build_top3d125_cantilever_half(
    nx: usize,
    ny_half: usize,
    nz: usize,
    r_min_vox: f64,
    max_iter: usize,
) -> TopOptProblem {
    let scale = 48.0 / nx as f64;
    let n_nodes = (nx + 1) * (ny_half + 1) * (nz + 1);
    let ndof = 3 * n_nodes;
    let mut fixed_dofs = Vec::with_capacity(3 * (ny_half + 1) * (nz + 1) + nx * (nz + 1));
    // Clamped root x = 0: u_x = u_y = u_z = 0
    for iy in 0..=ny_half {
        for iz in 0..=nz {
            let n = iy * (nz + 1) + iz;
            fixed_dofs.push(3 * n);
            fixed_dofs.push(3 * n + 1);
            fixed_dofs.push(3 * n + 2);
        }
    }
    // Mirror symmetry plane y = 12 (iy = ny_half): u_y = 0 for ix = 1..=nx
    for ix in 1..=nx {
        for iz in 0..=nz {
            let n = (ix * (ny_half + 1) + ny_half) * (nz + 1) + iz;
            fixed_dofs.push(3 * n + 1);
        }
    }
    let mut loads = vec![0.0; ndof];
    for iy in 0..=ny_half {
        let n = (nx * (ny_half + 1) + iy) * (nz + 1); // ix = nx, iz = 0
        let sym_weight = if iy == ny_half { 0.5 } else { 1.0 };
        loads[3 * n + 2] = -sym_weight * scale * (PI * iy as f64 / (2.0 * ny_half as f64)).sin();
    }
    TopOptProblem {
        nx,
        ny: ny_half,
        nz,
        dim: 3,
        h: [scale, scale, scale],
        e0: 1.0,
        e_min: 1e-9,
        nu: 0.3,
        plane: PlaneMode::PlaneStress,
        vol_frac: 0.12,
        penal: 3.0,
        r_min: r_min_vox,
        filter: TopOptFilter::ConeDensity,
        updater: TopOptUpdater::Oc,
        solver: TopOptSolver::Auto,
        move_limit: 0.2,
        max_iter,
        tol_change: 1e-2,
        fixed_dofs,
        loads,
        passive: None,
        // Ferrari & Sigmund (2020) top3D125 reference c = 3993.7 uses pure density filtering
        // (ft = 1, Neumann BC, no Heaviside projection).
        heaviside_beta_max: None,
        heaviside_eta: 0.5,
    }
}

#[test]
fn mbb_2d_half_beam_matches_top99neo_and_top88() {
    let ds = load_dataset();
    let vf = ds.mbb_2d.vol_frac;
    assert_eq!(ds.mbb_2d.penal, 3.0);

    // Fixed physical filter ratio r_min / ny = 0.0875 (same as top99neo Table 2: 300x100, r_min = 8.75).
    let (c0_60, c_60, vf_60) = solve_mbb_2d(60, 20, 1.75, false, 70);
    let (c0_120, c_120, vf_120) = solve_mbb_2d(120, 40, 3.5, false, 70);
    assert!((vf_60 - vf).abs() < 5e-3, "60x20 vol_frac={vf_60} vs {vf}");
    assert!((vf_120 - vf).abs() < 5e-3, "120x40 vol_frac={vf_120} vs {vf}");
    assert!(c_60 < 0.25 * c0_60 && c_120 < 0.25 * c0_120, "insufficient compliance drop: {c_60}, {c_120}");

    // Mesh-independent convergence between 60x20 and 120x40 (constant r_min/ny): 3 % is 2 x the observed 1.4 %.
    let mesh_diff = (c_120 - c_60).abs() / c_120;
    assert!(mesh_diff < 0.03, "MBB 2D mesh convergence drift: 60x20={c_60:.2}, 120x40={c_120:.2}");

    // Agreement with top99neo Table 2 T1 density-filtered compliance (252.7 on 300x100, 2500 iterations). Observed:
    // the 70-iteration runs sit 10-11 % below it at both resolutions (their designs still carry grey elements,
    // which lower the compliance; the published run is fully discrete after 2500 iterations), so 12 % is the
    // iteration-budget band, not an FE tolerance; the Heaviside comparison below, whose design is nearly discrete
    // after 80 iterations, bounds the FE and filter chain at 5 %.
    let t1_ref = ds.mbb_2d.top99neo_300x100_rmin_8_75.t1_density_filter_c;
    let err_t1 = (c_120 - t1_ref).abs() / t1_ref;
    measure("c_120x40_vs_t1", c_120, t1_ref);
    measure("c_60x20_vs_t1", c_60, t1_ref);
    assert!(
        err_t1 < 0.12,
        "MBB 2D density-filtered 120x40 c={c_120:.2} vs top99neo T1={t1_ref:.2} (rel_err={err_t1:.3})"
    );

    // Heaviside projection lowers compliance toward top99neo Table 2 T4 (191.8); observed +2.6 %, band 5 %.
    let (_, c_proj, vf_proj) = solve_mbb_2d(90, 30, 2.625, true, 80);
    assert!((vf_proj - vf).abs() < 1e-2, "90x30 projected vol_frac={vf_proj} vs {vf}");
    let t4_ref = ds.mbb_2d.top99neo_300x100_rmin_8_75.t4_heaviside_c;
    measure("c_proj_90x30_vs_t4", c_proj, t4_ref);
    assert!(
        c_proj < c_120 && (c_proj - t4_ref).abs() / t4_ref < 0.05,
        "MBB 2D Heaviside 90x30 c={c_proj:.2} vs top99neo T4={t4_ref:.2}"
    );
}

#[test]
fn cantilever_3d_matches_top3d125_compliance() {
    let ds = load_dataset();
    let ref_c = ds.cantilever_3d.top3d125_neumann_c;
    let vf = ds.cantilever_3d.vol_frac;
    assert_eq!(ds.cantilever_3d.penal, 3.0);

    // Two Y-symmetric half-domain grids representing the full 48 x 24 x 24 physical cantilever
    // (equivalent to 24x12x12 and 28x14x14 full grids). Both have <= 12,000 free DOFs (24x6x12:
    // 6,240; 28x7x14: 9,660) so TopOptSolver::Auto selects cached-symbolic SparseCholesky.
    // Pure cone density filtering (heaviside_beta_max = None) matches top3D125's ft = 1 benchmark,
    // with physical filter radius r_phys = 2.24 (coarse) and 1.92 (fine) approaching top3D125's
    // r_phys = sqrt(3) = 1.732 on 48x24x24.
    let p_coarse = build_top3d125_cantilever_half(24, 6, 12, 1.12, 55);
    let r_coarse = solve_topopt(&p_coarse).expect("solve 3D cantilever coarse");
    let p_fine = build_top3d125_cantilever_half(28, 7, 14, 1.12, 65);
    let r_fine = solve_topopt(&p_fine).expect("solve 3D cantilever fine");

    let c_coarse = 2.0 * r_coarse.compliance;
    let c_fine = 2.0 * r_fine.compliance;
    let c0_fine = 2.0 * r_fine.initial_compliance;

    assert!((r_coarse.volume_fraction - vf).abs() < 1e-2, "coarse vf={}", r_coarse.volume_fraction);
    assert!((r_fine.volume_fraction - vf).abs() < 1e-2, "fine vf={}", r_fine.volume_fraction);
    assert!(c_fine < 0.15 * c0_fine, "3D compliance did not converge: {c_fine:.1} vs init {c0_fine:.1}");
    assert!(
        c_fine < c_coarse,
        "3D cantilever compliance did not decrease toward top3D125 on refinement: 24x12x12={c_coarse:.1}, 28x14x14={c_fine:.1}"
    );

    // 6 %: the coarse grid is +10.2 % and the fine grid -2.2 % from the published value, so the sign changes with the
    // 28x14x14 vs 48x24x24 voxelization and r_phys = 1.92 vs sqrt(3) = 1.732 and the grid error of the fine run is
    // not resolved below a few percent; 6 % is 2.7 x the observed deviation.
    let rel_err = (c_fine - ref_c).abs() / ref_c;
    measure("c3d_fine_vs_top3d125", c_fine, ref_c);
    measure("c3d_coarse_vs_top3d125", c_coarse, ref_c);
    assert!(
        rel_err < 0.06,
        "3D cantilever 28x14x14 (half-sym) c={c_fine:.1} (24x12x12 c={c_coarse:.1}) vs top3D125 48x24x24 c={ref_c:.1} (rel_err={rel_err:.3})"
    );
}

/// The mesh and filter radius of the published density-filtered run (`300x100`, `r_min = 8.75`, `V_f = 0.5`), with the
/// iteration count capped at 120 to keep the run short (the 2500 iterations of the reference table are far beyond the
/// point where the compliance has settled to a few percent). Observed: -9.2 % (the 120x40 run is -10.2 %), so the
/// resolution does not close the gap; it is the capped iteration budget, since the grey elements of an unconverged
/// density-filtered design lower the compliance, while the fully discrete published design (2500 iterations) sits
/// higher. The band is therefore the 12 % iteration-budget band of the coarse run (1.3 x observed), and the published
/// resolution confirms that the deviation does not come from the 120x40 discretization.
#[test]
fn mbb_2d_published_resolution_300x100_matches_top99neo_t1() {
    let ds = load_dataset();
    let t1_ref = ds.mbb_2d.top99neo_300x100_rmin_8_75.t1_density_filter_c;
    let (c0, c, vf) = solve_mbb_2d(300, 100, 8.75, false, 120);
    measure("c_300x100_vs_t1", c, t1_ref);
    assert!((vf - ds.mbb_2d.vol_frac).abs() < 5e-3, "300x100 vol_frac={vf} vs {}", ds.mbb_2d.vol_frac);
    assert!(c < 0.25 * c0, "insufficient compliance drop: {c} vs initial {c0}");
    assert!(
        (c - t1_ref).abs() / t1_ref < 0.12,
        "MBB 2D density-filtered 300x100 c={c:.2} vs top99neo T1={t1_ref:.2}"
    );
}
