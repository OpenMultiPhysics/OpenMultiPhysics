//! Cross-solver comparison of 3D SIMP topology optimization on the Michell cantilever against
//! SimScale Topology Optimization (CPU) and the published reference of Sigmund, Aage & Andreassen
//! (2016) `[SAA16]`.
//!
//! Reference provenance:
//! - Solver: SimScale Topology Optimization (CPU), runs computed 2026-11-19 (page updated
//!   2026-12-09).
//! - Source: https://www.simscale.com/docs/validation-cases/topology-optimization/
//! - Literature reference: O. Sigmund, N. Aage & E. Andreassen (2016), "On the (non-)optimality
//!   of Michell structures", Struct. Multidisc. Optim. 54(2), 361-373,
//!   doi:10.1007/s00158-016-1420-7 (`[SAA16]`, Tables 2 and 3).
//! - Date read: 2026-12-27.
//! - Published performance metrics (SimScale CPU hexahedral runs, informational only and never
//!   asserted on): `32x64x8` (16,384 elems, 383 iters) 19 min 45 s; `48x96x12 f=0.15` (55,296
//!   elems, 320 iters) 18 min 06 s; `64x128x16` (131,072 elems, 355 iters) 50 min 08 s;
//!   `48x96x12` volume-fraction sweep `f = 0.10..0.50` 7 min 37 s to 20 min 36 s. Recorded in
//!   `data/simscale_topopt_michell.json`.
//!
//! Model definition and symmetry reduction:
//! - Full design domain: Michell cantilever of proportions `W : L : t = 1 : 2 : 1/4` measuring
//!   `25 x 50 x 6.25 mm` (`W = 0.025 m`, span `L = 0.050 m`, thickness `t = 0.00625 m`, aspect
//!   ratio `a = L / W = 2.0`), clamped on the `25 x 6.25 mm` base (`x = 0`), with total transverse
//!   load `F = 1000 N` along `+y` distributed uniformly over the central fifth of the free end
//!   (`x = L`, `y in [-W/10, +W/10]`, `z in [-t/2, +t/2]`).
//! - Material and SIMP setup: `E = 210 GPa`, `nu = 0.3`, penalty `p = 3`, density cone filter
//!   `r_min = 1.2` elements, smoothed Heaviside projection continuation up to `beta = 16`.
//! - Exact quarter-domain reduction: thickness mirror symmetry on `z = 0` (`u_z = 0`) and
//!   mid-depth load antisymmetry on `y = 0` (`u_x = u_z = 0`, `u_y` free) reduce the problem to
//!   `x in [0, L]`, `y in [0, W/2]`, `z in [0, t/2]` carrying `F_quarter = F / 4 = 250 N` over
//!   `y in [0, W/10]`, `z in [0, t/2]`. Full-domain compliance is `C = 4 * C_quarter`, and the
//!   dimensionless normalized compliance is `Phi = (C * E * t / F^2) * f * a`.
//! - Aligning the longest axis (`L`) along `ix` keeps the cross-sectional sparse-Cholesky front
//!   compact (`17 x 5` nodes on the quarter model of SimScale's full `32x64x8` mesh), allowing the
//!   exact `32x64x8` resolution and a `24x48x6` volume-fraction sweep (`f = 0.15, 0.30, 0.50`) to
//!   run well within one minute in release mode.
//!
//! Tolerances:
//! - Volume conservation `|V - f| < 1e-2` (Heaviside continuation with discrete OC update).
//! - Exact `32x64x8` mesh (`f = 0.15`): `Phi` within 10% of SimScale's published `55.01` and
//!   `[SAA16]` `54.53` (covers differences in optimizer OC vs SimScale, 95-iteration budget vs
//!   383 iterations at `move_limit = 0.01`, quarter-domain filter boundary, and non-convex
//!   `beta = 16` continuation; SimScale itself sits +0.9% to +3.1% above `[SAA16]`).
//! - `24x48x6` volume-fraction sweep (`f = 0.15, 0.30, 0.50`): verifies the U-shaped `Phi(f)`
//!   minimum near `f = 0.30` and agreement within 15% of SimScale's finer `48x96x12` sweep
//!   (accounts for the coarser `24x48x6` voxelization, where `32x64x8` already sits +4.4% above
//!   `48x96x12`).

use crate::common::{cross_solver, measure};
use omp::pde::topopt::{
    PlaneMode, TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater, solve_topopt,
};
use serde::Deserialize;

const L_SPAN: f64 = 0.050;
const W_DEPTH: f64 = 0.025;
const T_THICK: f64 = 0.00625;
const ASPECT_A: f64 = L_SPAN / W_DEPTH; // 2.0

#[derive(Deserialize)]
struct SetupRef {
    load_n: f64,
    e_pa: f64,
    nu: f64,
    penal: f64,
    r_min_elems: f64,
}

#[derive(Deserialize)]
struct MeshRunRef {
    label: String,
    vol_frac: f64,
    saa16_phi: f64,
    simscale_phi: f64,
    simscale_continuous_c_j: f64,
    wall_time_s: u64,
}

#[derive(Deserialize)]
struct SweepRunRef {
    vol_frac: f64,
    saa16_phi: f64,
    simscale_phi: f64,
    wall_time_s: u64,
}

#[derive(Deserialize)]
struct MichellDataset {
    setup: SetupRef,
    mesh_refinement_f015: Vec<MeshRunRef>,
    volume_fraction_sweep_48x96x12: Vec<SweepRunRef>,
}

fn load_dataset() -> MichellDataset {
    cross_solver::parse_typed_checked(
        "simscale_topopt_michell",
        include_str!("data/simscale_topopt_michell.json"),
    )
}

/// Builds the exact quarter-symmetry (`y in [0, W/2]`, `z in [0, t/2]`) 3D Michell cantilever
/// corresponding to full mesh `(2 * ny_half) x nx x (2 * nz_half)` (width x span x thickness).
///
/// Full-domain compliance equals `4.0 * res.compliance`.
fn build_michell_quarter(
    nx: usize,
    ny_half: usize,
    nz_half: usize,
    vol_frac: f64,
    setup: &SetupRef,
    max_iter: usize,
) -> TopOptProblem {
    let h = L_SPAN / nx as f64;
    assert!(
        ((ny_half as f64 * h) - 0.5 * W_DEPTH).abs() < 1e-12
            && ((nz_half as f64 * h) - 0.5 * T_THICK).abs() < 1e-12,
        "voxel grid ({nx}, {ny_half}, {nz_half}) must have cubic cells matching 2 : 0.5 : 0.125"
    );

    let n_nodes = (nx + 1) * (ny_half + 1) * (nz_half + 1);
    let ndof = 3 * n_nodes;
    let nid = |ix: usize, iy: usize, iz: usize| (ix * (ny_half + 1) + iy) * (nz_half + 1) + iz;

    let mut fixed_dofs = Vec::with_capacity(
        3 * (ny_half + 1) * (nz_half + 1)
            + 2 * nx * (nz_half + 1)
            + nx * (ny_half + 1),
    );
    // Clamped base at x = 0 (ix = 0): u_x = u_y = u_z = 0
    for iy in 0..=ny_half {
        for iz in 0..=nz_half {
            let n = nid(0, iy, iz);
            fixed_dofs.push(3 * n);
            fixed_dofs.push(3 * n + 1);
            fixed_dofs.push(3 * n + 2);
        }
    }
    // Thickness mirror symmetry at z = 0 (iz = 0): u_z = 0
    for ix in 1..=nx {
        for iy in 0..=ny_half {
            let n = nid(ix, iy, 0);
            fixed_dofs.push(3 * n + 2);
        }
    }
    // Mid-depth antisymmetry at y = 0 (iy = 0) under transverse +y load: u_x = u_z = 0, u_y free
    for ix in 1..=nx {
        for iz in 0..=nz_half {
            let n = nid(ix, 0, iz);
            fixed_dofs.push(3 * n);
            fixed_dofs.push(3 * n + 2);
        }
    }
    fixed_dofs.sort_unstable();
    fixed_dofs.dedup();

    // Uniform +y traction over the central fifth of the free tip (y in [0, W/10], z in [0, t/2])
    // carrying F_quarter = F_full / 4 integrated consistently with bilinear surface shape functions.
    let mut loads = vec![0.0; ndof];
    let y_load = 0.1 * W_DEPTH;
    let f_quarter = 0.25 * setup.load_n;
    let tau_y = f_quarter / (y_load * (0.5 * T_THICK));
    for iy in 0..ny_half {
        let ya = iy as f64 * h;
        let yb = ((iy + 1) as f64 * h).min(y_load);
        if yb <= ya {
            continue;
        }
        let xi0 = (ya - iy as f64 * h) / h;
        let xi1 = (yb - iy as f64 * h) / h;
        let wy1 = 0.5 * (xi1 * xi1 - xi0 * xi0);
        let wy0 = (xi1 - xi0) - wy1;
        for iz in 0..nz_half {
            let cell_area = h * h;
            for (dy, wy) in [(0usize, wy0), (1usize, wy1)] {
                for dz in [0usize, 1usize] {
                    let n = nid(nx, iy + dy, iz + dz);
                    loads[3 * n + 1] += tau_y * cell_area * wy * 0.5;
                }
            }
        }
    }
    let load_sum: f64 = loads.iter().sum();
    assert!(
        (load_sum - f_quarter).abs() < 1e-9 * f_quarter,
        "quarter load sum {load_sum:.12e} != F/4 = {f_quarter:.12e}"
    );

    TopOptProblem {
        nx,
        ny: ny_half,
        nz: nz_half,
        dim: 3,
        h: [h, h, h],
        e0: setup.e_pa,
        e_min: 1e-9 * setup.e_pa,
        nu: setup.nu,
        plane: PlaneMode::PlaneStress,
        vol_frac,
        penal: setup.penal,
        r_min: setup.r_min_elems,
        filter: TopOptFilter::ConeDensity,
        updater: TopOptUpdater::Oc,
        solver: TopOptSolver::SparseCholesky,
        move_limit: 0.04,
        max_iter,
        tol_change: 2e-3,
        fixed_dofs,
        loads,
        passive: None,
        heaviside_beta_max: Some(16.0),
        heaviside_eta: 0.5,
    }
}

/// Computes normalized compliance `Phi = (C * E * t / F^2) * f * a` from full-domain compliance `c_full` [J].
fn normalized_phi(c_full: f64, vol_frac: f64, setup: &SetupRef) -> f64 {
    (c_full * setup.e_pa * T_THICK / (setup.load_n * setup.load_n)) * vol_frac * ASPECT_A
}

#[test]
fn simscale_michell_3d_mesh_refinement_matches_published_phi() {
    let ds = load_dataset();
    // Verify published performance numbers are recorded (informational only; never asserted as a speed target).
    assert!(ds.mesh_refinement_f015.iter().all(|r| r.wall_time_s > 0));
    let ref_32 = ds
        .mesh_refinement_f015
        .iter()
        .find(|r| r.label == "32x64x8")
        .expect("32x64x8 reference entry");
    let vf = ref_32.vol_frac;

    // Coarse 16x32x4 (quarter 32x8x2) -> medium 24x48x6 (quarter 48x12x3) -> SimScale 32x64x8 (quarter 64x16x4).
    let r16 = solve_topopt(&build_michell_quarter(32, 8, 2, vf, &ds.setup, 150)).expect("solve 16x32x4");
    let r24 = solve_topopt(&build_michell_quarter(48, 12, 3, vf, &ds.setup, 180)).expect("solve 24x48x6");
    let r32 = solve_topopt(&build_michell_quarter(64, 16, 4, vf, &ds.setup, 200)).expect("solve 32x64x8");

    let c16 = 4.0 * r16.compliance;
    let c24 = 4.0 * r24.compliance;
    let c32 = 4.0 * r32.compliance;
    let c0_32 = 4.0 * r32.initial_compliance;

    let phi16 = normalized_phi(c16, vf, &ds.setup);
    let phi24 = normalized_phi(c24, vf, &ds.setup);
    let phi32 = normalized_phi(c32, vf, &ds.setup);

    for (tag, res) in [("16x32x4", &r16), ("24x48x6", &r24), ("32x64x8", &r32)] {
        assert!(
            (res.volume_fraction - vf).abs() < 1e-2,
            "{tag}: volume fraction {} vs target {vf}",
            res.volume_fraction
        );
    }
    assert!(
        c32 < 0.25 * c0_32,
        "32x64x8 compliance did not drop sufficiently: {c32:.5} J vs initial {c0_32:.5} J"
    );
    // Mesh refinement improves stiffness (lowers normalized compliance Phi), matching SimScale/SAA16 trend.
    assert!(
        phi32 < phi16,
        "Michell 3D Phi did not decrease with mesh refinement: 16x32x4={phi16:.2}, 24x48x6={phi24:.2}, 32x64x8={phi32:.2}"
    );

    measure("michell_32x64x8_phi_vs_simscale", phi32, ref_32.simscale_phi);
    measure("michell_32x64x8_phi_vs_saa16", phi32, ref_32.saa16_phi);
    measure("michell_32x64x8_c_vs_simscale", c32, ref_32.simscale_continuous_c_j);
    measure("michell_24x48x6_phi_vs_simscale32", phi24, ref_32.simscale_phi);

    // 10% cross-solver agreement band on 32x64x8: accounts for OC vs SimScale optimizer, 95-iter
    // budget vs SimScale's 383 iterations (move_limit 0.01), quarter-domain cone filter Neumann BC,
    // and non-convex beta=16 projection staging (SimScale itself sits +0.9% to +3.1% above SAA16).
    let err_ss = (phi32 - ref_32.simscale_phi).abs() / ref_32.simscale_phi;
    let err_saa = (phi32 - ref_32.saa16_phi).abs() / ref_32.saa16_phi;
    assert!(
        err_ss < 0.10,
        "32x64x8 Michell Phi={phi32:.2} (C={c32:.4} J) vs SimScale {:.2} ({:.4} J), rel_err={err_ss:.3}",
        ref_32.simscale_phi,
        ref_32.simscale_continuous_c_j
    );
    assert!(
        err_saa < 0.10,
        "32x64x8 Michell Phi={phi32:.2} vs SAA16 {:.2}, rel_err={err_saa:.3}",
        ref_32.saa16_phi
    );
}

#[test]
fn simscale_michell_3d_volume_fraction_sweep_matches_u_curve() {
    let ds = load_dataset();
    assert!(ds.volume_fraction_sweep_48x96x12.iter().all(|r| r.wall_time_s > 0));

    // Three representative volume fractions on the fast 24x48x6 (quarter 48x12x3) mesh to verify
    // the U-shaped Phi(f) curve and quantitative agreement with SimScale's 48x96x12 sweep.
    let targets = [0.15_f64, 0.30, 0.50];
    let mut phis = Vec::with_capacity(targets.len());

    for vf in targets {
        let ref_row = ds
            .volume_fraction_sweep_48x96x12
            .iter()
            .find(|r| (r.vol_frac - vf).abs() < 1e-9)
            .unwrap_or_else(|| panic!("missing sweep entry for f={vf}"));
        let res = solve_topopt(&build_michell_quarter(48, 12, 3, vf, &ds.setup, 220))
            .unwrap_or_else(|e| panic!("solve Michell f={vf}: {e}"));
        assert!(
            (res.volume_fraction - vf).abs() < 1e-2,
            "f={vf}: volume fraction {} outside 1e-2",
            res.volume_fraction
        );
        let c_full = 4.0 * res.compliance;
        let phi = normalized_phi(c_full, vf, &ds.setup);
        measure(&format!("michell_24x48x6_f{:.2}_phi_vs_simscale48", vf), phi, ref_row.simscale_phi);
        measure(&format!("michell_24x48x6_f{:.2}_phi_vs_saa16_48", vf), phi, ref_row.saa16_phi);

        // 15% band comparing 24x48x6 against SimScale's finer 48x96x12 sweep: coarsening from
        // 48x96x12 to 32x64x8 already raises Phi by +4.4% (52.67 -> 55.01), so 24x48x6 adds
        // another ~6-8% discretization stiffness on top of optimizer/continuation differences.
        let err_ss = (phi - ref_row.simscale_phi).abs() / ref_row.simscale_phi;
        assert!(
            err_ss < 0.15,
            "Michell 24x48x6 f={vf}: Phi={phi:.2} vs SimScale 48x96x12 {:.2} (SAA16 {:.2}), rel_err={err_ss:.3}",
            ref_row.simscale_phi,
            ref_row.saa16_phi
        );
        phis.push(phi);
    }

    // U-shaped normalized compliance curve: f = 0.30 achieves lower Phi than both f = 0.15 and f = 0.50
    // (SimScale 48x96x12: 52.67 -> 50.59 -> 54.72; SAA16: 51.38 -> 50.30 -> 55.14).
    assert!(
        phis[1] < phis[0] && phis[1] < phis[2],
        "expected U-shaped Phi(f) with minimum at f=0.30, got f=0.15: {:.2}, f=0.30: {:.2}, f=0.50: {:.2}",
        phis[0],
        phis[1],
        phis[2]
    );
}
