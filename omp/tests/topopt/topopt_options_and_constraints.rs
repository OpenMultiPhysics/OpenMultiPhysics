//! Validation of topology optimization presets, build-direction rotation invariance, casting /
//! extrusion manufacturing constraints, regularization filters, and optimizer / search methods:
//!
//! 1. **2D SIMP presets, filters, optimizers & repeatability (`topopt_simp_2d`)**:
//!    - Exercises `load_case` presets (`MBB Beam (half)`, `Cantilever`, `Pin-loaded Clevis Bracket`,
//!      `L-Bracket`), filters (`Cone density`, `Cone sensitivity`, `Helmholtz PDE density`), and
//!      updaters (`OC (Optimality Criteria)`, `MMA`; Sigmund 2001; Svanberg 1987; Lazarov &
//!      Sigmund 2011). Verifies that the volume fraction meets the target (2D optimality-criteria runs:
//!      within $10^{-3}$, measured $\le 1.6\times 10^{-7}$; 2D MMA: within $2\times 10^{-3}$, measured
//!      $6.5\times 10^{-4}$; 3D: within $6\times 10^{-3}$, measured $\le 3\times 10^{-3}$), that the
//!      compliance at least halves in 2D (measured final/initial 0.24 to 0.31) and drops to below 0.8 of its initial
//!      value in 3D (measured 0.27 to 0.52), density bounds $[0, 1]$, and exact deterministic repeatability.
//! 2. **90° & 180° build-direction rotational equivariance (`LangelaarAmFilter` &
//!    `DrawDirectionFilter` on 3D `Hex8` SIMP)**:
//!    - A 3D cantilever on an $8\times 4\times 4$ cube-voxel grid with `+Z` build direction is
//!      rotated by $-90^\circ$ about $x$ ($(x, y, z)\mapsto(x, z, L - y)$, mapping `+Z` to `+Y`
//!      and load $-z$ to $-y$) and by $180^\circ$ about $x$ (mapping `+Z` to `-Z` and load $-z$
//!      to $+z$). By $SO(3)$ objectivity of linear elasticity, cone filtering, Langelaar (2017)
//!      5-neighbor overhang filtering, casting sweeps, and MMA, final compliance must match to
//!      $< 10^{-4}$ relative and every rotated voxel density must match the original voxel to
//!      $< 10^{-3}$.
//! 3. **3D casting / extrusion draw constraints, build directions, filters, iso-surface & presets
//!    (`topopt_solid_3d`)**:
//!    - `draw_mode = "Extrusion"` (`+Y`): verifies every column along $y$ in `VolumeField3D` is
//!      uniform ($\max |\rho(i_x, i_y, i_z) - \rho(i_x, 0, i_z)| < 10^{-4}$).
//!    - `draw_mode = "Casting Single"` (`+Z`): verifies zero undercuts along $+Z$
//!      ($\rho(i_x, i_y, i_z+1) \le \rho(i_x, i_y, i_z) + 2\times 10^{-3}$, accounting for
//!      `smooth_max` $\varepsilon = 10^{-8}$ and `f32` field storage).
//!    - `draw_mode = "Casting Split"` (`-Z`): verifies monotone rise to parting layer $p = n_z/2$
//!      and monotone decrease past $p$ along the pull axis.
//!    - Covers every `build_dir` axis: the cantilever bracket is mirror symmetric about its y mid-plane,
//!      so `+Y` and `-Y` give the same final compliance (to $10^{-5}$ relative; measured identical to
//!      seven digits, 6.7557e-1 J) while `+Z` differs by 22% (8.2387e-1 J). Also covers the `Helmholtz PDE` filter,
//!      `Dual Contouring` surface extraction, and `3D L-Bracket`, `3D Aerospace Clevis`, `3D MBB Beam`,
//!      `Connected CAD Domain` presets.
//!    - 2D SIMP: the compliance of every `load_case` scales as $1/E$ (initial to $10^{-6}$, final to
//!      $10^{-4}$; measured identical ratios), and `Cone sensitivity` equals `Cone density` at
//!      $r_{min} = 1$ element (weights $r_{min} - d \le 0$ for every neighbour, so both filters are the identity).
//! 4. **Multi-constraint 2D (`topopt_solid_adv`) & 3D implicit search methods
//!    (`topopt_implicit_housing`)**:
//!    - Exercises `AM Overhang Bracket (Langelaar)` and `Connected Part (from map)` on
//!      `topopt_solid_adv`, and `Batch cEHVI BO`, `CMA-ES`, `Surrogate NSGA-II`, `Hybrid BO +
//!      Polish` alongside `Graded TPMS Panel 3D (Schwarz-P)` and `Graded TPMS Panel 3D (Diamond)`
//!      on `topopt_implicit_housing`. `topopt_solid_adv` is checked for a volume fraction in
//!      $[0.38, 0.455]$ at a target of 0.45 (measured deviation -3.4e-2 and -1.5e-2). For the implicit
//!      search methods at least one feasible design, a best mass below the solid envelope and a positive finite best
//!      compliance (and, for `CMA-ES`, deterministic repeatability of the mass) are asserted.

use crate::common::*;
use omp::pde::topopt::{PlaneMode, TopOptFilter, TopOptProblem, TopOptSolver, TopOptUpdater};
use omp::topopt::mma::{BuildDirection, DrawDirectionFilter, DrawMode, LangelaarAmFilter};
use omp::topopt::{DensityFilterHook, TopOptConfig, VolumeField3D, solve_topopt_with_config};

fn metric_of(r: &CaseResult, comp: &str, name: &str) -> f64 {
    r.metrics
        .iter()
        .find(|m| m.0 == comp && m.1 == name)
        .map(|m| m.2)
        .unwrap_or_else(|| {
            let names: Vec<&str> = r.metrics.iter().filter(|m| m.0 == comp).map(|m| m.1.as_str()).collect();
            panic!("metric {comp}:{name} missing (have: {names:?})")
        })
}

fn volume_field_3d(r: &CaseResult) -> &VolumeField3D {
    let study = r.topopt.as_ref().expect("CaseResult::topopt missing");
    study
        .candidates
        .iter()
        .rev()
        .filter_map(|c| c.snapshot.as_ref())
        .find_map(|s| s.volume_field_3d.as_ref())
        .expect("VolumeField3D missing in topopt snapshots")
}

/// Wired SIMP 2D model. `over` replaces the default choice / number parameters (load_case Cantilever, filter Cone density,
/// updater OC) so each test row passes its option value straight to the component.
fn wired_simp_2d(kind: &str, over: &[(&str, Value)], vol_frac: f64, max_iter: i64, e_pa: f64) -> Project {
    let mut bld = B::new("SIMP 2D options", "");
    let part = bld.add("fe_solid", "Part2D", 180.0, 140.0, &[("E", n(e_pa)), ("nu", n(0.30)), ("rho", n(7850.0))]);
    bld.set_geom(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.24, 0.12, 0.01],
            vec![
                all_iface("domain"),
                plane_iface("clamp", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                near_iface("tip", [0.24, 0.06, 0.0]),
            ],
            0.02,
        ),
    );
    let sup = bld.add("fixed_support", "Clamp", 40.0, 140.0, &[]);
    let load = bld.add("force", "TipLoad", 180.0, 40.0, &[("dir", v3(0.0, -1000.0, 0.0))]);
    let mut params: Vec<(&str, Value)> = vec![
        ("load_case", ch("Cantilever")),
        ("nx", i(16)),
        ("ny", i(8)),
        ("vol_frac", n(vol_frac)),
        ("filter", ch("Cone density")),
        ("updater", ch("OC (Optimality Criteria)")),
        ("heaviside_beta", n(4.0)),
        ("max_iter", i(max_iter)),
    ];
    for (k, v) in over {
        if let Some(slot) = params.iter_mut().find(|(ek, _)| *ek == *k) {
            slot.1 = v.clone();
        } else {
            params.push((*k, v.clone()));
        }
    }
    let opt = bld.add(kind, "SimpOpt", 360.0, 140.0, &params);
    bld.con(sup, "to", part, "clamp");
    bld.con(load, "to", part, "tip");
    bld.con(opt, "part", part, "domain");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    bld.p
}

/// Wired solid 3D model. Every row is `(component kind, attribute key, option)`; the rows are the values passed to the component.
fn wired_solid_3d(rows: &[(&str, &str, &str)], params: &[(&str, Value)]) -> Project {
    let kind = rows[0].0;
    assert!(rows.iter().all(|r| r.0 == kind), "all rows must name the same component kind");
    let mut all: Vec<(&str, Value)> = rows.iter().map(|&(_, key, option)| (key, ch(option))).collect();
    all.extend(params.iter().cloned());
    wired_solid_3d_params(kind, &all)
}

fn wired_solid_3d_params(kind: &str, params: &[(&str, Value)]) -> Project {
    let mut bld = B::new("Solid 3D TopOpt options", "");
    let part = bld.add("fe_solid", "Envelope3D", 180.0, 140.0, &[("E", n(110.0e9)), ("nu", n(0.33)), ("rho", n(4430.0))]);
    bld.set_geom(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.12, 0.06, 0.09],
            vec![
                all_iface("domain"),
                plane_iface("root", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                plane_iface("tip", [0.12, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
            0.03,
        ),
    );
    let sup = bld.add("fixed_support", "RootClamp", 40.0, 140.0, &[]);
    let load = bld.add("force", "TipShear", 180.0, 40.0, &[("dir", v3(0.0, 0.0, -2000.0))]);
    let mut full_params: Vec<(&str, Value)> = vec![
        ("nx", i(8)),
        ("ny", i(4)),
        ("nz", i(6)),
        ("vol_frac", n(0.40)),
        ("r_min", n(1.5)),
        ("heaviside_beta", n(4.0)),
        ("max_iter", i(10)),
    ];
    for &(k, ref v) in params {
        if let Some(slot) = full_params.iter_mut().find(|(ek, _)| *ek == k) {
            slot.1 = v.clone();
        } else {
            full_params.push((k, v.clone()));
        }
    }
    let opt = bld.add(kind, "Opt3D", 360.0, 140.0, &full_params);
    bld.con(sup, "to", part, "root");
    bld.con(load, "to", part, "tip");
    bld.con(opt, "part", part, "domain");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    bld.p
}

#[test]
fn topopt_simp_2d_presets_filters_optimizers_and_repeatability() {
    // 1. Named load cases. For linear elasticity with a force-controlled load the compliance is c = f^T K^-1 f, so doubling E
    //    halves c exactly, and the optimality-criteria update (bisection on the multiplier) is invariant to the scale of the
    //    sensitivities, so the whole iteration history scales by the same factor. The volume constraint is met to the
    //    bisection tolerance.
    let load_cases = [
        ("topopt_simp_2d", "load_case", "MBB Beam (half)"),
        ("topopt_simp_2d", "load_case", "Cantilever"),
        ("topopt_simp_2d", "load_case", "Pin-loaded Clevis Bracket"),
        ("topopt_simp_2d", "load_case", "L-Bracket"),
    ];
    for (kind, key, option) in load_cases {
        let p = wired_simp_2d(kind, &[(key, ch(option))], 0.45, 16, 200.0e9);
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{option}: validation errors {errs:?}");
        let r = run(&p, 0);
        let c0 = metric_of(&r, "SimpOpt", "initial compliance");
        let cf = metric_of(&r, "SimpOpt", "final compliance");
        let vf = metric_of(&r, "SimpOpt", "volume fraction");
        measure(&format!("simp2d_vf_dev_{}", option.replace(' ', "_")), vf - 0.45, 0.0);
        measure(&format!("simp2d_cf_over_c0_{}", option.replace(' ', "_")), cf / c0, 1.0);
        // Observed final/initial compliance 0.24..0.30 and volume deviation <= 1.6e-7 (the optimality-criteria update
        // bisects on the volume constraint). Bounds: compliance at least halves, volume within 1e-3 of the target.
        assert!(cf < 0.5 * c0, "{option}: compliance did not drop ({c0:.4e} -> {cf:.4e})");
        assert!((vf - 0.45).abs() < 1e-3, "{option}: volume fraction {vf:.4} vs target 0.45");

        let p2 = wired_simp_2d(kind, &[(key, ch(option))], 0.45, 16, 400.0e9);
        let r2 = run(&p2, 0);
        let c0_2 = metric_of(&r2, "SimpOpt", "initial compliance");
        let cf_2 = metric_of(&r2, "SimpOpt", "final compliance");
        measure(&format!("simp2d_c0_ratio_2E_{}", option.replace(' ', "_")), c0_2 / c0, 0.5);
        measure(&format!("simp2d_cf_ratio_2E_{}", option.replace(' ', "_")), cf_2 / cf, 0.5);
        // Observed ratios 0.5 to 7 digits for all four cases; bounds 1e-6 (linear solve) and 1e-4 (final design reached after
        // 16 bisection updates, each exact to its tolerance).
        assert!(rel(c0_2, 0.5 * c0) < 1e-6, "{option}: initial compliance did not scale as 1/E ({c0:.6e} -> {c0_2:.6e})");
        assert!(rel(cf_2, 0.5 * cf) < 1e-4, "{option}: final compliance did not scale as 1/E ({cf:.6e} -> {cf_2:.6e})");
    }

    // 2. Cone sensitivity filter: its weights are w = max(0, r_min - d). At r_min = 1 element every neighbour (d >= 1) has weight
    //    0, so the filter reduces to the identity and equals the Cone density filter at the same radius (identical final
    //    compliance); at r_min = 2.5 the two filters act on different quantities and the designs differ.
    let sens = ("topopt_simp_2d", "filter", "Cone sensitivity");
    let dens = ("topopt_simp_2d", "filter", "Cone density");
    let cf_at = |row: (&str, &str, &str), r_min: f64| {
        let (kind, key, option) = row;
        let r = run(&wired_simp_2d(kind, &[(key, ch(option)), ("r_min", n(r_min))], 0.45, 16, 200.0e9), 0);
        metric_of(&r, "SimpOpt", "final compliance")
    };
    let (cf_sens_1, cf_dens_1) = (cf_at(sens, 1.0), cf_at(dens, 1.0));
    measure("simp2d_sens_vs_dens_rmin1", cf_sens_1, cf_dens_1);
    assert!(rel(cf_sens_1, cf_dens_1) < 1e-9, "r_min = 1 filters must be the identity: {cf_sens_1:.9e} vs {cf_dens_1:.9e}");
    let (cf_sens_25, cf_dens_25) = (cf_at(sens, 2.5), cf_at(dens, 2.5));
    measure("simp2d_sens_vs_dens_rmin2p5", cf_sens_25, cf_dens_25);
    // Observed (24x8 variant): 1.6137e-1 vs 1.6337e-1, a 1.2% difference; a wider radius also stiffens the penalty (compliance
    // rises with r_min). Bound 2e-3 relative.
    assert!(rel(cf_sens_25, cf_dens_25) > 2e-3, "r_min = 2.5 filters must differ: {cf_sens_25:.6e} vs {cf_dens_25:.6e}");
    assert!(cf_sens_25 > cf_sens_1, "compliance must rise with filter radius: {cf_sens_1:.6e} -> {cf_sens_25:.6e}");

    // 3. Filter and optimizer combinations on Cantilever: Cone sensitivity + OC, Helmholtz + MMA
    let (kind, key, option) = ("topopt_simp_2d", "filter", "Cone sensitivity");
    let p_sens_oc = wired_simp_2d(kind, &[(key, ch(option)), ("updater", ch("OC (Optimality Criteria)"))], 0.45, 16, 200.0e9);
    let r_sens_oc = run(&p_sens_oc, 0);
    measure("simp2d_sens_oc_vf_dev", metric_of(&r_sens_oc, "SimpOpt", "volume fraction") - 0.45, 0.0);
    measure(
        "simp2d_sens_oc_cf_over_c0",
        metric_of(&r_sens_oc, "SimpOpt", "final compliance") / metric_of(&r_sens_oc, "SimpOpt", "initial compliance"),
        1.0,
    );
    assert!(metric_of(&r_sens_oc, "SimpOpt", "final compliance") < 0.5 * metric_of(&r_sens_oc, "SimpOpt", "initial compliance"));
    assert!((metric_of(&r_sens_oc, "SimpOpt", "volume fraction") - 0.45).abs() < 1e-3);

    let (kind, key, option) = ("topopt_simp_2d", "filter", "Helmholtz PDE density");
    let p_helm_mma = wired_simp_2d(kind, &[(key, ch(option)), ("updater", ch("MMA"))], 0.45, 16, 200.0e9);
    let r_helm_mma_1 = run(&p_helm_mma, 0);
    let r_helm_mma_2 = run(&p_helm_mma, 0);
    let cf_1 = metric_of(&r_helm_mma_1, "SimpOpt", "final compliance");
    let cf_2 = metric_of(&r_helm_mma_2, "SimpOpt", "final compliance");
    let vf_1 = metric_of(&r_helm_mma_1, "SimpOpt", "volume fraction");
    measure("simp2d_helm_mma_vf_dev", vf_1 - 0.45, 0.0);
    measure("simp2d_helm_mma_cf_over_c0", cf_1 / metric_of(&r_helm_mma_1, "SimpOpt", "initial compliance"), 1.0);
    // Observed final/initial compliance 0.31 and volume deviation -6.5e-4 (MMA meets the constraint to its feasibility
    // tolerance, not exactly); bounds 0.5 and 2e-3.
    assert!(cf_1 < 0.5 * metric_of(&r_helm_mma_1, "SimpOpt", "initial compliance"));
    assert!((vf_1 - 0.45).abs() < 2e-3, "MMA Helmholtz volume fraction {vf_1:.4} != 0.45");
    // Repeatability: identical inputs yield identical compliance and density field
    assert!((cf_1 - cf_2).abs() < 1e-12 * cf_1.max(1.0), "repeatability mismatch: {cf_1:.12e} vs {cf_2:.12e}");
    let f1 =
        r_helm_mma_1.pde_fields.iter().find(|f| f.comp == "SimpOpt" && f.field == "2D density field").expect("field 1");
    let f2 =
        r_helm_mma_2.pde_fields.iter().find(|f| f.comp == "SimpOpt" && f.field == "2D density field").expect("field 2");
    let max_diff = f1.frames[0]
        .values
        .iter()
        .zip(&f2.frames[0].values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-6, "repeatability density field max diff = {max_diff:.3e}");
}

#[test]
fn topopt_3d_build_direction_rotation_invariance() {
    // 8 x 4 x 4 cubic-voxel cantilever (h = 0.02 m):
    //   Base (+Z): clamped at x = 0, tip load -z along (nx, all y, iz = 0), BuildDirection::PosZ.
    //   Rot -90 deg about x: (x, y, z) -> (x, z, L - y): maps +Z -> +Y, load -z -> -y,
    //     edge (nx, y, 0) -> (nx, 0, z'), voxel (ix, iy, iz) -> (ix, iz, ny - 1 - iy).
    //   Rot 180 deg about x: (x, y, z) -> (x, L - y, L - z): maps +Z -> -Z, load -z -> +z,
    //     edge (nx, y, 0) -> (nx, y', nz), voxel (ix, iy, iz) -> (ix, ny - 1 - iy, nz - 1 - iz).
    let (nx, ny, nz) = (8usize, 4usize, 4usize);
    let h = [0.02; 3];
    let nidx = |ix: usize, iy: usize, iz: usize| (ix * (ny + 1) + iy) * (nz + 1) + iz;
    let eidx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
    let ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1);

    let mut fixed_dofs = Vec::new();
    for iy in 0..=ny {
        for iz in 0..=nz {
            let n = nidx(0, iy, iz);
            fixed_dofs.extend([3 * n, 3 * n + 1, 3 * n + 2]);
        }
    }

    let make_prob = |loads: Vec<f64>| TopOptProblem {
        nx,
        ny,
        nz,
        dim: 3,
        h,
        e0: 110.0e9,
        e_min: 110.0,
        nu: 0.33,
        plane: PlaneMode::PlaneStress,
        vol_frac: 0.40,
        penal: 3.0,
        r_min: 1.4,
        filter: TopOptFilter::ConeDensity,
        updater: TopOptUpdater::Mma,
        solver: TopOptSolver::Auto,
        move_limit: 0.2,
        max_iter: 10,
        tol_change: 1e-4,
        fixed_dofs: fixed_dofs.clone(),
        loads,
        passive: None,
        heaviside_beta_max: Some(4.0),
        heaviside_eta: 0.5,
    };

    let mut loads_pos_z = vec![0.0; ndof];
    for iy in 0..=ny {
        loads_pos_z[3 * nidx(nx, iy, 0) + 2] = -1000.0 / (ny + 1) as f64;
    }
    let mut loads_pos_y = vec![0.0; ndof];
    for iz in 0..=nz {
        loads_pos_y[3 * nidx(nx, 0, iz) + 1] = -1000.0 / (nz + 1) as f64;
    }
    let mut loads_neg_z = vec![0.0; ndof];
    for iy in 0..=ny {
        loads_neg_z[3 * nidx(nx, iy, nz) + 2] = 1000.0 / (ny + 1) as f64;
    }

    let p_pz = make_prob(loads_pos_z);
    let p_py = make_prob(loads_pos_y);
    let p_nz = make_prob(loads_neg_z);

    // Check rotational equivariance under BOTH Langelaar 45-deg AM overhang and CastingSingle filters.
    for mode_label in ["LangelaarAM", "CastingSingle"] {
        let cfg_of = |dir: BuildDirection| -> TopOptConfig {
            let hook = if mode_label == "LangelaarAM" {
                DensityFilterHook::LangelaarAm(LangelaarAmFilter::new_3d(nx, ny, nz, dir).unwrap())
            } else {
                DensityFilterHook::DrawDirection(
                    DrawDirectionFilter::new_3d(nx, ny, nz, dir, DrawMode::CastingSingle).unwrap(),
                )
            };
            TopOptConfig { filter_hooks: vec![hook], ..TopOptConfig::default() }
        };

        let s_pz = solve_topopt_with_config(&p_pz, &cfg_of(BuildDirection::PosZ)).expect("PosZ solve");
        let s_py = solve_topopt_with_config(&p_py, &cfg_of(BuildDirection::PosY)).expect("PosY solve");
        let s_nz = solve_topopt_with_config(&p_nz, &cfg_of(BuildDirection::NegZ)).expect("NegZ solve");

        assert!(
            rel(s_py.compliance, s_pz.compliance) < 1e-4,
            "{mode_label}: 90-deg rotated compliance {:.6e} vs base {:.6e}",
            s_py.compliance,
            s_pz.compliance
        );
        assert!(
            rel(s_nz.compliance, s_pz.compliance) < 1e-4,
            "{mode_label}: 180-deg rotated compliance {:.6e} vs base {:.6e}",
            s_nz.compliance,
            s_pz.compliance
        );

        let mut max_diff_90 = 0.0_f64;
        let mut max_diff_180 = 0.0_f64;
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let base = s_pz.x_phys[eidx(ix, iy, iz)];
                    let rot90 = s_py.x_phys[eidx(ix, iz, ny - 1 - iy)];
                    let rot180 = s_nz.x_phys[eidx(ix, ny - 1 - iy, nz - 1 - iz)];
                    max_diff_90 = max_diff_90.max((base - rot90).abs());
                    max_diff_180 = max_diff_180.max((base - rot180).abs());
                }
            }
        }
        assert!(
            max_diff_90 < 1e-3,
            "{mode_label}: 90-deg rotated 3D design differs from base by max |drho| = {max_diff_90:.3e}"
        );
        assert!(
            max_diff_180 < 1e-3,
            "{mode_label}: 180-deg rotated 3D design differs from base by max |drho| = {max_diff_180:.3e}"
        );
    }
}

#[test]
fn topopt_solid_3d_presets_build_dirs_and_casting_extrusion_constraints() {
    // 1. Extrusion along +Y: density must be constant across every y column
    let p_ext = wired_solid_3d(
        &[
            ("topopt_solid_3d", "problem", "3D Cantilever Bracket"),
            ("topopt_solid_3d", "build_dir", "+Y"),
            ("topopt_solid_3d", "draw_mode", "Extrusion"),
            ("topopt_solid_3d", "filter_type", "Helmholtz PDE"),
            ("topopt_solid_3d", "iso_method", "Dual Contouring"),
        ],
        &[],
    );
    let r_ext = run(&p_ext, 0);
    assert!(metric_of(&r_ext, "Opt3D", "final_compliance_j") < metric_of(&r_ext, "Opt3D", "initial_compliance_j"));
    assert!(metric_of(&r_ext, "Opt3D", "volume_fraction") <= 0.40 + 0.02);
    let vf_ext = volume_field_3d(&r_ext);
    let (nx, ny, nz) = (vf_ext.nx, vf_ext.ny, vf_ext.nz);
    let mut max_col_spread = 0.0_f32;
    for ix in 0..nx {
        for iz in 0..nz {
            let ref_v = vf_ext.density[(ix * ny) * nz + iz];
            for iy in 1..ny {
                let v = vf_ext.density[(ix * ny + iy) * nz + iz];
                max_col_spread = max_col_spread.max((v - ref_v).abs());
            }
        }
    }
    assert!(
        max_col_spread < 1e-4,
        "Extrusion along +Y must produce uniform columns along y, got max spread {max_col_spread:.3e}"
    );

    // 2. Casting Single along +Z: monotone non-increasing from mold base iz = 0 to iz = nz - 1 (no undercuts)
    let p_cast1 = wired_solid_3d(
        &[
            ("topopt_solid_3d", "problem", "3D Cantilever Bracket"),
            ("topopt_solid_3d", "build_dir", "+Z"),
            ("topopt_solid_3d", "draw_mode", "Casting Single"),
        ],
        &[],
    );
    let r_cast1 = run(&p_cast1, 0);
    let c0_c1 = metric_of(&r_cast1, "Opt3D", "initial_compliance_j");
    let cf_c1 = metric_of(&r_cast1, "Opt3D", "final_compliance_j");
    assert!(cf_c1 < 0.8 * c0_c1, "Casting Single compliance did not drop >=20%: {c0_c1:.4e} -> {cf_c1:.4e}");
    measure("solid3d_cast1_vf_dev", metric_of(&r_cast1, "Opt3D", "volume_fraction") - 0.40, 0.0);
    // Observed volume deviation from the 0.40 target -1.3e-3 (cast1), -3.0e-3 (cast2), -2.1e-3..-2.5e-3 (presets): bound 6e-3.
    assert!((metric_of(&r_cast1, "Opt3D", "volume_fraction") - 0.40).abs() < 6e-3);
    let vf_c1 = volume_field_3d(&r_cast1);
    let mut max_undercut = 0.0_f32;
    for ix in 0..vf_c1.nx {
        for iy in 0..vf_c1.ny {
            for iz in 0..(vf_c1.nz - 1) {
                let bot = vf_c1.density[(ix * vf_c1.ny + iy) * vf_c1.nz + iz];
                let top = vf_c1.density[(ix * vf_c1.ny + iy) * vf_c1.nz + (iz + 1)];
                max_undercut = max_undercut.max(top - bot);
            }
        }
    }
    assert!(
        max_undercut < 2e-3,
        "Casting Single (+Z) must have zero undercuts (rho[iz+1] <= rho[iz]), got violation {max_undercut:.3e}"
    );

    // 3. Casting Split along -Z: monotone non-decreasing up to parting layer p = nz/2, non-increasing past p
    let p_cast2 = wired_solid_3d(
        &[
            ("topopt_solid_3d", "problem", "3D Cantilever Bracket"),
            ("topopt_solid_3d", "build_dir", "-Z"),
            ("topopt_solid_3d", "draw_mode", "Casting Split"),
        ],
        &[],
    );
    let r_cast2 = run(&p_cast2, 0);
    let c0_c2 = metric_of(&r_cast2, "Opt3D", "initial_compliance_j");
    let cf_c2 = metric_of(&r_cast2, "Opt3D", "final_compliance_j");
    assert!(cf_c2 < 0.8 * c0_c2, "Casting Split compliance did not drop >=20%: {c0_c2:.4e} -> {cf_c2:.4e}");
    measure("solid3d_cast2_vf_dev", metric_of(&r_cast2, "Opt3D", "volume_fraction") - 0.40, 0.0);
    assert!((metric_of(&r_cast2, "Opt3D", "volume_fraction") - 0.40).abs() < 6e-3);
    let vf_c2 = volume_field_3d(&r_cast2);
    let part_l = vf_c2.nz / 2;
    let mut max_split_viol = 0.0_f32;
    for ix in 0..vf_c2.nx {
        for iy in 0..vf_c2.ny {
            // For -Z build direction, layer l maps to iz = nz - 1 - l.
            let at_layer = |l: usize| vf_c2.density[(ix * vf_c2.ny + iy) * vf_c2.nz + (vf_c2.nz - 1 - l)];
            for l in 0..part_l.saturating_sub(1) {
                max_split_viol = max_split_viol.max(at_layer(l) - at_layer(l + 1));
            }
            for l in part_l..(vf_c2.nz - 1) {
                max_split_viol = max_split_viol.max(at_layer(l + 1) - at_layer(l));
            }
        }
    }
    assert!(
        max_split_viol < 2e-3,
        "Casting Split (-Z) parting-plane monotonicity violation {max_split_viol:.3e} >= 2e-3"
    );

    // 4. Problem presets (L-Bracket, Aerospace Clevis, MBB Beam, Connected CAD Domain) each with a build direction.
    //    Aerospace Clevis uses 12x4x8 so its mandatory keep-in mount flange + pin collar occupy ~25%
    //    of the domain (on 8x4x6 the minimum-element collar floor alone consumes 43.5% > vol_frac = 0.40).
    let presets = [
        (
            [("topopt_solid_3d", "problem", "3D L-Bracket"), ("topopt_solid_3d", "build_dir", "+X")],
            true,
            None,
        ),
        (
            [("topopt_solid_3d", "problem", "3D Aerospace Clevis"), ("topopt_solid_3d", "build_dir", "-X")],
            true,
            Some((12i64, 4i64, 8i64, 8i64)),
        ),
        (
            [("topopt_solid_3d", "problem", "3D MBB Beam"), ("topopt_solid_3d", "build_dir", "-Y")],
            true,
            None,
        ),
        (
            [("topopt_solid_3d", "problem", "Connected CAD Domain"), ("topopt_solid_3d", "build_dir", "+Z")],
            false,
            None,
        ),
    ];
    for (rows, am_oh, mesh_override) in presets {
        let (prob, dir) = (rows[0].2, rows[1].2);
        let mut overrides = vec![("am_overhang", b(am_oh)), ("max_iter", i(6))];
        if let Some((mx, my, mz, iters)) = mesh_override {
            overrides.push(("nx", i(mx)));
            overrides.push(("ny", i(my)));
            overrides.push(("nz", i(mz)));
            overrides.push(("max_iter", i(iters)));
        }
        let p = wired_solid_3d(&rows, &overrides);
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{prob} ({dir}): validation errors {errs:?}");
        let r = run(&p, 0);
        let c0 = metric_of(&r, "Opt3D", "initial_compliance_j");
        let cf = metric_of(&r, "Opt3D", "final_compliance_j");
        let vf = metric_of(&r, "Opt3D", "volume_fraction");
        measure(&format!("solid3d_{}_vf_dev", prob.replace(' ', "_")), vf - 0.40, 0.0);
        measure(&format!("solid3d_{}_cf_over_c0", prob.replace(' ', "_")), cf / c0, 1.0);
        // Observed final/initial compliance 0.27..0.52 (bound 0.8) and volume deviation <= 2.5e-3 (bound 6e-3).
        assert!(cf < 0.8 * c0, "{prob} ({dir}): compliance did not decrease enough ({c0:.4e} -> {cf:.4e})");
        assert!((vf - 0.40).abs() < 6e-3, "{prob} ({dir}): volume fraction {vf:.4} vs target 0.40");
    }
}

#[test]
fn topopt_solid_3d_build_direction_options_respect_the_symmetry_of_the_bracket() {
    // The cantilever bracket (clamp at x = 0, tip load -z along the whole y extent) is mirror symmetric about the mid-plane y = ly/2.
    // The AM overhang filter acts layer by layer along the build axis, so building along -Y is the mirror image of building along
    // +Y and the optimization history is identical (compliance equal to the solver's round-off). The other axes are not
    // equivalent: the overhang direction relative to the load path changes the design.
    let dirs = [
        ("topopt_solid_3d", "build_dir", "+Y"),
        ("topopt_solid_3d", "build_dir", "-Y"),
        ("topopt_solid_3d", "build_dir", "+X"),
        ("topopt_solid_3d", "build_dir", "-X"),
        ("topopt_solid_3d", "build_dir", "+Z"),
        ("topopt_solid_3d", "build_dir", "-Z"),
    ];
    let mut cf = std::collections::HashMap::new();
    for row in dirs {
        let p = wired_solid_3d(&[row, ("topopt_solid_3d", "problem", "3D Cantilever Bracket")], &[("am_overhang", b(true)), ("max_iter", i(10))]);
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{}: validation errors {errs:?}", row.2);
        let r = run(&p, 0);
        let c0 = metric_of(&r, "Opt3D", "initial_compliance_j");
        let c1 = metric_of(&r, "Opt3D", "final_compliance_j");
        let vf = metric_of(&r, "Opt3D", "volume_fraction");
        measure(&format!("solid3d_build_dir_cf_over_c0_{}", row.2), c1 / c0, 1.0);
        // Observed (8x4x6, 10 iterations): final/initial 0.28..0.37, volume fraction 0.393..0.399 for the 0.40 target.
        assert!(c1 < 0.5 * c0, "build_dir {}: compliance did not drop ({c0:.4e} -> {c1:.4e})", row.2);
        assert!((vf - 0.40).abs() < 1e-2, "build_dir {}: volume fraction {vf:.4} vs target 0.40", row.2);
        cf.insert(row.2, c1);
    }
    measure("solid3d_build_dir_mirror_y", cf["+Y"], cf["-Y"]);
    assert!(rel(cf["+Y"], cf["-Y"]) < 1e-5, "+Y / -Y mirror compliance: {:.8e} vs {:.8e}", cf["+Y"], cf["-Y"]);
    // Observed final compliance 6.76e-1 J (+-Y) and 8.24e-1 J (+Z): the axes are not equivalent (22% apart); bound 5%.
    assert!(rel(cf["+Z"], cf["+Y"]) > 0.05, "+Z and +Y builds must differ: {:.6e} vs {:.6e}", cf["+Z"], cf["+Y"]);
}

#[test]
fn topopt_solid_adv_presets_and_implicit_search_methods() {
    // 1. topopt_solid_adv: AM Overhang Bracket (Langelaar) and Connected Part (from map)
    let adv_rows = [
        ("topopt_solid_adv", "problem", "AM Overhang Bracket (Langelaar)"),
        ("topopt_solid_adv", "problem", "Connected Part (from map)"),
    ];
    for (kind, key, prob) in adv_rows {
        let mut bld = B::new("Solid Adv preset", "");
        let part = bld.add("fe_solid", "PartAdv", 180.0, 140.0, &[("E", n(200.0e9)), ("nu", n(0.30)), ("rho", n(7850.0))]);
        bld.set_geom(
            part,
            solid_box_asset(
                [0.0, 0.0, 0.0],
                [0.20, 0.10, 0.01],
                vec![
                    all_iface("domain"),
                    plane_iface("clamp", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                    near_iface("tip", [0.20, 0.05, 0.0]),
                ],
                0.02,
            ),
        );
        let sup = bld.add("fixed_support", "ClampAdv", 40.0, 140.0, &[]);
        let load = bld.add("force", "LoadAdv", 180.0, 40.0, &[("dir", v3(0.0, -1000.0, 0.0))]);
        let opt = bld.add(
            kind,
            "AdvOpt",
            360.0,
            140.0,
            &[
                (key, ch(prob)),
                ("nx", i(10)),
                ("ny", i(6)),
                ("vol_frac", n(0.45)),
                ("r_min", n(1.5)),
                ("max_iter", i(8)),
            ],
        );
        bld.con(sup, "to", part, "clamp");
        bld.con(load, "to", part, "tip");
        bld.con(opt, "part", part, "domain");
        bld.p.study.kind = StudyKind::Static;
        bld.p.study.gravity = [0.0; 3];
        let errs = validation_errors(&bld.p);
        assert!(errs.is_empty(), "{prob}: validation errors {errs:?}");
        let r = run(&bld.p, 0);
        let vf = metric_of(&r, "AdvOpt", "volume_fraction");
        measure(&format!("solid_adv_vf_dev_{}", prob.replace(' ', "_")), vf - 0.45, 0.0);
        // The overhang and connectivity constraints leave the design lighter than the 0.45 cap: observed deviation -3.4e-2
        // (AM overhang) and -1.5e-2 (connected part); the cap itself must hold (<= 0.455) and the design may not be empty.
        assert!((0.38..=0.455).contains(&vf), "{prob}: volume fraction {vf:.4} outside [0.38, 0.455]");
        assert!(r.topopt.is_some(), "{prob}: TopOptStudyResult missing");
    }

    // 2. topopt_implicit_housing: all 4 non-default search methods + Schwarz-P and Diamond TPMS presets
    let housing_cases = [
        (
            ("topopt_implicit_housing", "assembly_kind", "Graded TPMS Panel 3D (Schwarz-P)"),
            ("topopt_implicit_housing", "search_method", "Batch cEHVI BO"),
        ),
        (
            ("topopt_implicit_housing", "assembly_kind", "Graded TPMS Panel 3D (Diamond)"),
            ("topopt_implicit_housing", "search_method", "Surrogate NSGA-II"),
        ),
        (
            ("topopt_implicit_housing", "assembly_kind", "Graded TPMS Panel 3D (Schwarz-P)"),
            ("topopt_implicit_housing", "search_method", "CMA-ES"),
        ),
        (
            ("topopt_implicit_housing", "assembly_kind", "Graded TPMS Panel 3D (Diamond)"),
            ("topopt_implicit_housing", "search_method", "Hybrid BO + Polish"),
        ),
    ];
    let mut cma_mass_first = None;
    for ((kind, kind_key, assembly_kind), (_, method_key, search_method)) in housing_cases {
        let build_housing = || {
            let mut bld = B::new("Implicit Housing search", "");
            let part = bld.add(
                "fe_solid",
                "PanelEnv",
                180.0,
                140.0,
                &[("E", n(110.0e9)), ("nu", n(0.34)), ("rho", n(4430.0))],
            );
            bld.set_geom(
                part,
                solid_box_asset(
                    [0.0, 0.0, 0.0],
                    [0.10, 0.06, 0.02],
                    vec![
                        all_iface("domain"),
                        plane_iface("root", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                        plane_iface("tip", [0.10, 0.0, 0.0], [1.0, 0.0, 0.0]),
                    ],
                    0.02,
                ),
            );
            let sup = bld.add("fixed_support", "RootFix", 40.0, 140.0, &[]);
            let load = bld.add("force", "PanelTipLoad", 180.0, 40.0, &[("dir", v3(0.0, 0.0, -1200.0))]);
            let opt = bld.add(
                kind,
                "HousingOpt",
                360.0,
                140.0,
                &[
                    (kind_key, ch(assembly_kind)),
                    (method_key, ch(search_method)),
                    ("max_evals", i(6)),
                    ("init_doe", i(3)),
                    ("mesh_size_mm", n(15.0)),
                    ("rebuild_bench_samples", i(0)),
                ],
            );
            bld.con(sup, "to", part, "root");
            bld.con(load, "to", part, "tip");
            bld.con(opt, "part", part, "domain");
            bld.p.study.kind = StudyKind::Static;
            bld.p.study.gravity = [0.0; 3];
            bld.p
        };
        let p = build_housing();
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{assembly_kind}/{search_method}: validation errors {errs:?}");
        let r = run(&p, 0);
        let best_mass = metric_of(&r, "HousingOpt", "best_mass_kg");
        let best_comp = metric_of(&r, "HousingOpt", "best_compliance_j");
        let feasible_count = metric_of(&r, "HousingOpt", "feasible_count");
        let tag = format!("{}_{}", assembly_kind.replace(' ', "_"), search_method.replace(' ', "_"));
        measure(&format!("housing_feasible_count_{tag}"), feasible_count, 1.0);
        measure(&format!("housing_best_mass_{tag}"), best_mass, metric_of(&r, "HousingOpt", "baseline_mass_kg"));
        measure(&format!("housing_best_comp_{tag}"), best_comp, f64::NAN);
        assert!(
            best_mass > 0.0 && best_mass.is_finite() && best_comp > 0.0 && best_comp.is_finite(),
            "{assembly_kind}/{search_method}: invalid best_mass={best_mass}, best_comp={best_comp}"
        );
        // Every method found feasible designs (observed 4..12 of 6 evaluations plus the polish stage), and a graded TPMS panel
        // inside the 0.10 x 0.06 x 0.02 m envelope (solid mass 0.5316 kg at 4430 kg/m^3) weighs less than the solid block
        // (observed 0.211..0.223 kg).
        assert!(feasible_count >= 1.0, "{assembly_kind}/{search_method}: no feasible design (count {feasible_count})");
        let solid_mass = 0.10 * 0.06 * 0.02 * 4430.0;
        assert!(best_mass < solid_mass, "{assembly_kind}/{search_method}: best mass {best_mass} kg >= solid block {solid_mass} kg");
        if search_method == "CMA-ES" {
            cma_mass_first = Some(best_mass);
            let r_rep = run(&build_housing(), 0);
            let m_rep = metric_of(&r_rep, "HousingOpt", "best_mass_kg");
            assert!(
                (m_rep - best_mass).abs() < 1e-12,
                "CMA-ES deterministic seed must be repeatable: {best_mass:.12e} vs {m_rep:.12e}"
            );
        }
    }
    assert!(cma_mass_first.is_some());
}


// Merged from topopt/options_topopt.rs
mod merged_options_topopt {
    // Remaining `topopt_*` problem and optimizer choices, each run on a small model with the invariants the problem
    // guarantees (conservation, closed-form bookkeeping, feasibility bounds, a better objective than the starting design).
    //
    // 1. `topopt_wave` problems "RF 90-deg Dielectric Bend" and "Acoustic Sound Barrier 2D" (the example
    //    `topopt_wave_inverse_design` with a smaller grid): the bend is lossy by the model's loss tangent, so power only
    //    obeys the one-sided bound `|S11|^2 + |S21|^2 <= 1.01` (Pozar, *Microwave Engineering*, 4th ed.); the optimizer
    //    must raise the transmitted power `|S21|^2` above the uniform start and keep the dielectric volume fraction at the
    //    target (+0.02, the band the other topopt tests use). The barrier lowers the sound pressure level in the
    //    listener zone: the attenuation `initial - final` is positive.
    // 2. `topopt_fluid_cht` `dim_mode` "3D (Volumetric)" with problem "Manifold Splitter 3D" (example
    //    `topopt_coldplate_cht_3d`): the staggered MAC grid conserves mass to the linear solver tolerance (relative
    //    imbalance < 1e-6, the bound of the 2D wiring test), the fluid fraction meets the target within 3e-3 and the
    //    objective falls.
    // 3. `topopt_implicit_housing` `assembly_kind` "Custom CAD Domain (Mode B/D)" with `custom_param_mode` "Graded TPMS
    //    Infill (Mode D)" and "Parametric Capsules (Mode A)" on a 0.10 x 0.06 x 0.02 m titanium cantilever (E = 110 GPa,
    //    rho = 4430 kg/m^3, tip load 1200 N): any design inside the envelope has at most the envelope mass
    //    `rho V = 0.5316 kg`, and removing material cannot lower the compliance of the full beam, which the
    //    Euler-Bernoulli beam gives as `F^2 L^3 / (3 E I) = 0.1091 J` (`I = b h^3 / 12 = 4e-8 m^4`, Roark's Formulas for
    //    Stress and Strain); a factor 0.85 below it allows for the coarse Tet4 mesh (the graded TPMS result reads 7.1 %
    //    below it). The compliance is reported only when the best candidate went through the finite-element stage. The
    //    two parametrizations optimize different variables, so their variable lists differ.
    // 4. `topopt_ipm_motor` `param_mode` "Implicit B-Spline Level-Set" and `search_method` "CMA-ES", "Hybrid BO + Polish",
    //    "Surrogate NSGA-II": the baseline V-magnet mass is the closed form `4 p L_m t_m L_z rho_PM = 2.7846 kg`
    //    (p = 4 pole pairs, L_m = 25.5 mm, t_m = 6.5 mm, L_z = 0.14 m, rho_PM = 7500 kg/m^3, 1e-3 like the wiring test), the
    //    reported mass reduction is `(baseline - best)/baseline`, the efficiency is a percentage, and CMA-ES with its fixed
    //    seed is repeatable. The level-set parametrization is seen in the design vector (5 magnet variables and 9 control
    //    points, against 11 variables of the capsule rotor), not in the mass of the best design: with four evaluations
    //    the capsule rotor keeps the baseline as its best design (2.7846 kg).

    use crate::common::*;
    use std::f64::consts::PI;

    fn metric_of(r: &CaseResult, comp: &str, name: &str) -> f64 {
        r.metrics
            .iter()
            .find(|m| m.0 == comp && m.1 == name)
            .unwrap_or_else(|| panic!("metric '{comp}/{name}' missing"))
            .2
    }

    /// A metric that the component reports only when it is finite (the best candidate reached the stage that
    /// computes it); `None` when it is absent.
    fn optional_metric(r: &CaseResult, comp: &str, name: &str) -> Option<f64> {
        r.metrics.iter().find(|m| m.0 == comp && m.1 == name).map(|m| m.2)
    }

    #[test]
    fn wave_bend_and_sound_barrier_problems_improve_their_objective_within_the_physical_bounds() {
        // 1a. RF 90-deg dielectric bend
        let mut p = demo_id("topopt_wave_inverse_design");
        set_attr(&mut p, "topopt_wave", "problem", ch("RF 90-deg Dielectric Bend"));
        set_attr(&mut p, "topopt_wave", "nx", i(24));
        set_attr(&mut p, "topopt_wave", "ny", i(24));
        set_attr(&mut p, "topopt_wave", "max_iter", i(15));
        let r = run(&p, 0);
        let (s21_0, s21_1) = (metric_of(&r, "Wave_Inverse_Design", "initial_s21_sq"), metric_of(&r, "Wave_Inverse_Design", "final_s21_sq"));
        let (s11_0, s11_1) = (metric_of(&r, "Wave_Inverse_Design", "initial_s11_sq"), metric_of(&r, "Wave_Inverse_Design", "final_s11_sq"));
        let vf = metric_of(&r, "Wave_Inverse_Design", "volume_fraction");
        let (obj_0, obj_1) =
            (metric_of(&r, "Wave_Inverse_Design", "initial_objective"), metric_of(&r, "Wave_Inverse_Design", "final_objective"));
        measure("topopt_bend_s21_initial", s21_0, f64::NAN);
        measure("topopt_bend_s21_final", s21_1, f64::NAN);
        measure("topopt_bend_power_sum_final", s11_1 + s21_1, 1.0);
        measure("topopt_bend_volume_fraction", vf, 0.50);
        assert!(s11_0 + s21_0 <= 1.01 && s11_1 + s21_1 <= 1.01, "bend power sums {} {}", s11_0 + s21_0, s11_1 + s21_1);
        assert!(s21_1 > s21_0, "bend: |S21|^2 did not rise ({s21_0} -> {s21_1})");
        assert!(obj_1 < obj_0, "bend: objective did not fall ({obj_0} -> {obj_1})");
        assert!(vf > 0.0 && vf <= 0.50 + 0.02, "bend: volume fraction {vf}");

        // 1b. acoustic sound barrier
        let mut p = demo_id("topopt_wave_inverse_design");
        set_attr(&mut p, "topopt_wave", "problem", ch("Acoustic Sound Barrier 2D"));
        set_attr(&mut p, "topopt_wave", "nx", i(40));
        set_attr(&mut p, "topopt_wave", "ny", i(20));
        set_attr(&mut p, "topopt_wave", "max_iter", i(15));
        let r = run(&p, 0);
        let (spl_0, spl_1) = (
            metric_of(&r, "Wave_Inverse_Design", "initial_zone_spl_db"),
            metric_of(&r, "Wave_Inverse_Design", "final_zone_spl_db"),
        );
        let atten = metric_of(&r, "Wave_Inverse_Design", "attenuation_db");
        let vf = metric_of(&r, "Wave_Inverse_Design", "volume_fraction");
        measure("topopt_barrier_attenuation_db", atten, f64::NAN);
        measure("topopt_barrier_volume_fraction", vf, 0.50);
        assert!((atten - (spl_0 - spl_1)).abs() < 1e-9, "attenuation {atten} dB is not initial - final SPL");
        assert!(atten > 0.5, "barrier: the zone SPL did not fall by 0.5 dB ({spl_0} -> {spl_1} dB)");
        assert!(vf > 0.0 && vf <= 0.50 + 0.02, "barrier: volume fraction {vf}");
    }

    #[test]
    fn fluid_cht_in_three_dimensions_splits_the_manifold_flow_with_discrete_mass_conservation() {
        let mut p = demo_id("topopt_coldplate_cht_3d");
        set_attr(&mut p, "topopt_fluid_cht", "dim_mode", ch("3D (Volumetric)"));
        set_attr(&mut p, "topopt_fluid_cht", "problem", ch("Manifold Splitter 3D"));
        set_attr(&mut p, "topopt_fluid_cht", "nx", i(12));
        set_attr(&mut p, "topopt_fluid_cht", "ny", i(8));
        set_attr(&mut p, "topopt_fluid_cht", "nz", i(5));
        set_attr(&mut p, "topopt_fluid_cht", "max_iter", i(12));
        let r = run(&p, 0);
        let comp = "Fluid_CHT_3D_TopOpt";
        let mass = metric_of(&r, comp, "mass_imbalance_rel");
        let vf = metric_of(&r, comp, "final_vol_frac");
        let (obj_0, obj_1) = (metric_of(&r, comp, "initial_objective"), metric_of(&r, comp, "final_objective"));
        measure("topopt_manifold_mass_imbalance", mass, 0.0);
        measure("topopt_manifold_final_vol_frac", vf, 0.45);
        measure("topopt_manifold_objective_ratio", obj_1 / obj_0, f64::NAN);
        assert!(mass < 1e-6, "manifold: relative mass imbalance {mass}");
        // the volume constraint is active: 0.4492 observed against the target 0.45 (-1.7e-3); bound 3e-3
        assert!((vf - 0.45).abs() < 3e-3, "manifold: fluid fraction {vf} against the target 0.45");
        assert!(obj_1 < obj_0, "manifold: objective did not fall ({obj_0} -> {obj_1})");
        assert!(metric_of(&r, comp, "pressure_drop_pa") > 0.0, "manifold: no pressure drop");
    }

    fn housing_project(custom_mode: &str) -> Project {
        let mut bld = B::new("Custom CAD housing", "");
        let part =
            bld.add("fe_solid", "PanelEnv", 180.0, 140.0, &[("E", n(110.0e9)), ("nu", n(0.34)), ("rho", n(4430.0))]);
        bld.set_geom(
            part,
            solid_box_asset(
                [0.0, 0.0, 0.0],
                [0.10, 0.06, 0.02],
                vec![
                    all_iface("domain"),
                    plane_iface("root", [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
                    plane_iface("tip", [0.10, 0.0, 0.0], [1.0, 0.0, 0.0]),
                ],
                0.02,
            ),
        );
        let sup = bld.add("fixed_support", "RootFix", 40.0, 140.0, &[]);
        let load = bld.add("force", "PanelTipLoad", 180.0, 40.0, &[("dir", v3(0.0, 0.0, -1200.0))]);
        let (kind, assembly_key, assembly_option) =
            ("topopt_implicit_housing", "assembly_kind", "Custom CAD Domain (Mode B/D)");
        let opt = bld.add(
            kind,
            "HousingOpt",
            360.0,
            140.0,
            &[
                (assembly_key, ch(assembly_option)),
                ("custom_param_mode", ch(custom_mode)),
                ("max_evals", i(6)),
                ("init_doe", i(3)),
                ("mesh_size_mm", n(15.0)),
                ("rebuild_bench_samples", i(0)),
            ],
        );
        bld.con(sup, "to", part, "root");
        bld.con(load, "to", part, "tip");
        bld.con(opt, "part", part, "domain");
        bld.p.study.kind = StudyKind::Static;
        bld.p.study.gravity = [0.0; 3];
        bld.p
    }

    #[test]
    fn custom_cad_housing_modes_stay_inside_the_envelope_mass_and_above_the_full_beam_compliance() {
        let rho_v = 4430.0 * 0.10 * 0.06 * 0.02;
        let (f, l, e, inertia) = (1200.0_f64, 0.10_f64, 110.0e9_f64, 0.06 * 0.02_f64.powi(3) / 12.0);
        let c_beam = f * f * l.powi(3) / (3.0 * e * inertia);
        let mut names = Vec::new();
        // (kind, key, option)
        for (kind, key, option) in [
            ("topopt_implicit_housing", "custom_param_mode", "Graded TPMS Infill (Mode D)"),
            ("topopt_implicit_housing", "custom_param_mode", "Parametric Capsules (Mode A)"),
        ] {
            assert_eq!(kind, "topopt_implicit_housing");
            let p = housing_project(option);
            let errs = validation_errors(&p);
            assert!(errs.is_empty(), "{key} = {option}: validation errors {errs:?}");
            let r = run(&p, 0);
            let mass = metric_of(&r, "HousingOpt", "best_mass_kg");
            // the compliance is reported only when the best candidate went through the finite-element stage
            let comp = optional_metric(&r, "HousingOpt", "best_compliance_j");
            measure(&format!("housing_custom_{option}_best_mass"), mass, rho_v);
            measure(&format!("housing_custom_{option}_best_compliance"), comp.unwrap_or(f64::NAN), c_beam);
            assert!(mass > 0.0 && mass <= 1.02 * rho_v, "{key} = {option}: mass {mass} kg against the envelope {rho_v} kg");
            if option.starts_with("Graded TPMS") {
                assert!(comp.is_some(), "{key} = {option}: no compliance reported");
            }
            // 0.85: the coarse 15 mm Tet4 mesh of the 20 mm thick beam is stiffer than the beam theory (the TPMS
            // result reads -7.1 % from the full-beam value; twice that is the bound)
            if let Some(c) = comp {
                assert!(c >= 0.85 * c_beam, "{key} = {option}: compliance {c} J below 0.85 x the full beam {c_beam} J");
            }
            let study = r.topopt.as_ref().expect("topopt study result");
            assert!(
                study.problem_name.contains(option),
                "{key} = {option}: the study ran as '{}' instead of the chosen parametrization",
                study.problem_name
            );
            names.push(study.var_names.clone());
        }
        assert_ne!(names[0], names[1], "Mode D and Mode A must optimize different variables");
    }

    fn ipm_project(param_mode: &str, search_method: &str) -> Project {
        let mut bld = B::new("IPM motor options", "");
        let mag = bld.add("mag_domain_2d", "Motor_Mag", 140.0, 140.0, &[("depth", n(0.140))]);
        let sh = bld.add("shaft", "Rotor_Shaft", 320.0, 260.0, &[("inertia", n(0.05)), ("speed0", n(12_000.0 * PI / 30.0))]);
        let topopt = bld.add(
            "topopt_ipm_motor",
            "IpmTopOpt",
            320.0,
            140.0,
            &[
                ("preset", ch("EV 150kW Hairpin IPM")),
                ("param_mode", ch(param_mode)),
                ("search_method", ch(search_method)),
                ("max_evals", i(4)),
                ("init_doe", i(2)),
                ("overspeed_factor", n(1.10)),
                ("pm_temp_c", n(150.0)),
                ("min_bridge_mm", n(1.0)),
                ("sigma_allow_mpa", n(320.0)),
                ("run_uq", i(0)),
            ],
        );
        bld.con(topopt, "machine", mag, "domain");
        bld.con(topopt, "shaft", sh, "shaft");
        bld.p.study.kind = StudyKind::Static;
        bld.p.study.gravity = [0.0; 3];
        bld.p
    }

    #[test]
    fn ipm_rotor_level_set_and_search_methods_keep_the_closed_form_magnet_baseline() {
        let m_ref = 16.0 * 0.0255 * 0.0065 * 0.140 * 7500.0;
        // (kind, key, option, other attribute)
        for (kind, key, option, other) in [
            ("topopt_ipm_motor", "param_mode", "Implicit B-Spline Level-Set", "Auto"),
            ("topopt_ipm_motor", "search_method", "CMA-ES", "Implicit MMV (Capsules)"),
            ("topopt_ipm_motor", "search_method", "Hybrid BO + Polish", "Implicit MMV (Capsules)"),
            ("topopt_ipm_motor", "search_method", "Surrogate NSGA-II", "Implicit MMV (Capsules)"),
        ] {
            assert_eq!(kind, "topopt_ipm_motor");
            let p = if key == "param_mode" { ipm_project(option, other) } else { ipm_project(other, option) };
            let errs = validation_errors(&p);
            assert!(errs.is_empty(), "{key} = {option}: validation errors {errs:?}");
            let r = run(&p, 0);
            let base = metric_of(&r, "IpmTopOpt", "baseline_magnet_mass_kg");
            let best = metric_of(&r, "IpmTopOpt", "best_magnet_mass_kg");
            let red = metric_of(&r, "IpmTopOpt", "magnet_mass_reduction_pct");
            // reported only when the best candidate went through the drive-cycle stage, which four evaluations may not reach
            let eff = optional_metric(&r, "IpmTopOpt", "best_wltc_eff_pct");
            measure(&format!("ipm_{option}_baseline_mass"), base, m_ref);
            measure(&format!("ipm_{option}_best_mass"), best, f64::NAN);
            measure(&format!("ipm_{option}_wltc_eff"), eff.unwrap_or(f64::NAN), f64::NAN);
            assert_rel_close(base, m_ref, 1e-3, &format!("{key} = {option}: baseline magnet mass"));
            assert!(best > 0.0 && best.is_finite(), "{key} = {option}: best magnet mass {best}");
            assert!(
                (red - 100.0 * (base - best) / base).abs() < 1e-6,
                "{key} = {option}: reported reduction {red} % against (baseline - best)/baseline"
            );
            if let Some(e) = eff {
                assert!(e > 0.0 && e <= 100.0, "{key} = {option}: WLTC efficiency {e} %");
            }
            // The design vector carries the parametrization: the capsule rotor has 11 variables of one barrier layer,
            // the level-set rotor the 5 magnet variables plus the 3 x 3 control points of the B-spline offset field.
            // Whether the best design beats the baseline within the evaluation budget (4 evaluations here) depends on
            // the search, so the mass of the best design is not a test of the option.
            let names = &r.topopt.as_ref().expect("topopt study result").var_names;
            if option == "Implicit B-Spline Level-Set" {
                assert_eq!(names.len(), 14, "{key} = {option}: design variables {names:?}");
                assert!(names.iter().any(|v| v == "bsp_c_8"), "{key} = {option}: control points of the level set in {names:?}");
                assert!(!names.iter().any(|v| v.starts_with("cap_")), "{key} = {option}: capsule variables in {names:?}");
            } else {
                assert_eq!(names.len(), 11, "{key} = {option}: design variables {names:?}");
                assert!(names.iter().any(|v| v == "cap_out_rad_scale_0"), "{key} = {option}: capsule variables in {names:?}");
                assert!(!names.iter().any(|v| v.starts_with("bsp_")), "{key} = {option}: level-set variables in {names:?}");
            }
            if option == "CMA-ES" {
                let again = metric_of(&run(&p, 0), "IpmTopOpt", "best_magnet_mass_kg");
                assert!((again - best).abs() < 1e-12, "CMA-ES with its fixed seed must repeat: {best} vs {again}");
            }
        }
    }
}
