//! Validation of topology optimization presets, build-direction rotation invariance, casting /
//! extrusion manufacturing constraints, regularization filters, and optimizer / search methods:
//!
//! 1. **2D SIMP presets, filters, optimizers & repeatability (`topopt_simp_2d`)**:
//!    - Exercises `load_case` presets (`MBB Beam (half)`, `Cantilever`, `Pin-loaded Clevis Bracket`,
//!      `L-Bracket`), filters (`Cone density`, `Cone sensitivity`, `Helmholtz PDE density`), and
//!      updaters (`OC (Optimality Criteria)`, `MMA`; Sigmund 2001; Svanberg 1987; Lazarov &
//!      Sigmund 2011). Verifies volume-fraction satisfaction, compliance reduction, density bounds
//!      $[0, 1]$, and exact deterministic repeatability.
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
//!    - Covers remaining `build_dir` axes (`+X`, `-X`, `-Y`), `Helmholtz PDE` filter, `Dual
//!      Contouring` surface extraction, and `3D L-Bracket`, `3D Aerospace Clevis`, `3D MBB Beam`,
//!      `Connected CAD Domain` presets.
//! 4. **Multi-constraint 2D (`topopt_solid_adv`) & 3D implicit search methods
//!    (`topopt_implicit_housing`)**:
//!    - Exercises `AM Overhang Bracket (Langelaar)` and `Connected Part (from map)` on
//!      `topopt_solid_adv`, and `Batch cEHVI BO`, `CMA-ES`, `Surrogate NSGA-II`, `Hybrid BO +
//!      Polish` alongside `Graded TPMS Panel 3D (Schwarz-P)` and `Graded TPMS Panel 3D (Diamond)`
//!      on `topopt_implicit_housing`, verifying feasibility/finite objectives and deterministic
//!      repeatability.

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

fn wired_simp_2d(load_case: &str, filter: &str, updater: &str, vol_frac: f64, max_iter: i64) -> Project {
    let mut bld = B::new("SIMP 2D options", "");
    let part = bld.add("fe_solid", "Part2D", 180.0, 140.0, &[("E", n(200.0e9)), ("nu", n(0.30)), ("rho", n(7850.0))]);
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
    let opt = bld.add(
        "topopt_simp_2d",
        "SimpOpt",
        360.0,
        140.0,
        &[
            ("load_case", ch(load_case)),
            ("nx", i(16)),
            ("ny", i(8)),
            ("vol_frac", n(vol_frac)),
            ("filter", ch(filter)),
            ("updater", ch(updater)),
            ("heaviside_beta", n(4.0)),
            ("max_iter", i(max_iter)),
        ],
    );
    bld.con(sup, "to", part, "clamp");
    bld.con(load, "to", part, "tip");
    bld.con(opt, "part", part, "domain");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    bld.p
}

fn wired_solid_3d(params: &[(&str, Value)]) -> Project {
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
    let opt = bld.add("topopt_solid_3d", "Opt3D", 360.0, 140.0, &full_params);
    bld.con(sup, "to", part, "root");
    bld.con(load, "to", part, "tip");
    bld.con(opt, "part", part, "domain");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    bld.p
}

#[test]
fn topopt_simp_2d_presets_filters_optimizers_and_repeatability() {
    // 1. Named presets: MBB Beam (half), Cantilever, Pin-loaded Clevis Bracket, L-Bracket
    for load_case in ["MBB Beam (half)", "Cantilever", "Pin-loaded Clevis Bracket", "L-Bracket"] {
        let p = wired_simp_2d(load_case, "Cone density", "OC (Optimality Criteria)", 0.45, 16);
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{load_case}: validation errors {errs:?}");
        let r = run(&p, 0);
        let c0 = metric_of(&r, "SimpOpt", "initial compliance");
        let cf = metric_of(&r, "SimpOpt", "final compliance");
        let vf = metric_of(&r, "SimpOpt", "volume fraction");
        assert!(cf < 0.85 * c0, "{load_case}: compliance did not drop ({c0:.4e} -> {cf:.4e})");
        assert!(vf <= 0.45 + 0.025 && vf >= 0.45 - 0.05, "{load_case}: volume fraction {vf:.4} vs target 0.45");
    }

    // 2. Filter and optimizer combinations on Cantilever: Cone sensitivity + OC, Helmholtz + MMA
    let p_sens_oc = wired_simp_2d("Cantilever", "Cone sensitivity", "OC (Optimality Criteria)", 0.45, 16);
    let r_sens_oc = run(&p_sens_oc, 0);
    assert!(metric_of(&r_sens_oc, "SimpOpt", "final compliance") < 0.70 * metric_of(&r_sens_oc, "SimpOpt", "initial compliance"));
    assert!((metric_of(&r_sens_oc, "SimpOpt", "volume fraction") - 0.45).abs() < 0.025);

    let p_helm_mma = wired_simp_2d("Cantilever", "Helmholtz PDE density", "MMA", 0.45, 16);
    let r_helm_mma_1 = run(&p_helm_mma, 0);
    let r_helm_mma_2 = run(&p_helm_mma, 0);
    let cf_1 = metric_of(&r_helm_mma_1, "SimpOpt", "final compliance");
    let cf_2 = metric_of(&r_helm_mma_2, "SimpOpt", "final compliance");
    let vf_1 = metric_of(&r_helm_mma_1, "SimpOpt", "volume fraction");
    assert!(cf_1 < 0.75 * metric_of(&r_helm_mma_1, "SimpOpt", "initial compliance"));
    assert!((vf_1 - 0.45).abs() < 0.025, "MMA Helmholtz volume fraction {vf_1:.4} != 0.45");
    // Repeatability: identical inputs yield identical compliance and density field
    assert!((cf_1 - cf_2).abs() < 1e-12 * cf_1.max(1.0), "repeatability mismatch: {cf_1:.12e} vs {cf_2:.12e}");
    let f1 = r_helm_mma_1.fields.iter().find(|f| f.comp == "SimpOpt" && f.name == "2D density field").expect("field 1");
    let f2 = r_helm_mma_2.fields.iter().find(|f| f.comp == "SimpOpt" && f.name == "2D density field").expect("field 2");
    let max_diff = f1.values[0]
        .iter()
        .zip(&f2.values[0])
        .map(|(a, b)| (a[0] - b[0]).abs())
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
    let p_ext = wired_solid_3d(&[
        ("problem", ch("3D Cantilever Bracket")),
        ("build_dir", ch("+Y")),
        ("draw_mode", ch("Extrusion")),
        ("filter_type", ch("Helmholtz PDE")),
        ("iso_method", ch("Dual Contouring")),
    ]);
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
    let p_cast1 = wired_solid_3d(&[
        ("problem", ch("3D Cantilever Bracket")),
        ("build_dir", ch("+Z")),
        ("draw_mode", ch("Casting Single")),
    ]);
    let r_cast1 = run(&p_cast1, 0);
    assert!(metric_of(&r_cast1, "Opt3D", "final_compliance_j") < metric_of(&r_cast1, "Opt3D", "initial_compliance_j"));
    assert!(metric_of(&r_cast1, "Opt3D", "volume_fraction") <= 0.40 + 0.02);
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
    let p_cast2 = wired_solid_3d(&[
        ("problem", ch("3D Cantilever Bracket")),
        ("build_dir", ch("-Z")),
        ("draw_mode", ch("Casting Split")),
    ]);
    let r_cast2 = run(&p_cast2, 0);
    assert!(metric_of(&r_cast2, "Opt3D", "final_compliance_j") < metric_of(&r_cast2, "Opt3D", "initial_compliance_j"));
    assert!(metric_of(&r_cast2, "Opt3D", "volume_fraction") <= 0.40 + 0.02);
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

    // 4. Remaining build directions (+X, -X, -Y) and 3D problem presets (L-Bracket, Aerospace Clevis, MBB Beam, Connected CAD Domain).
    //    Aerospace Clevis uses 12x4x8 so its mandatory keep-in mount flange + pin collar occupy ~25%
    //    of the domain (on 8x4x6 the minimum-element collar floor alone consumes 43.5% > vol_frac = 0.40).
    let preset_dir_pairs = [
        ("3D L-Bracket", "+X", true, None),
        ("3D Aerospace Clevis", "-X", true, Some((12i64, 4i64, 8i64, 8i64))),
        ("3D MBB Beam", "-Y", true, None),
        ("Connected CAD Domain", "+Z", false, None),
    ];
    for (prob, dir, am_oh, mesh_override) in preset_dir_pairs {
        let mut overrides = vec![
            ("problem", ch(prob)),
            ("build_dir", ch(dir)),
            ("am_overhang", b(am_oh)),
            ("max_iter", i(6)),
        ];
        if let Some((mx, my, mz, iters)) = mesh_override {
            overrides.push(("nx", i(mx)));
            overrides.push(("ny", i(my)));
            overrides.push(("nz", i(mz)));
            overrides.push(("max_iter", i(iters)));
        }
        let p = wired_solid_3d(&overrides);
        let errs = validation_errors(&p);
        assert!(errs.is_empty(), "{prob} ({dir}): validation errors {errs:?}");
        let r = run(&p, 0);
        let c0 = metric_of(&r, "Opt3D", "initial_compliance_j");
        let cf = metric_of(&r, "Opt3D", "final_compliance_j");
        let vf = metric_of(&r, "Opt3D", "volume_fraction");
        assert!(cf < c0, "{prob} ({dir}): compliance did not decrease ({c0:.4e} -> {cf:.4e})");
        assert!(vf <= 0.40 + 0.03, "{prob} ({dir}): volume fraction {vf:.4} exceeds cap 0.40");
    }
}

#[test]
fn topopt_solid_adv_presets_and_implicit_search_methods() {
    // 1. topopt_solid_adv: AM Overhang Bracket (Langelaar) and Connected Part (from map)
    for prob in ["AM Overhang Bracket (Langelaar)", "Connected Part (from map)"] {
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
            "topopt_solid_adv",
            "AdvOpt",
            360.0,
            140.0,
            &[
                ("problem", ch(prob)),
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
        assert!(vf > 0.0 && vf <= 0.45 + 0.05, "{prob}: volume fraction {vf:.4} out of range");
        assert!(r.topopt.is_some(), "{prob}: TopOptStudyResult missing");
    }

    // 2. topopt_implicit_housing: all 4 non-default search methods + Schwarz-P and Diamond TPMS presets
    let housing_cases = [
        ("Graded TPMS Panel 3D (Schwarz-P)", "Batch cEHVI BO"),
        ("Graded TPMS Panel 3D (Diamond)", "Surrogate NSGA-II"),
        ("Graded TPMS Panel 3D (Schwarz-P)", "CMA-ES"),
        ("Graded TPMS Panel 3D (Diamond)", "Hybrid BO + Polish"),
    ];
    let mut cma_mass_first = None;
    for (assembly_kind, search_method) in housing_cases {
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
                "topopt_implicit_housing",
                "HousingOpt",
                360.0,
                140.0,
                &[
                    ("assembly_kind", ch(assembly_kind)),
                    ("search_method", ch(search_method)),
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
        assert!(
            best_mass > 0.0 && best_mass.is_finite() && best_comp > 0.0 && best_comp.is_finite(),
            "{assembly_kind}/{search_method}: invalid best_mass={best_mass}, best_comp={best_comp}"
        );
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
