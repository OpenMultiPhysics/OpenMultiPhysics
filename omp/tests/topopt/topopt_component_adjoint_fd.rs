//! Discrete adjoint vs central finite-difference gradient checks through `omp::topopt::comps`
//! and its map-extracted component pipelines:
//!
//! 1. **`topopt_simp_2d` map-extracted component pipeline (`ConeDensity` and `HelmholtzPde` + Heaviside):**
//!    Wires a 2D cantilever `fe_solid` + `fixed_support` + `force` + `topopt_simp_2d` on a model
//!    map, extracts the problem via `extract_solid_2d_from_map` + `build_simp_problem_from_map`,
//!    and verifies that the full filtered + Heaviside-projected discrete compliance sensitivity
//!    $\partial c / \partial x_k$ from `eval_compliance_and_sensitivity_with_config` matches
//!    central finite differences $(c(\mathbf{x} + h \mathbf{e}_k) - c(\mathbf{x} - h \mathbf{e}_k)) / (2 h)$
//!    ($h = 10^{-6}$) to $< 10^{-5}$ relative error across interior and boundary design variables.
//!
//! 2. **`topopt_solid_adv` component pipeline (compliance + $qp$-relaxed KS von Mises stress):**
//!    Extracts the wired cantilever `fe_solid` via `extract_solid_2d_from_map`, constructs the
//!    2D `Tri3` mesh (`2 * nx * ny` triangles, cell-to-triangle density expansion + pullback),
//!    `ConeFilter`, `HeavisideProjection`, and `SolidFemWorkspace` identically to `topopt_solid_adv`,
//!    and verifies BOTH exact compliance sensitivity $\partial C / \partial x_k$ and exact
//!    $qp$-relaxed Kreisselmeier–Steinhauser von Mises stress adjoint $\partial \sigma_{\text{KS}} / \partial x_k$
//!    against central finite differences ($h = 10^{-6}$) to $< 10^{-5}$ relative error. Also runs
//!    `omp::topopt::comps::run_standalone` on the wired `topopt_solid_adv` component to verify
//!    end-to-end compliance descent.
//!
//! 3. **`topopt_solid_adv` thermal conduction component pipeline (thermal compliance + KS max temperature):**
//!    Wires a thermal `fe_solid` + `temperature_bc` + `heat_source` + `topopt_solid_adv`, extracts
//!    via `extract_solid_2d_from_map`, and verifies BOTH $\partial C_{\text{th}} / \partial x_k$
//!    and $\partial T_{\text{KS}} / \partial x_k$ through `ConeFilter` + `HeavisideProjection`
//!    against central finite differences ($h = 10^{-6}$) to $< 10^{-5}$ relative error.
//!
//! # References
//! * M. P. Bendsøe, O. Sigmund, *Topology Optimization: Theory, Methods and Applications*,
//!   Springer, 2003 (SIMP compliance adjoint, density filtering, and Heaviside chain rule).
//! * C. Le, J. Norato, T. Bruns, C. Ha, D. Tortorelli, "Stress-based topology optimization for
//!   continua", *Struct. Multidisc. Optim.* 41:605–620, 2010 ($qp$-relaxed KS von Mises adjoint).

use crate::common::*;
use omp::pde::solid::PlaneKind;
use omp::topopt::comps::{TOPOPT_SOLID_ADV, run_standalone};
use omp::topopt::map_extract::{build_simp_problem_from_map, extract_solid_2d_from_map};
use omp::topopt::{
    ConductivityInterpolation, ConeFilter, HeavisideProjection, SolidFemWorkspace, SolidSolverCache,
    SolidSolverOptions, StiffnessInterpolation, StressAggregation, TopOptConfig, TopOptFilter,
    TopOptUpdater, eval_compliance_and_ks_stress_unstructured,
    eval_compliance_and_sensitivity_with_config, eval_thermal_conduction_unstructured,
};

fn build_wired_cantilever_project(nx: usize, ny: usize, max_iter: i64) -> (Project, u32) {
    let mut bld = B::new("topopt_comp_adjoint_cantilever", "");
    let part = bld.add(
        "fe_solid",
        "CantileverPart",
        180.0,
        140.0,
        &[("E", n(200.0e9)), ("nu", n(0.30)), ("rho", n(7850.0))],
    );
    bld.set_geom(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.24, 0.12, 0.01],
            vec![
                all_iface("design_domain"),
                plane_iface("clamp_left", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                near_iface("tip_load", [0.24, 0.06, 0.0]),
            ],
            0.02,
        ),
    );
    let clamp = bld.add(
        "fixed_support",
        "ClampLeft",
        40.0,
        140.0,
        &[("cx", b(true)), ("cy", b(true)), ("cz", b(true))],
    );
    let tip = bld.add("force", "TipLoad", 180.0, 40.0, &[("dir", v3(0.0, -1000.0, 0.0))]);
    let comp = bld.add(
        TOPOPT_SOLID_ADV,
        "AdvOpt",
        360.0,
        140.0,
        &[
            ("problem", ch("Connected Part (from map)")),
            ("nx", i(nx as i64)),
            ("ny", i(ny as i64)),
            ("vol_frac", n(0.45)),
            ("r_min", n(1.5)),
            ("max_iter", i(max_iter)),
        ],
    );
    bld.con(clamp, "to", part, "clamp_left");
    bld.con(tip, "to", part, "tip_load");
    bld.con(comp, "part", part, "design_domain");
    bld.p.study.kind = StudyKind::Static;
    bld.p.study.gravity = [0.0; 3];
    (bld.p, part)
}

/// Builds the same structured `2 * nx * ny` `Tri3` mesh and cell geometry used inside
/// `omp::topopt::comps::solid_adv`.
fn build_structured_tri3_mesh(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
) -> (omp::fe::Mesh, Vec<[f64; 3]>, Vec<f64>) {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for ix in 0..=nx {
        for iy in 0..=ny {
            nodes.push([ix as f64 * dx, iy as f64 * dy, 0.0]);
        }
    }
    let nid = |ix: usize, iy: usize| (ix * (ny + 1) + iy) as u32;
    let mut elems = Vec::with_capacity(2 * nx * ny);
    let mut centroids = Vec::with_capacity(nx * ny);
    let mut vols = Vec::with_capacity(nx * ny);
    for ix in 0..nx {
        for iy in 0..ny {
            let n00 = nid(ix, iy);
            let n10 = nid(ix + 1, iy);
            let n11 = nid(ix + 1, iy + 1);
            let n01 = nid(ix, iy + 1);
            elems.push(vec![n00, n10, n11]);
            elems.push(vec![n00, n11, n01]);
            centroids.push([(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dy, 0.0]);
            vols.push(dx * dy);
        }
    }
    let mesh = omp::fe::Mesh { nodes, elems, shape: ElemShape::Tri3, ..Default::default() };
    (mesh, centroids, vols)
}

fn non_uniform_design(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| 0.25 + 0.55 * (0.5 + 0.5 * (0.73 * k as f64 + 0.41).sin()))
        .collect()
}

#[test]
fn simp_2d_component_map_adjoint_matches_central_fd() {
    let (nx, ny) = (10usize, 6usize);
    let (proj, part_id) = build_wired_cantilever_project(nx, ny, 6);
    let part = proj.comp(part_id).expect("part component");
    let ext = extract_solid_2d_from_map(&proj, 0, part, nx, ny);
    let x = non_uniform_design(nx * ny);
    let probes = [0usize, 3, 11, 22, 31, 44, 53, nx * ny - 1];
    let h = 1.0e-6;

    for (filter_name, filter) in [
        ("ConeDensity", TopOptFilter::ConeDensity),
        ("HelmholtzPde", TopOptFilter::HelmholtzDensity),
    ] {
        let prob = build_simp_problem_from_map(
            &ext,
            0.45,
            3.0,
            1.6,
            4.0,
            filter,
            TopOptUpdater::Mma,
            10,
        )
        .expect("build_simp_problem_from_map");
        let cfg = TopOptConfig::default();
        let (_c0, dc_adj) =
            eval_compliance_and_sensitivity_with_config(&prob, &cfg, &x).expect("SIMP adjoint");

        for &k in &probes {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += h;
            xm[k] -= h;
            let (cp, _) = eval_compliance_and_sensitivity_with_config(&prob, &cfg, &xp).expect("FD +h");
            let (cm, _) = eval_compliance_and_sensitivity_with_config(&prob, &cfg, &xm).expect("FD -h");
            let fd = (cp - cm) / (2.0 * h);
            let adj = dc_adj[k];
            let err = (adj - fd).abs() / fd.abs().max(1e-12);
            assert!(
                err < 1.0e-5,
                "SIMP ({filter_name}) cell {k}: adjoint = {adj:.8e} vs FD = {fd:.8e} (rel = {err:.3e})"
            );
        }
    }
}

#[test]
fn solid_adv_component_compliance_and_ks_stress_adjoint_matches_central_fd() {
    let (nx, ny) = (10usize, 6usize);
    let (proj, part_id) = build_wired_cantilever_project(nx, ny, 8);
    let part = proj.comp(part_id).expect("part component");
    let ext = extract_solid_2d_from_map(&proj, 0, part, nx, ny);

    let (mesh, centroids, vols) = build_structured_tri3_mesh(nx, ny, ext.lx, ext.ly);
    let ws = SolidFemWorkspace::new_elastic_only(&mesh, ext.nu, PlaneKind::Stress, ext.thickness)
        .expect("SolidFemWorkspace");
    let dx = ext.lx / nx as f64;
    let dy = ext.ly / ny as f64;
    let filter = ConeFilter::new(&centroids, &vols, 1.5 * dx.max(dy)).expect("ConeFilter");
    let proj_h = HeavisideProjection::new(4.0, 0.5).expect("HeavisideProjection");

    let mut fixed_dofs = Vec::new();
    for sup in &ext.supports {
        for &(ix, iy) in &sup.nodes {
            let node = ix * (ny + 1) + iy;
            if sup.cx {
                fixed_dofs.push((2 * node, 0.0));
            }
            if sup.cy {
                fixed_dofs.push((2 * node + 1, 0.0));
            }
        }
    }
    let mut loads = vec![0.0_f64; ws.ndof()];
    for f_bc in &ext.forces {
        let w = 1.0 / (f_bc.nodes.len().max(1) as f64);
        for &(ix, iy) in &f_bc.nodes {
            let node = ix * (ny + 1) + iy;
            loads[2 * node] += f_bc.fx * w;
            loads[2 * node + 1] += f_bc.fy * w;
        }
    }

    let interp = StiffnessInterpolation::Simp { p: 3.0, e0: ext.e0, e_min: 1.0e-6 * ext.e0 };
    let q_stress = 0.5;
    let agg = StressAggregation::Ks { rho_ks: 8.0, sigma_ref: 25.0e6 };
    let opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();

    let eval_chain = |x: &[f64], need_grads: bool, cache: &mut SolidSolverCache| {
        let x_tilde = filter.forward(x);
        let rho_cell = proj_h.forward(&x_tilde);
        let mut rho_tri = Vec::with_capacity(2 * rho_cell.len());
        for &r in &rho_cell {
            rho_tri.push(r);
            rho_tri.push(r);
        }
        let ev = eval_compliance_and_ks_stress_unstructured(
            &ws,
            &rho_tri,
            interp,
            q_stress,
            agg,
            &fixed_dofs,
            None,
            &loads,
            need_grads,
            &opts,
            cache,
        )
        .expect("eval_compliance_and_ks_stress_unstructured");
        if !need_grads {
            return (ev.compliance, ev.aggregated_stress_pa, Vec::new(), Vec::new());
        }
        let reduce = |tri_g: &[f64]| -> Vec<f64> {
            (0..rho_cell.len()).map(|c| tri_g[2 * c] + tri_g[2 * c + 1]).collect()
        };
        let dc_cell = filter.backward(&proj_h.backward(&x_tilde, &reduce(&ev.d_compliance_d_rho)));
        let ds_cell = filter.backward(&proj_h.backward(&x_tilde, &reduce(&ev.d_stress_d_rho)));
        (ev.compliance, ev.aggregated_stress_pa, dc_cell, ds_cell)
    };

    let x = non_uniform_design(nx * ny);
    let (_c0, _s0, dc_adj, ds_adj) = eval_chain(&x, true, &mut cache);

    let probes = [0usize, 5, 14, 25, 33, 42, 51, nx * ny - 1];
    let h = 1.0e-6;
    for &k in &probes {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[k] += h;
        xm[k] -= h;
        let (cp, sp, _, _) = eval_chain(&xp, false, &mut cache);
        let (cm, sm, _, _) = eval_chain(&xm, false, &mut cache);

        let fd_c = (cp - cm) / (2.0 * h);
        let err_c = (dc_adj[k] - fd_c).abs() / fd_c.abs().max(1e-12);
        assert!(
            err_c < 1.0e-5,
            "solid_adv compliance cell {k}: adj = {:.8e} vs FD = {fd_c:.8e} (rel = {err_c:.3e})",
            dc_adj[k]
        );

        let fd_s = (sp - sm) / (2.0 * h);
        let err_s = (ds_adj[k] - fd_s).abs() / fd_s.abs().max(1e-6);
        assert!(
            err_s < 1.0e-5,
            "solid_adv KS stress cell {k}: adj = {:.8e} vs FD = {fd_s:.8e} (rel = {err_s:.3e})",
            ds_adj[k]
        );
    }

    // End-to-end component execution check: `run_standalone` drives MMA using these sensitivities
    // and strictly reduces structural compliance.
    let res = run_standalone(&proj, 0).expect("topopt_solid_adv run_standalone");
    assert!(res.error.is_none(), "topopt_solid_adv returned error: {:?}", res.error);
    let c_curve = res
        .curves
        .iter()
        .find(|c| c.comp == "AdvOpt" && c.name.to_ascii_lowercase().contains("compliance"))
        .expect("AdvOpt compliance history curve");
    assert!(c_curve.y.len() >= 2, "expected >= 2 MMA iterations, got {}", c_curve.y.len());
    assert!(
        *c_curve.y.last().unwrap() < c_curve.y[0],
        "expected topopt_solid_adv compliance to decrease: {:.4e} -> {:.4e}",
        c_curve.y[0],
        c_curve.y.last().unwrap()
    );
}

/// Heat load set on the `heat_source` component and expected back from the extraction.
const HEAT_LOAD: f64 = 50.0;

#[test]
fn solid_adv_thermal_component_adjoint_matches_central_fd() {
    let (nx, ny) = (8usize, 6usize);
    let mut bld = B::new("topopt_comp_adjoint_thermal", "");
    let part = bld.add(
        "fe_solid",
        "HeatsinkPlate",
        180.0,
        140.0,
        &[("E", n(70.0e9)), ("nu", n(0.33)), ("k", n(200.0)), ("rho", n(2700.0))],
    );
    bld.set_geom(
        part,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.16, 0.12, 0.01],
            vec![
                all_iface("design_domain"),
                plane_iface("cold_sink", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
                plane_iface("hot_side", [0.16, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ],
            0.02,
        ),
    );
    let sink = bld.add("temperature_bc", "ColdSink", 40.0, 140.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    let heat = bld.add("heat_source", "HeatInput", 180.0, 40.0, &[("q", f(FnSpec::Const { v: HEAT_LOAD }))]);
    let comp = bld.add(
        TOPOPT_SOLID_ADV,
        "ThermOpt",
        360.0,
        140.0,
        &[("problem", ch("Thermal Conduction (Heat Sink)")), ("nx", i(nx as i64)), ("ny", i(ny as i64))],
    );
    bld.con(sink, "to", part, "cold_sink");
    bld.con(heat, "to", part, "hot_side");
    bld.con(comp, "part", part, "design_domain");
    bld.p.study.kind = StudyKind::Static;

    let ext = extract_solid_2d_from_map(&bld.p, 0, bld.p.comp(part).unwrap(), nx, ny);
    let (mesh, centroids, vols) = build_structured_tri3_mesh(nx, ny, ext.lx, ext.ly);
    let ws = SolidFemWorkspace::new(&mesh, ext.nu, PlaneKind::Stress, ext.thickness, 0.0)
        .expect("thermal SolidFemWorkspace");
    let filter = ConeFilter::new(&centroids, &vols, 1.5 * (ext.lx / nx as f64).max(ext.ly / ny as f64))
        .expect("ConeFilter");
    let proj_h = HeavisideProjection::new(3.0, 0.5).expect("HeavisideProjection");

    let mut fixed_temps = Vec::new();
    let mut nodal_heat = vec![0.0_f64; ws.n_nodes];
    for bc in &ext.thermal_bcs {
        if bc.kind == "temperature_bc" {
            for &(ix, iy) in &bc.nodes {
                fixed_temps.push((ix * (ny + 1) + iy, bc.value));
            }
        } else if bc.kind == "heat_source" || bc.kind == "heat_flux_bc" {
            let share = bc.value / (bc.nodes.len().max(1) as f64);
            for &(ix, iy) in &bc.nodes {
                nodal_heat[ix * (ny + 1) + iy] += share;
            }
        }
    }
    // The heat load must come from the map extraction (no hand-made substitute). The library attribute of the
    // `heat_source` kind is `q` (its library unit is W/m^3); the extractor passes the value through unchanged and this
    // test spreads it over the nodes of the hot side as a lumped nodal load, so the sum over the nodes must equal the
    // value set on the component exactly, and every loaded node must lie on the hot side (ix = nx).
    let hot_bc = ext
        .thermal_bcs
        .iter()
        .find(|bc| bc.kind == "heat_source")
        .expect("extraction must return the heat_source component as a thermal boundary condition");
    assert!(!hot_bc.nodes.is_empty(), "heat_source extracted with no nodes");
    assert!(
        hot_bc.nodes.iter().all(|&(ix, _)| ix == nx),
        "heat_source nodes must lie on the hot side (ix = {nx}): {:?}",
        hot_bc.nodes
    );
    let total_heat: f64 = nodal_heat.iter().sum();
    assert!(
        (total_heat - HEAT_LOAD).abs() <= 1e-12 * HEAT_LOAD,
        "extracted nodal heat sum {total_heat} differs from the applied {HEAT_LOAD}"
    );
    assert!(!fixed_temps.is_empty(), "expected extracted Dirichlet temperature nodes");

    let interp = ConductivityInterpolation::Simp { p: 3.0, k0: ext.k_solid, k_min: 1.0e-4 * ext.k_solid };
    let opts = SolidSolverOptions::default();
    let mut cache = SolidSolverCache::default();

    let eval_th = |x: &[f64], cache: &mut SolidSolverCache| {
        let x_tilde = filter.forward(x);
        let rho_cell = proj_h.forward(&x_tilde);
        let mut rho_tri = Vec::with_capacity(2 * rho_cell.len());
        for &r in &rho_cell {
            rho_tri.push(r);
            rho_tri.push(r);
        }
        let ev = eval_thermal_conduction_unstructured(
            &ws,
            &rho_tri,
            interp,
            &nodal_heat,
            None,
            &[],
            &fixed_temps,
            10.0,
            100.0,
            &opts,
            cache,
        )
        .expect("eval_thermal_conduction_unstructured");
        let reduce = |tri_g: &[f64]| -> Vec<f64> {
            (0..rho_cell.len()).map(|c| tri_g[2 * c] + tri_g[2 * c + 1]).collect()
        };
        let dc = filter.backward(&proj_h.backward(&x_tilde, &reduce(&ev.d_compliance_d_rho)));
        let dt = filter.backward(&proj_h.backward(&x_tilde, &reduce(&ev.d_ks_temp_d_rho)));
        (ev.thermal_compliance, ev.ks_max_temp_k, dc, dt)
    };

    let x = non_uniform_design(nx * ny);
    let (_c0, _t0, dc_adj, dt_adj) = eval_th(&x, &mut cache);
    let h = 1.0e-6;
    for &k in &[0usize, 5, 13, 21, 32, nx * ny - 1] {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[k] += h;
        xm[k] -= h;
        let (cp, tp, _, _) = eval_th(&xp, &mut cache);
        let (cm, tm, _, _) = eval_th(&xm, &mut cache);
        let fd_c = (cp - cm) / (2.0 * h);
        let err_c = (dc_adj[k] - fd_c).abs() / fd_c.abs().max(1e-12);
        assert!(
            err_c < 1.0e-5,
            "thermal compliance cell {k}: adj = {:.8e} vs FD = {fd_c:.8e} (rel = {err_c:.3e})",
            dc_adj[k]
        );
        let fd_t = (tp - tm) / (2.0 * h);
        let err_t = (dt_adj[k] - fd_t).abs() / fd_t.abs().max(1e-12);
        assert!(
            err_t < 1.0e-5,
            "thermal KS temperature cell {k}: adj = {:.8e} vs FD = {fd_t:.8e} (rel = {err_t:.3e})",
            dt_adj[k]
        );
    }
}
