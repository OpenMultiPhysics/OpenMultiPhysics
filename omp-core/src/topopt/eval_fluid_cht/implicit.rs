//! Mode A / B implicit channel SDF parametrization (`ImplicitChannelChtPhysics`).

use std::any::Any;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::geom::implicit::{cubic_bspline_weights, eval_bspline_tensor_2d, smin_cubic};
use crate::topopt::{ConstraintMargin, EvalStageSpec, StageOutcome, TopOptPhysics, TopologySnapshot};

use super::adjoint_2d::{EvalGradMode, eval_fluid_cht_inner};
use super::types::{FlowBoundaryBc, FluidChtProblem, FluidChtSolverCache};

// =================================================================================================
// Mode A / B Implicit Channel SDF Physics (`TopOptPhysics` for cEHVI / NSGA-II / Polish)
// =================================================================================================

/// Mode A / Mode B channel SDF parameterization for [`ImplicitChannelChtPhysics`].
#[derive(Clone, Debug, PartialEq)]
pub enum ChannelParametrization {
    /// Mode A single continuous capsule polyline `inlet -> wp_0 -> ... -> wp_{M-1} -> outlet`.
    /// Design vector `theta`: `[x_0, y_0, ..., x_{M-1}, y_{M-1}, r_0, ..., r_M]`.
    SingleChannelCapsules {
        n_waypoints: usize,
        inlet: [f64; 2],
        outlet: [f64; 2],
        r_min: f64,
        r_max: f64,
        smooth_k: f64,
    },
    /// Mode A symmetric or free dual-branch cooling manifold splitting after `inlet` into two
    /// multi-segment capsule branches (`upper`, `lower`) that recombine at `outlet`.
    /// Design vector `theta`: `[x_{0,0}, y_{0,0}, ..., x_{1,0}, y_{1,0}, ..., r_{0,0}, ..., r_{1,0}, ...]`.
    DualBranchCapsules {
        n_waypoints_per_branch: usize,
        inlet: [f64; 2],
        outlet: [f64; 2],
        r_min: f64,
        r_max: f64,
        smooth_k: f64,
    },
    /// Mode B free-form 2D cubic B-spline level-set channel field (`nu × nv` control weights)
    /// smoothly unioned with fixed inlet/outlet port capsules (`(a, b, radius)`).
    BSplineLevelSet { nu: usize, nv: usize, smooth_k: f64, port_capsules: Vec<([f64; 2], [f64; 2], f64)> },
}

/// Cascaded Mode A / Mode B implicit channel CHT evaluator implementing [`TopOptPhysics`].
///
/// * **Stage 0 (`gate = true`):** Rasterizes the channel SDF `\phi(\mathbf{x}, \theta)` onto the
///   MAC cell grid, checks fluid volume fraction `V_f <= vol_frac_max` and inlet/outlet port fluid
///   coverage `cov_{port} >= min_port_coverage`, and emits exact constraint gradients.
/// * **Stage 1 (`gate = false`):** Solves steady 2D Darcy–Brinkman Navier–Stokes + CHT energy and
///   coupled discrete adjoints, returning `pressure_drop_pa` and `peak_temp_k` (`T_{KS}`) plus
///   exact chain-rule gradients `d(obj)/dtheta` for multi-objective `cEHVI` / `NSGA-II` + Tier-2
///   local gradient polish.
#[derive(Clone, Debug)]
pub struct ImplicitChannelChtPhysics {
    pub name: String,
    pub problem: FluidChtProblem,
    pub param: ChannelParametrization,
    /// Smooth SDF-to-density half-width `h_sdf` [m].
    pub sdf_half_width_m: f64,
    /// Minimum required smooth-minimum fluid coverage across inlet/outlet boundary ports.
    pub min_port_coverage: f64,
    /// Waypoint clearance from West/East boundaries [m] in Mode A.
    pub x_margin_m: f64,
    /// Waypoint clearance from South/North boundaries [m] in Mode A.
    pub y_margin_m: f64,
}

#[derive(Clone)]
struct CachedStage0Channel {
    theta: Vec<f64>,
    rho_bar: Vec<f64>,
    drho_dtheta: Option<Vec<f64>>, // row-major nc x n_theta
    solver_cache: FluidChtSolverCache,
}

impl ImplicitChannelChtPhysics {
    /// Creates an implicit Mode A/B channel CHT evaluator from an existing [`FluidChtProblem`].
    pub fn new(
        name: impl Into<String>,
        problem: FluidChtProblem,
        param: ChannelParametrization,
    ) -> Result<Self, String> {
        problem.validate()?;
        let h_sdf = 1.35 * problem.dx().max(problem.dy());
        let margin_x = (0.08 * problem.lx_m).min(0.4 * problem.lx_m);
        let margin_y = (0.10 * problem.ly_m).min(0.4 * problem.ly_m);
        Ok(Self {
            name: name.into(),
            problem,
            param,
            sdf_half_width_m: h_sdf,
            min_port_coverage: 0.40,
            x_margin_m: margin_x,
            y_margin_m: margin_y,
        })
    }

    /// Ready-to-use Mode A dual-branch capsule cold plate benchmark (`100 × 60 mm`, water/Al6061)
    /// for multi-objective `(pressure_drop_pa, peak_temp_k)` optimization.
    pub fn cold_plate_capsules(
        nx: usize,
        ny: usize,
        vol_frac: f64,
        n_waypoints_per_branch: usize,
    ) -> Result<Self, String> {
        let mut prob = FluidChtProblem::cold_plate_cht_2d(nx, ny, vol_frac);
        prob.q_brinkman = 0.1;
        let param = ChannelParametrization::DualBranchCapsules {
            n_waypoints_per_branch: n_waypoints_per_branch.max(1),
            inlet: [0.0, 0.5 * prob.ly_m],
            outlet: [prob.lx_m, 0.5 * prob.ly_m],
            r_min: 0.003,
            r_max: 0.012,
            smooth_k: 0.006,
        };
        Self::new("cold_plate_cht_capsules_2d", prob, param)
    }

    /// Ready-to-use Mode B cubic B-spline level-set cold plate benchmark (`100 × 60 mm`).
    pub fn cold_plate_bspline(nx: usize, ny: usize, vol_frac: f64, nu: usize, nv: usize) -> Result<Self, String> {
        let mut prob = FluidChtProblem::cold_plate_cht_2d(nx, ny, vol_frac);
        prob.q_brinkman = 0.1;
        let ym = 0.5 * prob.ly_m;
        let port_capsules = vec![([0.0, ym], [0.012, ym], 0.008), ([prob.lx_m - 0.012, ym], [prob.lx_m, ym], 0.008)];
        let param =
            ChannelParametrization::BSplineLevelSet { nu: nu.max(4), nv: nv.max(4), smooth_k: 0.005, port_capsules };
        Self::new("cold_plate_cht_bspline_2d", prob, param)
    }

    /// Evaluates channel SDF `\phi`, projected fluid density `\bar{\rho} \in [0, 1]`, and
    /// optionally the exact Jacobian `d\bar{\rho}/d\theta` (`nc * n_theta` row-major).
    pub fn eval_sdf_and_density(
        &self,
        theta: &[f64],
        need_grads: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, Option<Vec<f64>>), String> {
        let expected_dim = self.var_bounds().len();
        if theta.len() != expected_dim {
            return Err(format!("ImplicitChannelChtPhysics theta length {} != expected {expected_dim}", theta.len()));
        }

        let nx = self.problem.nx;
        let ny = self.problem.ny;
        let nc = nx * ny;
        let h = self.sdf_half_width_m.max(1e-6);

        let mut phis = vec![0.0; nc];
        let mut rho_bar = vec![0.0; nc];
        let mut drho_dtheta = if need_grads { Some(vec![0.0; nc * expected_dim]) } else { None };

        // Smooth minimum over a slice of `(val, local_grad)` with exact chain rule.
        let smooth_union_vals = |items: &[(f64, Vec<f64>)], k: f64| -> (f64, Vec<f64>) {
            let mut acc_v = items[0].0;
            let mut acc_g = items[0].1.clone();
            for (v, g) in items.iter().skip(1) {
                let next_v = smin_cubic(acc_v, *v, k);
                let diff = (acc_v - *v).abs();
                let (wa, wb) = if k <= 0.0 || diff >= k {
                    if acc_v <= *v { (1.0, 0.0) } else { (0.0, 1.0) }
                } else {
                    let hb = (k - diff) / k;
                    if acc_v <= *v {
                        (1.0 - 0.5 * hb * hb, 0.5 * hb * hb)
                    } else {
                        (0.5 * hb * hb, 1.0 - 0.5 * hb * hb)
                    }
                };
                for idx in 0..acc_g.len() {
                    acc_g[idx] = wa * acc_g[idx] + wb * g[idx];
                }
                acc_v = next_v;
            }
            (acc_v, acc_g)
        };

        for i in 0..nx {
            for j in 0..ny {
                let c = self.problem.cell_idx(i, j);
                let p = self.problem.cell_center(i, j);
                let (phi, dphi_dth) = match &self.param {
                    ChannelParametrization::SingleChannelCapsules { n_waypoints, inlet, outlet, smooth_k, .. } => {
                        let m = *n_waypoints;
                        let n_seg = m + 1;
                        let mut pts = Vec::with_capacity(m + 2);
                        pts.push(*inlet);
                        for k in 0..m {
                            pts.push([theta[2 * k], theta[2 * k + 1]]);
                        }
                        pts.push(*outlet);
                        let r_base = 2 * m;

                        let mut seg_vals = Vec::with_capacity(n_seg);
                        for s in 0..n_seg {
                            let a = pts[s];
                            let b = pts[s + 1];
                            let r = theta[r_base + s];
                            let (d, ga, gb, gr) = capsule_sdf_and_grad(p, a, b, r);
                            let mut g = if need_grads { vec![0.0; expected_dim] } else { Vec::new() };
                            if need_grads {
                                if s > 0 {
                                    g[2 * (s - 1)] += ga[0];
                                    g[2 * (s - 1) + 1] += ga[1];
                                }
                                if s < m {
                                    g[2 * s] += gb[0];
                                    g[2 * s + 1] += gb[1];
                                }
                                g[r_base + s] += gr;
                            }
                            seg_vals.push((d, g));
                        }
                        smooth_union_vals(&seg_vals, *smooth_k)
                    }
                    ChannelParametrization::DualBranchCapsules {
                        n_waypoints_per_branch,
                        inlet,
                        outlet,
                        smooth_k,
                        ..
                    } => {
                        let m = *n_waypoints_per_branch;
                        let n_seg = m + 1;
                        let r_base = 4 * m;
                        let mut seg_vals = Vec::with_capacity(2 * n_seg);

                        for br in 0..2usize {
                            let wp_off = br * 2 * m;
                            let r_off = r_base + br * n_seg;
                            let mut pts = Vec::with_capacity(m + 2);
                            pts.push(*inlet);
                            for k in 0..m {
                                pts.push([theta[wp_off + 2 * k], theta[wp_off + 2 * k + 1]]);
                            }
                            pts.push(*outlet);
                            for s in 0..n_seg {
                                let (d, ga, gb, gr) = capsule_sdf_and_grad(p, pts[s], pts[s + 1], theta[r_off + s]);
                                let mut g = if need_grads { vec![0.0; expected_dim] } else { Vec::new() };
                                if need_grads {
                                    if s > 0 {
                                        g[wp_off + 2 * (s - 1)] += ga[0];
                                        g[wp_off + 2 * (s - 1) + 1] += ga[1];
                                    }
                                    if s < m {
                                        g[wp_off + 2 * s] += gb[0];
                                        g[wp_off + 2 * s + 1] += gb[1];
                                    }
                                    g[r_off + s] += gr;
                                }
                                seg_vals.push((d, g));
                            }
                        }
                        smooth_union_vals(&seg_vals, *smooth_k)
                    }
                    ChannelParametrization::BSplineLevelSet { nu, nv, smooth_k, port_capsules } => {
                        let u = p[0] / self.problem.lx_m;
                        let v = p[1] / self.problem.ly_m;
                        let phi_bs = eval_bspline_tensor_2d(*nu, *nv, theta, u, v);
                        let mut g_bs = if need_grads { bspline_tensor_2d_grad(*nu, *nv, u, v) } else { Vec::new() };
                        if port_capsules.is_empty() {
                            (phi_bs, g_bs)
                        } else {
                            let mut phi_port = f64::INFINITY;
                            for &(a, b, r) in port_capsules {
                                let (d, _, _, _) = capsule_sdf_and_grad(p, a, b, r);
                                phi_port = if phi_port.is_infinite() { d } else { smin_cubic(phi_port, d, *smooth_k) };
                            }
                            let comb = smin_cubic(phi_bs, phi_port, *smooth_k);
                            if need_grads {
                                let diff = (phi_bs - phi_port).abs();
                                let wa = if *smooth_k <= 0.0 || diff >= *smooth_k {
                                    if phi_bs <= phi_port { 1.0 } else { 0.0 }
                                } else {
                                    let hb = (*smooth_k - diff) / *smooth_k;
                                    if phi_bs <= phi_port { 1.0 - 0.5 * hb * hb } else { 0.5 * hb * hb }
                                };
                                for g in &mut g_bs {
                                    *g *= wa;
                                }
                            }
                            (comb, g_bs)
                        }
                    }
                };

                phis[c] = phi;
                let rho = 0.5 * (1.0 - (phi / h).tanh());
                rho_bar[c] = rho;
                if let Some(ref mut drho) = drho_dtheta {
                    let drho_dphi = -2.0 * rho * (1.0 - rho) / h;
                    let row_off = c * expected_dim;
                    for k in 0..expected_dim {
                        drho[row_off + k] = drho_dphi * dphi_dth[k];
                    }
                }
            }
        }

        // Enforce any explicit non-design fixed cells and passive solid keep-out bosses
        for (c, fd) in self.problem.fixed_density.iter().enumerate() {
            let forced = if self.problem.passive_solid.get(c).copied().unwrap_or(false) { Some(0.0) } else { *fd };
            if let Some(val) = forced {
                rho_bar[c] = val.clamp(0.0, 1.0);
                if let Some(ref mut drho) = drho_dtheta {
                    let row_off = c * expected_dim;
                    drho[row_off..row_off + expected_dim].fill(0.0);
                }
            }
        }

        Ok((phis, rho_bar, drho_dtheta))
    }

    fn port_coverage_and_grad(
        &self,
        rho_bar: &[f64],
        drho_dtheta: Option<&[f64]>,
        n_theta: usize,
    ) -> (f64, Option<Vec<f64>>) {
        let nx = self.problem.nx;
        let ny = self.problem.ny;
        let mut in_cells = Vec::new();
        let mut out_cells = Vec::new();

        for j in 0..ny {
            match self.problem.west_bc[j] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(0, j)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(0, j)),
                _ => {}
            }
            match self.problem.east_bc[j] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(nx - 1, j)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(nx - 1, j)),
                _ => {}
            }
        }
        for i in 0..nx {
            match self.problem.south_bc[i] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(i, 0)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(i, 0)),
                _ => {}
            }
            match self.problem.north_bc[i] {
                FlowBoundaryBc::Inlet { .. } => in_cells.push(self.problem.cell_idx(i, ny - 1)),
                FlowBoundaryBc::Outlet { .. } => out_cells.push(self.problem.cell_idx(i, ny - 1)),
                _ => {}
            }
        }

        let mut port_groups = Vec::new();
        if !in_cells.is_empty() {
            port_groups.push(in_cells);
        }
        if !out_cells.is_empty() {
            port_groups.push(out_cells);
        }
        if port_groups.is_empty() {
            return (1.0, drho_dtheta.map(|_| vec![0.0; n_theta]));
        }

        let avgs: Vec<f64> =
            port_groups.iter().map(|grp| grp.iter().map(|&c| rho_bar[c]).sum::<f64>() / grp.len() as f64).collect();

        // Smooth KS lower bound across inlet & outlet average coverages
        let rho_ks = 16.0;
        let m = avgs.iter().copied().fold(f64::INFINITY, f64::min);
        let exps: Vec<f64> = avgs.iter().map(|&a| (-rho_ks * (a - m)).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let cov = m - sum_e.ln() / rho_ks;

        let grad = drho_dtheta.map(|drho| {
            let mut g = vec![0.0; n_theta];
            for (gi, grp) in port_groups.iter().enumerate() {
                let w_grp = (exps[gi] / sum_e) / grp.len() as f64;
                for &c in grp {
                    let off = c * n_theta;
                    for k in 0..n_theta {
                        g[k] += w_grp * drho[off + k];
                    }
                }
            }
            g
        });
        (cov, grad)
    }
}

impl TopOptPhysics for ImplicitChannelChtPhysics {
    fn name(&self) -> &str {
        &self.name
    }

    fn stages(&self) -> Vec<EvalStageSpec> {
        vec![
            EvalStageSpec { name: "channel_sdf_geometry_gate".into(), nominal_ms: 0.2, gate: true },
            EvalStageSpec { name: "coupled_brinkman_cht_solve".into(), nominal_ms: 15.0, gate: false },
        ]
    }

    fn objective_specs(&self) -> Vec<(String, bool, String)> {
        vec![("pressure_drop_pa".into(), true, "Pa".into()), ("peak_temp_k".into(), true, "K".into())]
    }

    fn var_bounds(&self) -> Vec<(String, f64, f64)> {
        let lx = self.problem.lx_m;
        let ly = self.problem.ly_m;
        let x_lo = self.x_margin_m.min(0.45 * lx);
        let x_hi = (lx - self.x_margin_m).max(x_lo + 1e-6);
        let y_lo = self.y_margin_m.min(0.45 * ly);
        let y_hi = (ly - self.y_margin_m).max(y_lo + 1e-6);

        match &self.param {
            ChannelParametrization::SingleChannelCapsules { n_waypoints, r_min, r_max, .. } => {
                let m = *n_waypoints;
                let mut out = Vec::with_capacity(2 * m + m + 1);
                for k in 0..m {
                    out.push((format!("wp_{k}_x_m"), x_lo, x_hi));
                    out.push((format!("wp_{k}_y_m"), y_lo, y_hi));
                }
                for s in 0..=m {
                    out.push((format!("seg_{s}_r_m"), *r_min, *r_max));
                }
                out
            }
            ChannelParametrization::DualBranchCapsules { n_waypoints_per_branch, r_min, r_max, .. } => {
                let m = *n_waypoints_per_branch;
                let mut out = Vec::with_capacity(2 * (2 * m + m + 1));
                for br in 0..2usize {
                    let tag = if br == 0 { "top" } else { "bot" };
                    for k in 0..m {
                        out.push((format!("{tag}_wp_{k}_x_m"), x_lo, x_hi));
                        out.push((format!("{tag}_wp_{k}_y_m"), y_lo, y_hi));
                    }
                }
                for br in 0..2usize {
                    let tag = if br == 0 { "top" } else { "bot" };
                    for s in 0..=m {
                        out.push((format!("{tag}_seg_{s}_r_m"), *r_min, *r_max));
                    }
                }
                out
            }
            ChannelParametrization::BSplineLevelSet { nu, nv, .. } => {
                let scale = 0.5 * lx.min(ly);
                let mut out = Vec::with_capacity(nu * nv);
                for i in 0..*nu {
                    for j in 0..*nv {
                        out.push((format!("bspline_c_{i}_{j}"), -scale, scale));
                    }
                }
                out
            }
        }
    }

    fn baseline(&self) -> Option<Vec<f64>> {
        let lx = self.problem.lx_m;
        let ly = self.problem.ly_m;
        match &self.param {
            ChannelParametrization::SingleChannelCapsules { n_waypoints, inlet, outlet, r_min, r_max, .. } => {
                let m = *n_waypoints;
                let mut th = Vec::with_capacity(3 * m + 1);
                for k in 0..m {
                    let t = (k + 1) as f64 / (m + 1) as f64;
                    th.push(inlet[0] + t * (outlet[0] - inlet[0]));
                    th.push(inlet[1] + t * (outlet[1] - inlet[1]));
                }
                let r0 = 0.5 * (r_min + r_max);
                th.resize(3 * m + 1, r0);
                Some(th)
            }
            ChannelParametrization::DualBranchCapsules {
                n_waypoints_per_branch, inlet, outlet, r_min, r_max, ..
            } => {
                let m = *n_waypoints_per_branch;
                let mut th = Vec::with_capacity(2 * (3 * m + 1));
                let y_hi = (ly - self.y_margin_m).min(0.74 * ly);
                let y_lo = self.y_margin_m.max(0.26 * ly);
                for (br, y_target) in [(0usize, y_hi), (1usize, y_lo)] {
                    let _ = br;
                    for k in 0..m {
                        let t = (k + 1) as f64 / (m + 1) as f64;
                        let arch = (PI * t).sin();
                        th.push(inlet[0] + t * (outlet[0] - inlet[0]));
                        let y_mid = 0.5 * (inlet[1] + outlet[1]);
                        th.push(y_mid + arch * (y_target - y_mid));
                    }
                }
                let r0 = (r_min + 0.35 * (r_max - r_min)).clamp(*r_min, *r_max);
                th.resize(2 * (3 * m + 1), r0);
                Some(th)
            }
            ChannelParametrization::BSplineLevelSet { nu, nv, .. } => {
                let scale = 0.15 * lx.min(ly);
                let mut th = Vec::with_capacity(nu * nv);
                for i in 0..*nu {
                    let u = if *nu > 1 { i as f64 / (*nu - 1) as f64 } else { 0.5 };
                    for j in 0..*nv {
                        let v = if *nv > 1 { j as f64 / (*nv - 1) as f64 } else { 0.5 };
                        // Negative along middle horizontal corridor (`v ~ 0.5`), positive near walls.
                        let d_mid = (v - 0.5).abs();
                        let end_pin = 0.05 * ((u - 0.5).abs() - 0.5);
                        th.push(scale * (d_mid - 0.22 + end_pin));
                    }
                }
                Some(th)
            }
        }
    }

    fn eval_stage(
        &self,
        stage_idx: usize,
        theta: &[f64],
        need_grads: bool,
        state: &mut Box<dyn Any + Send>,
        cancel: &AtomicBool,
    ) -> Result<StageOutcome, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err("evaluation cancelled".into());
        }
        let t0 = Instant::now();
        let n_theta = theta.len();
        let design_idx = self.problem.design_indices();
        let n_des = design_idx.len() as f64;

        match stage_idx {
            0 => {
                let (_phis, rho_bar, drho_dtheta) = self.eval_sdf_and_density(theta, need_grads)?;
                let vf: f64 = design_idx.iter().map(|&c| rho_bar[c]).sum::<f64>() / n_des;
                let (port_cov, port_cov_grad) = self.port_coverage_and_grad(&rho_bar, drho_dtheta.as_deref(), n_theta);

                let vf_grad = drho_dtheta.as_ref().map(|drho| {
                    let mut g = vec![0.0; n_theta];
                    for &c in &design_idx {
                        let off = c * n_theta;
                        for k in 0..n_theta {
                            g[k] += drho[off + k] / n_des;
                        }
                    }
                    g
                });

                let mut constraints = vec![
                    ConstraintMargin::le("fluid_volume_fraction", vf, self.problem.vol_frac_max, "-"),
                    ConstraintMargin::ge("port_fluid_coverage", port_cov, self.min_port_coverage, "-"),
                ];
                let mut constraint_grads =
                    vec![vf_grad.clone(), port_cov_grad.map(|g| g.into_iter().map(|v| -v).collect())];
                if let Some(vmin) = self.problem.vol_frac_min {
                    constraints.push(ConstraintMargin::ge("fluid_volume_fraction_min", vf, vmin, "-"));
                    constraint_grads.push(vf_grad.map(|g| g.into_iter().map(|v| -v).collect()));
                }

                let mut metrics = BTreeMap::new();
                metrics.insert("exact_build".into(), 1.0);
                metrics.insert("fluid_volume_fraction".into(), vf);
                metrics.insert("port_fluid_coverage".into(), port_cov);

                let snapshot = Some(TopologySnapshot {
                    bbox_2d: ([0.0, 0.0], [self.problem.lx_m, self.problem.ly_m]),
                    grid_nx: self.problem.nx,
                    grid_ny: self.problem.ny,
                    primary_field: rho_bar.clone(),
                    primary_label: "fluid_density".into(),
                    overlay_fields: BTreeMap::new(),
                    contours: Vec::new(),
                    summary_metrics: BTreeMap::from([("fluid_volume_fraction".into(), vf)]),
                    ..Default::default()
                });

                *state = Box::new(CachedStage0Channel {
                    theta: theta.to_vec(),
                    rho_bar,
                    drho_dtheta,
                    solver_cache: FluidChtSolverCache::default(),
                });

                Ok(StageOutcome {
                    objectives: BTreeMap::new(),
                    objective_grads: BTreeMap::new(),
                    constraints,
                    constraint_grads,
                    metrics,
                    snapshot,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            1 => {
                if state.downcast_ref::<CachedStage0Channel>().is_none() {
                    let (_phis, rho_bar, drho_dtheta) = self.eval_sdf_and_density(theta, need_grads)?;
                    *state = Box::new(CachedStage0Channel {
                        theta: theta.to_vec(),
                        rho_bar,
                        drho_dtheta,
                        solver_cache: FluidChtSolverCache::default(),
                    });
                }
                let cached = state
                    .downcast_mut::<CachedStage0Channel>()
                    .ok_or_else(|| "internal state type mismatch".to_string())?;
                if cached.theta.as_slice() != theta {
                    let (_phis, rho_bar, drho_dtheta) = self.eval_sdf_and_density(theta, need_grads)?;
                    cached.theta.clear();
                    cached.theta.extend_from_slice(theta);
                    cached.rho_bar = rho_bar;
                    cached.drho_dtheta = drho_dtheta;
                } else if need_grads && cached.drho_dtheta.is_none() {
                    let (_, _, dg) = self.eval_sdf_and_density(theta, true)?;
                    cached.drho_dtheta = dg;
                }

                let grad_mode = if need_grads { EvalGradMode::DpAndTks } else { EvalGradMode::None };
                let ev = eval_fluid_cht_inner(
                    &self.problem,
                    &cached.rho_bar,
                    grad_mode,
                    false,
                    &mut cached.solver_cache,
                    None,
                )?;

                let mut objectives = BTreeMap::new();
                objectives.insert("pressure_drop_pa".into(), ev.pressure_drop_pa);
                objectives.insert("peak_temp_k".into(), ev.ks_peak_temp_k);

                let mut objective_grads = BTreeMap::new();
                if need_grads && let Some(ref drho) = cached.drho_dtheta {
                    let nc = self.problem.n_cells();
                    let mut g_dp = vec![0.0; n_theta];
                    let mut g_tks = vec![0.0; n_theta];
                    for c in 0..nc {
                        let off = c * n_theta;
                        let s_dp = ev.d_dp_drho[c];
                        let s_tk = ev.d_tks_drho[c];
                        for k in 0..n_theta {
                            let drc = drho[off + k];
                            g_dp[k] += s_dp * drc;
                            g_tks[k] += s_tk * drc;
                        }
                    }
                    objective_grads.insert("pressure_drop_pa".into(), g_dp);
                    objective_grads.insert("peak_temp_k".into(), g_tks);
                }

                let mut metrics = BTreeMap::new();
                metrics.insert("power_dissipation_w".into(), ev.power_dissipation_w);
                metrics.insert("mean_heated_temp_k".into(), ev.mean_heated_temp_k);
                metrics.insert("max_heated_temp_k".into(), ev.max_heated_temp_k);
                metrics.insert("mass_imbalance_rel".into(), ev.mass_imbalance_rel);
                metrics.insert("energy_imbalance_rel".into(), ev.energy_imbalance_rel);

                let u_mag: Vec<f64> = ev.u_cell.iter().zip(&ev.v_cell).map(|(u, v)| u.hypot(*v)).collect();
                let mut overlays = BTreeMap::new();
                overlays.insert("velocity_mag_m_s".into(), u_mag);
                overlays.insert("pressure_pa".into(), ev.p_cell);
                overlays.insert("temperature_k".into(), ev.t_cell);

                let snapshot = Some(TopologySnapshot {
                    bbox_2d: ([0.0, 0.0], [self.problem.lx_m, self.problem.ly_m]),
                    grid_nx: self.problem.nx,
                    grid_ny: self.problem.ny,
                    primary_field: cached.rho_bar.clone(),
                    primary_label: "fluid_density".into(),
                    overlay_fields: overlays,
                    contours: Vec::new(),
                    summary_metrics: BTreeMap::from([
                        ("pressure_drop_pa".into(), ev.pressure_drop_pa),
                        ("peak_temp_k".into(), ev.ks_peak_temp_k),
                    ]),
                    ..Default::default()
                });

                Ok(StageOutcome {
                    objectives,
                    objective_grads,
                    constraints: Vec::new(),
                    constraint_grads: Vec::new(),
                    metrics,
                    snapshot,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            other => Err(format!("ImplicitChannelChtPhysics::eval_stage invalid stage index {other}")),
        }
    }
}

/// Exact capsule signed distance and partial derivatives w.r.t. `(a, b, r)`.
#[inline]
fn capsule_sdf_and_grad(p: [f64; 2], a: [f64; 2], b: [f64; 2], r: f64) -> (f64, [f64; 2], [f64; 2], f64) {
    let pax = p[0] - a[0];
    let pay = p[1] - a[1];
    let bax = b[0] - a[0];
    let bay = b[1] - a[1];
    let l2 = bax * bax + bay * bay;
    let t = if l2 > 1e-30 { ((pax * bax + pay * bay) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let dx = pax - t * bax;
    let dy = pay - t * bay;
    let dist = dx.hypot(dy);
    let (nx, ny) = if dist > 1e-15 { (dx / dist, dy / dist) } else { (0.0, 0.0) };
    (dist - r, [-(1.0 - t) * nx, -(1.0 - t) * ny], [-t * nx, -t * ny], -1.0)
}

/// Exact basis weights `d(eval_bspline_tensor_2d)/d(coeffs)` at normalized `(u, v) in [0, 1]^2`.
fn bspline_tensor_2d_grad(nu: usize, nv: usize, u: f64, v: f64) -> Vec<f64> {
    let mut g = vec![0.0; nu * nv];
    if nu == 0 || nv == 0 {
        return g;
    }
    if nu == 1 && nv == 1 {
        g[0] = 1.0;
        return g;
    }
    let su = u.clamp(0.0, 1.0) * nu.saturating_sub(1) as f64;
    let sv = v.clamp(0.0, 1.0) * nv.saturating_sub(1) as f64;
    let iu = (su.floor() as isize).min(nu.saturating_sub(2) as isize).max(0);
    let iv = (sv.floor() as isize).min(nv.saturating_sub(2) as isize).max(0);
    let tu = (su - iu as f64).clamp(0.0, 1.0);
    let tv = (sv - iv as f64).clamp(0.0, 1.0);
    let wu = cubic_bspline_weights(tu);
    let wv = cubic_bspline_weights(tv);
    let max_u = (nu - 1) as isize;
    let max_v = (nv - 1) as isize;
    for a in 0..4isize {
        let ci = (iu + a - 1).clamp(0, max_u) as usize;
        let wa = wu[a as usize];
        for b in 0..4isize {
            let cj = (iv + b - 1).clamp(0, max_v) as usize;
            g[ci * nv + cj] += wa * wv[b as usize];
        }
    }
    g
}
