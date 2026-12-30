//! Design Space post-processor for DOE, parametric optimization, surrogate response surfaces,
//! and Monte Carlo uncertainty quantification (`RTab::DesignSpace`).

use super::icons;
use super::numfield;
use super::ribbon::OptSubView;
use super::theme;
use super::topopt_view::{TopOptInspectorView, TopOptViewAction};
use super::viewkit::{self, fmt_time, fmt_unit, fmt2};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Shape, Stroke, StrokeKind, Vec2,
};
use egui_plot::{Bar, BarChart, GridMark, Line, LineStyle, MarkerShape, PlotPoint, PlotPoints, Points, Polygon};
use omp::library::{self, ParamKind};
use omp::model::{Project, Value};
use omp::opt::gp::{GaussianProcess, MeanKind};
use omp::opt::mc::pearson_r;
use omp::opt::schema::{
    Candidate, EvalStatus, KpiStats, MonteCarloResult, OptimizationResult, SurrogateDiagnostics, SurrogateKind,
};
use omp::topopt::TopOptStudyResult;
use std::sync::Arc;

/// Explicit run/navigation intent emitted from empty states or the inline Topology Setup view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmptyRunAction {
    RunOpt,
    RunDoe,
    RunMc,
    RunStudy,
    OpenSetup,
}

const TOPOPT_BUILTINS: &[(&str, &str, &str)] = &[
    ("topopt_simp_2d", "2D Structural SIMP (Q4)", "Fast compliance minimization with optional cutout/load wiring"),
    ("topopt_solid_adv", "2D Solid Multi-Physics (Tri3)", "MMA with stress, AM overhang, compliant mechanism, modal & thermal modes"),
    ("topopt_solid_3d", "3D Structural SIMP (Hex8)", "3D elasticity with AM overhang, draw direction & buckling checks"),
    ("topopt_implicit_housing", "3D Implicit Housing / TPMS", "Parametric implicit housing or spatially graded TPMS lattice"),
    ("topopt_fluid_cht", "Fluid & Conjugate Heat Transfer", "Staggered MAC Darcy–Brinkman flow and CHT topology optimization"),
    ("topopt_ipm_motor", "IPM Motor Rotor", "Multi-objective magnet mass vs efficiency with stress & demag limits"),
    ("topopt_wave", "RF / Acoustic Wave Inverse", "2D complex-Helmholtz inverse design for waveguides & acoustics"),
];

/// User actions emitted from the Design Space candidate action bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesignSpaceAction {
    ApplyToModel { case: usize, cand: usize },
    AddAsCase { case: usize, cand: usize },
    InspectFull { case: usize, cand: usize },
    TopOpt(TopOptViewAction),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DsTab {
    #[default]
    Convergence,
    Pareto,
    Parallel,
    PairMatrix,
    Sensitivity,
    ResponseSurface,
    MonteCarlo,
    TopologyMorph,
}

#[allow(dead_code)]
impl DsTab {
    const ALL: [DsTab; 8] = [
        DsTab::Convergence,
        DsTab::Pareto,
        DsTab::Parallel,
        DsTab::PairMatrix,
        DsTab::Sensitivity,
        DsTab::ResponseSurface,
        DsTab::MonteCarlo,
        DsTab::TopologyMorph,
    ];

    fn label(self) -> &'static str {
        match self {
            DsTab::Convergence => "Convergence",
            DsTab::Pareto => "Pareto front",
            DsTab::Parallel => "Parallel coordinates",
            DsTab::PairMatrix => "Pair matrix",
            DsTab::Sensitivity => "Sensitivity",
            DsTab::ResponseSurface => "Response surface",
            DsTab::MonteCarlo => "Monte Carlo",
            DsTab::TopologyMorph => "Topology morph",
        }
    }
}

struct GpCache {
    opt_ptr: usize,
    n_cands: usize,
    obj_idx: usize,
    gp: Result<GaussianProcess, String>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    subsampled_from: Option<usize>,
    grid_key: Option<(usize, usize, Vec<u64>)>,
    grid_mean: Vec<f64>,
}

pub struct DesignSpaceView {
    pub tab: DsTab,
    pub selected_cand: Option<usize>,
    /// Multi-case optimization selector: `None` = "All Cases (Compare)" when `opt_results.len() > 1`,
    /// `Some(case_idx)` = specific `OptimizationResult` matching `.case == case_idx`.
    pub opt_case_sel: Option<usize>,
    /// Selected `.case` index for Monte Carlo results when `mc_results.len() > 1`.
    pub mc_case_sel: usize,
    reset: bool,
    // Pareto controls
    pareto_x: usize,
    pareto_y: usize,
    pareto_color: usize,
    pareto_show_infeasible: bool,
    pareto_cmp_show_all: bool,
    // Parallel coordinates brushing
    pc_filters: Vec<[f64; 2]>,
    pc_include_infeasible: bool,
    // Pair matrix axes (indices into vars ++ objs)
    pm_axes: Vec<usize>,
    // Sensitivity & MC controls
    mc_kpi: usize,
    mc_band: usize,
    // Response surface controls & cached GP
    rs_obj: usize,
    rs_x_var: usize,
    rs_y_var: usize,
    rs_2d: bool,
    rs_fixed: Vec<f64>,
    gp_cache: Option<GpCache>,
    // Candidate search / table / CSV export status
    cand_search: String,
    table_pareto_only: bool,
    export_status: Option<(bool, String)>,
    /// One-frame sub-view override set by the Optimize workspace ribbon (`set_preferred_subview`),
    /// hiding the duplicate inner tab bar while dispatching directly to the requested sub-view.
    preferred_subview: Option<OptSubView>,
    /// Candidate indices pinned for side-by-side comparison in `OptSubView::Compare`.
    compare_cands: Vec<usize>,
    /// Selected objective index for optimization-only sensitivity correlation ranking.
    opt_sens_obj: usize,
    /// Pending explicit run/setup action emitted by empty states or Topology Setup.
    pending_empty_action: Option<EmptyRunAction>,
    /// True when the inline Topology Setup view mutated `Project` during the last frame.
    project_changed: bool,
    /// Selected component ID inside the inline Topology Setup view when multiple `topopt_*` exist.
    topopt_setup_comp: Option<u32>,
    pub topopt: TopOptInspectorView,
}

impl Default for DesignSpaceView {
    fn default() -> Self {
        Self {
            tab: DsTab::Convergence,
            selected_cand: None,
            opt_case_sel: None,
            mc_case_sel: 0,
            reset: false,
            pareto_x: 0,
            pareto_y: 1,
            pareto_color: 0,
            pareto_show_infeasible: true,
            pareto_cmp_show_all: false,
            pc_filters: Vec::new(),
            pc_include_infeasible: false,
            pm_axes: Vec::new(),
            mc_kpi: 0,
            mc_band: 0,
            rs_obj: 0,
            rs_x_var: 0,
            rs_y_var: 1,
            rs_2d: false,
            rs_fixed: Vec::new(),
            gp_cache: None,
            cand_search: String::new(),
            table_pareto_only: false,
            export_status: None,
            preferred_subview: None,
            compare_cands: Vec::new(),
            opt_sens_obj: 0,
            pending_empty_action: None,
            project_changed: false,
            topopt_setup_comp: None,
            topopt: TopOptInspectorView::default(),
        }
    }
}

impl DesignSpaceView {
    /// Consumes a pending explicit empty-state or Topology Setup action.
    pub fn take_empty_action(&mut self) -> Option<EmptyRunAction> {
        self.pending_empty_action.take()
    }

    /// Consumes whether the inline Topology Setup view mutated `Project` on the last frame.
    pub fn take_project_changed(&mut self) -> bool {
        std::mem::take(&mut self.project_changed)
    }

    /// Renders Design Space views with mutable access to `Project` so `OptSubView::Topology`
    /// shows an interactive Topology Setup editor before any `topopt` results exist.
    pub fn show_with_project(
        &mut self,
        ui: &mut egui::Ui,
        project: &mut Project,
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt: Option<&TopOptStudyResult>,
    ) -> Option<DesignSpaceAction> {
        self.show_inner(ui, Some(project), opt_results, mc_results, topopt)
    }
    /// Returns the currently active `OptimizationResult` matching `opt_case_sel` (or the first one).
    pub fn active_opt<'a>(&self, opt_results: &'a [Arc<OptimizationResult>]) -> Option<&'a OptimizationResult> {
        if opt_results.len() <= 1 {
            opt_results.first().map(|r| r.as_ref())
        } else {
            match self.opt_case_sel {
                Some(ci) => opt_results.iter().find(|r| r.case == ci).map(|r| r.as_ref()),
                None => opt_results.first().map(|r| r.as_ref()),
            }
        }
    }

    /// Returns `(case_idx, candidate_idx)` for the currently selected optimization candidate.
    pub fn active_candidate(&self, opt_results: &[Arc<OptimizationResult>]) -> Option<(usize, usize)> {
        let opt = self.active_opt(opt_results)?;
        let idx = self.selected_cand?;
        (idx < opt.candidates.len()).then_some((opt.case, idx))
    }

    /// Drives the active optimization sub-view directly from the Optimize workspace ribbon
    /// (`OptSubView`) for the upcoming frame, suppressing the duplicate inner tab bar.
    pub fn set_preferred_subview(&mut self, sub: OptSubView) {
        self.preferred_subview = Some(sub);
        self.tab = match sub {
            OptSubView::Problem | OptSubView::McSetup | OptSubView::Calibrate => self.tab,
            OptSubView::Designs | OptSubView::Compare => DsTab::Pareto,
            OptSubView::Surface => DsTab::ResponseSurface,
            OptSubView::Topology => DsTab::TopologyMorph,
            OptSubView::Convergence => DsTab::Convergence,
            OptSubView::Sensitivity => DsTab::Sensitivity,
            OptSubView::Matrix => DsTab::PairMatrix,
            OptSubView::Uncertainty => DsTab::MonteCarlo,
        };
    }

    /// Convenience helper to render a specific Optimize ribbon sub-view directly.
    #[allow(dead_code)]
    pub fn show_subview(
        &mut self,
        ui: &mut egui::Ui,
        sub: OptSubView,
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt: Option<&TopOptStudyResult>,
    ) -> Option<DesignSpaceAction> {
        self.set_preferred_subview(sub);
        self.show(ui, opt_results, mc_results, topopt)
    }

    /// Resets the bounds of all Design Space plots back to their data.
    pub fn reset_views(&mut self) {
        self.reset = true;
        self.topopt.reset_views();
    }

    pub fn sync_topopt(&mut self, study: Option<&TopOptStudyResult>) {
        self.topopt.sync_study(study);
        if study.is_some() {
            self.tab = DsTab::TopologyMorph;
        }
    }

    pub fn sync_opt(&mut self, opt: Option<&OptimizationResult>) {
        self.gp_cache = None;
        self.compare_cands.clear();
        self.opt_sens_obj = 0;
        let Some(opt) = opt else {
            self.selected_cand = None;
            self.opt_case_sel = None;
            return;
        };
        self.selected_cand = opt
            .best_index
            .or_else(|| opt.pareto_indices.first().copied())
            .or_else(|| opt.candidates.iter().position(|c| matches!(c.status, EvalStatus::Ok)));
        let total_axes = opt.var_names.len() + opt.obj_names.len();
        self.pareto_x = 0;
        self.pareto_y = if opt.obj_names.len() >= 2 {
            1
        } else if total_axes >= 2 {
            opt.obj_names.len()
        } else {
            0
        };
        self.pareto_color = 0;
        self.pc_filters = vec![[0.0, 1.0]; total_axes + opt.con_names.len()];
        self.pm_axes = (0..total_axes.min(5)).collect();
        self.rs_obj = 0;
        self.rs_x_var = 0;
        self.rs_y_var = usize::from(opt.var_names.len() > 1);
        self.rs_2d = opt.var_names.len() >= 2;
        self.init_rs_fixed(opt);
        if matches!(self.tab, DsTab::Sensitivity | DsTab::MonteCarlo) {
            self.tab = DsTab::Convergence;
        }
    }

    fn select_opt_case(&mut self, opt: &OptimizationResult) {
        self.opt_case_sel = Some(opt.case);
        self.sync_opt(Some(opt));
    }

    pub fn sync_mc(&mut self, mc: Option<&MonteCarloResult>) {
        self.mc_kpi = 0;
        self.mc_band = 0;
        if let Some(mc) = mc {
            self.mc_case_sel = mc.case;
            let has_sobol_or_prcc = mc.stats.iter().any(|s| !s.sensitivities.is_empty());
            if !matches!(self.tab, DsTab::Sensitivity | DsTab::MonteCarlo) {
                self.tab = if !mc.stats.is_empty() {
                    DsTab::MonteCarlo
                } else if has_sobol_or_prcc {
                    DsTab::Sensitivity
                } else {
                    self.tab
                };
            }
        } else {
            self.mc_case_sel = 0;
        }
    }

    fn init_rs_fixed(&mut self, opt: &OptimizationResult) {
        let d = opt.var_names.len();
        self.rs_fixed = vec![0.0; d];
        if let Some(ref_cand) = opt
            .best_index
            .and_then(|i| opt.candidates.get(i))
            .or_else(|| opt.candidates.iter().find(|c| matches!(c.status, EvalStatus::Ok)))
        {
            for j in 0..d {
                self.rs_fixed[j] = ref_cand.params.get(j).copied().unwrap_or(0.0);
            }
        }
    }

    pub fn tree_summary(
        &mut self,
        ui: &mut egui::Ui,
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt: Option<&TopOptStudyResult>,
    ) {
        let dark = ui.visuals().dark_mode;
        ui.label(RichText::new("Design space").strong());
        if let Some(study) = topopt {
            let n_feas = study.candidates.iter().filter(|c| c.feasible).count();
            egui::CollapsingHeader::new(RichText::new("Topology optimization").strong())
                .id_salt("ds_tree_topopt")
                .default_open(true)
                .show(ui, |ui| {
                    if !study.problem_name.trim().is_empty() {
                        ui.label(RichText::new(&study.problem_name).small().strong());
                    }
                    ui.label(
                        RichText::new(format!(
                            "Evaluations: {} ({n_feas} feasible)",
                            study.total_evals.max(study.candidates.len())
                        ))
                        .small(),
                    );
                    ui.label(RichText::new(format!("Pareto points: {}", study.pareto_indices.len())).small());
                    if study.total_elapsed_ms > 0.0 {
                        ui.label(
                            RichText::new(format!("Wall time: {}", fmt_time(study.total_elapsed_ms * 1e-3))).small(),
                        );
                    }
                    if let Some(bi) = study.best_feasible_index
                        && let Some(c) = study.candidates.get(bi)
                    {
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(format!("Best: #{}", c.id)).strong().small());
                            if ui.small_button("Select").clicked() {
                                self.topopt.selected_idx = Some(bi);
                                self.tab = DsTab::TopologyMorph;
                            }
                        });
                        for (k, (name, _, unit)) in study.objective_specs.iter().enumerate() {
                            if let Some(&v) = c.objectives.get(k)
                                && v.is_finite()
                            {
                                ui.label(RichText::new(format!("  {name} = {}", fmt_unit(v, unit))).small());
                            }
                        }
                    }
                });
        }
        if opt_results.len() > 1 {
            if let Some(ci) = self.opt_case_sel
                && !opt_results.iter().any(|r| r.case == ci)
            {
                self.opt_case_sel = None;
            }
            let mut pick: Option<Option<usize>> = None;
            egui::CollapsingHeader::new(
                RichText::new(format!("Optimization / DOE ({} cases)", opt_results.len())).strong(),
            )
            .id_salt("ds_tree_opt")
            .default_open(true)
            .show(ui, |ui| {
                if ui
                    .selectable_label(self.opt_case_sel.is_none(), format!("All Cases ({})", opt_results.len()))
                    .clicked()
                {
                    pick = Some(None);
                }
                for (i, opt) in opt_results.iter().enumerate() {
                    let n_feas =
                        opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
                    let best_str = opt
                        .best_index
                        .and_then(|bi| opt.candidates.get(bi))
                        .and_then(|c| {
                            opt.obj_names.first().zip(c.objectives.first()).map(|(n, &v)| {
                                let u = opt.obj_units.first().map(|s| s.as_str()).unwrap_or("");
                                format!("{n}={}", fmt_unit(v, u))
                            })
                        })
                        .unwrap_or_default();
                    let sel = self.opt_case_sel == Some(opt.case);
                    let col = theme::series_line(i, dark);
                    let lbl = opt_case_label(opt);
                    if ui
                        .add(egui::Button::selectable(sel, (RichText::new("●").color(col), RichText::new(lbl))))
                        .clicked()
                    {
                        pick = Some(Some(i));
                    }
                    let meta = if best_str.is_empty() {
                        format!("  {n_feas}/{} feasible", opt.candidates.len())
                    } else {
                        format!("  {n_feas}/{} feas · {best_str}", opt.candidates.len())
                    };
                    ui.label(RichText::new(meta).small().weak());
                }
                if let Some(ci) = self.opt_case_sel
                    && let Some(opt) = opt_results.iter().find(|r| r.case == ci)
                {
                    ui.separator();
                    self.render_opt_tree_details(ui, opt);
                }
            });
            if let Some(choice) = pick {
                match choice {
                    None => {
                        self.opt_case_sel = None;
                        if matches!(self.tab, DsTab::Sensitivity | DsTab::MonteCarlo | DsTab::TopologyMorph) {
                            self.tab = DsTab::Convergence;
                        }
                    }
                    Some(idx) => {
                        self.select_opt_case(opt_results[idx].as_ref());
                    }
                }
            }
        } else if let Some(opt) = opt_results.first() {
            egui::CollapsingHeader::new(RichText::new("Optimization / DOE").strong())
                .id_salt("ds_tree_opt")
                .default_open(true)
                .show(ui, |ui| {
                    self.render_opt_tree_details(ui, opt);
                });
        }
        if mc_results.len() > 1 {
            if !mc_results.iter().any(|m| m.case == self.mc_case_sel) {
                self.mc_case_sel = mc_results[0].case;
            }
            let mut pick_mc: Option<usize> = None;
            egui::CollapsingHeader::new(RichText::new(format!("Monte Carlo UQ ({} cases)", mc_results.len())).strong())
                .id_salt("ds_tree_mc")
                .default_open(true)
                .show(ui, |ui| {
                    for (i, mc) in mc_results.iter().enumerate() {
                        let sel = self.mc_case_sel == mc.case;
                        let col = theme::series_line(i, dark);
                        let lbl = mc_case_label(mc);
                        if ui
                            .add(egui::Button::selectable(sel, (RichText::new("●").color(col), RichText::new(lbl))))
                            .clicked()
                        {
                            pick_mc = Some(mc.case);
                        }
                        ui.label(
                            RichText::new(format!(
                                "  Pf={} · β={} · n={}",
                                viewkit::fmt_pct(mc.pf * 100.0),
                                fmt2(mc.reliability_beta),
                                mc.samples_x.len()
                            ))
                            .small()
                            .weak(),
                        );
                    }
                    if let Some(mc) = mc_results.iter().find(|m| m.case == self.mc_case_sel) {
                        ui.separator();
                        render_mc_tree_details(ui, mc);
                    }
                });
            if let Some(ci) = pick_mc {
                self.mc_case_sel = ci;
                self.mc_kpi = 0;
                self.mc_band = 0;
                if !matches!(self.tab, DsTab::MonteCarlo | DsTab::Sensitivity) {
                    self.tab = DsTab::MonteCarlo;
                }
            }
        } else if let Some(mc) = mc_results.first() {
            egui::CollapsingHeader::new(RichText::new("Monte Carlo UQ").strong())
                .id_salt("ds_tree_mc")
                .default_open(true)
                .show(ui, |ui| {
                    render_mc_tree_details(ui, mc);
                });
        }
    }

    fn render_opt_tree_details(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) {
        let n_ok = opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok)).count();
        let n_feas = opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
        ui.label(RichText::new(format!("Method: {}", opt.method_used)).small());
        ui.label(
            RichText::new(format!("Evaluations: {} ({n_ok} ok, {n_feas} feasible)", opt.candidates.len())).small(),
        );
        ui.label(RichText::new(format!("Pareto points: {}", opt.pareto_indices.len())).small());
        ui.label(RichText::new(format!("Wall time: {}", fmt_time(opt.wall_time))).small());
        if let Some(reason) = &opt.stopped_reason {
            ui.label(RichText::new(format!("Stopped: {reason}")).small().weak());
        }
        if let Some(bi) = opt.best_index
            && let Some(c) = opt.candidates.get(bi)
        {
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("Best: #{}", c.id)).strong().small());
                if ui.small_button("Select").clicked() {
                    self.selected_cand = Some(bi);
                }
            });
            for (j, name) in opt.var_names.iter().enumerate() {
                if let Some(&v) = c.params.get(j) {
                    let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
                    ui.label(RichText::new(format!("  {name} = {}", fmt_unit(v, u))).small());
                }
            }
            for (k, name) in opt.obj_names.iter().enumerate() {
                if let Some(&v) = c.objectives.get(k) {
                    let u = opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
                    ui.label(RichText::new(format!("  {name} = {}", fmt_unit(v, u))).small());
                }
            }
        }
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt: Option<&TopOptStudyResult>,
    ) -> Option<DesignSpaceAction> {
        self.show_inner(ui, None, opt_results, mc_results, topopt)
    }

    fn show_inner(
        &mut self,
        ui: &mut egui::Ui,
        mut project: Option<&mut Project>,
        opt_results: &[Arc<OptimizationResult>],
        mc_results: &[Arc<MonteCarloResult>],
        topopt: Option<&TopOptStudyResult>,
    ) -> Option<DesignSpaceAction> {
        let ribbon_sub = self.preferred_subview.take();
        if ribbon_sub == Some(OptSubView::Surface) {
            super::rom_explorer::show_embedded_contents(ui);
            self.reset = false;
            return None;
        }

        if ribbon_sub == Some(OptSubView::Topology) && topopt.is_none() {
            self.show_topology_setup(ui, project.as_deref_mut());
            self.reset = false;
            return None;
        }

        let mut action = None;
        if opt_results.is_empty() && mc_results.is_empty() && topopt.is_none() {
            let (icon, title, hint, cta_lbl, empty_act) = match ribbon_sub {
                Some(OptSubView::Uncertainty) => (
                    icons::views::HIST,
                    "No Monte Carlo uncertainty results",
                    "Add uncertain variables under UQ setup in the Optimize ribbon and run a study to inspect distributions and quantiles.",
                    "Run Monte Carlo",
                    EmptyRunAction::RunMc,
                ),
                Some(OptSubView::Compare) => (
                    icons::views::COMPARE,
                    "No candidates to compare",
                    "Define design variables under Opt setup in the Optimize ribbon, then run a study to compare design candidates side by side.",
                    "Run Optimization",
                    EmptyRunAction::RunOpt,
                ),
                Some(OptSubView::Designs | OptSubView::Convergence | OptSubView::Matrix) => (
                    icons::ui::CHART,
                    "No optimization or DOE results",
                    "Define design variables under Opt setup in the Optimize ribbon, then run an optimization or DOE study to explore trade-offs here.",
                    "Run Optimization",
                    EmptyRunAction::RunOpt,
                ),
                _ => (
                    icons::ui::CHART,
                    "No design space results",
                    "Set up the study under Opt setup, UQ setup or Topology in the Optimize ribbon, then run it to explore trade-offs here.",
                    "Run study",
                    EmptyRunAction::RunStudy,
                ),
            };
            run_empty_state(ui, icon, title, hint, cta_lbl, empty_act, &mut self.pending_empty_action);
            self.reset = false;
            return None;
        }

        // Validate case selectors against current results
        if opt_results.len() > 1 {
            if let Some(ci) = self.opt_case_sel
                && !opt_results.iter().any(|r| r.case == ci)
            {
                self.opt_case_sel = None;
            }
        }
        if !mc_results.is_empty() && !mc_results.iter().any(|m| m.case == self.mc_case_sel) {
            self.mc_case_sel = mc_results[0].case;
        }

        // Auto-switch away from unavailable sub-tabs only when using the standalone Results tab bar
        let has_opt = !opt_results.is_empty();
        let has_mc = !mc_results.is_empty();
        let tab_ok = |t: DsTab| match t {
            DsTab::Convergence | DsTab::Pareto | DsTab::Parallel | DsTab::PairMatrix | DsTab::ResponseSurface => {
                has_opt
            }
            DsTab::Sensitivity => has_mc || has_opt,
            DsTab::MonteCarlo => has_mc,
            DsTab::TopologyMorph => topopt.is_some(),
        };
        if ribbon_sub.is_none() && !tab_ok(self.tab) {
            self.tab = if has_opt {
                DsTab::Convergence
            } else if topopt.is_some() {
                DsTab::TopologyMorph
            } else {
                DsTab::MonteCarlo
            };
        }

        let dark = ui.visuals().dark_mode;

        // Multi-case pill bar for Optimization / DOE results
        let is_opt_view = match ribbon_sub {
            Some(OptSubView::Designs | OptSubView::Compare | OptSubView::Convergence | OptSubView::Matrix) => true,
            Some(OptSubView::Sensitivity) => !has_mc && has_opt,
            Some(_) => false,
            None => matches!(
                self.tab,
                DsTab::Convergence | DsTab::Pareto | DsTab::Parallel | DsTab::PairMatrix | DsTab::ResponseSurface
            ),
        };
        if opt_results.len() > 1 && is_opt_view {
            let mut pick_case: Option<Option<usize>> = None;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Case:").small().strong().color(theme::ink_muted(dark)));
                let all_sel = self.opt_case_sel.is_none();
                if ui
                    .selectable_label(all_sel, format!("All cases ({})", opt_results.len()))
                    .on_hover_text("Compare all optimization cases side by side with overlaid plots")
                    .clicked()
                    && !all_sel
                {
                    pick_case = Some(None);
                }
                for (i, r) in opt_results.iter().enumerate() {
                    let sel = self.opt_case_sel == Some(r.case);
                    let col = theme::series_line(i, dark);
                    let lbl = opt_case_label(r);
                    let n_feas =
                        r.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
                    let resp = ui
                        .add(egui::Button::selectable(sel, (RichText::new("●").color(col), RichText::new(lbl))))
                        .on_hover_text(format!(
                            "{} · {n_feas}/{} feasible · {}",
                            r.method_used,
                            r.candidates.len(),
                            fmt_time(r.wall_time),
                        ));
                    if resp.clicked() && !sel {
                        pick_case = Some(Some(i));
                    }
                }
            });
            if let Some(choice) = pick_case {
                match choice {
                    None => {
                        self.opt_case_sel = None;
                    }
                    Some(idx) => {
                        self.select_opt_case(opt_results[idx].as_ref());
                    }
                }
            }
            ui.separator();
        }

        // Multi-case pill bar for Monte Carlo UQ results
        let is_mc_view = match ribbon_sub {
            Some(OptSubView::Uncertainty) => true,
            Some(OptSubView::Sensitivity) => has_mc,
            Some(_) => false,
            None => matches!(self.tab, DsTab::MonteCarlo | DsTab::Sensitivity),
        };
        if mc_results.len() > 1 && is_mc_view {
            let mut pick_mc: Option<usize> = None;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("MC case:").small().strong().color(theme::ink_muted(dark)));
                for (i, m) in mc_results.iter().enumerate() {
                    let sel = self.mc_case_sel == m.case;
                    let col = theme::series_line(i, dark);
                    let lbl = mc_case_label(m);
                    let resp = ui
                        .add(egui::Button::selectable(sel, (RichText::new("●").color(col), RichText::new(lbl))))
                        .on_hover_text(format!(
                            "n={} ({} feasible) · Pf={} · β={}",
                            m.samples_x.len(),
                            m.n_feasible,
                            viewkit::fmt_pct(m.pf * 100.0),
                            fmt2(m.reliability_beta),
                        ));
                    if resp.clicked() && !sel {
                        pick_mc = Some(m.case);
                    }
                }
            });
            if let Some(ci) = pick_mc {
                self.mc_case_sel = ci;
                self.mc_kpi = 0;
                self.mc_band = 0;
            }
            ui.separator();
        }

        // Resolve active opt / mc after any pill click
        let compare_opt = opt_results.len() > 1 && self.opt_case_sel.is_none();
        let active_opt: Option<&OptimizationResult> = if opt_results.len() <= 1 {
            opt_results.first().map(|r| r.as_ref())
        } else {
            match self.opt_case_sel {
                Some(ci) => opt_results.iter().find(|r| r.case == ci).map(|r| r.as_ref()),
                None => opt_results.first().map(|r| r.as_ref()),
            }
        };
        let active_mc: Option<&MonteCarloResult> =
            mc_results.iter().find(|m| m.case == self.mc_case_sel).or_else(|| mc_results.first()).map(|m| m.as_ref());

        let single_case_opt_tab = match ribbon_sub {
            Some(OptSubView::Designs | OptSubView::Compare | OptSubView::Matrix) => true,
            Some(_) => false,
            None => matches!(self.tab, DsTab::Parallel | DsTab::PairMatrix | DsTab::ResponseSurface),
        };
        let show_single_opt_controls = (!compare_opt || single_case_opt_tab) && is_opt_view;

        // Navigation tabs (Convergence, Pareto, Parallel, Pair matrix, Sensitivity, Response
        // surface, 3D explorer) and candidate actions (Apply design, Add as case, Inspect 3D/CFD)
        // live in the top ribbon; only surface inline status notices here when present.
        if let Some((ok, msg)) = &self.export_status {
            viewkit::status_banner(ui, if *ok { viewkit::Severity::Success } else { viewkit::Severity::Error }, msg);
            ui.add_space(4.0);
        }

        // Helper banner on single-case optimization tabs when "All cases" is active
        if compare_opt
            && single_case_opt_tab
            && ribbon_sub != Some(OptSubView::Compare)
            && let Some(opt) = active_opt
        {
            ui.label(
                RichText::new(format!("Showing {} — pick a case above to switch.", opt_case_label(opt)))
                    .small()
                    .color(theme::ink_muted(dark)),
            );
            ui.add_space(2.0);
        }

        // Top summary warning banner when any evaluations failed in the active optimization result.
        if is_opt_view
            && let Some(opt) = active_opt
        {
            let failed: Vec<&Candidate> =
                opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Failed(_))).collect();
            if !failed.is_empty() {
                let first_err = match &failed[0].status {
                    EvalStatus::Failed(err) => err.as_str(),
                    _ => "evaluation error",
                };
                let summary = if failed.len() == 1 {
                    format!("1 candidate evaluation failed (#{}): {first_err}", failed[0].id)
                } else {
                    format!(
                        "{} of {} candidate evaluations failed (first #{}: {first_err})",
                        failed.len(),
                        opt.candidates.len(),
                        failed[0].id
                    )
                };
                viewkit::status_banner(ui, viewkit::Severity::Warn, &summary);
                egui::CollapsingHeader::new(RichText::new(format!("Show failed candidates ({})", failed.len())).small())
                    .id_salt(("ds_failed_cands", opt.case))
                    .default_open(false)
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().max_height(140.0).show(ui, |ui| {
                            for fc in &failed {
                                let msg = match &fc.status {
                                    EvalStatus::Failed(e) => e.as_str(),
                                    _ => "evaluation error",
                                };
                                ui.label(
                                    RichText::new(format!("#{}: {msg}", fc.id))
                                        .small()
                                        .color(theme::error(dark)),
                                );
                            }
                        });
                    });
                ui.add_space(4.0);
            }
        }

        // Compact selected-candidate summary & Jump-# bar (action buttons live in the ribbon)
        let show_action_bar = show_single_opt_controls
            && !matches!(ribbon_sub, Some(OptSubView::Designs | OptSubView::Compare | OptSubView::Topology | OptSubView::Uncertainty | OptSubView::Sensitivity))
            && !matches!(self.tab, DsTab::TopologyMorph | DsTab::MonteCarlo | DsTab::Sensitivity);
        if show_action_bar
            && let Some(opt) = active_opt
        {
            let selected = self.selected_cand.and_then(|idx| opt.candidates.get(idx).map(|c| (idx, c)));
            self.candidate_summary_bar(ui, opt, selected);
            ui.separator();
        }

        match ribbon_sub {
            Some(OptSubView::Designs) => {
                if let Some(opt) = active_opt {
                    if let Some(a) = self.show_designs_linked(ui, opt) {
                        action = Some(a);
                    }
                } else {
                    run_empty_state(
                        ui,
                        icons::views::PARETO,
                        "No optimization or DOE results",
                        "Define design variables under Opt setup in the Optimize ribbon, then run a study to explore the Pareto scatter, candidate preview, and parallel coordinates.",
                        "Run Optimization",
                        EmptyRunAction::RunOpt,
                        &mut self.pending_empty_action,
                    );
                }
            }
            Some(OptSubView::Compare) => {
                if let Some(a) = self.show_compare(ui, opt_results, active_opt) {
                    action = Some(a);
                }
            }
            Some(OptSubView::Topology) => {
                if let Some(study) = topopt {
                    action = self.topopt.show(ui, study).map(DesignSpaceAction::TopOpt);
                } else {
                    self.show_topology_setup(ui, project.as_deref_mut());
                }
            }
            Some(OptSubView::Convergence) => {
                if compare_opt {
                    self.show_convergence_compare(ui, opt_results);
                } else if let Some(opt) = active_opt {
                    let matching_mc = mc_results
                        .iter()
                        .find(|m| m.case == opt.case)
                        .map(|m| m.as_ref())
                        .or_else(|| mc_results.first().filter(|_| mc_results.len() == 1).map(|m| m.as_ref()));
                    self.show_convergence(ui, opt, matching_mc);
                } else {
                    run_empty_state(
                        ui,
                        icons::views::CURVES,
                        "No convergence history",
                        "Define design variables under Opt setup in the Optimize ribbon, then run a study to inspect objective convergence.",
                        "Run Optimization",
                        EmptyRunAction::RunOpt,
                        &mut self.pending_empty_action,
                    );
                }
            }
            Some(OptSubView::Sensitivity) => {
                if let Some(mc) = active_mc {
                    if mc_results.len() > 1 {
                        ui.label(
                            RichText::new(format!("Showing {} — pick an MC case above to switch.", mc_case_label(mc)))
                                .small()
                                .color(theme::ink_muted(dark)),
                        );
                        ui.add_space(2.0);
                    }
                    self.show_sensitivity(ui, mc);
                } else if let Some(opt) = active_opt {
                    self.show_opt_sensitivity(ui, opt);
                } else {
                    viewkit::empty_state(
                        ui,
                        icons::views::PARALLEL,
                        "No sensitivity results",
                        "Run a Monte Carlo or optimization study to rank parameter sensitivities.",
                    );
                }
            }
            Some(OptSubView::Matrix) => {
                if let Some(opt) = active_opt {
                    self.show_pair_matrix(ui, opt);
                } else {
                    run_empty_state(
                        ui,
                        icons::ui::PATTERN,
                        "No pair matrix data",
                        "Define design variables under Opt setup in the Optimize ribbon, then run a study to inspect correlations across design variables and objectives.",
                        "Run DOE",
                        EmptyRunAction::RunDoe,
                        &mut self.pending_empty_action,
                    );
                }
            }
            Some(OptSubView::Uncertainty) => {
                if let Some(mc) = active_mc {
                    self.show_monte_carlo(ui, mc_results, mc);
                } else {
                    run_empty_state(
                        ui,
                        icons::views::HIST,
                        "No Monte Carlo uncertainty results",
                        "Add uncertain variables under UQ setup in the Optimize ribbon and run a study to inspect distributions and quantiles.",
                        "Run Monte Carlo",
                        EmptyRunAction::RunMc,
                        &mut self.pending_empty_action,
                    );
                }
            }
            Some(OptSubView::Surface) => {}
            None | Some(OptSubView::Problem | OptSubView::McSetup | OptSubView::Calibrate) => match self.tab {
                DsTab::Convergence => {
                    if compare_opt {
                        self.show_convergence_compare(ui, opt_results);
                    } else if let Some(opt) = active_opt {
                        let matching_mc = mc_results
                            .iter()
                            .find(|m| m.case == opt.case)
                            .map(|m| m.as_ref())
                            .or_else(|| mc_results.first().filter(|_| mc_results.len() == 1).map(|m| m.as_ref()));
                        self.show_convergence(ui, opt, matching_mc);
                    }
                }
                DsTab::Pareto => {
                    if compare_opt {
                        self.show_pareto_compare(ui, opt_results);
                    } else if let Some(opt) = active_opt {
                        self.show_pareto(ui, opt);
                    }
                }
                DsTab::Parallel => {
                    if let Some(opt) = active_opt {
                        self.show_parallel(ui, opt);
                    }
                }
                DsTab::PairMatrix => {
                    if let Some(opt) = active_opt {
                        self.show_pair_matrix(ui, opt);
                    }
                }
                DsTab::Sensitivity => {
                    if let Some(mc) = active_mc {
                        if mc_results.len() > 1 {
                            ui.label(
                                RichText::new(format!("Showing {} — pick an MC case above to switch.", mc_case_label(mc)))
                                    .small()
                                    .color(theme::ink_muted(dark)),
                            );
                            ui.add_space(2.0);
                        }
                        self.show_sensitivity(ui, mc);
                    } else if let Some(opt) = active_opt {
                        self.show_opt_sensitivity(ui, opt);
                    }
                }
                DsTab::ResponseSurface => {
                    if let Some(opt) = active_opt {
                        self.show_response_surface(ui, opt);
                    }
                }
                DsTab::TopologyMorph => {
                    if let Some(study) = topopt {
                        action = self.topopt.show(ui, study).map(DesignSpaceAction::TopOpt);
                    }
                }
                DsTab::MonteCarlo => {
                    if let Some(mc) = active_mc {
                        self.show_monte_carlo(ui, mc_results, mc);
                    }
                }
            },
        }
        self.reset = false;

        action
    }

    fn candidate_summary_bar(
        &mut self,
        ui: &mut egui::Ui,
        opt: &OptimizationResult,
        selected: Option<(usize, &Candidate)>,
    ) {
        let dark = ui.visuals().dark_mode;
        egui::Frame::NONE
            .fill(theme::panel_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_default(dark)))
            .corner_radius(CornerRadius::same(theme::r_md()))
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    if let Some((idx, cand)) = selected {
                        let ok = matches!(cand.status, EvalStatus::Ok);
                        ui.label(theme::semibold(format!("Selected candidate #{}", cand.id)).color(theme::ink_primary(dark)));
                        if let EvalStatus::Failed(err) = &cand.status {
                            ui.colored_label(theme::error(dark), "Eval error")
                                .on_hover_text(err);
                        } else if !ok {
                            ui.colored_label(theme::error(dark), "Eval error");
                        } else if cand.feasible {
                            ui.colored_label(theme::success(dark), "Meets criteria");
                        } else {
                            ui.colored_label(
                                theme::warn(dark),
                                format!("Review (viol = {})", fmt2(cand.max_violation)),
                            );
                        }
                        if opt.pareto_indices.contains(&idx) {
                            ui.colored_label(theme::accent(dark), theme::semibold("Pareto"));
                        }
                        ui.separator();
                        let params_summary: Vec<String> = opt
                            .var_names
                            .iter()
                            .enumerate()
                            .filter_map(|(j, n)| {
                                cand.params.get(j).map(|&v| {
                                    let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
                                    format!("{n}={}", fmt_unit(v, u))
                                })
                            })
                            .collect();
                        ui.label(RichText::new(params_summary.join(", ")).small().color(theme::ink_secondary(dark)));
                        if !cand.objectives.is_empty() {
                            ui.separator();
                            let objs_summary: Vec<String> = opt
                                .obj_names
                                .iter()
                                .enumerate()
                                .filter_map(|(k, n)| {
                                    cand.objectives.get(k).map(|&v| {
                                        let u = opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
                                        format!("{n}={}", fmt_unit(v, u))
                                    })
                                })
                                .collect();
                            ui.label(RichText::new(objs_summary.join(", ")).small().strong());
                        }
                    } else {
                        ui.label(
                            RichText::new("Select a candidate in a plot or enter its ID to inspect and apply.")
                                .small()
                                .color(theme::ink_muted(dark)),
                        );
                    }
                    ui.separator();
                    ui.label(RichText::new("Jump #").small().color(theme::ink_muted(dark)));
                    let jump_resp = ui.add(
                        egui::TextEdit::singleline(&mut self.cand_search)
                            .id(ui.make_persistent_id("ds_cand_jump"))
                            .hint_text("ID…")
                            .desired_width(60.0),
                    );
                    if jump_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        let q = self.cand_search.trim().trim_start_matches('#');
                        if let Ok(id) = q.parse::<usize>() {
                            if let Some(pos) = opt.candidates.iter().position(|c| c.id == id) {
                                self.selected_cand = Some(pos);
                                self.export_status = None;
                            } else {
                                self.export_status = Some((false, format!("Candidate #{id} not found.")));
                            }
                        }
                    }
                });
            });
    }

    // ----------------------------------------------------------------------- Multi-Case Comparison

    fn show_convergence_compare(&mut self, ui: &mut egui::Ui, opt_results: &[Arc<OptimizationResult>]) {
        let dark = ui.visuals().dark_mode;
        let total_evals: usize = opt_results.iter().map(|r| r.candidates.len()).sum();
        let total_feas: usize = opt_results
            .iter()
            .flat_map(|r| r.candidates.iter())
            .filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible)
            .count();
        let total_wall: f64 = opt_results.iter().map(|r| r.wall_time).sum();

        egui::ScrollArea::vertical().id_salt("ds_conv_cmp_scroll").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                stat_card(ui, "Cases", &opt_results.len().to_string(), "multi-case comparison");
                stat_card(
                    ui,
                    "Total evaluations",
                    &total_evals.to_string(),
                    &format!("{total_feas} feasible across all cases"),
                );
                stat_card(ui, "Total wall time", &fmt_time(total_wall), "sum across cases");
            });
            ui.add_space(8.0);

            self.show_opt_comparison_table(ui, opt_results);
            ui.add_space(10.0);

            let any_conv = opt_results.iter().any(|r| r.convergence.iter().any(|(_, y)| y.is_finite()));
            if any_conv {
                let (obj0_name, obj0_unit) = opt_results
                    .iter()
                    .find_map(|r| {
                        r.obj_names.first().map(|n| {
                            let u = r.obj_units.first().map(|s| s.as_str()).unwrap_or("");
                            (n.as_str(), u)
                        })
                    })
                    .unwrap_or(("Objective", ""));
                let ys = viewkit::UnitSel::get(ui.ctx(), obj0_unit);
                let h = 300.0_f32.min((ui.available_height() * 0.5).max(200.0));
                let reset = self.reset;
                viewkit::chart_card(
                    ui,
                    "Overlaid convergence curves",
                    None,
                    |ui| {
                        viewkit::chart_menu(ui, "Overlaid convergence curves", ("evaluation", ""), || {
                            opt_results
                                .iter()
                                .map(|r| {
                                    let pts = conv_points(&r.convergence, &ys);
                                    series(&format!("Case {}: {}", r.case + 1, r.case_name), &ys.shown, pts)
                                })
                                .collect()
                        });
                    },
                    |ui| {
                        let mut plot = viewkit::with_legend(
                            ui,
                            viewkit::plot(("opt_conv_cmp_plot", opt_results.len(), &ys.shown)).height(h),
                        );
                        if reset {
                            plot = plot.reset();
                        }
                        let resp = plot.show(ui, |pu| {
                            let mut hv = viewkit::Hover::begin(pu, None);
                            for (i, opt) in opt_results.iter().enumerate() {
                                let pts = conv_points(&opt.convergence, &ys);
                                if pts.is_empty() {
                                    continue;
                                }
                                let col = theme::series_line(i, dark);
                                let lbl = opt_case_label(opt);
                                hv.line(pu, lbl, col, 2.2, LineStyle::Solid, &ys.shown, pts.clone());
                                pu.points(Points::new("", pts).radius(3.2).color(col));
                            }
                            hv
                        });
                        resp.inner.paint(ui, &resp.transform, "Evaluation", "");
                        viewkit::axis_chips(
                            ui,
                            &resp.response,
                            &resp.transform,
                            Some(("Evaluation", "")),
                            Some((obj0_name, obj0_unit)),
                        );
                    },
                );
            } else {
                ui.label(RichText::new("No scalar convergence traces recorded across these cases.").weak());
            }
        });
    }

    fn show_opt_comparison_table(&mut self, ui: &mut egui::Ui, opt_results: &[Arc<OptimizationResult>]) {
        let dark = ui.visuals().dark_mode;
        ui.label(RichText::new("Multi-Case Optimization Comparison").strong());

        // Union of objective (name, unit) across cases in order of first appearance.
        let mut obj_cols: Vec<(String, String)> = Vec::new();
        for opt in opt_results {
            for (k, name) in opt.obj_names.iter().enumerate() {
                if !obj_cols.iter().any(|(n, _)| n == name) {
                    let u = opt.obj_units.get(k).cloned().unwrap_or_default();
                    obj_cols.push((name.clone(), u));
                }
            }
        }

        // Best candidate per case (preferring best_index; noting feasibility).
        let best_cands: Vec<Option<&Candidate>> =
            opt_results.iter().map(|opt| opt.best_index.and_then(|bi| opt.candidates.get(bi))).collect();

        // Determine per-objective highlight direction and best case index across feasible winners.
        let mut best_case_for_obj: Vec<Option<usize>> = vec![None; obj_cols.len()];
        for (oi, (obj_name, _)) in obj_cols.iter().enumerate() {
            let mut votes_max = 0usize;
            let mut votes_min = 0usize;
            for (ci, opt) in opt_results.iter().enumerate() {
                let Some(k) = opt.obj_names.iter().position(|n| n == obj_name) else {
                    continue;
                };
                let Some(bc) = best_cands[ci] else { continue };
                if !bc.feasible {
                    continue;
                }
                let Some(&bv) = bc.objectives.get(k) else { continue };
                if !bv.is_finite() {
                    continue;
                }
                let mut fmin = f64::INFINITY;
                let mut fmax = f64::NEG_INFINITY;
                for c in &opt.candidates {
                    if matches!(c.status, EvalStatus::Ok)
                        && c.feasible
                        && let Some(&v) = c.objectives.get(k)
                        && v.is_finite()
                    {
                        fmin = fmin.min(v);
                        fmax = fmax.max(v);
                    }
                }
                if fmax - fmin > 1e-12 {
                    if (fmax - bv).abs() < (bv - fmin).abs() {
                        votes_max += 1;
                    } else {
                        votes_min += 1;
                    }
                }
            }
            let prefer_max = votes_max > votes_min;
            let mut best_ci: Option<(usize, f64)> = None;
            for (ci, opt) in opt_results.iter().enumerate() {
                let Some(k) = opt.obj_names.iter().position(|n| n == obj_name) else {
                    continue;
                };
                let Some(bc) = best_cands[ci] else { continue };
                if !bc.feasible {
                    continue;
                }
                let Some(&bv) = bc.objectives.get(k) else { continue };
                if !bv.is_finite() {
                    continue;
                }
                let better = match best_ci {
                    None => true,
                    Some((_, prev)) => {
                        if prefer_max {
                            bv > prev
                        } else {
                            bv < prev
                        }
                    }
                };
                if better {
                    best_ci = Some((ci, bv));
                }
            }
            best_case_for_obj[oi] = best_ci.map(|(ci, _)| ci);
        }

        let obj_sels: Vec<viewkit::UnitSel> =
            obj_cols.iter().map(|(_, u)| viewkit::UnitSel::get(ui.ctx(), u)).collect();

        let mut inspect_idx: Option<usize> = None;
        egui::ScrollArea::horizontal().id_salt("ds_opt_cmp_table_scroll").show(ui, |ui| {
            egui::Grid::new("ds_opt_cmp_grid").spacing([12.0, 5.0]).show(ui, |ui| {
                ui.label(RichText::new("Case").strong());
                ui.label(RichText::new("Method").strong());
                ui.label(RichText::new("Candidates").strong());
                for (oi, (name, _)) in obj_cols.iter().enumerate() {
                    let shown_u = &obj_sels[oi].shown;
                    let hdr = if shown_u.is_empty() { name.clone() } else { format!("{name} [{shown_u}]") };
                    ui.label(RichText::new(hdr).strong());
                }
                ui.label(RichText::new("Best design").strong());
                ui.label(RichText::new("Wall time").strong());
                ui.label("");
                ui.end_row();

                for (i, opt) in opt_results.iter().enumerate() {
                    let col = theme::series_line(i, dark);
                    let lbl = opt_case_label(opt);
                    let n_ok = opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok)).count();
                    let n_feas =
                        opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
                    let n_fail = opt.candidates.len().saturating_sub(n_ok);

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("●").color(col));
                        ui.label(RichText::new(lbl).strong());
                    });
                    ui.label(&opt.method_used);
                    let cand_txt = format!("{n_feas} / {}", opt.candidates.len());
                    let cand_resp = if n_feas == 0 {
                        ui.colored_label(theme::warn(dark), cand_txt)
                    } else {
                        ui.label(RichText::new(cand_txt).monospace())
                    };
                    cand_resp.on_hover_text(format!(
                        "{n_ok} ok · {n_feas} feasible · {n_fail} failed · {} Pareto",
                        opt.pareto_indices.len()
                    ));

                    let bc = best_cands[i];
                    for (oi, (obj_name, _)) in obj_cols.iter().enumerate() {
                        let us = &obj_sels[oi];
                        if let Some(k) = opt.obj_names.iter().position(|n| n == obj_name)
                            && let Some(c) = bc
                            && let Some(&v) = c.objectives.get(k)
                            && v.is_finite()
                        {
                            let val_str = fmt_unit(us.v(v), &us.shown);
                            if c.feasible {
                                if best_case_for_obj[oi] == Some(i) {
                                    ui.colored_label(theme::success(dark), RichText::new(val_str).monospace().strong())
                                        .on_hover_text("Best feasible value across cases");
                                } else {
                                    ui.label(RichText::new(val_str).monospace());
                                }
                            } else {
                                ui.colored_label(theme::warn(dark), RichText::new(format!("{val_str}*")).monospace())
                                    .on_hover_text("Best infeasible candidate (no feasible design found)");
                            }
                        } else {
                            ui.label(RichText::new("–").weak());
                        }
                    }

                    if let Some(c) = bc {
                        let parts: Vec<String> = opt
                            .var_names
                            .iter()
                            .enumerate()
                            .filter_map(|(j, n)| {
                                c.params.get(j).map(|&v| {
                                    let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
                                    let us = viewkit::UnitSel::get(ui.ctx(), u);
                                    format!("{n}={}", fmt_unit(us.v(v), &us.shown))
                                })
                            })
                            .collect();
                        let full = parts.join(", ");
                        let short =
                            if parts.len() > 3 { format!("{}, …", parts[..3].join(", ")) } else { full.clone() };
                        let resp = ui.label(RichText::new(short).small().monospace());
                        if parts.len() > 3 {
                            resp.on_hover_text(full);
                        }
                    } else {
                        ui.label(RichText::new("–").weak());
                    }

                    ui.label(RichText::new(fmt_time(opt.wall_time)).monospace());
                    if ui.small_button("Inspect").on_hover_text("Jump to this case's full Design Space view").clicked()
                    {
                        inspect_idx = Some(i);
                    }
                    ui.end_row();
                }
            });
        });

        if let Some(i) = inspect_idx {
            self.select_opt_case(opt_results[i].as_ref());
        }
    }

    fn show_pareto_compare(&mut self, ui: &mut egui::Ui, opt_results: &[Arc<OptimizationResult>]) {
        let Some(ref_opt) =
            opt_results.iter().find(|r| Self::axis_count(r) > 0 && !r.candidates.is_empty()).map(|r| r.as_ref())
        else {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No Pareto candidates",
                "Evaluate designs to compare Pareto fronts across cases.",
            );
            return;
        };
        let n_axes = Self::axis_count(ref_opt);
        self.pareto_x = self.pareto_x.min(n_axes - 1);
        self.pareto_y = self.pareto_y.min(n_axes - 1);

        let dark = ui.visuals().dark_mode;
        let mut jump_to: Option<(usize, usize)> = None;

        egui::ScrollArea::vertical().id_salt("ds_pareto_cmp_scroll").auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let axis_text = |i: usize| {
                    let (n, u) = Self::axis_label(ref_opt, i);
                    if u.is_empty() { n } else { format!("{n} [{u}]") }
                };
                ui.label("X:");
                egui::ComboBox::from_id_salt("pareto_cmp_x").selected_text(axis_text(self.pareto_x)).show_ui(
                    ui,
                    |ui| {
                        for i in 0..n_axes {
                            ui.selectable_value(&mut self.pareto_x, i, axis_text(i));
                        }
                    },
                );
                ui.label("Y:");
                egui::ComboBox::from_id_salt("pareto_cmp_y").selected_text(axis_text(self.pareto_y)).show_ui(
                    ui,
                    |ui| {
                        for i in 0..n_axes {
                            ui.selectable_value(&mut self.pareto_y, i, axis_text(i));
                        }
                    },
                );
                ui.checkbox(&mut self.pareto_cmp_show_all, "Show Non-Pareto Feasible");
                ui.label(RichText::new("Click any point to inspect that case & candidate").small().weak());
            });

            let (x_name, x_unit) = Self::axis_label(ref_opt, self.pareto_x);
            let (y_name, y_unit) = Self::axis_label(ref_opt, self.pareto_y);
            let xs = viewkit::UnitSel::get(ui.ctx(), &x_unit);
            let ys = viewkit::UnitSel::get(ui.ctx(), &y_unit);

            let mut hit_pts: Vec<(usize, usize, [f64; 2])> = Vec::new();
            struct CaseParetoSeries {
                label: String,
                color: Color32,
                pareto_line: Vec<[f64; 2]>,
                pareto_pts: Vec<[f64; 2]>,
                feas_non_p: Vec<[f64; 2]>,
            }
            let mut series: Vec<CaseParetoSeries> = Vec::with_capacity(opt_results.len());
            for (ci, opt) in opt_results.iter().enumerate() {
                let col = theme::series_line(ci, dark);
                let lbl = opt_case_label(opt);
                let mut pareto_pts = Vec::new();
                let mut feas_non_p = Vec::new();
                for (idx, c) in opt.candidates.iter().enumerate() {
                    if !matches!(c.status, EvalStatus::Ok) || !c.feasible {
                        continue;
                    }
                    let rx = axis_value_matched(opt, c, self.pareto_x, ref_opt);
                    let ry = axis_value_matched(opt, c, self.pareto_y, ref_opt);
                    if !rx.is_finite() || !ry.is_finite() {
                        continue;
                    }
                    let pt = [xs.v(rx), ys.v(ry)];
                    if opt.pareto_indices.contains(&idx) {
                        pareto_pts.push(pt);
                        hit_pts.push((ci, idx, pt));
                    } else {
                        feas_non_p.push(pt);
                        if self.pareto_cmp_show_all || opt.pareto_indices.is_empty() {
                            hit_pts.push((ci, idx, pt));
                        }
                    }
                }
                let mut pareto_line = pareto_pts.clone();
                pareto_line.sort_by(|a, b| a[0].total_cmp(&b[0]));
                series.push(CaseParetoSeries { label: lbl, color: col, pareto_line, pareto_pts, feas_non_p });
            }

            let h = ui.available_height().max(280.0);
            let mut plot = viewkit::with_legend(
                ui,
                viewkit::plot((
                    "opt_pareto_cmp_plot",
                    opt_results.len(),
                    self.pareto_x,
                    self.pareto_y,
                    &xs.shown,
                    &ys.shown,
                ))
                .height(h),
            );
            if self.reset {
                plot = plot.reset();
            }
            let resp = plot.show(ui, |pu| {
                viewkit::axis_input(pu, [true, true]);
                for s in series {
                    if self.pareto_cmp_show_all && !s.feas_non_p.is_empty() {
                        pu.points(
                            Points::new("", s.feas_non_p.clone())
                                .shape(MarkerShape::Circle)
                                .radius(3.2)
                                .color(s.color.gamma_multiply(0.45)),
                        );
                    }
                    if s.pareto_line.len() >= 2 {
                        pu.line(Line::new(s.label, s.pareto_line).color(s.color).width(2.0));
                        pu.points(Points::new("", s.pareto_pts).shape(MarkerShape::Diamond).radius(5.5).color(s.color));
                    } else if !s.pareto_pts.is_empty() {
                        pu.points(
                            Points::new(s.label, s.pareto_pts).shape(MarkerShape::Diamond).radius(5.5).color(s.color),
                        );
                    } else if !s.feas_non_p.is_empty() {
                        pu.points(
                            Points::new(s.label, s.feas_non_p).shape(MarkerShape::Circle).radius(4.0).color(s.color),
                        );
                    }
                }
            });

            let frame = *resp.transform.frame();
            let ptr = resp.response.hover_pos().filter(|p| frame.contains(*p));
            let nearest = ptr.and_then(|p| {
                hit_pts
                    .iter()
                    .map(|&(ci, idx, pt)| {
                        let s = resp.transform.position_from_point(&PlotPoint::new(pt[0], pt[1]));
                        (ci, idx, s.distance(p))
                    })
                    .filter(|(_, _, d)| *d <= 18.0)
                    .min_by(|a, b| a.2.total_cmp(&b.2))
                    .map(|(ci, idx, _)| (ci, idx))
            });
            if resp.response.clicked()
                && !resp.response.dragged()
                && let Some((ci, idx)) = nearest
            {
                jump_to = Some((ci, idx));
            }
            if let Some((ci, idx)) = nearest
                && let Some(p) = ptr
                && let Some(opt) = opt_results.get(ci)
                && let Some(c) = opt.candidates.get(idx)
            {
                let txt = format!("[{}]\n{}", opt_case_label(opt), format_candidate_tooltip(ui.ctx(), opt, idx, c));
                viewkit::tip(&ui.painter_at(frame.expand(200.0)), ui.ctx().content_rect(), p, &txt, dark);
            }

            viewkit::axis_chips(
                ui,
                &resp.response,
                &resp.transform,
                Some((&x_name, &x_unit)),
                Some((&y_name, &y_unit)),
            );
        });

        if let Some((ci, idx)) = jump_to
            && let Some(opt) = opt_results.get(ci)
        {
            self.select_opt_case(opt.as_ref());
            self.selected_cand = Some(idx);
        }
    }

    // --------------------------------------------------------------------------------- Convergence

    fn show_convergence(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult, mc: Option<&MonteCarloResult>) {
        let dark = ui.visuals().dark_mode;
        let n_ok = opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok)).count();
        let n_feas = opt.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
        let n_fail = opt.candidates.len().saturating_sub(n_ok);

        egui::ScrollArea::vertical().id_salt("ds_conv_scroll").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                stat_card(ui, "Method", &opt.method_used, &format!("Wall: {}", fmt_time(opt.wall_time)));
                stat_card(
                    ui,
                    "Evaluations",
                    &opt.candidates.len().to_string(),
                    &format!("{n_ok} ok · {n_feas} feasible · {n_fail} failed"),
                );
                stat_card(ui, "Pareto set", &opt.pareto_indices.len().to_string(), "non-dominated feasible");
                if let Some(bi) = opt.best_index
                    && let Some(c) = opt.candidates.get(bi)
                {
                    let best_txt = opt
                        .obj_names
                        .first()
                        .zip(c.objectives.first())
                        .map(|(n, &v)| {
                            let u = opt.obj_units.first().map(|s| s.as_str()).unwrap_or("");
                            format!("{n}: {}", fmt_unit(v, u))
                        })
                        .unwrap_or_else(|| format!("#{}", c.id));
                    stat_card(
                        ui,
                        &format!("Best (#{})", c.id),
                        &best_txt,
                        if c.feasible { "feasible" } else { "best infeasible" },
                    );
                }
            });
            ui.add_space(8.0);

            if !opt.convergence.is_empty() {
                let obj0_name = opt.obj_names.first().map(|s| s.as_str()).unwrap_or("Objective");
                let obj0_unit = opt.obj_units.first().map(|s| s.as_str()).unwrap_or("");
                let ys = viewkit::UnitSel::get(ui.ctx(), obj0_unit);
                let pts = conv_points(&opt.convergence, &ys);
                let h = 280.0_f32.min((ui.available_height() * 0.45).max(180.0));
                let col = theme::accent(dark);
                let reset = self.reset;
                viewkit::chart_card(
                    ui,
                    "Convergence",
                    None,
                    |ui| {
                        viewkit::chart_menu(ui, "Convergence", ("evaluation", ""), || {
                            vec![series("Best feasible objective", &ys.shown, pts.clone())]
                        });
                    },
                    |ui| {
                        let mut plot =
                            viewkit::with_legend(ui, viewkit::plot(("opt_conv_plot", opt.case, &ys.shown)).height(h));
                        if reset {
                            plot = plot.reset();
                        }
                        let resp = plot.show(ui, |pu| {
                            let mut hv = viewkit::Hover::begin(pu, None);
                            hv.line(pu, "Best feasible objective", col, 2.2, LineStyle::Solid, &ys.shown, pts.clone());
                            pu.points(Points::new("Improvements", pts.clone()).radius(3.5).color(col));
                            hv
                        });
                        resp.inner.paint(ui, &resp.transform, "Evaluation", "");
                        viewkit::axis_chips(
                            ui,
                            &resp.response,
                            &resp.transform,
                            Some(("Evaluation", "")),
                            Some((obj0_name, obj0_unit)),
                        );
                    },
                );
                ui.add_space(8.0);
            } else {
                ui.label(
                    RichText::new(
                        "No scalar convergence trace recorded (DOE or no feasible objective improvements yet).",
                    )
                    .weak(),
                );
                ui.add_space(6.0);
            }

            // Surrogate diagnostics
            let all_diag: Vec<&SurrogateDiagnostics> =
                opt.surrogate_diag.iter().chain(mc.iter().flat_map(|m| m.surrogate_diag.iter())).collect();
            if !all_diag.is_empty() {
                draw_surrogate_diag(ui, "ds_diag_grid", &all_diag, dark);
                ui.add_space(6.0);
            }

            if !opt.log.is_empty() {
                viewkit::card(ui, &format!("Design log ({})", opt.log.len()), None, |ui| {
                    egui::Grid::new("ds_log_grid").spacing([12.0, 4.0]).show(ui, |ui| {
                        for entry in &opt.log {
                            ui.label(RichText::new(&entry.timestamp).monospace().small().color(theme::ink_muted(dark)));
                            ui.label(theme::semibold(&entry.stage).size(11.5).color(theme::ink_primary(dark)));
                            ui.label(RichText::new(&entry.summary).small());
                            if entry.verified {
                                ui.colored_label(theme::success(dark), RichText::new("Verified").small());
                            } else {
                                ui.label(RichText::new("Unverified").small().color(theme::ink_muted(dark)));
                            }
                            ui.end_row();
                        }
                    });
                });
            }

            // Searchable Candidate & Pareto Table with CSV Copy/Export
            if !opt.candidates.is_empty() {
                ui.add_space(6.0);
                egui::CollapsingHeader::new(
                    theme::semibold(format!("Candidates and Pareto table ({})", opt.candidates.len()))
                        .color(theme::ink_primary(dark)),
                )
                .id_salt("ds_cand_table_hdr")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut self.table_pareto_only, format!("Pareto only ({})", opt.pareto_indices.len()));
                        viewkit::search_box(
                            ui,
                            ui.make_persistent_id("ds_cand_table_search"),
                            &mut self.cand_search,
                            "Filter by ID or status…",
                            None,
                        );
                        if ui.add(icons::button(icons::ui::COPY, "Copy CSV")).clicked() {
                            ui.ctx().copy_text(build_candidates_csv(opt, self.table_pareto_only));
                            self.export_status = Some((true, "Copied candidates CSV to clipboard.".into()));
                        }
                    });
                    let q = self.cand_search.trim().trim_start_matches('#').to_ascii_lowercase();
                    egui::ScrollArea::both().id_salt("ds_cand_table_scroll").max_height(260.0).show(ui, |ui| {
                        egui::Grid::new("ds_cand_table_grid").spacing([10.0, 4.0]).show(ui, |ui| {
                            ui.label(theme::medium("ID").color(theme::ink_secondary(dark)));
                            ui.label(theme::medium("Status").color(theme::ink_secondary(dark)));
                            for (j, n) in opt.var_names.iter().enumerate() {
                                let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
                                let hdr = if u.is_empty() { n.clone() } else { format!("{n} [{u}]") };
                                ui.label(theme::medium(hdr).color(theme::ink_secondary(dark)));
                            }
                            for (k, n) in opt.obj_names.iter().enumerate() {
                                let u = opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
                                let hdr = if u.is_empty() { n.clone() } else { format!("{n} [{u}]") };
                                ui.label(theme::medium(hdr).color(theme::ink_secondary(dark)));
                            }
                            ui.end_row();
                            let mut shown = 0usize;
                            for (idx, c) in opt.candidates.iter().enumerate() {
                                let is_p = opt.pareto_indices.contains(&idx);
                                if self.table_pareto_only && !is_p {
                                    continue;
                                }
                                let status_str = if !matches!(c.status, EvalStatus::Ok) {
                                    "Eval error"
                                } else if is_p {
                                    "Pareto"
                                } else if c.feasible {
                                    "Meets criteria"
                                } else {
                                    "Review"
                                };
                                if !q.is_empty()
                                    && !c.id.to_string().contains(&q)
                                    && !status_str.to_ascii_lowercase().contains(&q)
                                {
                                    continue;
                                }
                                shown += 1;
                                if shown > 500 {
                                    break;
                                }
                                let is_sel = self.selected_cand == Some(idx);
                                if ui.selectable_label(is_sel, format!("#{}", c.id)).clicked() {
                                    self.selected_cand = Some(idx);
                                }
                                let st_col = if !matches!(c.status, EvalStatus::Ok) {
                                    theme::error(dark)
                                } else if is_p {
                                    theme::order_line(dark)
                                } else if c.feasible {
                                    theme::success(dark)
                                } else {
                                    theme::warn(dark)
                                };
                                let st_resp = ui.colored_label(st_col, status_str);
                                if let EvalStatus::Failed(err) = &c.status {
                                    st_resp.on_hover_text(err);
                                }
                                for j in 0..opt.var_names.len() {
                                    let txt = c.params.get(j).map(|&v| fmt2(v)).unwrap_or_else(|| "–".into());
                                    ui.label(RichText::new(txt).monospace());
                                }
                                for k in 0..opt.obj_names.len() {
                                    let txt = c.objectives.get(k).map(|&v| fmt2(v)).unwrap_or_else(|| "–".into());
                                    ui.label(RichText::new(txt).monospace());
                                }
                                ui.end_row();
                            }
                        });
                    });
                });
            }
        });
    }

    // -------------------------------------------------------------------------------- Pareto Front

    fn axis_count(opt: &OptimizationResult) -> usize {
        opt.obj_names.len() + opt.var_names.len() + 1
    }

    fn axis_label(opt: &OptimizationResult, idx: usize) -> (String, String) {
        let no = opt.obj_names.len();
        let nv = opt.var_names.len();
        if idx < no {
            (opt.obj_names[idx].clone(), opt.obj_units.get(idx).cloned().unwrap_or_default())
        } else if idx - no < nv {
            let vi = idx - no;
            (opt.var_names[vi].clone(), opt.var_units.get(vi).cloned().unwrap_or_default())
        } else {
            ("Max violation".into(), String::new())
        }
    }

    fn axis_value(opt: &OptimizationResult, cand: &Candidate, idx: usize) -> f64 {
        let no = opt.obj_names.len();
        let nv = opt.var_names.len();
        if idx < no {
            cand.objectives.get(idx).copied().unwrap_or(f64::NAN)
        } else if idx - no < nv {
            cand.params.get(idx - no).copied().unwrap_or(f64::NAN)
        } else {
            cand.max_violation
        }
    }

    fn show_pareto(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) {
        egui::ScrollArea::vertical().id_salt("ds_pareto_scroll").auto_shrink([false, false]).show(ui, |ui| {
            self.show_pareto_contents(ui, opt, None);
        });
    }

    fn show_pareto_contents(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult, forced_h: Option<f32>) {
        let n_axes = Self::axis_count(opt);
        if n_axes == 0 || opt.candidates.is_empty() {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No Pareto candidates",
                "Evaluate designs to inspect the Pareto front.",
            );
            return;
        }
        self.pareto_x = self.pareto_x.min(n_axes - 1);
        self.pareto_y = self.pareto_y.min(n_axes - 1);
        self.pareto_color = self.pareto_color.min(n_axes - 1);

        {
            ui.horizontal_wrapped(|ui| {
                let axis_text = |i: usize| {
                    let (n, u) = Self::axis_label(opt, i);
                    if u.is_empty() { n } else { format!("{n} [{u}]") }
                };
                ui.label("X:");
                egui::ComboBox::from_id_salt("pareto_x").selected_text(axis_text(self.pareto_x)).show_ui(ui, |ui| {
                    for i in 0..n_axes {
                        ui.selectable_value(&mut self.pareto_x, i, axis_text(i));
                    }
                });
                ui.label("Y:");
                egui::ComboBox::from_id_salt("pareto_y").selected_text(axis_text(self.pareto_y)).show_ui(ui, |ui| {
                    for i in 0..n_axes {
                        ui.selectable_value(&mut self.pareto_y, i, axis_text(i));
                    }
                });
                ui.label("Color:");
                egui::ComboBox::from_id_salt("pareto_c").selected_text(axis_text(self.pareto_color)).show_ui(
                    ui,
                    |ui| {
                        for i in 0..n_axes {
                            ui.selectable_value(&mut self.pareto_color, i, axis_text(i));
                        }
                    },
                );
                ui.checkbox(&mut self.pareto_show_infeasible, "Show infeasible");
                if ui.add(icons::button(icons::ui::COPY, "Copy Pareto CSV")).clicked() {
                    ui.ctx().copy_text(build_candidates_csv(opt, !opt.pareto_indices.is_empty()));
                    self.export_status = Some((true, "Copied Pareto table CSV to clipboard.".into()));
                }
                ui.label(RichText::new("Click a point to select candidate").small().color(theme::ink_muted(ui.visuals().dark_mode)));
            });

            let (x_name, x_unit) = Self::axis_label(opt, self.pareto_x);
            let (y_name, y_unit) = Self::axis_label(opt, self.pareto_y);
            let (c_name, c_unit) = Self::axis_label(opt, self.pareto_color);
            let xs = viewkit::UnitSel::get(ui.ctx(), &x_unit);
            let ys = viewkit::UnitSel::get(ui.ctx(), &y_unit);
            let cs = viewkit::UnitSel::get(ui.ctx(), &c_unit);

            let mut c_min = f64::INFINITY;
            let mut c_max = f64::NEG_INFINITY;
            let mut plotted: Vec<(usize, [f64; 2], f64, bool, bool)> = Vec::new();
            for (i, c) in opt.candidates.iter().enumerate() {
                if !matches!(c.status, EvalStatus::Ok) {
                    continue;
                }
                if !self.pareto_show_infeasible && !c.feasible {
                    continue;
                }
                let raw_x = Self::axis_value(opt, c, self.pareto_x);
                let raw_y = Self::axis_value(opt, c, self.pareto_y);
                let raw_c = Self::axis_value(opt, c, self.pareto_color);
                if !raw_x.is_finite() || !raw_y.is_finite() {
                    continue;
                }
                let xv = xs.v(raw_x);
                let yv = ys.v(raw_y);
                let cv = if raw_c.is_finite() { cs.v(raw_c) } else { f64::NAN };
                if c.feasible && cv.is_finite() {
                    c_min = c_min.min(cv);
                    c_max = c_max.max(cv);
                }
                let is_pareto = opt.pareto_indices.contains(&i);
                plotted.push((i, [xv, yv], cv, c.feasible, is_pareto));
            }

            let dark = ui.visuals().dark_mode;
            let h = forced_h.unwrap_or_else(|| ui.available_height().max(260.0));
            let mut pareto_line: Vec<[f64; 2]> = opt
                .pareto_indices
                .iter()
                .filter_map(|&i| {
                    let c = opt.candidates.get(i)?;
                    let x = Self::axis_value(opt, c, self.pareto_x);
                    let y = Self::axis_value(opt, c, self.pareto_y);
                    (x.is_finite() && y.is_finite()).then_some([xs.v(x), ys.v(y)])
                })
                .collect();
            pareto_line.sort_by(|a, b| a[0].total_cmp(&b[0]));

            let infeas_pts: Vec<[f64; 2]> = plotted.iter().filter(|p| !p.3).map(|p| p.1).collect();
            let feas_non_p: Vec<[f64; 2]> = plotted.iter().filter(|p| p.3 && !p.4).map(|p| p.1).collect();
            let pareto_pts: Vec<[f64; 2]> = plotted.iter().filter(|p| p.4).map(|p| p.1).collect();
            let sel_pt: Vec<[f64; 2]> = self
                .selected_cand
                .and_then(|si| plotted.iter().find(|p| p.0 == si).map(|p| vec![p.1]))
                .unwrap_or_default();

            let pareto_col = theme::order_line(dark);
            let feas_col = theme::accent(dark);
            let infeas_col = theme::ink_muted(dark);
            let sel_col = theme::error(dark);

            let has_colorbar = c_max > c_min && c_min.is_finite() && c_max.is_finite();
            ui.horizontal(|ui| {
                viewkit::chart_menu(ui, "Pareto scatter", (x_name.as_str(), xs.shown.as_str()), || {
                    vec![series(&y_name, &ys.shown, plotted.iter().map(|p| p.1).collect())]
                });
            });
            let mut plot =
                viewkit::plot(("opt_pareto_plot", opt.case, self.pareto_x, self.pareto_y, &xs.shown, &ys.shown))
                    .height(h);
            if self.reset {
                plot = plot.reset();
            }
            // Keep the series legend in the top-left when the color bar occupies the top-right.
            let plot = if has_colorbar {
                if viewkit::legend_on(ui.ctx()) {
                    plot.legend(egui_plot::Legend::default().position(egui_plot::Corner::LeftTop))
                } else {
                    plot
                }
            } else {
                viewkit::with_legend(ui, plot)
            };
            let resp = plot.show(ui, |pu| {
                viewkit::axis_input(pu, [true, true]);
                if !infeas_pts.is_empty() {
                    pu.points(
                        Points::new("Infeasible", infeas_pts).shape(MarkerShape::Cross).radius(4.0).color(infeas_col),
                    );
                }
                if !feas_non_p.is_empty() {
                    pu.points(
                        Points::new("Feasible", feas_non_p)
                            .shape(MarkerShape::Circle)
                            .radius(4.0)
                            .color(feas_col.gamma_multiply(0.7)),
                    );
                }
                if pareto_line.len() >= 2 {
                    pu.line(Line::new("Pareto front", pareto_line).color(pareto_col).width(1.8));
                }
                if !pareto_pts.is_empty() {
                    pu.points(
                        Points::new("Pareto optimal", pareto_pts)
                            .shape(MarkerShape::Diamond)
                            .radius(6.0)
                            .color(pareto_col),
                    );
                }
                if !sel_pt.is_empty() {
                    pu.points(Points::new("Selected", sel_pt).shape(MarkerShape::Asterisk).radius(8.5).color(sel_col));
                }
            });

            // Paint color-mapped feasible dots & color bar when metric varies
            let frame = *resp.transform.frame();
            if c_max > c_min && c_min.is_finite() && c_max.is_finite() {
                let painter = ui.painter_at(frame);
                for &(idx, pt, cv, feas, is_p) in &plotted {
                    if !feas || !cv.is_finite() {
                        continue;
                    }
                    let t = ((cv - c_min) / (c_max - c_min)).clamp(0.0, 1.0) as f32;
                    let col = colormap(t);
                    let screen = resp.transform.position_from_point(&PlotPoint::new(pt[0], pt[1]));
                    let r = if is_p { 5.5 } else { 4.2 };
                    painter.circle_filled(screen, r, col);
                    if Some(idx) == self.selected_cand {
                        painter.circle_stroke(screen, 8.0, Stroke::new(2.0, sel_col));
                    } else if is_p {
                        painter.circle_stroke(screen, r + 1.0, Stroke::new(1.3, pareto_col));
                    }
                }
                let (_, tc, _) = viewkit::theme(dark);
                let clbl = if cs.shown.is_empty() { c_name } else { format!("{c_name} [{}]", cs.shown) };
                viewkit::legend(&painter, frame, &clbl, c_min as f32, c_max as f32, tc, &|v| {
                    let t = ((v as f64 - c_min) / (c_max - c_min)).clamp(0.0, 1.0) as f32;
                    colormap(t)
                });
            }

            // Hover tooltip & click-to-select
            let ptr = resp.response.hover_pos().filter(|p| frame.contains(*p));
            let nearest = ptr.and_then(|p| {
                plotted
                    .iter()
                    .map(|&(idx, pt, _, _, _)| {
                        let s = resp.transform.position_from_point(&PlotPoint::new(pt[0], pt[1]));
                        (idx, s.distance(p))
                    })
                    .filter(|(_, d)| *d <= 18.0)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(idx, _)| idx)
            });

            if resp.response.clicked()
                && !resp.response.dragged()
                && let Some(idx) = nearest
            {
                self.selected_cand = Some(idx);
            }

            if let Some(idx) = nearest
                && let Some(p) = ptr
                && let Some(c) = opt.candidates.get(idx)
            {
                let txt = format_candidate_tooltip(ui.ctx(), opt, idx, c);
                viewkit::tip(&ui.painter_at(frame.expand(200.0)), ui.ctx().content_rect(), p, &txt, dark);
            }

            viewkit::axis_chips(
                ui,
                &resp.response,
                &resp.transform,
                Some((&x_name, &x_unit)),
                Some((&y_name, &y_unit)),
            );
        }
    }

    // ------------------------------------------------------------------------ Parallel Coordinates

    fn show_parallel(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) {
        egui::ScrollArea::vertical().id_salt("ds_parallel_outer_scroll").auto_shrink([false, false]).show(ui, |ui| {
            self.show_parallel_contents(ui, opt, None);
        });
    }

    fn show_parallel_contents(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult, forced_h: Option<f32>) {
        let nv = opt.var_names.len();
        let no = opt.obj_names.len();
        let nc = opt.con_names.len();
        let m = nv + no + nc;
        if m == 0 || opt.candidates.is_empty() {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No variables or objectives",
                "Run an optimization or DOE study to inspect parallel coordinates.",
            );
            return;
        }
        if self.pc_filters.len() != m {
            self.pc_filters = vec![[0.0, 1.0]; m];
        }

        {
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.pc_include_infeasible, "Include infeasible");
            if ui.add(icons::button(icons::ui::RESET, "Reset axis filters")).clicked() {
                self.pc_filters.fill([0.0, 1.0]);
            }
            ui.label(
                RichText::new("Adjust physical range filters below each axis to brush trade-offs; click a line to select candidate")
                    .small()
                    .color(theme::ink_muted(ui.visuals().dark_mode)),
            );
        });

        let get_val = |c: &Candidate, a: usize| -> f64 {
            if a < nv {
                c.params.get(a).copied().unwrap_or(f64::NAN)
            } else if a - nv < no {
                c.objectives.get(a - nv).copied().unwrap_or(f64::NAN)
            } else {
                c.constraints.get(a - nv - no).copied().unwrap_or(f64::NAN)
            }
        };
        let get_name = |a: usize| -> String {
            if a < nv {
                opt.var_names[a].clone()
            } else if a - nv < no {
                opt.obj_names[a - nv].clone()
            } else {
                opt.con_names[a - nv - no].clone()
            }
        };
        let get_unit = |a: usize| -> &str {
            if a < nv {
                opt.var_units.get(a).map(|s| s.as_str()).unwrap_or("")
            } else if a - nv < no {
                opt.obj_units.get(a - nv).map(|s| s.as_str()).unwrap_or("")
            } else {
                ""
            }
        };

        let ok_cands: Vec<(usize, &Candidate)> = opt
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| matches!(c.status, EvalStatus::Ok) && (self.pc_include_infeasible || c.feasible))
            .collect();
        if ok_cands.is_empty() {
            viewkit::empty_state(ui, icons::ui::FILTER, "No matching candidates", "Try enabling 'Include infeasible' to view evaluated designs.");
            return;
        }

        let mut mins = vec![f64::INFINITY; m];
        let mut maxs = vec![f64::NEG_INFINITY; m];
        for &(_, c) in &ok_cands {
            for a in 0..m {
                let v = get_val(c, a);
                if v.is_finite() {
                    mins[a] = mins[a].min(v);
                    maxs[a] = maxs[a].max(v);
                }
            }
        }
        for a in 0..m {
            if !mins[a].is_finite() {
                mins[a] = 0.0;
                maxs[a] = 1.0;
            } else if (maxs[a] - mins[a]).abs() <= 1e-15 {
                mins[a] -= 0.5;
                maxs[a] += 0.5;
            }
        }

        let norm_val = |c: &Candidate, a: usize| -> f64 {
            let v = get_val(c, a);
            if !v.is_finite() {
                0.5
            } else {
                ((v - mins[a]) / (maxs[a] - mins[a])).clamp(0.0, 1.0)
            }
        };

        let dark = ui.visuals().dark_mode;
        let (bg, tc, wall) = viewkit::theme(dark);
        let sel_col = theme::error(dark);
        let pareto_col = theme::order_line(dark);
        let plot_h = forced_h.unwrap_or_else(|| (ui.available_height() - 108.0).max(210.0));
        let avail_w = ui.available_width();
        let canvas_w = if m >= 6 { avail_w.max(m as f32 * 116.0) } else { avail_w };
        let mut matching_count = 0usize;

        egui::ScrollArea::horizontal().id_salt("pc_canvas_scroll").show(ui, |ui| {
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(canvas_w, plot_h), egui::Sense::click());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);
            painter.rect_stroke(rect, CornerRadius::same(theme::R_SM), Stroke::new(1.0, wall.gamma_multiply(0.3)), StrokeKind::Inside);

            let pad_x = 54.0;
            let pad_top = 44.0;
            let pad_bot = 28.0;
            let x_of = |a: usize| -> f32 {
                if m <= 1 {
                    rect.center().x
                } else {
                    rect.left() + pad_x + (a as f32 / (m - 1) as f32) * (rect.width() - 2.0 * pad_x).max(20.0)
                }
            };
            let y_of = |frac: f64| -> f32 {
                let top = rect.top() + pad_top;
                let bot = rect.bottom() - pad_bot;
                bot - (frac as f32) * (bot - top).max(10.0)
            };

            let mut polylines: Vec<(usize, Vec<Pos2>)> = Vec::with_capacity(ok_cands.len());
            let mut layers: Vec<(u8, usize, Vec<Pos2>, Color32, f32)> = Vec::new();
            for &(idx, c) in &ok_cands {
                let mut match_all = true;
                let mut pts = Vec::with_capacity(m);
                for a in 0..m {
                    let f = norm_val(c, a);
                    if f + 1e-9 < self.pc_filters[a][0] || f - 1e-9 > self.pc_filters[a][1] {
                        match_all = false;
                    }
                    pts.push(Pos2::new(x_of(a), y_of(f)));
                }
                if match_all {
                    matching_count += 1;
                }
                let is_sel = self.selected_cand == Some(idx);
                let is_p = opt.pareto_indices.contains(&idx);
                let (tier, col, w) = if is_sel {
                    (3, sel_col, 2.8)
                } else if !match_all {
                    (0, wall.gamma_multiply(0.15), 1.0)
                } else if !c.feasible {
                    (0, wall.gamma_multiply(0.35), 1.1)
                } else if is_p {
                    (2, pareto_col, 2.0)
                } else {
                    let t = if no > 0 { norm_val(c, nv) as f32 } else { 0.3 };
                    (1, theme::adapt_for_theme(colormap(t), dark).gamma_multiply(0.8), 1.3)
                };
                polylines.push((idx, pts.clone()));
                layers.push((tier, idx, pts, col, w));
            }
            layers.sort_by_key(|l| l.0);
            for (_, _, pts, col, w) in layers {
                painter.add(Shape::line(pts, Stroke::new(w, col)));
            }

            // Draw vertical axes and brush bands with guaranteed title-to-max-tick clearance
            let col_step = if m > 1 { (rect.width() - 2.0 * pad_x) / (m - 1) as f32 } else { rect.width() };
            let max_lbl_w = (col_step - 8.0).max(52.0);
            let font_title = FontId::proportional(theme::FONT_MIN);
            let font_tick = FontId::proportional(theme::FONT_MIN);
            for a in 0..m {
                let x = x_of(a);
                let y_top = y_of(1.0);
                let y_bot = y_of(0.0);
                painter.line_segment([Pos2::new(x, y_top), Pos2::new(x, y_bot)], Stroke::new(1.2, wall.gamma_multiply(0.6)));
                let [f_lo, f_hi] = self.pc_filters[a];
                if f_lo > 0.0 || f_hi < 1.0 {
                    let b_rect = Rect::from_min_max(Pos2::new(x - 4.0, y_of(f_hi)), Pos2::new(x + 4.0, y_of(f_lo)));
                    painter.rect_filled(b_rect, 2.0, theme::accent(dark).gamma_multiply(0.35));
                    painter.rect_stroke(b_rect, 2.0, Stroke::new(1.2, theme::accent(dark)), StrokeKind::Outside);
                }
                let raw_name = get_name(a);
                let g_name = painter.layout_no_wrap(raw_name.clone(), font_title.clone(), tc);
                let name_shown = if g_name.size().x <= max_lbl_w {
                    raw_name
                } else {
                    let mut chars: Vec<char> = raw_name.chars().collect();
                    while chars.len() > 2 {
                        chars.pop();
                        let cand: String = chars.iter().collect::<String>() + "…";
                        if painter.layout_no_wrap(cand.clone(), font_title.clone(), tc).size().x <= max_lbl_w {
                            break;
                        }
                    }
                    chars.iter().collect::<String>() + "…"
                };
                painter.text(Pos2::new(x, rect.top() + 5.0), Align2::CENTER_TOP, name_shown, font_title.clone(), tc);
                painter.text(Pos2::new(x, y_top - 4.0), Align2::CENTER_BOTTOM, fmt2(maxs[a]), font_tick.clone(), tc.gamma_multiply(0.75));
                painter.text(Pos2::new(x, y_bot + 4.0), Align2::CENTER_TOP, fmt2(mins[a]), font_tick.clone(), tc.gamma_multiply(0.75));
            }

            // Hover & click nearest polyline
            if let Some(p) = resp.hover_pos().filter(|p| rect.contains(*p)) {
                let hit = polylines
                    .iter()
                    .map(|(idx, pts)| (*idx, viewkit::poly_dist(p, pts)))
                    .filter(|(_, d)| *d <= 10.0)
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((idx, _)) = hit {
                    if resp.clicked() {
                        self.selected_cand = Some(idx);
                    }
                    if let Some(c) = opt.candidates.get(idx) {
                        let txt = format_candidate_tooltip(ui.ctx(), opt, idx, c);
                        viewkit::tip(&ui.painter_at(rect.expand(200.0)), ui.ctx().content_rect(), p, &txt, dark);
                    }
                }
            }
        });

        ui.add_space(4.0);
        ui.label(RichText::new(format!("Matching filter: {matching_count} / {} candidates", ok_cands.len())).small().weak());

        // Per-axis brush sliders in physical units (mins[a]..=maxs[a])
        egui::ScrollArea::horizontal().id_salt("pc_sliders").show(ui, |ui| {
            ui.horizontal(|ui| {
                for a in 0..m {
                    let span = (maxs[a] - mins[a]).max(1e-15);
                    let u = get_unit(a);
                    let lbl = if u.is_empty() { get_name(a) } else { format!("{} [{u}]", get_name(a)) };
                    let mut phys_lo = mins[a] + self.pc_filters[a][0] * span;
                    let mut phys_hi = mins[a] + self.pc_filters[a][1] * span;
                    let step = span * 0.01;
                    ui.vertical(|ui| {
                        ui.set_min_width(136.0);
                        ui.label(RichText::new(lbl).small().strong());
                        ui.horizontal(|ui| {
                            super::numfield::bounded_drag(ui, &mut phys_lo, mins[a], phys_hi, |dv| {
                                dv.speed(step).prefix("min ").custom_formatter(|v, _| fmt2(v))
                            });
                            super::numfield::bounded_drag(ui, &mut phys_hi, phys_lo, maxs[a], |dv| {
                                dv.speed(step).prefix("max ").custom_formatter(|v, _| fmt2(v))
                            });
                        });
                        let f_lo = ((phys_lo - mins[a]) / span).clamp(0.0, 1.0);
                        let f_hi = ((phys_hi - mins[a]) / span).clamp(f_lo, 1.0);
                        self.pc_filters[a] = [f_lo, f_hi];
                    });
                }
            });
        });
        }
    }

    // ------------------------------------------------------------------------ Linked Designs & Compare

    fn show_designs_linked(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) -> Option<DesignSpaceAction> {
        let mut action = None;
        if self.selected_cand.is_none_or(|i| i >= opt.candidates.len()) {
            self.selected_cand = opt
                .best_index
                .or_else(|| opt.pareto_indices.first().copied())
                .or_else(|| opt.candidates.iter().position(|c| matches!(c.status, EvalStatus::Ok)));
        }

        egui::ScrollArea::vertical().id_salt("ds_designs_linked_scroll").auto_shrink([false, false]).show(ui, |ui| {
            let avail_w = ui.available_width();
            let gap = theme::SP_SM;
            if avail_w >= 820.0 {
                let left_w = ((avail_w - gap) * 0.63).max(360.0);
                let right_w = (avail_w - gap - left_w).max(260.0);
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    ui.allocate_ui_with_layout(Vec2::new(left_w, 340.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        viewkit::chart_card(ui, "Pareto scatter", None, |_| {}, |ui| {
                            self.show_pareto_contents(ui, opt, Some(265.0));
                        });
                    });
                    ui.allocate_ui_with_layout(Vec2::new(right_w, 340.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        if let Some(a) = self.show_candidate_preview_card(ui, opt) {
                            action = Some(a);
                        }
                    });
                });
            } else {
                viewkit::chart_card(ui, "Pareto scatter", None, |_| {}, |ui| {
                    self.show_pareto_contents(ui, opt, Some(250.0));
                });
                ui.add_space(theme::SP_SM);
                if let Some(a) = self.show_candidate_preview_card(ui, opt) {
                    action = Some(a);
                }
            }

            ui.add_space(theme::SP_SM);
            viewkit::chart_card(
                ui,
                "Parallel coordinates",
                Some("Linked selection and brushing"),
                |_| {},
                |ui| {
                    self.show_parallel_contents(ui, opt, Some(220.0));
                },
            );
        });
        action
    }

    fn show_candidate_preview_card(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) -> Option<DesignSpaceAction> {
        let dark = ui.visuals().dark_mode;
        let mut action = None;
        let Some(idx) = self.selected_cand.filter(|&i| i < opt.candidates.len()) else {
            viewkit::card(ui, "Candidate preview", None, |ui| {
                ui.label(
                    RichText::new("Select any point in the Pareto scatter or line in parallel coordinates to inspect its parameters and KPIs.")
                        .small()
                        .color(theme::ink_muted(dark)),
                );
            });
            return None;
        };
        let cand = &opt.candidates[idx];
        let ok = matches!(cand.status, EvalStatus::Ok);
        let is_pareto = opt.pareto_indices.contains(&idx);
        let is_pinned = self.compare_cands.contains(&idx);
        let subtitle = if !ok {
            "Eval error"
        } else if is_pareto {
            "Meets criteria · Pareto"
        } else if cand.feasible {
            "Meets criteria"
        } else {
            "Review constraints"
        };

        // Compute objective ranges across Ok candidates for normalized progress bars
        let obj_ranges: Vec<(f64, f64)> = (0..opt.obj_names.len())
            .map(|k| {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for c in &opt.candidates {
                    if matches!(c.status, EvalStatus::Ok)
                        && let Some(&v) = c.objectives.get(k)
                        && v.is_finite()
                    {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                if lo.is_finite() && hi.is_finite() { (lo, hi) } else { (0.0, 1.0) }
            })
            .collect();

        viewkit::card(ui, &format!("Candidate #{}", cand.id), Some(subtitle), |ui| {
            // Status pills
            ui.horizontal_wrapped(|ui| {
                let (st_txt, st_col) = if !ok {
                    ("Eval error".to_string(), theme::error(dark))
                } else if cand.feasible {
                    ("Meets criteria".to_string(), theme::success(dark))
                } else {
                    (format!("Review (viol {})", fmt2(cand.max_violation)), theme::warn(dark))
                };
                let st_resp = ui.colored_label(st_col, theme::semibold(st_txt).size(11.5));
                if let EvalStatus::Failed(err) = &cand.status {
                    st_resp.on_hover_text(err);
                }
                if is_pareto {
                    ui.colored_label(theme::accent(dark), theme::semibold("Pareto").size(11.5));
                }
                if opt.best_index == Some(idx) {
                    ui.colored_label(theme::success(dark), theme::semibold("Best").size(11.5));
                }
            });
            if let EvalStatus::Failed(err) = &cand.status {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, viewkit::Severity::Error, err);
            }
            ui.add_space(theme::SP_XS);

            // Objectives with relative bars
            if !opt.obj_names.is_empty() {
                ui.label(theme::semibold("Objectives").size(11.5).color(theme::ink_secondary(dark)));
                for (k, name) in opt.obj_names.iter().enumerate() {
                    let u = opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
                    if let Some(&v) = cand.objectives.get(k) {
                        let (lo, hi) = obj_ranges[k];
                        let frac = if (hi - lo).abs() > 1e-12 && v.is_finite() {
                            ((v - lo) / (hi - lo)).clamp(0.04, 1.0) as f32
                        } else {
                            0.5
                        };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(name).small().color(theme::ink_secondary(dark)));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(RichText::new(fmt_unit(v, u)).small().monospace().strong());
                            });
                        });
                        let (bar_r, _) =
                            ui.allocate_exact_size(Vec2::new(ui.available_width().max(40.0), 5.0), egui::Sense::hover());
                        let p = ui.painter_at(bar_r);
                        p.rect_filled(bar_r, CornerRadius::same(2), theme::well_fill(dark));
                        let fill_r = Rect::from_min_size(bar_r.min, Vec2::new(bar_r.width() * frac, bar_r.height()));
                        p.rect_filled(fill_r, CornerRadius::same(2), theme::series_line(k, dark));
                    }
                }
                ui.add_space(theme::SP_XS);
            }

            // Design variables
            if !opt.var_names.is_empty() {
                ui.label(theme::semibold("Design variables").size(11.5).color(theme::ink_secondary(dark)));
                egui::Grid::new(("ds_prev_vars", cand.id)).num_columns(2).spacing([12.0, 2.0]).show(ui, |ui| {
                    for (j, name) in opt.var_names.iter().enumerate() {
                        let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
                        ui.label(RichText::new(name).small().color(theme::ink_muted(dark)));
                        let val_s = cand.params.get(j).map(|&v| fmt_unit(v, u)).unwrap_or_else(|| "–".into());
                        ui.label(RichText::new(val_s).small().monospace().color(theme::ink_primary(dark)));
                        ui.end_row();
                    }
                });
                ui.add_space(theme::SP_XS);
            }

            // Action buttons
            ui.horizontal_wrapped(|ui| {
                let pin_lbl = if is_pinned { "Pinned in compare" } else { "Pin to compare" };
                if ui.selectable_label(is_pinned, pin_lbl).clicked() {
                    if is_pinned {
                        self.compare_cands.retain(|&x| x != idx);
                    } else {
                        if self.compare_cands.len() >= 4 {
                            self.compare_cands.remove(0);
                        }
                        self.compare_cands.push(idx);
                    }
                }
                if ui.small_button("Apply to model").clicked() {
                    action = Some(DesignSpaceAction::ApplyToModel { case: opt.case, cand: idx });
                }
                if ui.small_button("Add as case").clicked() {
                    action = Some(DesignSpaceAction::AddAsCase { case: opt.case, cand: idx });
                }
                if ui.small_button("Inspect 3D").clicked() {
                    action = Some(DesignSpaceAction::InspectFull { case: opt.case, cand: idx });
                }
            });
        });
        action
    }

    fn show_compare(
        &mut self,
        ui: &mut egui::Ui,
        opt_results: &[Arc<OptimizationResult>],
        active_opt: Option<&OptimizationResult>,
    ) -> Option<DesignSpaceAction> {
        let dark = ui.visuals().dark_mode;
        let mut action = None;
        let Some(opt) = active_opt else {
            run_empty_state(
                ui,
                icons::views::COMPARE,
                "No candidates to compare",
                "Define design variables under Opt setup in the Optimize ribbon, then run a study to compare candidates side by side.",
                "Run Optimization",
                EmptyRunAction::RunOpt,
                &mut self.pending_empty_action,
            );
            return None;
        };

        self.compare_cands.retain(|&i| i < opt.candidates.len());
        if self.compare_cands.is_empty() && !opt.candidates.is_empty() {
            if let Some(bi) = opt.best_index.filter(|&i| i < opt.candidates.len()) {
                self.compare_cands.push(bi);
            }
            for &pi in &opt.pareto_indices {
                if self.compare_cands.len() >= 3 {
                    break;
                }
                if pi < opt.candidates.len() && !self.compare_cands.contains(&pi) {
                    self.compare_cands.push(pi);
                }
            }
            for (i, c) in opt.candidates.iter().enumerate() {
                if self.compare_cands.len() >= 3 {
                    break;
                }
                if matches!(c.status, EvalStatus::Ok) && !self.compare_cands.contains(&i) {
                    self.compare_cands.push(i);
                }
            }
        }

        egui::ScrollArea::vertical().id_salt("ds_compare_scroll").auto_shrink([false, false]).show(ui, |ui| {
            if opt_results.len() > 1 {
                viewkit::card(ui, "Multi-case summary", None, |ui| {
                    self.show_opt_comparison_table(ui, opt_results);
                });
                ui.add_space(theme::SP_SM);
            }

            // Pinning toolbar
            viewkit::card(
                ui,
                "Side-by-side candidate comparison",
                Some("Pin up to 4 candidates to compare variables, objectives, and constraint margins"),
                |ui| {
                    let mut remove_idx: Option<usize> = None;
                    let mut add_idx: Option<usize> = None;
                    let mut pick_top_pareto = false;
                    ui.horizontal_wrapped(|ui| {
                        for (slot, &ci) in self.compare_cands.iter().enumerate() {
                            let c = &opt.candidates[ci];
                            let col = theme::series_line(slot, dark);
                            let label = if slot == 0 {
                                format!("#{} (baseline) ×", c.id)
                            } else {
                                format!("#{} ×", c.id)
                            };
                            if ui
                                .add(egui::Button::new(RichText::new(label).small().color(col)))
                                .on_hover_text("Remove candidate from comparison")
                                .clicked()
                            {
                                remove_idx = Some(ci);
                            }
                        }
                        if let Some(sel) = self.selected_cand.filter(|&i| i < opt.candidates.len() && !self.compare_cands.contains(&i))
                            && self.compare_cands.len() < 4
                            && ui.small_button(format!("+ Pin selected (#{})", opt.candidates[sel].id)).clicked()
                        {
                            add_idx = Some(sel);
                        }
                        if self.compare_cands.len() < 4 {
                            egui::ComboBox::from_id_salt("ds_cmp_add_cand")
                                .selected_text("+ Add candidate…")
                                .width(140.0)
                                .show_ui(ui, |ui| {
                                    for (i, c) in opt.candidates.iter().enumerate().take(80) {
                                        if self.compare_cands.contains(&i) {
                                            continue;
                                        }
                                        let tag = if opt.pareto_indices.contains(&i) { " (Pareto)" } else { "" };
                                        if ui.selectable_label(false, format!("#{}{tag}", c.id)).clicked() {
                                            add_idx = Some(i);
                                        }
                                    }
                                });
                        }
                        if !opt.pareto_indices.is_empty()
                            && ui.small_button("Top Pareto").on_hover_text("Compare up to 3 spread Pareto candidates").clicked()
                        {
                            pick_top_pareto = true;
                        }
                    });
                    if let Some(ci) = remove_idx {
                        self.compare_cands.retain(|&x| x != ci);
                    }
                    if let Some(ci) = add_idx && !self.compare_cands.contains(&ci) && self.compare_cands.len() < 4 {
                        self.compare_cands.push(ci);
                    }
                    if pick_top_pareto {
                        self.compare_cands.clear();
                        let p = &opt.pareto_indices;
                        let picks: Vec<usize> = if p.len() <= 3 {
                            p.clone()
                        } else {
                            vec![p[0], p[p.len() / 2], p[p.len() - 1]]
                        };
                        for ci in picks {
                            if ci < opt.candidates.len() && !self.compare_cands.contains(&ci) {
                                self.compare_cands.push(ci);
                            }
                        }
                    }
                },
            );
            ui.add_space(theme::SP_SM);

            if self.compare_cands.is_empty() {
                viewkit::empty_state(
                    ui,
                    icons::views::COMPARE,
                    "No candidates pinned",
                    "Use '+ Add candidate…' above or pin designs from the Designs view.",
                );
                return;
            }

            let pinned: Vec<usize> = self.compare_cands.clone();
            let base_cand = &opt.candidates[pinned[0]];

            // Side-by-side candidate cards
            let n_cols = pinned.len().min(4);
            let avail_w = ui.available_width();
            let gap = theme::SP_SM;
            let draw_card = |ui: &mut egui::Ui, slot: usize, ci: usize, act: &mut Option<DesignSpaceAction>| {
                let c = &opt.candidates[ci];
                let ok = matches!(c.status, EvalStatus::Ok);
                let is_p = opt.pareto_indices.contains(&ci);
                let col = theme::series_line(slot, dark);
                let sub = if slot == 0 {
                    "Baseline reference"
                } else if is_p {
                    "Pareto candidate"
                } else if c.feasible {
                    "Meets criteria"
                } else {
                    "Review constraints"
                };
                viewkit::card(ui, &format!("Candidate #{}", c.id), Some(sub), |ui| {
                    // Accent bar for candidate color identity
                    let (sw_r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().max(40.0), 3.0), egui::Sense::hover());
                    ui.painter().rect_filled(sw_r, CornerRadius::same(1), col);
                    ui.add_space(theme::SP_XS);

                    ui.horizontal_wrapped(|ui| {
                        if let EvalStatus::Failed(err) = &c.status {
                            ui.colored_label(theme::error(dark), RichText::new("Eval error").small().strong())
                                .on_hover_text(err);
                        } else if !ok {
                            ui.colored_label(theme::error(dark), RichText::new("Eval error").small().strong());
                        } else if c.feasible {
                            ui.colored_label(theme::success(dark), RichText::new("Meets criteria").small().strong());
                        } else {
                            ui.colored_label(
                                theme::warn(dark),
                                RichText::new(format!("Viol {}", fmt2(c.max_violation))).small().strong(),
                            );
                        }
                        if is_p {
                            ui.colored_label(theme::accent(dark), RichText::new("Pareto").small().strong());
                        }
                    });
                    if let EvalStatus::Failed(err) = &c.status {
                        ui.add_space(2.0);
                        viewkit::status_banner(ui, viewkit::Severity::Error, err);
                    }
                    ui.add_space(theme::SP_XS);

                    if !opt.obj_names.is_empty() {
                        ui.label(theme::semibold("Objectives").size(11.5).color(theme::ink_secondary(dark)));
                        egui::Grid::new(("ds_cmp_obj", slot, c.id)).num_columns(2).spacing([8.0, 2.0]).show(ui, |ui| {
                            for (k, name) in opt.obj_names.iter().enumerate() {
                                let u = opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
                                ui.label(RichText::new(name).small().color(theme::ink_muted(dark)));
                                if let Some(&v) = c.objectives.get(k) {
                                    let delta_s = if slot > 0
                                        && let Some(&bv) = base_cand.objectives.get(k)
                                        && bv.is_finite()
                                        && v.is_finite()
                                        && bv.abs() > 1e-12
                                    {
                                        let pct = 100.0 * (v - bv) / bv.abs();
                                        format!(" ({pct:+.1}%)")
                                    } else {
                                        String::new()
                                    };
                                    ui.label(
                                        RichText::new(format!("{}{delta_s}", fmt_unit(v, u)))
                                            .small()
                                            .monospace()
                                            .color(theme::ink_primary(dark)),
                                    );
                                } else {
                                    ui.label(RichText::new("–").small().color(theme::ink_muted(dark)));
                                }
                                ui.end_row();
                            }
                        });
                        ui.add_space(theme::SP_XS);
                    }

                    if !opt.var_names.is_empty() {
                        ui.label(theme::semibold("Design variables").size(11.5).color(theme::ink_secondary(dark)));
                        egui::Grid::new(("ds_cmp_var", slot, c.id)).num_columns(2).spacing([8.0, 2.0]).show(ui, |ui| {
                            for (j, name) in opt.var_names.iter().enumerate() {
                                let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
                                ui.label(RichText::new(name).small().color(theme::ink_muted(dark)));
                                let txt = c.params.get(j).map(|&v| fmt_unit(v, u)).unwrap_or_else(|| "–".into());
                                ui.label(RichText::new(txt).small().monospace().color(theme::ink_primary(dark)));
                                ui.end_row();
                            }
                        });
                        ui.add_space(theme::SP_XS);
                    }

                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("Apply").on_hover_text("Apply variables to model").clicked() {
                            *act = Some(DesignSpaceAction::ApplyToModel { case: opt.case, cand: ci });
                        }
                        if ui.small_button("Add case").on_hover_text("Add as a new case").clicked() {
                            *act = Some(DesignSpaceAction::AddAsCase { case: opt.case, cand: ci });
                        }
                        if ui.small_button("Inspect 3D").on_hover_text("Run full 3D/CFD verification").clicked() {
                            *act = Some(DesignSpaceAction::InspectFull { case: opt.case, cand: ci });
                        }
                    });
                });
            };

            if avail_w >= 560.0 && n_cols > 1 {
                let col_w = ((avail_w - gap * (n_cols - 1) as f32) / n_cols as f32).max(200.0);
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for (slot, &ci) in pinned.iter().take(4).enumerate() {
                        ui.allocate_ui_with_layout(Vec2::new(col_w, 10.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                            draw_card(ui, slot, ci, &mut action);
                        });
                    }
                });
            } else {
                for (slot, &ci) in pinned.iter().take(4).enumerate() {
                    draw_card(ui, slot, ci, &mut action);
                    ui.add_space(theme::SP_SM);
                }
            }

            // Normalized objective profile comparison bar chart
            if !opt.obj_names.is_empty() && pinned.len() >= 2 {
                ui.add_space(theme::SP_SM);
                viewkit::chart_card(
                    ui,
                    "Normalized objective profile",
                    Some("0 = observed min, 1 = observed max"),
                    |_| {},
                    |ui| {
                        let m = opt.obj_names.len();
                        let ranges: Vec<(f64, f64)> = (0..m)
                            .map(|k| {
                                let mut lo = f64::INFINITY;
                                let mut hi = f64::NEG_INFINITY;
                                for c in &opt.candidates {
                                    if matches!(c.status, EvalStatus::Ok)
                                        && let Some(&v) = c.objectives.get(k)
                                        && v.is_finite()
                                    {
                                        lo = lo.min(v);
                                        hi = hi.max(v);
                                    }
                                }
                                if lo.is_finite() && hi.is_finite() && (hi - lo).abs() > 1e-12 {
                                    (lo, hi)
                                } else {
                                    (0.0, 1.0)
                                }
                            })
                            .collect();
                        let names_x = opt.obj_names.clone();
                        let mut plot = viewkit::with_legend(
                            ui,
                            viewkit::plot(("ds_cmp_profile", opt.case, pinned.len()))
                                .height(220.0)
                                .x_axis_formatter(move |mark, _| {
                                    let idx = mark.value.round();
                                    if (mark.value - idx).abs() < 1e-6 && idx >= 0.0 {
                                        names_x.get(idx as usize).cloned().unwrap_or_default()
                                    } else {
                                        String::new()
                                    }
                                })
                                .x_grid_spacer(move |_| {
                                    (0..m).map(|i| GridMark { value: i as f64, step_size: 1.0 }).collect()
                                }),
                        );
                        if self.reset {
                            plot = plot.reset();
                        }
                        let bw = (0.72 / pinned.len().max(1) as f64).min(0.28);
                        plot.show(ui, |pu| {
                            viewkit::axis_input(pu, [true, true]);
                            for (slot, &ci) in pinned.iter().enumerate() {
                                let c = &opt.candidates[ci];
                                let offset = (slot as f64 - 0.5 * (pinned.len() - 1) as f64) * bw;
                                let col = theme::series_line(slot, dark);
                                let bars: Vec<Bar> = (0..m)
                                    .filter_map(|k| {
                                        let v = *c.objectives.get(k)?;
                                        let (lo, hi) = ranges[k];
                                        let norm = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
                                        Some(Bar::new(k as f64 + offset, norm).width(bw * 0.88).fill(col))
                                    })
                                    .collect();
                                pu.bar_chart(BarChart::new(format!("#{}", c.id), bars));
                            }
                        });
                    },
                );
            }
        });
        action
    }

    fn show_opt_sensitivity(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) {
        let dark = ui.visuals().dark_mode;
        if opt.var_names.is_empty() || opt.obj_names.is_empty() {
            viewkit::empty_state(
                ui,
                icons::views::PARALLEL,
                "No sensitivity data",
                "At least one design variable and one objective are needed to rank parameter correlations.",
            );
            return;
        }
        self.opt_sens_obj = self.opt_sens_obj.min(opt.obj_names.len() - 1);

        egui::ScrollArea::vertical().id_salt("ds_opt_sens_scroll").show(ui, |ui| {
            viewkit::status_banner(
                ui,
                viewkit::Severity::Info,
                "Showing Pearson correlations from optimization evaluations. Run a Monte Carlo study for variance-based Sobol indices.",
            );
            ui.add_space(theme::SP_SM);
            ui.horizontal(|ui| {
                ui.label("Objective:");
                egui::ComboBox::from_id_salt("opt_sens_obj")
                    .selected_text(&opt.obj_names[self.opt_sens_obj])
                    .show_ui(ui, |ui| {
                        for (k, n) in opt.obj_names.iter().enumerate() {
                            ui.selectable_value(&mut self.opt_sens_obj, k, n);
                        }
                    });
            });
            ui.add_space(theme::SP_XS);

            let ok_cands: Vec<&Candidate> = opt
                .candidates
                .iter()
                .filter(|c| matches!(c.status, EvalStatus::Ok) && c.objectives.get(self.opt_sens_obj).is_some_and(|v| v.is_finite()))
                .collect();
            let ys: Vec<f64> = ok_cands.iter().map(|c| c.objectives[self.opt_sens_obj]).collect();
            let mut rows: Vec<(String, f64)> = opt
                .var_names
                .iter()
                .enumerate()
                .map(|(j, name)| {
                    let xs: Vec<f64> = ok_cands.iter().map(|c| c.params.get(j).copied().unwrap_or(f64::NAN)).collect();
                    let r = pearson_r(&xs, &ys);
                    (name.clone(), if r.is_finite() { r } else { 0.0 })
                })
                .collect();
            rows.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));

            viewkit::chart_card(
                ui,
                "Parameter correlation ranking",
                Some(&opt.obj_names[self.opt_sens_obj]),
                |_| {},
                |ui| {
                    let (bg, tc, wall) = viewkit::theme(dark);
                    let row_h = 24.0_f32;
                    let content_h = (rows.len() as f32 * row_h + 36.0).max(160.0);
                    let w = ui.available_width().max(220.0);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, content_h), egui::Sense::hover());
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);
                    painter.rect_stroke(
                        rect,
                        CornerRadius::same(theme::R_SM),
                        Stroke::new(1.0, wall.gamma_multiply(0.3)),
                        StrokeKind::Inside,
                    );
                    let label_w = 128.0_f32.min(w * 0.34);
                    let right_pad = 48.0;
                    let bar_left = rect.left() + label_w;
                    let bar_right = (rect.right() - right_pad).max(bar_left + 20.0);
                    let zero_x = 0.5 * (bar_left + bar_right);
                    let half_span = 0.5 * (bar_right - bar_left);
                    painter.line_segment(
                        [Pos2::new(zero_x, rect.top() + 8.0), Pos2::new(zero_x, rect.bottom() - 22.0)],
                        Stroke::new(1.2, wall.gamma_multiply(0.7)),
                    );
                    let font_min = FontId::proportional(theme::FONT_MIN);
                    painter.text(Pos2::new(bar_left, rect.bottom() - 4.0), Align2::LEFT_BOTTOM, "-1", font_min.clone(), theme::ink_muted(dark));
                    painter.text(Pos2::new(zero_x, rect.bottom() - 4.0), Align2::CENTER_BOTTOM, "0", font_min.clone(), theme::ink_muted(dark));
                    painter.text(Pos2::new(bar_right, rect.bottom() - 4.0), Align2::RIGHT_BOTTOM, "+1", font_min.clone(), theme::ink_muted(dark));
                    let pos_col = theme::series_line(0, dark);
                    let neg_col = theme::series_line(6, dark);
                    for (i, (name, r)) in rows.iter().enumerate() {
                        let yc = rect.top() + 10.0 + (i as f32 + 0.5) * row_h;
                        painter.text(Pos2::new(bar_left - 6.0, yc), Align2::RIGHT_CENTER, name, font_min.clone(), tc);
                        let dx = (r.clamp(-1.0, 1.0) as f32) * half_span;
                        let (x0, x1, col) = if dx >= 0.0 { (zero_x, zero_x + dx, pos_col) } else { (zero_x + dx, zero_x, neg_col) };
                        let bh = (row_h * 0.62).max(10.0);
                        let br = Rect::from_min_max(Pos2::new(x0, yc - 0.5 * bh), Pos2::new(x1.max(x0 + 1.0), yc + 0.5 * bh));
                        painter.rect_filled(br, 2.0, col);
                        painter.text(Pos2::new(bar_right + 4.0, yc), Align2::LEFT_CENTER, format!("{r:+.2}"), font_min.clone(), tc);
                    }
                },
            );
            ui.add_space(theme::SP_SM);
            viewkit::card(ui, "Correlation table", None, |ui| {
                egui::Grid::new("ds_opt_sens_table").spacing([16.0, 4.0]).show(ui, |ui| {
                    ui.label(theme::medium("Design variable").color(theme::ink_secondary(dark)));
                    ui.label(theme::medium("Pearson r").color(theme::ink_secondary(dark)));
                    ui.label(theme::medium("|r| rank").color(theme::ink_secondary(dark)));
                    ui.end_row();
                    for (rank, (name, r)) in rows.iter().enumerate() {
                        ui.label(name);
                        ui.label(RichText::new(format!("{r:+.3}")).monospace());
                        ui.label(RichText::new(format!("#{}", rank + 1)).monospace().color(theme::ink_muted(dark)));
                        ui.end_row();
                    }
                });
            });
        });
    }

    // --------------------------------------------------------------------------------- Pair Matrix

    fn show_pair_matrix(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) {
        let total = opt.var_names.len() + opt.obj_names.len();
        if total == 0 || opt.candidates.is_empty() {
            ui.label(RichText::new("No variables/objectives for pair matrix.").weak());
            return;
        }
        self.pm_axes.retain(|&i| i < total);
        if self.pm_axes.is_empty() {
            self.pm_axes = (0..total.min(5)).collect();
        }
        let axis_name = |i: usize| -> String {
            if i < opt.var_names.len() {
                opt.var_names[i].clone()
            } else {
                opt.obj_names[i - opt.var_names.len()].clone()
            }
        };
        let axis_unit = |i: usize| -> &str {
            if i < opt.var_names.len() {
                opt.var_units.get(i).map(|s| s.as_str()).unwrap_or("")
            } else {
                opt.obj_units.get(i - opt.var_names.len()).map(|s| s.as_str()).unwrap_or("")
            }
        };
        let axis_title = |i: usize| -> String {
            let n = axis_name(i);
            let u = axis_unit(i);
            if u.is_empty() { n } else { format!("{n} [{u}]") }
        };
        let axis_val = |c: &Candidate, i: usize| -> f64 {
            if i < opt.var_names.len() {
                c.params.get(i).copied().unwrap_or(f64::NAN)
            } else {
                c.objectives.get(i - opt.var_names.len()).copied().unwrap_or(f64::NAN)
            }
        };

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Axes (up to 5):").strong());
            for i in 0..total {
                let mut on = self.pm_axes.contains(&i);
                let enabled = on || self.pm_axes.len() < 5;
                if ui.add_enabled(enabled, egui::Checkbox::new(&mut on, axis_name(i))).changed() {
                    if on {
                        self.pm_axes.push(i);
                    } else {
                        self.pm_axes.retain(|&x| x != i);
                    }
                }
            }
        });

        let k = self.pm_axes.len();
        if k == 0 {
            return;
        }
        let ok_cands: Vec<(usize, &Candidate)> =
            opt.candidates.iter().enumerate().filter(|(_, c)| matches!(c.status, EvalStatus::Ok)).collect();
        if ok_cands.is_empty() {
            ui.label(RichText::new("No successful evaluations yet.").weak());
            return;
        }

        let dark = ui.visuals().dark_mode;
        let pareto_col = theme::order_line(dark);
        let feas_col = theme::accent(dark);
        let infeas_col = theme::ink_muted(dark);

        let cell_sz = ((ui.available_width() - 24.0) / k as f32)
            .min((ui.available_height() - 40.0) / k as f32)
            .clamp(110.0, 240.0);

        egui::ScrollArea::both().id_salt("ds_pair_matrix_scroll").show(ui, |ui| {
            egui::Grid::new("ds_pair_grid").spacing([6.0, 6.0]).show(ui, |ui| {
                for row in 0..k {
                    let yi = self.pm_axes[row];
                    for col in 0..k {
                        let xi = self.pm_axes[col];
                        if col > row {
                            ui.allocate_exact_size(Vec2::splat(cell_sz), egui::Sense::hover());
                        } else if col == row {
                            // Diagonal histogram
                            let vals: Vec<f64> =
                                ok_cands.iter().map(|(_, c)| axis_val(c, xi)).filter(|v| v.is_finite()).collect();
                            let mut sorted = vals.clone();
                            sorted.sort_by(|a, b| a.total_cmp(b));
                            let (edges, counts) = omp::opt::mc::build_histogram(&sorted);
                            let bars: Vec<Bar> = counts
                                .iter()
                                .enumerate()
                                .map(|(bi, &cnt)| {
                                    let cx = 0.5 * (edges[bi] + edges[bi + 1]);
                                    let w = (edges[bi + 1] - edges[bi]).max(1e-12) * 0.88;
                                    Bar::new(cx, cnt as f64).width(w).fill(feas_col.gamma_multiply(0.8))
                                })
                                .collect();
                            ui.vertical(|ui| {
                                ui.set_width(cell_sz);
                                ui.label(RichText::new(axis_title(xi)).small().strong());
                                let mut plot = viewkit::plot(("pm_diag", row, col))
                                    .width(cell_sz)
                                    .height((cell_sz - 22.0).max(80.0));
                                if self.reset {
                                    plot = plot.reset();
                                }
                                plot.show(ui, |pu| {
                                    viewkit::axis_input(pu, [true, true]);
                                    pu.bar_chart(BarChart::new("", bars));
                                });
                            });
                        } else {
                            // Lower-triangular scatter + Pearson r
                            let mut xs = Vec::new();
                            let mut ys = Vec::new();
                            let mut pts_feas = Vec::new();
                            let mut pts_par = Vec::new();
                            let mut pts_inf = Vec::new();
                            let mut all_pts = Vec::new();
                            for &(ci, c) in &ok_cands {
                                let x = axis_val(c, xi);
                                let y = axis_val(c, yi);
                                if x.is_finite() && y.is_finite() {
                                    xs.push(x);
                                    ys.push(y);
                                    all_pts.push((ci, [x, y]));
                                    if !c.feasible {
                                        pts_inf.push([x, y]);
                                    } else if opt.pareto_indices.contains(&ci) {
                                        pts_par.push([x, y]);
                                    } else {
                                        pts_feas.push([x, y]);
                                    }
                                }
                            }
                            let r = pearson_r(&xs, &ys);
                            ui.vertical(|ui| {
                                ui.set_width(cell_sz);
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!("{} vs {}", axis_title(yi), axis_title(xi))).small(),
                                    );
                                    ui.colored_label(
                                        if r.abs() > 0.7 { pareto_col } else { ui.visuals().weak_text_color() },
                                        RichText::new(format!("r={r:.2}")).small().strong(),
                                    );
                                });
                                let mut plot = viewkit::plot(("pm_cell", row, col))
                                    .width(cell_sz)
                                    .height((cell_sz - 24.0).max(80.0));
                                if self.reset {
                                    plot = plot.reset();
                                }
                                let resp = plot.show(ui, |pu| {
                                    viewkit::axis_input(pu, [true, true]);
                                    if !pts_inf.is_empty() {
                                        pu.points(
                                            Points::new("Infeasible", pts_inf)
                                                .shape(MarkerShape::Cross)
                                                .radius(2.8)
                                                .color(infeas_col),
                                        );
                                    }
                                    if !pts_feas.is_empty() {
                                        pu.points(Points::new("Feasible", pts_feas).radius(3.0).color(feas_col));
                                    }
                                    if !pts_par.is_empty() {
                                        pu.points(
                                            Points::new("Pareto", pts_par)
                                                .shape(MarkerShape::Diamond)
                                                .radius(4.5)
                                                .color(pareto_col),
                                        );
                                    }
                                });
                                let frame = *resp.transform.frame();
                                if let Some(p) = resp.response.hover_pos().filter(|p| frame.contains(*p))
                                    && let Some((ci, _)) = all_pts
                                        .iter()
                                        .map(|(ci, pt)| {
                                            (
                                                *ci,
                                                resp.transform
                                                    .position_from_point(&PlotPoint::new(pt[0], pt[1]))
                                                    .distance(p),
                                            )
                                        })
                                        .filter(|(_, d)| *d <= 12.0)
                                        .min_by(|a, b| a.1.total_cmp(&b.1))
                                {
                                    if resp.response.clicked() {
                                        self.selected_cand = Some(ci);
                                    }
                                    if let Some(c) = opt.candidates.get(ci) {
                                        let txt = format_candidate_tooltip(ui.ctx(), opt, ci, c);
                                        viewkit::tip(
                                            &ui.painter_at(frame.expand(200.0)),
                                            ui.ctx().content_rect(),
                                            p,
                                            &txt,
                                            dark,
                                        );
                                    }
                                }
                            });
                        }
                    }
                    ui.end_row();
                }
            });
        });
    }

    // --------------------------------------------------------------------------------- Sensitivity

    fn show_sensitivity(&mut self, ui: &mut egui::Ui, mc: &MonteCarloResult) {
        if mc.stats.is_empty() {
            ui.label(RichText::new("No MC output KPIs to compute sensitivities.").weak());
            return;
        }
        self.mc_kpi = self.mc_kpi.min(mc.stats.len() - 1);
        ui.horizontal(|ui| {
            ui.label("Output KPI:");
            egui::ComboBox::from_id_salt("sens_kpi").selected_text(&mc.stats[self.mc_kpi].name).show_ui(ui, |ui| {
                for (i, s) in mc.stats.iter().enumerate() {
                    ui.selectable_value(&mut self.mc_kpi, i, &s.name);
                }
            });
        });
        let stat = &mc.stats[self.mc_kpi];
        if stat.sensitivities.is_empty() {
            ui.label(RichText::new("No sensitivity indices recorded for this KPI.").weak());
            return;
        }

        let dark = ui.visuals().dark_mode;
        let has_sobol = stat.sensitivities.iter().any(|s| s.sobol_first.abs() > 1e-9 || s.sobol_total.abs() > 1e-9);
        let narrow = ui.available_width() < 780.0;
        let plot_h = if narrow { 240.0 } else { (ui.available_height() - 210.0).clamp(220.0, 360.0) };

        egui::ScrollArea::vertical().id_salt("ds_sens_scroll").show(ui, |ui| {
            let draw_sobol = |ui: &mut egui::Ui, w: f32| {
                ui.vertical(|ui| {
                    ui.set_width(w);
                    ui.label(RichText::new("Sobol Indices (First-Order S_i vs Total-Effect S_Ti)").strong());
                    if !has_sobol {
                        ui.label(
                            RichText::new("Sobol indices not computed (enable 'Compute Sobol' in MC settings).")
                                .small()
                                .weak(),
                        );
                    }
                    let names: Vec<String> = stat.sensitivities.iter().map(|s| s.var_name.clone()).collect();
                    let n = names.len();
                    let mut bars_s1 = Vec::with_capacity(n);
                    let mut bars_st = Vec::with_capacity(n);
                    for (i, s) in stat.sensitivities.iter().enumerate() {
                        bars_s1.push(
                            Bar::new(i as f64 - 0.18, s.sobol_first)
                                .width(0.32)
                                .name(format!("{} (S_i)", s.var_name))
                                .fill(theme::accent(dark)),
                        );
                        bars_st.push(
                            Bar::new(i as f64 + 0.18, s.sobol_total)
                                .width(0.32)
                                .name(format!("{} (S_Ti)", s.var_name))
                                .fill(theme::series_line(1, dark)),
                        );
                    }
                    let names_x = names.clone();
                    let mut plot = viewkit::with_legend(
                        ui,
                        viewkit::plot(("ds_sobol", mc.case, self.mc_kpi))
                            .width(w)
                            .height(plot_h)
                            .x_axis_formatter(move |m, _| {
                                let idx = m.value.round();
                                if (m.value - idx).abs() < 1e-6 && idx >= 0.0 {
                                    names_x.get(idx as usize).cloned().unwrap_or_default()
                                } else {
                                    String::new()
                                }
                            })
                            .x_grid_spacer(move |_| {
                                (0..n).map(|i| GridMark { value: i as f64, step_size: 1.0 }).collect()
                            }),
                    );
                    if self.reset {
                        plot = plot.reset();
                    }
                    plot.show(ui, |pu| {
                        viewkit::axis_input(pu, [true, true]);
                        pu.bar_chart(BarChart::new("First-order S_i", bars_s1));
                        pu.bar_chart(BarChart::new("Total-effect S_Ti", bars_st));
                    });
                });
            };

            let draw_tornado = |ui: &mut egui::Ui, w: f32| {
                ui.vertical(|ui| {
                    ui.set_width(w);
                    ui.label(RichText::new("Signed PRCC Tornado Chart").strong());
                    let mut sorted = stat.sensitivities.clone();
                    sorted.sort_by(|a, b| b.prcc.abs().total_cmp(&a.prcc.abs()));
                    let (bg, tc, wall) = viewkit::theme(dark);
                    let row_h = 24.0_f32;
                    let content_h = (sorted.len() as f32 * row_h + 36.0).max(plot_h);
                    egui::ScrollArea::vertical().id_salt(("ds_prcc_scroll", self.mc_kpi)).max_height(plot_h).show(
                        ui,
                        |ui| {
                            let inner_w = ui.available_width().min(w).max(160.0);
                            let (rect, _) = ui.allocate_exact_size(Vec2::new(inner_w, content_h), egui::Sense::hover());
                            let painter = ui.painter_at(rect);
                            painter.rect_filled(rect, CornerRadius::same(theme::R_SM), bg);
                            painter.rect_stroke(
                                rect,
                                CornerRadius::same(theme::R_SM),
                                Stroke::new(1.0, wall.gamma_multiply(0.3)),
                                StrokeKind::Inside,
                            );

                            let label_w = 114.0_f32.min(inner_w * 0.34);
                            let right_pad = 48.0;
                            let bar_left = rect.left() + label_w;
                            let bar_right = (rect.right() - right_pad).max(bar_left + 20.0);
                            let zero_x = 0.5 * (bar_left + bar_right);
                            let half_span = 0.5 * (bar_right - bar_left);

                            painter.line_segment(
                                [Pos2::new(zero_x, rect.top() + 8.0), Pos2::new(zero_x, rect.bottom() - 22.0)],
                                Stroke::new(1.2, wall.gamma_multiply(0.7)),
                            );
                            let font_min = FontId::proportional(theme::FONT_MIN);
                            painter.text(
                                Pos2::new(bar_left, rect.bottom() - 4.0),
                                Align2::LEFT_BOTTOM,
                                "-1",
                                font_min.clone(),
                                tc.gamma_multiply(0.75),
                            );
                            painter.text(
                                Pos2::new(zero_x, rect.bottom() - 4.0),
                                Align2::CENTER_BOTTOM,
                                "0",
                                font_min.clone(),
                                tc.gamma_multiply(0.75),
                            );
                            painter.text(
                                Pos2::new(bar_right, rect.bottom() - 4.0),
                                Align2::RIGHT_BOTTOM,
                                "+1",
                                font_min.clone(),
                                tc.gamma_multiply(0.75),
                            );

                            let lbl_clip = painter.with_clip_rect(Rect::from_min_max(
                                Pos2::new(rect.left() + 4.0, rect.top()),
                                Pos2::new(bar_left - 4.0, rect.bottom() - 20.0),
                            ));
                            let pos_col = theme::series_line(0, dark);
                            let neg_col = theme::series_line(6, dark);
                            for (i, s) in sorted.iter().enumerate() {
                                let yc = rect.top() + 10.0 + (i as f32 + 0.5) * row_h;
                                lbl_clip.text(
                                    Pos2::new(bar_left - 6.0, yc),
                                    Align2::RIGHT_CENTER,
                                    &s.var_name,
                                    font_min.clone(),
                                    tc,
                                );
                                let dx = (s.prcc.clamp(-1.0, 1.0) as f32) * half_span;
                                let (x0, x1, col) = if dx >= 0.0 {
                                    (zero_x, zero_x + dx, pos_col)
                                } else {
                                    (zero_x + dx, zero_x, neg_col)
                                };
                                let bh = (row_h * 0.62).max(10.0);
                                let br = Rect::from_min_max(
                                    Pos2::new(x0, yc - 0.5 * bh),
                                    Pos2::new(x1.max(x0 + 1.0), yc + 0.5 * bh),
                                );
                                painter.rect_filled(br, 2.0, col);
                                painter.text(
                                    Pos2::new(bar_right + 4.0, yc),
                                    Align2::LEFT_CENTER,
                                    format!("{:+.2}", s.prcc),
                                    font_min.clone(),
                                    tc,
                                );
                            }
                        },
                    );
                });
            };

            if narrow {
                let w = ui.available_width();
                draw_sobol(ui, w);
                ui.add_space(10.0);
                draw_tornado(ui, w);
            } else {
                let w = ((ui.available_width() - 16.0) * 0.5).max(260.0);
                ui.horizontal_top(|ui| {
                    draw_sobol(ui, w);
                    ui.add_space(12.0);
                    draw_tornado(ui, w);
                });
            }

            ui.add_space(10.0);
            viewkit::card(ui, "Sensitivity indices", None, |ui| {
                egui::Grid::new("ds_sens_table").spacing([14.0, 4.0]).show(ui, |ui| {
                    ui.label(theme::medium("Variable").color(theme::ink_secondary(dark)));
                    ui.label(theme::medium("Sobol S_i").color(theme::ink_secondary(dark)));
                    ui.label(theme::medium("Sobol S_Ti").color(theme::ink_secondary(dark)));
                    ui.label(theme::medium("Pearson r").color(theme::ink_secondary(dark)));
                    ui.label(theme::medium("Spearman ρ").color(theme::ink_secondary(dark)));
                    ui.label(theme::medium("PRCC").color(theme::ink_secondary(dark)));
                    ui.end_row();
                    for s in &stat.sensitivities {
                        ui.label(&s.var_name);
                        ui.label(RichText::new(format!("{:.3}", s.sobol_first)).monospace());
                        ui.label(RichText::new(format!("{:.3}", s.sobol_total)).monospace());
                        ui.label(RichText::new(format!("{:+.3}", s.pearson_r)).monospace());
                        ui.label(RichText::new(format!("{:+.3}", s.spearman_rho)).monospace());
                        ui.label(RichText::new(format!("{:+.3}", s.prcc)).monospace());
                        ui.end_row();
                    }
                });
            });
        });
    }

    // ---------------------------------------------------------------------------- Response Surface

    fn ensure_gp_cache(&mut self, opt: &OptimizationResult) {
        let d = opt.var_names.len();
        if d == 0 || opt.obj_names.is_empty() {
            self.gp_cache = None;
            return;
        }
        self.rs_obj = self.rs_obj.min(opt.obj_names.len() - 1);
        let ptr = opt as *const OptimizationResult as usize;
        let n_cands = opt.candidates.len();
        if let Some(c) = &self.gp_cache
            && c.opt_ptr == ptr
            && c.n_cands == n_cands
            && c.obj_idx == self.rs_obj
        {
            return;
        }

        let pts: Vec<&Candidate> = opt
            .candidates
            .iter()
            .filter(|c| {
                matches!(c.status, EvalStatus::Ok)
                    && c.params.len() == d
                    && c.objectives.get(self.rs_obj).is_some_and(|v| v.is_finite())
            })
            .collect();

        if pts.len() < 3 {
            self.gp_cache = Some(GpCache {
                opt_ptr: ptr,
                n_cands,
                obj_idx: self.rs_obj,
                gp: Err(format!("GP response surface needs at least 3 evaluated points (got {})", pts.len())),
                lo: vec![0.0; d],
                hi: vec![1.0; d],
                subsampled_from: None,
                grid_key: None,
                grid_mean: Vec::new(),
            });
            return;
        }

        let mut lo = vec![f64::INFINITY; d];
        let mut hi = vec![f64::NEG_INFINITY; d];
        for c in &pts {
            for j in 0..d {
                lo[j] = lo[j].min(c.params[j]);
                hi[j] = hi[j].max(c.params[j]);
            }
        }
        for j in 0..d {
            if !lo[j].is_finite() || (hi[j] - lo[j]).abs() <= 1e-12 {
                lo[j] = if lo[j].is_finite() { lo[j] - 0.5 } else { 0.0 };
                hi[j] = lo[j] + 1.0;
            }
        }
        const MAX_GP_PTS: usize = 150;
        let subsampled_from = (pts.len() > MAX_GP_PTS).then_some(pts.len());
        let fit_pts: Vec<&Candidate> = if pts.len() > MAX_GP_PTS {
            (0..MAX_GP_PTS).map(|i| pts[i * (pts.len() - 1) / (MAX_GP_PTS - 1)]).collect()
        } else {
            pts
        };
        let x_norm: Vec<Vec<f64>> = fit_pts
            .iter()
            .map(|c| (0..d).map(|j| ((c.params[j] - lo[j]) / (hi[j] - lo[j])).clamp(0.0, 1.0)).collect())
            .collect();
        let y: Vec<f64> = fit_pts.iter().map(|c| c.objectives[self.rs_obj]).collect();
        let gp = GaussianProcess::fit(&x_norm, &y, MeanKind::Universal, 3, 42);
        self.gp_cache = Some(GpCache {
            opt_ptr: ptr,
            n_cands,
            obj_idx: self.rs_obj,
            gp,
            lo,
            hi,
            subsampled_from,
            grid_key: None,
            grid_mean: Vec::new(),
        });
    }

    fn show_response_surface(&mut self, ui: &mut egui::Ui, opt: &OptimizationResult) {
        let d = opt.var_names.len();
        if d == 0 || opt.obj_names.is_empty() {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "Response surface unavailable",
                "At least 1 design variable and 1 objective are required.",
            );
            return;
        }
        self.rs_obj = self.rs_obj.min(opt.obj_names.len() - 1);
        self.rs_x_var = self.rs_x_var.min(d - 1);
        if d >= 2 {
            if self.rs_y_var >= d || self.rs_y_var == self.rs_x_var {
                self.rs_y_var = (self.rs_x_var + 1) % d;
            }
        } else {
            self.rs_2d = false;
        }
        if self.rs_fixed.len() != d {
            self.init_rs_fixed(opt);
        }

        egui::ScrollArea::vertical().id_salt("ds_rs_outer_scroll").auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Objective:");
                egui::ComboBox::from_id_salt("rs_obj").selected_text(&opt.obj_names[self.rs_obj]).show_ui(ui, |ui| {
                    for (k, n) in opt.obj_names.iter().enumerate() {
                        ui.selectable_value(&mut self.rs_obj, k, n);
                    }
                });
                if d >= 2 {
                    ui.selectable_value(&mut self.rs_2d, false, "1D Slice");
                    ui.selectable_value(&mut self.rs_2d, true, "2D Contour");
                }
                ui.label("X:");
                egui::ComboBox::from_id_salt("rs_xv").selected_text(&opt.var_names[self.rs_x_var]).show_ui(ui, |ui| {
                    for (j, n) in opt.var_names.iter().enumerate() {
                        ui.selectable_value(&mut self.rs_x_var, j, n);
                    }
                });
                if self.rs_2d && d >= 2 {
                    ui.label("Y:");
                    egui::ComboBox::from_id_salt("rs_yv").selected_text(&opt.var_names[self.rs_y_var]).show_ui(
                        ui,
                        |ui| {
                            for (j, n) in opt.var_names.iter().enumerate() {
                                if j != self.rs_x_var {
                                    ui.selectable_value(&mut self.rs_y_var, j, n);
                                }
                            }
                        },
                    );
                }
            });

            self.ensure_gp_cache(opt);
            let rs_obj = self.rs_obj;
            let rs_x = self.rs_x_var;
            let rs_y = self.rs_y_var;
            let rs_2d = self.rs_2d;
            let selected_cand = self.selected_cand;
            let Some(cache) = &mut self.gp_cache else { return };
            let subsampled_from = cache.subsampled_from;
            let (gp, lo, hi) = match &cache.gp {
                Ok(g) => (g, &cache.lo, &cache.hi),
                Err(e) => {
                    viewkit::status_banner(ui, viewkit::Severity::Warn, e);
                    return;
                }
            };

            // Collapsible Fixed variable sliders (auto-collapsed when > 3 variables so plot stays tall)
            let fixed_indices: Vec<usize> = (0..d).filter(|&j| j != rs_x && (!rs_2d || j != rs_y)).collect();
            if !fixed_indices.is_empty() {
                egui::CollapsingHeader::new(
                    RichText::new(format!("Fixed Variables ({})", fixed_indices.len())).small().strong(),
                )
                .id_salt("ds_rs_fixed_vars")
                .default_open(fixed_indices.len() <= 3)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for j in fixed_indices {
                            let mut v = self.rs_fixed[j].clamp(lo[j], hi[j]);
                            let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
                            let lbl = if u.is_empty() {
                                opt.var_names[j].clone()
                            } else {
                                format!("{} [{}]", opt.var_names[j], u)
                            };
                            if ui.add(egui::Slider::new(&mut v, lo[j]..=hi[j]).text(lbl)).changed() {
                                self.rs_fixed[j] = v;
                            }
                        }
                    });
                });
            }
            let rs_fixed = self.rs_fixed.clone();

            let dark = ui.visuals().dark_mode;
            let obj_name = &opt.obj_names[rs_obj];
            let obj_unit = opt.obj_units.get(rs_obj).map(|s| s.as_str()).unwrap_or("");
            let x_name = &opt.var_names[rs_x];
            let x_unit = opt.var_units.get(rs_x).map(|s| s.as_str()).unwrap_or("");

            let gp_note = match subsampled_from {
                Some(total) => format!(
                    "GP Matérn-5/2 ARD (fitted on 150 of {total} points) · LOO Q² = {:.3} · NRMSE = {:.4}",
                    gp.q2_loo, gp.nrmse_loo
                ),
                None => format!("GP Matérn-5/2 ARD · LOO Q² = {:.3} · NRMSE = {:.4}", gp.q2_loo, gp.nrmse_loo),
            };
            ui.label(RichText::new(gp_note).small().weak());

            let base_norm: Vec<f64> =
                (0..d).map(|j| ((rs_fixed[j] - lo[j]) / (hi[j] - lo[j])).clamp(0.0, 1.0)).collect();
            let h = ui.available_height().max(260.0);

            if !rs_2d {
                let xs = viewkit::UnitSel::get(ui.ctx(), x_unit);
                let ys = viewkit::UnitSel::get(ui.ctx(), obj_unit);
                let n = 100usize;
                let mut mean_pts = Vec::with_capacity(n);
                let mut hi_pts = Vec::with_capacity(n);
                let mut lo_pts = Vec::with_capacity(n);
                let mut q = base_norm.clone();
                for i in 0..n {
                    let t = i as f64 / (n - 1) as f64;
                    q[rs_x] = t;
                    let (mu, std) = gp.predict(&q);
                    let x = xs.v(lo[rs_x] + t * (hi[rs_x] - lo[rs_x]));
                    mean_pts.push([x, ys.v(mu)]);
                    hi_pts.push([x, ys.v(mu + 2.0 * std)]);
                    lo_pts.push([x, ys.v(mu - 2.0 * std)]);
                }
                let obs_feas: Vec<[f64; 2]> = opt
                    .candidates
                    .iter()
                    .filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible)
                    .filter_map(|c| {
                        let x = *c.params.get(rs_x)?;
                        let y = *c.objectives.get(rs_obj)?;
                        (x.is_finite() && y.is_finite()).then_some([xs.v(x), ys.v(y)])
                    })
                    .collect();
                let obs_inf: Vec<[f64; 2]> = opt
                    .candidates
                    .iter()
                    .filter(|c| matches!(c.status, EvalStatus::Ok) && !c.feasible)
                    .filter_map(|c| {
                        let x = *c.params.get(rs_x)?;
                        let y = *c.objectives.get(rs_obj)?;
                        (x.is_finite() && y.is_finite()).then_some([xs.v(x), ys.v(y)])
                    })
                    .collect();

                let col = theme::accent(dark);
                let band_col = col.gamma_multiply(0.14);
                let mut plot = viewkit::with_legend(
                    ui,
                    viewkit::plot(("rs_1d", opt.case, rs_obj, rs_x, &xs.shown, &ys.shown)).height(h),
                );
                if self.reset {
                    plot = plot.reset();
                }
                let resp = plot.show(ui, |pu| {
                    let mut hv = viewkit::Hover::begin(pu, None);
                    for w in 0..(n - 1) {
                        let poly = vec![hi_pts[w], hi_pts[w + 1], lo_pts[w + 1], lo_pts[w]];
                        pu.polygon(
                            Polygon::new("", PlotPoints::from(poly))
                                .fill_color(band_col)
                                .stroke(Stroke::NONE)
                                .allow_hover(false),
                        );
                    }
                    pu.line(
                        Line::new("μ ± 2σ", hi_pts)
                            .color(col.gamma_multiply(0.45))
                            .width(1.0)
                            .style(LineStyle::dashed_dense())
                            .allow_hover(false),
                    );
                    pu.line(
                        Line::new("", lo_pts)
                            .color(col.gamma_multiply(0.45))
                            .width(1.0)
                            .style(LineStyle::dashed_dense())
                            .allow_hover(false),
                    );
                    hv.line(pu, "GP mean μ", col, 2.2, LineStyle::Solid, &ys.shown, mean_pts);
                    if !obs_feas.is_empty() {
                        pu.points(
                            Points::new("Observed (feasible)", obs_feas).radius(4.0).color(theme::order_line(dark)),
                        );
                    }
                    if !obs_inf.is_empty() {
                        pu.points(
                            Points::new("Observed (infeasible)", obs_inf)
                                .shape(MarkerShape::Cross)
                                .radius(3.8)
                                .color(theme::ink_muted(dark)),
                        );
                    }
                    hv
                });
                resp.inner.paint(ui, &resp.transform, x_name, &xs.shown);
                viewkit::axis_chips(
                    ui,
                    &resp.response,
                    &resp.transform,
                    Some((x_name, x_unit)),
                    Some((obj_name, obj_unit)),
                );
            } else {
                // 2D Contour heatmap
                let y_name = &opt.var_names[rs_y];
                let y_unit = opt.var_units.get(rs_y).map(|s| s.as_str()).unwrap_or("");
                let xs = viewkit::UnitSel::get(ui.ctx(), x_unit);
                let ys = viewkit::UnitSel::get(ui.ctx(), y_unit);
                let zs = viewkit::UnitSel::get(ui.ctx(), obj_unit);
                let fixed_bits: Vec<u64> = rs_fixed.iter().map(|v| v.to_bits()).collect();
                let gkey = (rs_x, rs_y, fixed_bits);
                let gn = 28usize;
                if cache.grid_key.as_ref() != Some(&gkey) {
                    let mut gm = Vec::with_capacity(gn * gn);
                    let mut q = base_norm.clone();
                    for iy in 0..gn {
                        let ty = (iy as f64 + 0.5) / gn as f64;
                        q[rs_y] = ty;
                        for ix in 0..gn {
                            let tx = (ix as f64 + 0.5) / gn as f64;
                            q[rs_x] = tx;
                            let (m, _) = gp.predict(&q);
                            gm.push(m);
                        }
                    }
                    cache.grid_mean = gm;
                    cache.grid_key = Some(gkey);
                }

                let z_min_nat = cache.grid_mean.iter().copied().fold(f64::INFINITY, f64::min);
                let z_max_nat = cache.grid_mean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z_min = zs.v(z_min_nat);
                let z_max = zs.v(z_max_nat);

                let obs_feas: Vec<[f64; 2]> = opt
                    .candidates
                    .iter()
                    .filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible)
                    .filter_map(|c| Some([xs.v(*c.params.get(rs_x)?), ys.v(*c.params.get(rs_y)?)]))
                    .collect();
                let corners = vec![[xs.v(lo[rs_x]), ys.v(lo[rs_y])], [xs.v(hi[rs_x]), ys.v(hi[rs_y])]];

                let mut plot = viewkit::plot(("rs_2d", opt.case, rs_obj, rs_x, rs_y, &xs.shown, &ys.shown)).height(h);
                if self.reset {
                    plot = plot.reset();
                }
                let resp = plot.show(ui, |pu| {
                    viewkit::axis_input(pu, [true, true]);
                    pu.points(Points::new("", corners).radius(0.1).color(Color32::TRANSPARENT));
                    if !obs_feas.is_empty() {
                        pu.points(Points::new("Evaluated", obs_feas.clone()).radius(3.5).color(theme::accent(dark)));
                    }
                });

                let frame = *resp.transform.frame();
                let painter = ui.painter_at(frame);
                let dx = (hi[rs_x] - lo[rs_x]) / gn as f64;
                let dy = (hi[rs_y] - lo[rs_y]) / gn as f64;
                let span = (z_max - z_min).max(1e-12);
                for iy in 0..gn {
                    let y0 = ys.v(lo[rs_y] + iy as f64 * dy);
                    let y1 = ys.v(lo[rs_y] + (iy + 1) as f64 * dy);
                    for ix in 0..gn {
                        let x0 = xs.v(lo[rs_x] + ix as f64 * dx);
                        let x1 = xs.v(lo[rs_x] + (ix + 1) as f64 * dx);
                        let v = zs.v(cache.grid_mean[iy * gn + ix]);
                        let t = ((v - z_min) / span).clamp(0.0, 1.0) as f32;
                        let p0 = resp.transform.position_from_point(&PlotPoint::new(x0, y1));
                        let p1 = resp.transform.position_from_point(&PlotPoint::new(x1, y0));
                        let cell = Rect::from_min_max(
                            Pos2::new(p0.x.min(p1.x), p0.y.min(p1.y)),
                            Pos2::new(p0.x.max(p1.x) + 0.8, p0.y.max(p1.y) + 0.8),
                        );
                        painter.rect_filled(cell, 0.0, colormap(t).gamma_multiply(0.82));
                    }
                }
                // Re-draw observed points crisp on top of heatmap
                for (ci, c) in opt.candidates.iter().enumerate() {
                    if !matches!(c.status, EvalStatus::Ok) {
                        continue;
                    }
                    if let (Some(&x), Some(&y)) = (c.params.get(rs_x), c.params.get(rs_y)) {
                        let s = resp.transform.position_from_point(&PlotPoint::new(xs.v(x), ys.v(y)));
                        let is_sel = selected_cand == Some(ci);
                        painter.circle_filled(
                            s,
                            if is_sel { 5.5 } else { 3.5 },
                            if c.feasible { theme::panel_fill(false) } else { theme::ink_muted(dark) },
                        );
                        painter.circle_stroke(
                            s,
                            if is_sel { 6.5 } else { 3.5 },
                            Stroke::new(
                                if is_sel { 2.0 } else { 1.0 },
                                if is_sel { theme::error(dark) } else { theme::vp_edge(dark) },
                            ),
                        );
                    }
                }
                let (_, tc, _) = viewkit::theme(dark);
                let lbl = if zs.shown.is_empty() { obj_name.clone() } else { format!("{obj_name} [{}]", zs.shown) };
                viewkit::legend(&painter, frame, &lbl, z_min as f32, z_max as f32, tc, &|v| {
                    let t = ((v as f64 - z_min) / span).clamp(0.0, 1.0) as f32;
                    colormap(t)
                });

                if let Some(ptr) = resp.response.hover_pos().filter(|p| frame.contains(*p)) {
                    let pt = resp.transform.value_from_position(ptr);
                    let x_nat = if xs.a.abs() > 1e-30 { (pt.x - xs.b) / xs.a } else { pt.x };
                    let y_nat = if ys.a.abs() > 1e-30 { (pt.y - ys.b) / ys.a } else { pt.y };
                    let tx = ((x_nat - lo[rs_x]) / (hi[rs_x] - lo[rs_x])).clamp(0.0, 1.0);
                    let ty = ((y_nat - lo[rs_y]) / (hi[rs_y] - lo[rs_y])).clamp(0.0, 1.0);
                    let mut q = base_norm;
                    q[rs_x] = tx;
                    q[rs_y] = ty;
                    let (m, s) = gp.predict(&q);
                    let mut txt = format!(
                        "{x_name} = {}\n{y_name} = {}\nGP {obj_name} (height): {} ± {}",
                        fmt_unit(pt.x, &xs.shown),
                        fmt_unit(pt.y, &ys.shown),
                        fmt_unit(zs.v(m), &zs.shown),
                        fmt2(s * zs.a.abs()),
                    );
                    // If hovering near an evaluated candidate marker, include its exact evaluated details
                    let mut near_cand: Option<(usize, f32)> = None;
                    for (ci, c) in opt.candidates.iter().enumerate() {
                        if !matches!(c.status, EvalStatus::Ok) {
                            continue;
                        }
                        if let (Some(&cx), Some(&cy)) = (c.params.get(rs_x), c.params.get(rs_y)) {
                            let sp = resp.transform.position_from_point(&PlotPoint::new(xs.v(cx), ys.v(cy)));
                            let d = sp.distance(ptr);
                            if d <= 10.0 && near_cand.is_none_or(|(_, bd)| d < bd) {
                                near_cand = Some((ci, d));
                            }
                        }
                    }
                    if let Some((ci, _)) = near_cand
                        && let Some(c) = opt.candidates.get(ci)
                    {
                        let feas = if c.feasible { "feasible" } else { "infeasible" };
                        if let Some(&ov) = c.objectives.get(rs_obj) {
                            txt.push_str(&format!(
                                "\nCandidate #{} ({feas}): {}",
                                ci + 1,
                                fmt_unit(zs.v(ov), &zs.shown)
                            ));
                        } else {
                            txt.push_str(&format!("\nCandidate #{} ({feas})", ci + 1));
                        }
                    }
                    viewkit::tip(&ui.painter_at(frame.expand(200.0)), ui.ctx().content_rect(), ptr, &txt, dark);
                }

                viewkit::axis_chips(
                    ui,
                    &resp.response,
                    &resp.transform,
                    Some((x_name, x_unit)),
                    Some((y_name, y_unit)),
                );
            }
        });
    }

    // --------------------------------------------------------------------------------- Monte Carlo

    fn show_mc_comparison_table(&mut self, ui: &mut egui::Ui, mc_results: &[Arc<MonteCarloResult>]) {
        let dark = ui.visuals().dark_mode;
        let mut kpi_cols: Vec<(String, String)> = Vec::new();
        for mc in mc_results {
            for s in &mc.stats {
                if !kpi_cols.iter().any(|(n, _)| n == &s.name) {
                    kpi_cols.push((s.name.clone(), s.unit.clone()));
                }
            }
        }
        let kpi_sels: Vec<viewkit::UnitSel> =
            kpi_cols.iter().map(|(_, u)| viewkit::UnitSel::get(ui.ctx(), u)).collect();
        let best_pf_ci = mc_results
            .iter()
            .enumerate()
            .filter(|(_, m)| m.pf.is_finite())
            .min_by(|(_, a), (_, b)| a.pf.total_cmp(&b.pf))
            .map(|(i, _)| i);

        let mut pick_mc: Option<usize> = None;
        egui::CollapsingHeader::new(
            RichText::new(format!("Multi-Case Monte Carlo Summary ({} cases)", mc_results.len())).strong(),
        )
        .id_salt("ds_mc_cmp_hdr")
        .default_open(true)
        .show(ui, |ui| {
            egui::ScrollArea::horizontal().id_salt("ds_mc_cmp_scroll").show(ui, |ui| {
                egui::Grid::new("ds_mc_cmp_grid").spacing([12.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("Case").strong());
                    ui.label(RichText::new("Samples").strong());
                    ui.label(RichText::new("Pf").strong());
                    ui.label(RichText::new("Reliability β").strong());
                    for (ki, (name, _)) in kpi_cols.iter().enumerate() {
                        let shown_u = &kpi_sels[ki].shown;
                        let hdr = if shown_u.is_empty() {
                            format!("{name} (mean ± σ)")
                        } else {
                            format!("{name} [{shown_u}]")
                        };
                        ui.label(RichText::new(hdr).strong());
                    }
                    ui.label(RichText::new("Wall time").strong());
                    ui.label("");
                    ui.end_row();

                    for (i, mc) in mc_results.iter().enumerate() {
                        let col = theme::series_line(i, dark);
                        let lbl = mc_case_label(mc);
                        let is_active = self.mc_case_sel == mc.case;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("●").color(col));
                            if ui.selectable_label(is_active, RichText::new(lbl).strong()).clicked() && !is_active {
                                pick_mc = Some(mc.case);
                            }
                        });
                        ui.label(RichText::new(format!("{} ({} feas)", mc.samples_x.len(), mc.n_feasible)).monospace());
                        let pf_txt = viewkit::fmt_pct(mc.pf * 100.0);
                        if best_pf_ci == Some(i) {
                            ui.colored_label(theme::success(dark), RichText::new(pf_txt).monospace().strong())
                                .on_hover_text("Lowest failure probability across cases");
                        } else {
                            ui.label(RichText::new(pf_txt).monospace());
                        }
                        ui.label(RichText::new(fmt2(mc.reliability_beta)).monospace());
                        for (ki, (name, _)) in kpi_cols.iter().enumerate() {
                            if let Some(s) = mc.stats.iter().find(|s| &s.name == name) {
                                let us = &kpi_sels[ki];
                                let mean_s = fmt_unit(us.v(s.mean), &us.shown);
                                let std_s = fmt2(s.std * us.a.abs());
                                ui.label(RichText::new(format!("{mean_s} ± {std_s}")).monospace());
                            } else {
                                ui.label(RichText::new("–").weak());
                            }
                        }
                        ui.label(RichText::new(fmt_time(mc.wall_time)).monospace());
                        if is_active {
                            ui.label(RichText::new("Active").small().weak());
                        } else if ui.small_button("Inspect").clicked() {
                            pick_mc = Some(mc.case);
                        }
                        ui.end_row();
                    }
                });
            });
        });

        if let Some(ci) = pick_mc {
            self.mc_case_sel = ci;
            self.mc_kpi = 0;
            self.mc_band = 0;
        }
    }

    fn show_monte_carlo(&mut self, ui: &mut egui::Ui, mc_results: &[Arc<MonteCarloResult>], mc: &MonteCarloResult) {
        let dark = ui.visuals().dark_mode;
        egui::ScrollArea::vertical().id_salt("ds_mc_scroll").show(ui, |ui| {
            let mc = if mc_results.len() > 1 {
                self.show_mc_comparison_table(ui, mc_results);
                let active = mc_results
                    .iter()
                    .find(|m| m.case == self.mc_case_sel)
                    .or_else(|| mc_results.first())
                    .map(|m| m.as_ref())
                    .unwrap_or(mc);
                ui.add_space(8.0);
                ui.separator();
                ui.label(RichText::new(format!("Detailed Distributions — {}", mc_case_label(active))).strong());
                ui.add_space(4.0);
                active
            } else {
                mc
            };
            // Reliability & summary cards
            ui.horizontal_wrapped(|ui| {
                stat_card(
                    ui,
                    "Samples",
                    &mc.samples_x.len().to_string(),
                    &format!("{} feasible · {} failed · {}", mc.n_feasible, mc.n_failed, fmt_time(mc.wall_time)),
                );
                let pf_sub = if let Some(pf_p) = mc.pf_pessimistic {
                    format!(
                        "95% CI [{}, {}] · pess {}",
                        viewkit::fmt_pct(mc.pf_ci95[0] * 100.0),
                        viewkit::fmt_pct(mc.pf_ci95[1] * 100.0),
                        viewkit::fmt_pct(pf_p * 100.0)
                    )
                } else {
                    format!("95% CI [{}, {}]", viewkit::fmt_pct(mc.pf_ci95[0] * 100.0), viewkit::fmt_pct(mc.pf_ci95[1] * 100.0))
                };
                stat_card(ui, "Failure Prob. Pf", &viewkit::fmt_pct(mc.pf * 100.0), &pf_sub);
                stat_card(ui, "Reliability β", &fmt2(mc.reliability_beta), "-Φ⁻¹(Pf)");
            });
            if let Some(reason) = &mc.stopped_reason {
                ui.label(RichText::new(format!("Stopped: {reason}")).small().weak());
            }
            ui.add_space(6.0);

            if !mc.stats.is_empty() {
                self.mc_kpi = self.mc_kpi.min(mc.stats.len() - 1);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Output KPI:").strong());
                    egui::ComboBox::from_id_salt("mc_kpi_pick").selected_text(&mc.stats[self.mc_kpi].name).show_ui(
                        ui,
                        |ui| {
                            for (i, s) in mc.stats.iter().enumerate() {
                                ui.selectable_value(&mut self.mc_kpi, i, &s.name);
                            }
                        },
                    );
                });
                let stat = &mc.stats[self.mc_kpi];
                ui.horizontal_wrapped(|ui| {
                    stat_card(
                        ui,
                        "Mean ± Std",
                        &format!("{} ± {}", fmt_unit(stat.mean, &stat.unit), fmt2(stat.std)),
                        &format!("n = {}", stat.n),
                    );
                    stat_card(
                        ui,
                        "Median (P50)",
                        &fmt_unit(stat.p50, &stat.unit),
                        &format!("P5={} · P95={}", fmt2(stat.p5), fmt2(stat.p95)),
                    );
                    stat_card(
                        ui,
                        "IQR (P25–P75)",
                        &format!("[{}, {}]", fmt2(stat.p25), fmt2(stat.p75)),
                        &format!("P1={} · P99={}", fmt2(stat.p1), fmt2(stat.p99)),
                    );
                    stat_card(
                        ui,
                        "Range",
                        &format!("[{}, {}]", fmt2(stat.min), fmt2(stat.max)),
                        &format!("skew={:.2} · kurt={:.2}", stat.skewness, stat.excess_kurtosis),
                    );
                    if stat.cp.is_some() || stat.cpk.is_some() {
                        let cp = stat.cp.map(|v| format!("{v:.2}")).unwrap_or_else(|| "–".into());
                        let cpk = stat.cpk.map(|v| format!("{v:.2}")).unwrap_or_else(|| "–".into());
                        let lsl = stat.lsl.map(fmt2).unwrap_or_else(|| "–".into());
                        let usl = stat.usl.map(fmt2).unwrap_or_else(|| "–".into());
                        stat_card(ui, "Capability", &format!("Cp={cp} · Cpk={cpk}"), &format!("LSL={lsl} · USL={usl}"));
                    }
                });
                ui.add_space(6.0);

                let narrow = ui.available_width() < 760.0;
                let plot_h = 250.0;
                let col = theme::accent(dark);

                let draw_hist = |ui: &mut egui::Ui, w: f32| {
                    ui.vertical(|ui| {
                        ui.set_width(w);
                        let xs = viewkit::UnitSel::get(ui.ctx(), &stat.unit);
                        chart_title_row(ui, "Histogram", &stat.name, || {
                            let counts = stat.hist_counts.iter().zip(stat.hist_edges.windows(2));
                            let pts = counts.map(|(&n, e)| [xs.v(0.5 * (e[0] + e[1])), n as f64]).collect();
                            vec![series("Count", "", pts)]
                        });
                        let bars: Vec<Bar> = stat
                            .hist_counts
                            .iter()
                            .enumerate()
                            .filter_map(|(bi, &cnt)| {
                                let e0 = xs.v(*stat.hist_edges.get(bi)?);
                                let e1 = xs.v(*stat.hist_edges.get(bi + 1)?);
                                Some(
                                    Bar::new(0.5 * (e0 + e1), cnt as f64)
                                        .width((e1 - e0).abs().max(1e-12) * 0.9)
                                        .fill(col.gamma_multiply(0.85)),
                                )
                            })
                            .collect();
                        let mut plot =
                            viewkit::plot(("mc_hist", mc.case, self.mc_kpi, &xs.shown)).width(w).height(plot_h);
                        if self.reset {
                            plot = plot.reset();
                        }
                        let resp = plot.show(ui, |pu| {
                            viewkit::axis_input(pu, [true, true]);
                            pu.bar_chart(BarChart::new("Count", bars));
                        });
                        paint_spec_markers(ui, &resp.transform, stat, &xs);
                        viewkit::axis_chips(
                            ui,
                            &resp.response,
                            &resp.transform,
                            Some((&stat.name, &stat.unit)),
                            Some(("Count", "")),
                        );
                    });
                };

                let draw_cdf = |ui: &mut egui::Ui, w: f32| {
                    ui.vertical(|ui| {
                        ui.set_width(w);
                        let xs = viewkit::UnitSel::get(ui.ctx(), &stat.unit);
                        let mut ys: Vec<f64> = mc
                            .samples_y
                            .get(self.mc_kpi)
                            .map(|col| col.iter().copied().filter(|v| v.is_finite()).collect())
                            .unwrap_or_default();
                        ys.sort_by(|a, b| a.total_cmp(b));
                        let n = ys.len();
                        let pts: Vec<[f64; 2]> = ys
                            .iter()
                            .enumerate()
                            .map(|(i, &v)| [xs.v(v), (i as f64 + 0.5) / n.max(1) as f64])
                            .collect();
                        chart_title_row(ui, "Empirical CDF", &stat.name, || {
                            vec![series("Empirical CDF", "", pts.clone())]
                        });
                        let mut plot =
                            viewkit::plot(("mc_cdf", mc.case, self.mc_kpi, &xs.shown)).width(w).height(plot_h);
                        if self.reset {
                            plot = plot.reset();
                        }
                        let resp = plot.show(ui, |pu| {
                            let mut hv = viewkit::Hover::begin(pu, None);
                            hv.line(pu, "Empirical CDF", col, 2.0, LineStyle::Solid, "", pts);
                            hv
                        });
                        paint_spec_markers(ui, &resp.transform, stat, &xs);
                        resp.inner.paint(ui, &resp.transform, &stat.name, &xs.shown);
                        viewkit::axis_chips(
                            ui,
                            &resp.response,
                            &resp.transform,
                            Some((&stat.name, &stat.unit)),
                            Some(("CDF", "")),
                        );
                    });
                };

                if narrow {
                    let w = ui.available_width();
                    draw_hist(ui, w);
                    ui.add_space(8.0);
                    draw_cdf(ui, w);
                } else {
                    let w = ((ui.available_width() - 16.0) * 0.5).max(240.0);
                    ui.horizontal_top(|ui| {
                        draw_hist(ui, w);
                        ui.add_space(12.0);
                        draw_cdf(ui, w);
                    });
                }
            }

            // Surrogate LOO Diagnostics (also visible when MC is run standalone)
            if !mc.surrogate_diag.is_empty() {
                ui.add_space(10.0);
                let diag_refs: Vec<&SurrogateDiagnostics> = mc.surrogate_diag.iter().collect();
                draw_surrogate_diag(ui, "ds_mc_diag_grid", &diag_refs, dark);
            }

            // Percentile bands
            if !mc.bands.is_empty() {
                ui.add_space(10.0);
                ui.separator();
                self.mc_band = self.mc_band.min(mc.bands.len() - 1);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Tracked Channel Percentile Envelope (P5/P25/P50/P75/P95):").strong());
                    egui::ComboBox::from_id_salt("mc_band_pick")
                        .selected_text(&mc.bands[self.mc_band].channel)
                        .show_ui(ui, |ui| {
                            for (i, b) in mc.bands.iter().enumerate() {
                                ui.selectable_value(&mut self.mc_band, i, &b.channel);
                            }
                        });
                });
                let band = &mc.bands[self.mc_band];
                let m = band.grid.len().min(band.p50.len());
                if m >= 2 {
                    let ys = viewkit::UnitSel::get(ui.ctx(), &band.unit);
                    let p50: Vec<[f64; 2]> = (0..m).map(|i| [band.grid[i], ys.v(band.p50[i])]).collect();
                    let p5: Vec<[f64; 2]> = (0..m).map(|i| [band.grid[i], ys.v(band.p5[i])]).collect();
                    let p95: Vec<[f64; 2]> = (0..m).map(|i| [band.grid[i], ys.v(band.p95[i])]).collect();
                    let p25: Vec<[f64; 2]> = (0..m).map(|i| [band.grid[i], ys.v(band.p25[i])]).collect();
                    let p75: Vec<[f64; 2]> = (0..m).map(|i| [band.grid[i], ys.v(band.p75[i])]).collect();
                    chart_title_row(ui, "Percentile envelope", "t", || {
                        [("P5", &p5), ("P25", &p25), ("P50", &p50), ("P75", &p75), ("P95", &p95)]
                            .into_iter()
                            .map(|(name, pts)| series(name, &ys.shown, pts.clone()))
                            .collect()
                    });
                    let col = theme::accent(dark);
                    let c_outer = col.gamma_multiply(0.12);
                    let c_inner = col.gamma_multiply(0.22);
                    let mut plot = viewkit::with_legend(
                        ui,
                        viewkit::plot(("mc_band_plot", mc.case, self.mc_band, &ys.shown)).height(260.0),
                    );
                    if self.reset {
                        plot = plot.reset();
                    }
                    let resp = plot.show(ui, |pu| {
                        let mut hv = viewkit::Hover::begin(pu, None);
                        for i in 0..(m - 1) {
                            pu.polygon(
                                Polygon::new("", PlotPoints::from(vec![p95[i], p95[i + 1], p5[i + 1], p5[i]]))
                                    .fill_color(c_outer)
                                    .stroke(Stroke::NONE)
                                    .allow_hover(false),
                            );
                        }
                        for i in 0..(m - 1) {
                            pu.polygon(
                                Polygon::new("", PlotPoints::from(vec![p75[i], p75[i + 1], p25[i + 1], p25[i]]))
                                    .fill_color(c_inner)
                                    .stroke(Stroke::NONE)
                                    .allow_hover(false),
                            );
                        }
                        pu.line(
                            Line::new("P5 / P95", p5).color(col.gamma_multiply(0.35)).width(1.0).allow_hover(false),
                        );
                        pu.line(Line::new("", p95).color(col.gamma_multiply(0.35)).width(1.0).allow_hover(false));
                        pu.line(
                            Line::new("P25 / P75", p25)
                                .color(col.gamma_multiply(0.55))
                                .width(1.0)
                                .style(LineStyle::dashed_dense())
                                .allow_hover(false),
                        );
                        pu.line(
                            Line::new("", p75)
                                .color(col.gamma_multiply(0.55))
                                .width(1.0)
                                .style(LineStyle::dashed_dense())
                                .allow_hover(false),
                        );
                        hv.line(pu, "Median (P50)", col, 2.2, LineStyle::Solid, &ys.shown, p50);
                        hv
                    });
                    resp.inner.paint(ui, &resp.transform, "Grid", "");
                    viewkit::axis_chips(
                        ui,
                        &resp.response,
                        &resp.transform,
                        Some(("Grid", "")),
                        Some((&band.channel, &band.unit)),
                    );
                }
            }
        });
    }
}

fn opt_case_label(opt: &OptimizationResult) -> String {
    if !opt.case_name.trim().is_empty() { opt.case_name.clone() } else { format!("Case {}", opt.case + 1) }
}

fn mc_case_label(mc: &MonteCarloResult) -> String {
    if !mc.case_name.trim().is_empty() { mc.case_name.clone() } else { format!("Case {}", mc.case + 1) }
}

fn render_mc_tree_details(ui: &mut egui::Ui, mc: &MonteCarloResult) {
    ui.label(
        RichText::new(format!("Samples: {} ({} feasible, {} failed)", mc.samples_x.len(), mc.n_feasible, mc.n_failed))
            .small(),
    );
    ui.label(
        RichText::new(format!(
            "Pf: {} (95% CI [{}, {}])",
            viewkit::fmt_pct(mc.pf * 100.0),
            viewkit::fmt_pct(mc.pf_ci95[0] * 100.0),
            viewkit::fmt_pct(mc.pf_ci95[1] * 100.0)
        ))
        .small(),
    );
    if let Some(pf_p) = mc.pf_pessimistic {
        ui.label(RichText::new(format!("Pessimistic Pf: {}", viewkit::fmt_pct(pf_p * 100.0))).small());
    }
    ui.label(RichText::new(format!("Reliability β: {}", fmt2(mc.reliability_beta))).small());
    ui.label(RichText::new(format!("Wall time: {}", fmt_time(mc.wall_time))).small());
    if let Some(reason) = &mc.stopped_reason {
        ui.label(RichText::new(format!("Stopped: {reason}")).small().weak());
    }
    for s in &mc.stats {
        ui.label(RichText::new(format!("  {}: {} ± {}", s.name, fmt_unit(s.mean, &s.unit), fmt2(s.std))).small());
    }
}

fn axis_value_matched(opt: &OptimizationResult, cand: &Candidate, ref_idx: usize, ref_opt: &OptimizationResult) -> f64 {
    let ref_no = ref_opt.obj_names.len();
    let ref_nv = ref_opt.var_names.len();
    if ref_idx < ref_no {
        let name = &ref_opt.obj_names[ref_idx];
        if let Some(k) = opt.obj_names.iter().position(|n| n == name) {
            return cand.objectives.get(k).copied().unwrap_or(f64::NAN);
        }
        return cand.objectives.get(ref_idx).copied().unwrap_or(f64::NAN);
    }
    if ref_idx - ref_no < ref_nv {
        let vi = ref_idx - ref_no;
        let name = &ref_opt.var_names[vi];
        if let Some(j) = opt.var_names.iter().position(|n| n == name) {
            return cand.params.get(j).copied().unwrap_or(f64::NAN);
        }
        return cand.params.get(vi).copied().unwrap_or(f64::NAN);
    }
    cand.max_violation
}

fn draw_surrogate_diag(ui: &mut egui::Ui, grid_id: &str, diag: &[&SurrogateDiagnostics], dark: bool) {
    viewkit::card(ui, "Surrogate LOO diagnostics", None, |ui| {
        egui::Grid::new(grid_id).spacing([14.0, 4.0]).show(ui, |ui| {
            ui.label(theme::medium("Output").color(theme::ink_secondary(dark)));
            ui.label(theme::medium("Surrogate").color(theme::ink_secondary(dark)));
            ui.label(theme::medium("LOO Q²").color(theme::ink_secondary(dark)));
            ui.label(theme::medium("NRMSE").color(theme::ink_secondary(dark)));
            ui.label(theme::medium("N train").color(theme::ink_secondary(dark)));
            ui.label(theme::medium("Status").color(theme::ink_secondary(dark)));
            ui.end_row();
            for d in diag {
                ui.label(&d.output_name);
                ui.label(surrogate_kind_label(d.kind));
                let qcol = if d.q2_loo >= 0.95 {
                    theme::success(dark)
                } else if d.q2_loo >= 0.8 {
                    theme::warn(dark)
                } else {
                    theme::error(dark)
                };
                ui.colored_label(qcol, RichText::new(format!("{:.3}", d.q2_loo)).monospace());
                ui.label(RichText::new(format!("{:.4}", d.nrmse)).monospace());
                ui.label(RichText::new(d.n_train.to_string()).monospace());
                ui.label(d.warning.as_deref().unwrap_or("Meets criterion"));
                ui.end_row();
            }
        });
    });
}

fn surrogate_kind_label(kind: SurrogateKind) -> &'static str {
    match kind {
        SurrogateKind::GpMatern52 => "GP (Matérn-5/2)",
        SurrogateKind::Pce => "Polynomial Chaos (PCE)",
        SurrogateKind::Rbf => "Radial Basis Function (RBF)",
        SurrogateKind::MlpPinn => "Neural Surrogate (MLP)",
        SurrogateKind::ExternalOnnx => "External ONNX",
    }
}

pub(super) fn build_candidates_csv(opt: &OptimizationResult, pareto_only: bool) -> String {
    let mut out = String::new();
    let esc = |s: &str| {
        if s.contains(',') || s.contains('"') || s.contains('\n') {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s.to_string()
        }
    };
    let mut hdr = vec![
        "id".to_string(),
        "status".to_string(),
        "feasible".to_string(),
        "pareto".to_string(),
        "max_violation".to_string(),
    ];
    for (j, n) in opt.var_names.iter().enumerate() {
        let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
        hdr.push(esc(&if u.is_empty() { n.clone() } else { format!("{n} [{u}]") }));
    }
    for (k, n) in opt.obj_names.iter().enumerate() {
        let u = opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
        hdr.push(esc(&if u.is_empty() { n.clone() } else { format!("{n} [{u}]") }));
    }
    out.push_str(&hdr.join(","));
    out.push('\n');
    for (idx, c) in opt.candidates.iter().enumerate() {
        let is_p = opt.pareto_indices.contains(&idx);
        if pareto_only && !is_p {
            continue;
        }
        let status = match &c.status {
            EvalStatus::Ok => "ok",
            EvalStatus::Pending => "pending",
            EvalStatus::Running => "running",
            EvalStatus::Failed(_) => "failed",
        };
        let mut row = vec![
            c.id.to_string(),
            status.to_string(),
            c.feasible.to_string(),
            is_p.to_string(),
            format!("{}", c.max_violation),
        ];
        for j in 0..opt.var_names.len() {
            row.push(c.params.get(j).map(|v| format!("{v}")).unwrap_or_default());
        }
        for k in 0..opt.obj_names.len() {
            row.push(c.objectives.get(k).map(|v| format!("{v}")).unwrap_or_default());
        }
        out.push_str(&row.join(","));
        out.push('\n');
    }
    out
}

fn paint_spec_markers(ui: &egui::Ui, tr: &egui_plot::PlotTransform, stat: &KpiStats, xs: &viewkit::UnitSel) {
    let frame = *tr.frame();
    let painter = ui.painter_at(frame);
    let col = theme::error(ui.visuals().dark_mode);
    let font = FontId::proportional(theme::FONT_MIN);
    let mut prev_label_rect: Option<Rect> = None;
    for (lbl, opt_v) in [("LSL", stat.lsl), ("USL", stat.usl)] {
        if let Some(v) = opt_v {
            let vd = xs.v(v);
            let px = tr.position_from_point_x(vd);
            if px.is_finite() && px >= frame.left() && px <= frame.right() {
                painter
                    .line_segment([Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())], Stroke::new(1.6, col));
                let g = painter.layout_no_wrap(format!("{lbl}={}", fmt2(vd)), font.clone(), col);
                let gw = g.size().x;
                let gh = g.size().y;
                let mut lx = if px + 4.0 + gw <= frame.right() - 4.0 {
                    px + 4.0
                } else {
                    (px - 4.0 - gw).max(frame.left() + 4.0)
                };
                lx = lx.clamp(frame.left() + 4.0, (frame.right() - 4.0 - gw).max(frame.left() + 4.0));
                let mut ly = frame.top() + 3.0;
                let mut cand_rect = Rect::from_min_size(Pos2::new(lx, ly), Vec2::new(gw, gh));
                if let Some(pr) = prev_label_rect
                    && pr.intersects(cand_rect.expand(2.0))
                {
                    ly = pr.bottom() + 3.0;
                    cand_rect = Rect::from_min_size(Pos2::new(lx, ly), Vec2::new(gw, gh));
                }
                painter.galley(Pos2::new(lx, ly), g, col);
                prev_label_rect = Some(cand_rect);
            }
        }
    }
}

fn stat_card(ui: &mut egui::Ui, title: &str, value: &str, sub: &str) {
    let dark = ui.visuals().dark_mode;
    egui::Frame::NONE
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(CornerRadius::same(theme::r_md()))
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_min_width(140.0);
            ui.label(RichText::new(title).small().color(theme::ink_muted(dark)));
            ui.label(theme::semibold(value).color(theme::ink_primary(dark)));
            if !sub.is_empty() {
                ui.label(RichText::new(sub).small().color(theme::ink_muted(dark)));
            }
        });
}

fn format_candidate_tooltip(ctx: &egui::Context, opt: &OptimizationResult, idx: usize, c: &Candidate) -> String {
    let mut lines = Vec::new();
    let tag = if opt.pareto_indices.contains(&idx) { " · Pareto" } else { "" };
    let feas = if c.feasible { "feasible" } else { "infeasible" };
    lines.push(format!("Candidate #{} ({feas}{tag})", c.id));
    for (j, n) in opt.var_names.iter().enumerate() {
        if let Some(&v) = c.params.get(j) {
            let u = opt.var_units.get(j).map(|s| s.as_str()).unwrap_or("");
            let us = viewkit::UnitSel::get(ctx, u);
            lines.push(format!("  {n}: {}", fmt_unit(us.v(v), &us.shown)));
        }
    }
    for (k, n) in opt.obj_names.iter().enumerate() {
        if let Some(&v) = c.objectives.get(k) {
            let u = opt.obj_units.get(k).map(|s| s.as_str()).unwrap_or("");
            let us = viewkit::UnitSel::get(ctx, u);
            lines.push(format!("  {n}: {}", fmt_unit(us.v(v), &us.shown)));
        }
    }
    if !c.feasible {
        lines.push(format!("  max violation: {}", fmt2(c.max_violation)));
    }
    lines.join("\n")
}

/// One exported series of a chart.
fn series(name: &str, unit: &str, pts: Vec<[f64; 2]>) -> viewkit::ChartSeries {
    viewkit::ChartSeries { name: name.to_string(), unit: unit.to_string(), pts: Arc::new(pts) }
}

/// Title of a chart with its export menu; `data` runs only when a menu item is used.
fn chart_title_row(ui: &mut egui::Ui, title: &str, x_name: &str, data: impl FnOnce() -> Vec<viewkit::ChartSeries>) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).strong());
        viewkit::chart_menu(ui, title, (x_name, ""), data);
    });
}

/// Convergence trace `(evaluation, best objective)` in the shown unit, ordered by evaluation.
fn conv_points(trace: &[(usize, f64)], unit: &viewkit::UnitSel) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> =
        trace.iter().filter(|(_, y)| y.is_finite()).map(|&(id, y)| [id as f64, unit.v(y)]).collect();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    pts
}

impl DesignSpaceView {
    /// Renders an interactive Topology Setup view when no `topopt` study results exist yet.
    fn show_topology_setup(&mut self, ui: &mut egui::Ui, project: Option<&mut Project>) {
        let dark = ui.visuals().dark_mode;
        viewkit::page_column(ui, |ui| {
            viewkit::page_header(
                ui,
                "Topology Optimization Setup",
                "Inspect an existing topology optimization component or add one of the 7 built-in study components, tune key parameters, and run.",
            );
            egui::ScrollArea::vertical().id_salt("topopt_setup_scroll").show(ui, |ui| {
                let Some(project) = project else {
                    viewkit::status_banner(
                        ui,
                        viewkit::Severity::Info,
                        "No topology optimization results yet. Add a topopt_* component in the Model map or click Run Topology Study after wiring one.",
                    );
                    ui.add_space(theme::SP_SM);
                    viewkit::card(ui, "Built-in topology components", None, |ui| {
                        for (kind, title, desc) in TOPOPT_BUILTINS {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(theme::semibold(*title).color(theme::ink_primary(dark)));
                                ui.label(RichText::new(format!("({kind})")).small().monospace().weak());
                            });
                            ui.label(RichText::new(*desc).small().color(theme::ink_secondary(dark)));
                            ui.add_space(4.0);
                        }
                    });
                    ui.add_space(theme::SP_SM);
                    ui.horizontal_wrapped(|ui| {
                        let bg = theme::solid_accent_bg(dark);
                        let ink = theme::on_solid(bg);
                        if ui
                            .add(egui::Button::new(theme::semibold("Run Topology Study").color(ink)).fill(bg))
                            .clicked()
                        {
                            self.pending_empty_action = Some(EmptyRunAction::RunStudy);
                        }
                        if ui.button("Open setup").clicked() {
                            self.pending_empty_action = Some(EmptyRunAction::OpenSetup);
                        }
                    });
                    return;
                };

                let topopt_comps: Vec<(u32, String, String)> = project
                    .components
                    .iter()
                    .filter(|c| c.kind.starts_with("topopt_"))
                    .map(|c| (c.id, c.name.clone(), c.kind.clone()))
                    .collect();

                // Action bar: Run Topology Study + 1-click add component menu
                let mut add_kind: Option<&'static str> = None;
                ui.horizontal_wrapped(|ui| {
                    let bg = theme::solid_accent_bg(dark);
                    let ink = theme::on_solid(bg);
                    let can_run = !topopt_comps.is_empty();
                    if ui
                        .add_enabled(
                            can_run,
                            egui::Button::new(theme::semibold("Run Topology Study").color(ink))
                                .fill(bg)
                                .corner_radius(theme::r_sm()),
                        )
                        .on_disabled_hover_text("Add a topology optimization component first")
                        .clicked()
                    {
                        self.pending_empty_action = Some(EmptyRunAction::RunStudy);
                    }
                    if !topopt_comps.is_empty() {
                        ui.menu_button("+ Add topology component…", |ui| {
                            for (kind, title, desc) in TOPOPT_BUILTINS {
                                if ui.button(format!("{title} ({kind})")).on_hover_text(*desc).clicked() {
                                    add_kind = Some(*kind);
                                    ui.close();
                                }
                            }
                        });
                    }
                });
                ui.add_space(theme::SP_SM);

                if topopt_comps.is_empty() {
                    viewkit::card(
                        ui,
                        "Add a topology optimization component",
                        Some("Click any built-in component below to add it to the active model with default settings."),
                        |ui| {
                            for (kind, title, desc) in TOPOPT_BUILTINS {
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .button(format!("+ {title}"))
                                        .on_hover_text(format!("Add `{kind}` component to model"))
                                        .clicked()
                                    {
                                        add_kind = Some(*kind);
                                    }
                                    ui.label(RichText::new(*kind).small().monospace().weak());
                                    ui.label(RichText::new(*desc).small().color(theme::ink_secondary(dark)));
                                });
                                ui.add_space(3.0);
                            }
                        },
                    );
                } else {
                    // Select active topopt component if multiple exist
                    let active_id = match self.topopt_setup_comp {
                        Some(id) if topopt_comps.iter().any(|(cid, _, _)| *cid == id) => id,
                        _ => topopt_comps[0].0,
                    };
                    self.topopt_setup_comp = Some(active_id);
                    if topopt_comps.len() > 1 {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Component:").small().color(theme::ink_muted(dark)));
                            for (cid, name, kind) in &topopt_comps {
                                if ui.selectable_label(*cid == active_id, format!("{name} ({kind})")).clicked() {
                                    self.topopt_setup_comp = Some(*cid);
                                }
                            }
                        });
                        ui.add_space(theme::SP_XS);
                    }

                    if let Some(comp) = project.components.iter_mut().find(|c| c.id == active_id) {
                        let def_opt = library::def(&comp.kind);
                        let subtitle = def_opt.map(|d| d.name).unwrap_or(comp.kind.as_str());
                        viewkit::card(ui, &format!("{} ({})", comp.name, comp.kind), Some(subtitle), |ui| {
                            let Some(def) = def_opt else {
                                ui.label(RichText::new("No parameter schema found for this component.").small().weak());
                                return;
                            };
                            let is_key_param = |key: &str| {
                                let k = key.to_ascii_lowercase();
                                k.contains("vol")
                                    || k.contains("overhang")
                                    || k.contains("build_dir")
                                    || k.contains("draw_dir")
                                    || k.contains("stress")
                                    || k.contains("target")
                                    || k.contains("domain")
                                    || k.contains("physics")
                                    || k.contains("mode")
                                    || k.contains("preset")
                                    || k == "lx"
                                    || k == "ly"
                                    || k == "lz"
                            };
                            let mut changed = false;
                            let mut draw_param = |ui: &mut egui::Ui, p: &omp::library::ParamDef| {
                                let label = if p.label.is_empty() { p.key } else { p.label };
                                let unit = match p.kind {
                                    ParamKind::Num(u) | ParamKind::Vec3(u) => u,
                                    _ => "",
                                };
                                let entry = comp.params.entry(p.key.to_string()).or_insert_with(|| p.default.clone());
                                viewkit::form_row(ui, label, p.help, unit, |ui| match (&p.kind, entry) {
                                    (ParamKind::Num(_), Value::Num(v)) => {
                                        let spd = (v.abs() * 0.01).max(1e-3);
                                        changed |= numfield::bounded_sci(
                                            ui,
                                            v,
                                            f64::NEG_INFINITY,
                                            f64::INFINITY,
                                            spd,
                                        )
                                        .changed();
                                    }
                                    (ParamKind::Int, Value::Int(i)) => {
                                        changed |= numfield::bounded_drag(ui, i, -1e9, 1e9, |dv| dv).changed();
                                    }
                                    (ParamKind::Bool, Value::Bool(b)) => {
                                        changed |= ui.checkbox(b, "").changed();
                                    }
                                    (ParamKind::Choice(opts), Value::Choice(s)) => {
                                        egui::ComboBox::from_id_salt(("topopt_setup_ch", active_id, p.key))
                                            .selected_text(s.as_str())
                                            .show_ui(ui, |ui| {
                                                for &opt in *opts {
                                                    changed |= ui.selectable_value(s, opt.to_string(), opt).changed();
                                                }
                                            });
                                    }
                                    (ParamKind::DynChoice(opts_fn), Value::Choice(s)) => {
                                        let opts = opts_fn();
                                        egui::ComboBox::from_id_salt(("topopt_setup_dch", active_id, p.key))
                                            .selected_text(s.as_str())
                                            .show_ui(ui, |ui| {
                                                for opt in opts {
                                                    changed |= ui.selectable_value(s, opt.to_string(), opt).changed();
                                                }
                                            });
                                    }
                                    (ParamKind::Vec3(_), Value::Vec3(vec)) => {
                                        ui.horizontal(|ui| {
                                            for axis in vec.iter_mut() {
                                                changed |= numfield::bounded_sci(
                                                    ui,
                                                    axis,
                                                    f64::NEG_INFINITY,
                                                    f64::INFINITY,
                                                    0.01,
                                                )
                                                .changed();
                                            }
                                        });
                                    }
                                    (ParamKind::Text, Value::Text(t)) => {
                                        changed |= ui.text_edit_singleline(t).changed();
                                    }
                                    (_, v) => {
                                        ui.label(RichText::new(v.display()).small().monospace().weak());
                                    }
                                });
                            };

                            let key_params: Vec<_> = def.params.iter().filter(|p| is_key_param(p.key)).collect();
                            let other_params: Vec<_> = def.params.iter().filter(|p| !is_key_param(p.key)).collect();
                            if !key_params.is_empty() {
                                for p in key_params {
                                    draw_param(ui, p);
                                }
                            }
                            if !other_params.is_empty() {
                                ui.add_space(theme::SP_XS);
                                egui::CollapsingHeader::new(
                                    RichText::new(format!("All other parameters ({})", other_params.len())).small(),
                                )
                                .id_salt(("topopt_setup_more", active_id))
                                .default_open(false)
                                .show(ui, |ui| {
                                    for p in other_params {
                                        draw_param(ui, p);
                                    }
                                });
                            }
                            if changed {
                                self.project_changed = true;
                            }
                        });
                    }
                }

                if let Some(kind) = add_kind {
                    let x = 220.0 + (project.components.len() as f32 % 4.0) * 60.0;
                    let y = 180.0 + (project.components.len() as f32 / 4.0).floor() * 60.0;
                    let id = project.add(kind, [x, y]);
                    self.topopt_setup_comp = Some(id);
                    self.project_changed = true;
                }
            });
        });
    }
}

/// Empty state of a study without results, with an explicit run/setup action button.
fn run_empty_state(
    ui: &mut egui::Ui,
    icon: icons::Icon,
    title: &str,
    hint: &str,
    cta_label: &str,
    action: EmptyRunAction,
    out: &mut Option<EmptyRunAction>,
) {
    if viewkit::empty_state_cta(ui, icon, title, hint, Some(cta_label)) {
        *out = Some(action);
    }
}

/// Viridis on `t in [0, 1]`, for the magnitudes colored in the optimization charts.
fn colormap(t: f32) -> Color32 {
    let [r, g, b] = omp::colormap::eval_rgb(omp::colormap::Colormap::Viridis, t as f64);
    Color32::from_rgb(r, g, b)
}
