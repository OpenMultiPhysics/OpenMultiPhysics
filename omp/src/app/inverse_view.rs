//! Inverse Problem Analysis workspace views (`Workspace::Inverse`):
//! - [`show_setup`]: sensor measurements (inline, DAQ/CSV import, or model `meas_*` tables),
//!   unknown boundary/initial conditions & parameters, solver method (Auto / PINN / PINO /
//!   Adjoint / MAP Gauss-Newton / ES-MDA), optional standalone PDE + known BCs, and regularization.
//! - [`show_results`]: KPI summary, estimated BCs/ICs with 95% credible intervals, one-click
//!   "Apply recovered BCs / ICs to model", SVD identifiability & Morozov discrepancy diagnostics,
//!   interactive measured-vs-predicted sensor plots + residuals, and recovered BC/IC profile curves
//!   with ±2σ uncertainty bands.
//! - [`show_field`]: reconstructed 1D curve or 2D color heatmap with sensor coordinates overlaid.
//!
//! All views read [`omp::opt::inverse`] data structures only; they never recompute physics on the
//! UI thread.

use super::icons::{self, ui as ic, views as vi};
use super::numfield;
use super::theme;
use super::view3d::View3D;
use super::viewkit::{self, KpiItem, Severity};
use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, pos2, vec2,
};
use omp::colormap::Colormap;
use omp::model::{Project, Value};
use omp::opt::calibrate::{MEASURED_TABLE_PREFIX, daq_from_tables};
use omp::opt::inverse::{
    BcKind, BoundarySide, EstimatedUnknown, InverseKnownBc, InverseMethod, InversePdeSpec, InverseResult,
    InverseSensor, InverseSetup, InverseUnknown, SensorFit, SensorTarget, UnknownRole, UnknownTarget,
    sensors_from_daq, validate_inverse_setup,
};
use omp::run::CaseResult;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

/// Navigation / control action emitted by any of the Inverse workspace views to the main app shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InverseUiAction {
    None,
    GoSetup,
    GoResults,
    GoField,
    ExploreInRom,
    ExploreInPino,
    StopSolve,
}

struct InvUiState {
    daq_notice: Option<(bool, String)>,
    bulk_sensor_idx: Option<usize>,
    bulk_text: String,
    bulk_error: Option<String>,
    selected_sensor: usize,
    selected_profile: usize,
    apply_notes: Option<Result<Vec<String>, String>>,
    field_cmap: Colormap,
    show_sensors_on_field: bool,
    slice_horizontal: bool,
    slice_frac: f64,
    field_tex_key: u64,
    field_tex_rev: u64,
    field_tex: Option<TextureHandle>,
}

impl Default for InvUiState {
    fn default() -> Self {
        Self {
            daq_notice: None,
            bulk_sensor_idx: None,
            bulk_text: String::new(),
            bulk_error: None,
            selected_sensor: 0,
            selected_profile: 0,
            apply_notes: None,
            field_cmap: Colormap::Viridis,
            show_sensors_on_field: true,
            slice_horizontal: true,
            slice_frac: 0.5,
            field_tex_key: 0,
            field_tex_rev: 0,
            field_tex: None,
        }
    }
}

/// Mirror of `availability::Availability` gates for inverse stepper & apply buttons.
struct InvGates {
    results_err: Option<&'static str>,
    field_err: Option<&'static str>,
    explore_err: Option<&'static str>,
    apply_err: Option<&'static str>,
}

fn inverse_gates(project: &Project, setup: Option<&InverseSetup>, result: Option<&InverseResult>) -> InvGates {
    let pde_fields = project.components.iter().filter(|c| c.kind == omp::pde::field2d::KIND).count();
    let eff_setup = setup.or(project.inverse.as_ref());
    let has_pde = pde_fields > 0 || eff_setup.is_some_and(|s| s.pde.is_some());
    let channels_only =
        !has_pde && eff_setup.is_some_and(|s| !s.sensors.is_empty() || !s.unknowns.is_empty());
    let has_field = result.is_some_and(|r| !r.field_values.is_empty() && !r.field_grid_x.is_empty());

    let results_err = result.is_none().then_some("Solve the inverse problem first");
    let field_err = if has_field {
        None
    } else if channels_only {
        Some("The inverse problem has no PDE field to reconstruct")
    } else if result.is_some() {
        Some("The inverse solution has no reconstructed field")
    } else {
        Some("Solve the inverse problem first")
    };
    let explore_err = if channels_only {
        Some("The inverse problem has no PDE field to explore")
    } else if result.is_none() {
        Some("Solve the inverse problem first")
    } else if !has_pde {
        Some("Choose a PDE in Problem mode first")
    } else {
        None
    };
    let apply_err = if let Some(r) = result {
        let is_profile = |t: &UnknownTarget| match t {
            UnknownTarget::BoundaryProfile { side, .. } => *side != BoundarySide::Custom,
            UnknownTarget::InitialProfile { .. } => true,
            _ => false,
        };
        let profiles = r.estimates.iter().filter_map(|e| e.target.as_ref()).any(is_profile);
        let scalars = r.estimates.iter().any(|e| {
            matches!(e.target, None | Some(UnknownTarget::CaseParam(_) | UnknownTarget::ComponentAttr { .. }))
        });
        if profiles && pde_fields != 1 {
            Some("The recovered profiles need exactly one 2D PDE field component in the model")
        } else if !(profiles || scalars) {
            Some("The estimates belong to a standalone PDE, not to the model")
        } else {
            None
        }
    } else {
        Some("Solve the inverse problem first")
    };
    InvGates { results_err, field_err, explore_err, apply_err }
}

/// Consistent top workflow stepper & ROM/PINO exploration bar shared by Setup, Results, and Field views.
fn show_workflow_bar(
    ui: &mut egui::Ui,
    active_step: u8,
    gates: &InvGates,
    result: Option<&InverseResult>,
    action: &mut InverseUiAction,
) {
    let dark = ui.visuals().dark_mode;
    let has_res = result.is_some();
    let has_field = result.is_some_and(|r| !r.field_values.is_empty() && !r.field_grid_x.is_empty());
    let is_2d = result.is_some_and(|r| !r.field_grid_y.is_empty());

    egui::Frame::new()
        .fill(theme::panel_alt_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(CornerRadius::same(theme::r_md()))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                let step_pill = |ui: &mut egui::Ui,
                                 step: u8,
                                 icon: icons::Icon,
                                 label: &str,
                                 badge: Option<&str>,
                                 blocked: Option<&'static str>,
                                 target: InverseUiAction,
                                 act: &mut InverseUiAction| {
                    let is_active = active_step == step;
                    let accent = theme::accent(dark);
                    let bg = if is_active { theme::sel_bg(dark) } else { theme::well_fill(dark) };
                    let stroke = if is_active {
                        Stroke::new(1.2, theme::sel_line(dark))
                    } else {
                        Stroke::new(1.0, theme::border_subtle(dark))
                    };
                    let fg = if is_active { accent } else { theme::ink_primary(dark) };
                    let text = if let Some(b) = badge {
                        format!("{label}  {b}")
                    } else {
                        label.to_string()
                    };
                    let btn = egui::Button::new((
                        icons::atom_colored(icon, 13.0, if is_active { accent } else { theme::ink_secondary(dark) }),
                        RichText::new(text).size(12.0).color(fg),
                    ))
                    .fill(bg)
                    .stroke(stroke)
                    .corner_radius(CornerRadius::same(theme::r_sm()));
                    let enabled = is_active || blocked.is_none();
                    let resp = ui.add_enabled(enabled, btn);
                    if let Some(reason) = blocked {
                        resp.on_disabled_hover_text(reason);
                    } else if resp.clicked() && !is_active {
                        *act = target;
                    }
                };

                step_pill(ui, 0, vi::TARGET, "1. Sensors & unknowns", None, None, InverseUiAction::GoSetup, action);
                ui.label(RichText::new("→").color(theme::ink_muted(dark)));
                step_pill(
                    ui,
                    1,
                    vi::PLOT,
                    "2. Estimates & fits",
                    has_res.then_some("✓"),
                    gates.results_err,
                    InverseUiAction::GoResults,
                    action,
                );
                ui.label(RichText::new("→").color(theme::ink_muted(dark)));
                step_pill(
                    ui,
                    2,
                    vi::FIELD,
                    "3. Reconstructed field",
                    has_field.then_some(if is_2d { "2D" } else { "1D" }),
                    gates.field_err,
                    InverseUiAction::GoField,
                    action,
                );

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);

                let rom_resp = ui
                    .add_enabled(gates.explore_err.is_none(), icons::button(vi::SURFACE, "Explore ROM & BCs →"))
                    .on_hover_text("Explore the reconstructed field and drag boundary/initial condition sliders live in the 3D ROM Explorer");
                if let Some(reason) = gates.explore_err {
                    rom_resp.on_disabled_hover_text(reason);
                } else if rom_resp.clicked() {
                    *action = InverseUiAction::ExploreInRom;
                }
                let pino_resp = ui
                    .add_enabled(gates.explore_err.is_none(), icons::button(vi::WAVE, "PINO & BC Lab →"))
                    .on_hover_text("Play with different BCs/ICs on the reconstructed field, compare Live vs. Baseline, and train a PINO neural operator");
                if let Some(reason) = gates.explore_err {
                    pino_resp.on_disabled_hover_text(reason);
                } else if pino_resp.clicked() {
                    *action = InverseUiAction::ExploreInPino;
                }
            });
        });
    ui.add_space(theme::SP_SM);
}

thread_local! {
    static STATE: RefCell<HashMap<u64, InvUiState>> = RefCell::new(HashMap::new());
}

fn seed_bounds_from_value(u: &mut InverseUnknown, nom: f64, unit: &str) {
    if !nom.is_finite() {
        return;
    }
    let span = if nom.abs() > 1e-12 { 0.5 * nom.abs() } else { 1.0 };
    u.lo = nom - span;
    u.hi = nom + span;
    u.initial = Some(nom);
    if !unit.trim().is_empty() && unit.trim() != "-" {
        u.unit = unit.trim().to_string();
    }
}

fn lookup_case_param_nominal(project: &Project, name: &str) -> Option<(f64, String)> {
    let p = project.cases.params.iter().find(|p| p.name == name)?;
    let val = p.values.first().copied()?;
    Some((val, p.unit.clone()))
}

fn lookup_comp_attr_nominal(project: &Project, comp: &str, attr: &str) -> Option<(f64, String)> {
    let c = project.components.iter().find(|c| c.name == comp)?;
    let val = match c.params.get(attr)? {
        Value::Num(v) => *v,
        Value::Int(i) => *i as f64,
        _ => return None,
    };
    let unit = omp::library::def(&c.kind)
        .and_then(|d| d.params.iter().find(|p| p.key == attr))
        .map(|p| match p.kind {
            omp::library::ParamKind::Num(u) | omp::library::ParamKind::Vec3(u) => u,
            omp::library::ParamKind::Func(_, u) => u,
            _ => "",
        })
        .unwrap_or("")
        .to_string();
    Some((val, unit))
}

fn role_label(r: UnknownRole) -> &'static str {
    match r {
        UnknownRole::BoundaryCondition => "Boundary condition",
        UnknownRole::InitialCondition => "Initial condition",
        UnknownRole::SourceTerm => "Source term",
        UnknownRole::MaterialProperty => "Material property",
        UnknownRole::Parameter => "Parameter",
    }
}

const ALL_ROLES: [UnknownRole; 5] = [
    UnknownRole::BoundaryCondition,
    UnknownRole::InitialCondition,
    UnknownRole::SourceTerm,
    UnknownRole::MaterialProperty,
    UnknownRole::Parameter,
];

fn side_label(s: BoundarySide) -> &'static str {
    match s {
        BoundarySide::Left => "Left",
        BoundarySide::Right => "Right",
        BoundarySide::Bottom => "Bottom",
        BoundarySide::Top => "Top",
        BoundarySide::Custom => "Custom",
    }
}

const ALL_SIDES: [BoundarySide; 5] = [
    BoundarySide::Left,
    BoundarySide::Right,
    BoundarySide::Bottom,
    BoundarySide::Top,
    BoundarySide::Custom,
];

fn bc_kind_label(b: BcKind) -> &'static str {
    match b {
        BcKind::Dirichlet => "Dirichlet (value)",
        BcKind::Neumann => "Neumann (inward flux)",
        BcKind::Robin => "Robin (h, u_inf)",
    }
}

const ALL_BC_KINDS: [BcKind; 3] = [BcKind::Dirichlet, BcKind::Neumann, BcKind::Robin];

const ALL_METHODS: [InverseMethod; 6] = [
    InverseMethod::Auto,
    InverseMethod::Pinn,
    InverseMethod::Pino,
    InverseMethod::Adjoint,
    InverseMethod::MapGaussNewton,
    InverseMethod::EsMda,
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum SensorTargetTag {
    Channel,
    PdeFieldPoint,
    SpatialPoint,
}

impl SensorTargetTag {
    fn of(t: &SensorTarget) -> Self {
        match t {
            SensorTarget::Channel { .. } => Self::Channel,
            SensorTarget::PdeFieldPoint { .. } => Self::PdeFieldPoint,
            SensorTarget::SpatialPoint { .. } => Self::SpatialPoint,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Channel => "Model channel",
            Self::PdeFieldPoint => "PDE field probe (x, y)",
            Self::SpatialPoint => "Spatial point (PINN / PINO)",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnknownTargetTag {
    CaseParam,
    ComponentAttr,
    BoundaryProfile,
    InitialProfile,
    PdeCoeff,
}

impl UnknownTargetTag {
    fn of(t: &UnknownTarget) -> Self {
        match t {
            UnknownTarget::CaseParam(_) => Self::CaseParam,
            UnknownTarget::ComponentAttr { .. } => Self::ComponentAttr,
            UnknownTarget::BoundaryProfile { .. } => Self::BoundaryProfile,
            UnknownTarget::InitialProfile { .. } => Self::InitialProfile,
            UnknownTarget::PdeCoeff(_) => Self::PdeCoeff,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::CaseParam => "Case parameter",
            Self::ComponentAttr => "Component attribute",
            Self::BoundaryProfile => "Boundary profile g(s)",
            Self::InitialProfile => "Initial profile u0(x)",
            Self::PdeCoeff => "Standalone PDE coefficient",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PdeSpecTag {
    None,
    SteadyHeat1d,
    TransientHeat1d,
    Burgers1d,
    Wave1d,
    Poisson2d,
    Darcy2d,
    DampedOscillator,
}

impl PdeSpecTag {
    const ALL: [Self; 8] = [
        Self::None,
        Self::SteadyHeat1d,
        Self::TransientHeat1d,
        Self::Burgers1d,
        Self::Wave1d,
        Self::Poisson2d,
        Self::Darcy2d,
        Self::DampedOscillator,
    ];

    fn of(p: Option<&InversePdeSpec>) -> Self {
        match p {
            None => Self::None,
            Some(InversePdeSpec::SteadyHeat1d { .. }) => Self::SteadyHeat1d,
            Some(InversePdeSpec::TransientHeat1d { .. }) => Self::TransientHeat1d,
            Some(InversePdeSpec::Burgers1d { .. }) => Self::Burgers1d,
            Some(InversePdeSpec::Wave1d { .. }) => Self::Wave1d,
            Some(InversePdeSpec::Poisson2d { .. }) => Self::Poisson2d,
            Some(InversePdeSpec::Darcy2d { .. }) => Self::Darcy2d,
            Some(InversePdeSpec::DampedOscillator { .. }) => Self::DampedOscillator,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::None => "None (use OpenMultiPhysics model)",
            Self::SteadyHeat1d => "1D Steady Heat (k u_xx + q = 0)",
            Self::TransientHeat1d => "1D Transient Heat (u_t = a u_xx + s)",
            Self::Burgers1d => "1D Viscous Burgers (u_t + u u_x = nu u_xx)",
            Self::Wave1d => "1D Damped Wave (u_tt + d u_t = c^2 u_xx)",
            Self::Poisson2d => "2D Poisson (k Laplacian u + s = 0)",
            Self::Darcy2d => "2D Darcy Flow (-div(a grad u) = f)",
            Self::DampedOscillator => "Damped Oscillator (u'' + 2z w u' + w^2 u = 0)",
        }
    }

    fn default_spec(self) -> Option<InversePdeSpec> {
        match self {
            Self::None => None,
            Self::SteadyHeat1d => Some(InversePdeSpec::SteadyHeat1d { length: 1.0, k: 1.0, q: 0.0 }),
            Self::TransientHeat1d => {
                Some(InversePdeSpec::TransientHeat1d { length: 1.0, t_end: 0.5, alpha: 0.1, k: 1.0, source: 0.0 })
            }
            Self::Burgers1d => Some(InversePdeSpec::Burgers1d { length: 1.0, t_end: 0.2, nu: 0.05 }),
            Self::Wave1d => Some(InversePdeSpec::Wave1d { length: 1.0, t_end: 1.0, c: 1.0, damping: 0.0 }),
            Self::Poisson2d => Some(InversePdeSpec::Poisson2d { lx: 1.0, ly: 1.0, k: 1.0, source: 0.0 }),
            Self::Darcy2d => Some(InversePdeSpec::Darcy2d { lx: 1.0, ly: 1.0, forcing: 1.0 }),
            Self::DampedOscillator => Some(InversePdeSpec::DampedOscillator { t_end: 5.0, omega_n: 3.0, zeta: 0.15 }),
        }
    }
}

// =================================================================================================
// 1. Inverse Setup View
// =================================================================================================

/// Renders the Inverse problem setup page (`Workspace::Inverse` -> `InverseSubView::Setup`).
/// Returns `(edited, ui_action)`.
#[allow(clippy::too_many_arguments)]
pub fn show_setup(
    ui: &mut egui::Ui,
    doc_id: u64,
    project: &mut Project,
    results: &[CaseResult],
    result: Option<&InverseResult>,
    running: bool,
    progress: Option<(usize, usize, Option<f64>, &str)>,
    error: Option<&str>,
    mut on_solve_clicked: impl FnMut(),
) -> (bool, InverseUiAction) {
    let mut edited = false;
    let mut ui_action = InverseUiAction::None;

    // Edit a working copy and write back to `project.inverse` only when mutated so merely viewing
    // this workspace never marks an untouched model dirty.
    let mut setup = project.inverse.clone().unwrap_or_default();

    // Collect sorted model hints once per frame (cheap).
    let mut case_params: Vec<String> = project.cases.params.iter().map(|p| p.name.clone()).collect();
    case_params.sort();
    case_params.dedup();

    let mut comp_names: Vec<String> = project.components.iter().map(|c| c.name.clone()).collect();
    comp_names.sort();
    comp_names.dedup();

    let mut pde_comps: Vec<String> = project
        .components
        .iter()
        .filter(|c| c.kind == "pde_field_2d")
        .map(|c| c.name.clone())
        .collect();
    pde_comps.sort();

    STATE.with(|cell| {
        let mut map = cell.borrow_mut();
        let st = map.entry(doc_id).or_default();

        egui::ScrollArea::vertical().id_salt("inverse_setup_scroll").auto_shrink([false, false]).show(ui, |ui| {
            viewkit::page_column(ui, |ui| {
                let gates = inverse_gates(project, Some(&setup), result);
                show_workflow_bar(ui, 0, &gates, result, &mut ui_action);

                if let Some(res) = result {
                    let dark = ui.visuals().dark_mode;
                    let has_field = !res.field_values.is_empty() && !res.field_grid_x.is_empty();
                    egui::Frame::new()
                        .fill(theme::success_bg(dark))
                        .stroke(Stroke::new(1.0, theme::success(dark).gamma_multiply(0.45)))
                        .corner_radius(CornerRadius::same(theme::r_md()))
                        .inner_margin(Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                icons::show(ui, ic::CHECK, 14.0, theme::success(dark));
                                ui.label(
                                    theme::medium(format!(
                                        "Inverse solve completed ({} in {:.2} s, {}).",
                                        res.method_used,
                                        res.wall_time,
                                        viewkit::plural(res.estimates.len(), "estimate"),
                                    ))
                                    .size(12.0)
                                    .color(theme::ink_primary(dark)),
                                );
                                if ui.small_button("Inspect estimates & fits →").clicked() {
                                    ui_action = InverseUiAction::GoResults;
                                }
                                if has_field && ui.small_button("View reconstructed field →").clicked() {
                                    ui_action = InverseUiAction::GoField;
                                }
                            });
                        });
                    ui.add_space(theme::SP_SM);
                }

                viewkit::page_header(
                    ui,
                    "Inverse Analysis Setup",
                    "Infer unknown boundary conditions, initial conditions, sources, or parameters from sensor measurements.",
                );

                // --- Step 1: Problem Mode (Model-coupled vs Standalone PDE) ---
                if show_problem_mode_card(ui, &mut setup) {
                    edited = true;
                }
                ui.add_space(theme::SP_SM);

                // --- Card 2: Sensor Measurements ---
                if show_sensors_card(ui, st, project, results, &mut setup, &comp_names, &pde_comps) {
                    edited = true;
                }
                ui.add_space(theme::SP_SM);

                // --- Card 3: Unknown BCs / ICs / Parameters ---
                if show_unknowns_card(ui, project, &mut setup, &case_params, &comp_names) {
                    edited = true;
                }
                ui.add_space(theme::SP_SM);

                // --- Card 4: Method & Regularization ---
                if show_method_card(ui, &mut setup) {
                    edited = true;
                }
                ui.add_space(theme::SP_SM);

                // --- Validation & Solve Action Card ---
                show_solve_card(
                    ui,
                    project,
                    &setup,
                    running,
                    progress,
                    error,
                    &mut on_solve_clicked,
                    &mut ui_action,
                );
            });
        });
    });

    if edited {
        project.inverse = Some(setup);
    }
    (edited, ui_action)
}

fn show_problem_mode_card(ui: &mut egui::Ui, setup: &mut InverseSetup) -> bool {
    let mut edited = false;
    let mut standalone = setup.pde.is_some();
    viewkit::card(
        ui,
        "1. Problem Mode",
        Some("Choose whether to calibrate the active model or solve a standalone 1D/2D PDE"),
        |ui| {
            let changed = viewkit::segmented(
                ui,
                &mut standalone,
                &[(false, "Model-coupled"), (true, "Standalone PDE")],
            );
            if changed {
                if standalone {
                    if setup.pde.is_none() {
                        setup.pde = PdeSpecTag::SteadyHeat1d.default_spec();
                    }
                } else {
                    setup.pde = None;
                }
                edited = true;
            }
            if setup.pde.is_some() {
                ui.add_space(theme::SP_XS);
                let cur_pde = PdeSpecTag::of(setup.pde.as_ref());
                let mut next_pde = cur_pde;
                viewkit::form_row(ui, "Standalone PDE", "Governing PDE for standalone PINN / PINO inverse problems", "", |ui| {
                    egui::ComboBox::from_id_salt("inv_pde_combo")
                        .selected_text(cur_pde.label())
                        .show_ui(ui, |ui| {
                            for t in PdeSpecTag::ALL {
                                if t != PdeSpecTag::None {
                                    ui.selectable_value(&mut next_pde, t, t.label());
                                }
                            }
                        });
                });
                if next_pde != cur_pde {
                    setup.pde = next_pde.default_spec();
                    edited = true;
                }
                if let Some(pde) = &mut setup.pde {
                    ui.add_space(theme::SP_XS);
                    match pde {
                        InversePdeSpec::SteadyHeat1d { length, k, q } => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("L [m]:");
                                edited |= ui.add(egui::DragValue::new(length).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("k [W/(m K)]:");
                                edited |= ui.add(egui::DragValue::new(k).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("q [W/m^3]:");
                                edited |= ui.add(egui::DragValue::new(q).speed(0.1)).changed();
                            });
                        }
                        InversePdeSpec::TransientHeat1d { length, t_end, alpha, k, source } => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("L:");
                                edited |= ui.add(egui::DragValue::new(length).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("t_end:");
                                edited |= ui.add(egui::DragValue::new(t_end).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("alpha:");
                                edited |= ui.add(egui::DragValue::new(alpha).speed(0.01).range(1e-8..=1e4)).changed();
                                ui.label("k:");
                                edited |= ui.add(egui::DragValue::new(k).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("source:");
                                edited |= ui.add(egui::DragValue::new(source).speed(0.1)).changed();
                            });
                        }
                        InversePdeSpec::Burgers1d { length, t_end, nu } => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("L:");
                                edited |= ui.add(egui::DragValue::new(length).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("t_end:");
                                edited |= ui.add(egui::DragValue::new(t_end).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("nu:");
                                edited |= ui.add(egui::DragValue::new(nu).speed(0.005).range(1e-6..=1e3)).changed();
                            });
                        }
                        InversePdeSpec::Wave1d { length, t_end, c, damping } => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("L:");
                                edited |= ui.add(egui::DragValue::new(length).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("t_end:");
                                edited |= ui.add(egui::DragValue::new(t_end).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("c:");
                                edited |= ui.add(egui::DragValue::new(c).speed(0.05).range(1e-6..=1e5)).changed();
                                ui.label("damping:");
                                edited |= ui.add(egui::DragValue::new(damping).speed(0.02).range(0.0..=1e4)).changed();
                            });
                        }
                        InversePdeSpec::Poisson2d { lx, ly, k, source } => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Lx:");
                                edited |= ui.add(egui::DragValue::new(lx).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("Ly:");
                                edited |= ui.add(egui::DragValue::new(ly).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("k:");
                                edited |= ui.add(egui::DragValue::new(k).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("source:");
                                edited |= ui.add(egui::DragValue::new(source).speed(0.1)).changed();
                            });
                        }
                        InversePdeSpec::Darcy2d { lx, ly, forcing } => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Lx:");
                                edited |= ui.add(egui::DragValue::new(lx).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("Ly:");
                                edited |= ui.add(egui::DragValue::new(ly).speed(0.05).range(1e-6..=1e6)).changed();
                                ui.label("forcing:");
                                edited |= ui.add(egui::DragValue::new(forcing).speed(0.1)).changed();
                            });
                        }
                        InversePdeSpec::DampedOscillator { t_end, omega_n, zeta } => {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("t_end [s]:");
                                edited |= ui.add(egui::DragValue::new(t_end).speed(0.1).range(1e-4..=1e6)).changed();
                                ui.label("omega_n [rad/s]:");
                                edited |= ui.add(egui::DragValue::new(omega_n).speed(0.1).range(1e-4..=1e6)).changed();
                                ui.label("zeta:");
                                edited |= ui.add(egui::DragValue::new(zeta).speed(0.01).range(0.0..=10.0)).changed();
                            });
                        }
                    }

                    // Known BCs / ICs editor for standalone PDE
                    ui.add_space(theme::SP_XS);
                    egui::CollapsingHeader::new(
                        RichText::new(format!("Known boundary & initial conditions ({})", setup.known_bcs.len())).small(),
                    )
                    .id_salt("inv_known_bcs")
                    .default_open(!setup.known_bcs.is_empty())
                    .show(ui, |ui| {
                        if ui.small_button("+ Add known BC / IC").clicked() {
                            setup.known_bcs.push(InverseKnownBc {
                                side: BoundarySide::Left,
                                bc_kind: BcKind::Dirichlet,
                                value: 0.0,
                                robin_h: 0.0,
                                is_initial: false,
                                profile: Vec::new(),
                            });
                            edited = true;
                        }
                        let mut del_bc: Option<usize> = None;
                        for (bi, bc) in setup.known_bcs.iter_mut().enumerate() {
                            ui.push_id(("known_bc", bi), |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    edited |= ui.checkbox(&mut bc.is_initial, "Initial (t=0)").changed();
                                    if !bc.is_initial {
                                        egui::ComboBox::from_id_salt("kbc_side")
                                            .selected_text(side_label(bc.side))
                                            .show_ui(ui, |ui| {
                                                for s in ALL_SIDES {
                                                    if ui.selectable_value(&mut bc.side, s, side_label(s)).changed() {
                                                        edited = true;
                                                    }
                                                }
                                            });
                                        egui::ComboBox::from_id_salt("kbc_kind")
                                            .selected_text(bc_kind_label(bc.bc_kind))
                                            .show_ui(ui, |ui| {
                                                for bk in ALL_BC_KINDS {
                                                    if ui.selectable_value(&mut bc.bc_kind, bk, bc_kind_label(bk)).changed() {
                                                        edited = true;
                                                    }
                                                }
                                            });
                                    }
                                    ui.label("Value:");
                                    edited |= ui.add(egui::DragValue::new(&mut bc.value).speed(0.1)).changed();
                                    if !bc.is_initial && bc.bc_kind == BcKind::Robin {
                                        ui.label("h:");
                                        edited |= ui.add(egui::DragValue::new(&mut bc.robin_h).speed(0.1).range(0.0..=1e6)).changed();
                                    }
                                    if viewkit::row_action(ui, ic::CLOSE, "Remove known BC").clicked() {
                                        del_bc = Some(bi);
                                    }
                                });
                            });
                        }
                        if let Some(bi) = del_bc {
                            setup.known_bcs.remove(bi);
                            edited = true;
                        }
                    });
                }
            }
        },
    );
    edited
}

fn show_sensors_card(
    ui: &mut egui::Ui,
    st: &mut InvUiState,
    project: &Project,
    results: &[CaseResult],
    setup: &mut InverseSetup,
    comp_names: &[String],
    pde_comps: &[String],
) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut edited = false;

    viewkit::card(
        ui,
        "2. Sensor Measurements",
        Some("Observed time series or spatial probe readings"),
        |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.add(icons::button(ic::PLUS, "Add sensor")).clicked() {
                    let idx = setup.sensors.len() + 1;
                    let target = if setup.pde.is_some() {
                        SensorTarget::SpatialPoint { coords: vec![0.5], channel: 0 }
                    } else if let Some(first_pde) = pde_comps.first() {
                        SensorTarget::PdeFieldPoint { comp: first_pde.clone(), x: 0.5, y: 0.5 }
                    } else {
                        SensorTarget::Channel { channel: String::new() }
                    };
                    setup.sensors.push(InverseSensor {
                        name: format!("S{idx}"),
                        target,
                        times: vec![0.0],
                        values: vec![0.0],
                        noise_std: 1e-2,
                        weight: 1.0,
                        unit: String::new(),
                    });
                    edited = true;
                }

                if ui
                    .add(icons::button(ic::IMPORT, "Import DAQ / CSV…"))
                    .on_hover_text("Load TDMS, MDF4, HDF5, or CSV channels as inverse sensors")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("Measurement / DAQ", &["tdms", "mf4", "mdf", "h5", "hdf5", "csv"])
                        .pick_file()
                {
                    match omp::daq::read_daq_file(&path) {
                        Ok(daq) => {
                            let map: Vec<(String, String)> =
                                daq.channel_names().into_iter().map(|n| (n.clone(), n)).collect();
                            match sensors_from_daq(&daq, &map, 1e-2, 200) {
                                Ok(imported) => {
                                    let count = imported.len();
                                    setup.sensors.extend(imported);
                                    st.daq_notice = Some((
                                        false,
                                        format!(
                                            "Imported {} from {}",
                                            viewkit::plural(count, "sensor"),
                                            path.display()
                                        ),
                                    ));
                                    edited = true;
                                }
                                Err(e) => st.daq_notice = Some((true, e)),
                            }
                        }
                        Err(e) => st.daq_notice = Some((true, format!("DAQ import failed: {e}"))),
                    }
                }

                if ui
                    .add(icons::button(vi::TABLE, format!("Use model tables ({MEASURED_TABLE_PREFIX}*)")))
                    .on_hover_text("Import measured sensor time series from project lookup tables starting with meas_")
                    .clicked()
                {
                    match daq_from_tables(project, MEASURED_TABLE_PREFIX) {
                        Ok(daq) => {
                            let map: Vec<(String, String)> =
                                daq.channel_names().into_iter().map(|n| (n.clone(), n)).collect();
                            match sensors_from_daq(&daq, &map, 1e-2, 200) {
                                Ok(imported) => {
                                    let count = imported.len();
                                    setup.sensors.extend(imported);
                                    st.daq_notice = Some((
                                        false,
                                        format!("Loaded {} from model tables", viewkit::plural(count, "sensor")),
                                    ));
                                    edited = true;
                                }
                                Err(e) => st.daq_notice = Some((true, e)),
                            }
                        }
                        Err(e) => st.daq_notice = Some((true, e)),
                    }
                }

                ui.menu_button("Load PDE preset ▾", |ui| {
                    if ui.button("1D Steady Heat — recover right boundary T(L)").clicked() {
                        *setup = preset_steady_heat_bc();
                        st.daq_notice = Some((false, "Loaded 1D Steady Heat BC inverse preset.".into()));
                        edited = true;
                        ui.close();
                    }
                    if ui.button("Damped Oscillator — recover omega_n & zeta").clicked() {
                        *setup = preset_damped_oscillator();
                        st.daq_notice = Some((false, "Loaded Damped Oscillator inverse preset.".into()));
                        edited = true;
                        ui.close();
                    }
                    if ui.button("2D Poisson — recover top boundary temperature").clicked() {
                        *setup = preset_poisson_2d_bc();
                        st.daq_notice = Some((false, "Loaded 2D Poisson BC inverse preset.".into()));
                        edited = true;
                        ui.close();
                    }
                });
            });

            if let Some((is_err, msg)) = &st.daq_notice {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, if *is_err { Severity::Error } else { Severity::Success }, msg);
            }

            if setup.sensors.is_empty() {
                ui.add_space(theme::SP_XS);
                ui.label(
                    RichText::new("No sensors defined yet. Add a sensor, import a DAQ/CSV file, or load a PDE preset.")
                        .small()
                        .color(theme::ink_muted(dark)),
                );
                return;
            }

            ui.add_space(theme::SP_XS);
            let mut remove_idx: Option<usize> = None;

            for i in 0..setup.sensors.len() {
                let s = &mut setup.sensors[i];
                ui.push_id(("inv_sensor", i), |ui| {
                    egui::Frame::new()
                        .fill(theme::well_fill(dark))
                        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                        .corner_radius(CornerRadius::same(theme::r_md()))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            // Top row: name, target kind, noise, weight, unit, delete
                            ui.horizontal_wrapped(|ui| {
                                ui.label(theme::semibold(format!("#{}", i + 1)).color(theme::ink_muted(dark)));
                                if ui.add(egui::TextEdit::singleline(&mut s.name).desired_width(110.0).hint_text("Sensor name")).changed() {
                                    edited = true;
                                }

                                let cur_tag = SensorTargetTag::of(&s.target);
                                let mut next_tag = cur_tag;
                                egui::ComboBox::from_id_salt("target_kind")
                                    .selected_text(cur_tag.label())
                                    .show_ui(ui, |ui| {
                                        for tag in [
                                            SensorTargetTag::Channel,
                                            SensorTargetTag::PdeFieldPoint,
                                            SensorTargetTag::SpatialPoint,
                                        ] {
                                            ui.selectable_value(&mut next_tag, tag, tag.label());
                                        }
                                    });
                                if next_tag != cur_tag {
                                    s.target = match next_tag {
                                        SensorTargetTag::Channel => SensorTarget::Channel { channel: String::new() },
                                        SensorTargetTag::PdeFieldPoint => SensorTarget::PdeFieldPoint {
                                            comp: pde_comps.first().cloned().unwrap_or_default(),
                                            x: 0.5,
                                            y: 0.5,
                                        },
                                        SensorTargetTag::SpatialPoint => {
                                            SensorTarget::SpatialPoint { coords: vec![0.5], channel: 0 }
                                        }
                                    };
                                    edited = true;
                                }

                                ui.label("sigma:");
                                if numfield::bounded_sci(ui, &mut s.noise_std, 1e-12, 1e12, 1e-3).changed() {
                                    edited = true;
                                }
                                ui.label("w:");
                                if numfield::bounded_sci(ui, &mut s.weight, 1e-6, 1e6, 0.1).changed() {
                                    edited = true;
                                }
                                ui.label("Unit:");
                                if ui.add(egui::TextEdit::singleline(&mut s.unit).desired_width(52.0).hint_text("K")).changed() {
                                    edited = true;
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if viewkit::row_action(ui, ic::TRASH, "Remove sensor").clicked() {
                                        remove_idx = Some(i);
                                    }
                                });
                            });

                            // Target-specific fields
                            ui.add_space(4.0);
                            match &mut s.target {
                                SensorTarget::Channel { channel } => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Channel:");
                                        if ui
                                            .add(
                                                egui::TextEdit::singleline(channel)
                                                    .desired_width(220.0)
                                                    .hint_text("Component | channel or bare name"),
                                            )
                                            .changed()
                                        {
                                            edited = true;
                                        }
                                        {
                                            // Build real channel choices from results and component specs.
                                            let mut choices: BTreeSet<String> = BTreeSet::new();
                                            for r in results {
                                                for ch in &r.channels {
                                                    choices.insert(format!("{} | {}", ch.comp, ch.name));
                                                }
                                            }
                                            for c in &project.components {
                                                if let Some(chs) = omp::mcp::channels::channels_of(&c.kind) {
                                                    for (ch_name, _) in chs {
                                                        choices.insert(format!("{} | {ch_name}", c.name));
                                                    }
                                                }
                                            }
                                            if !choices.is_empty() {
                                                ui.menu_button("Pick channel ▾", |ui| {
                                                    egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                                                        for spec in &choices {
                                                            if ui.button(spec).clicked() {
                                                                *channel = spec.clone();
                                                                edited = true;
                                                                ui.close();
                                                            }
                                                        }
                                                    });
                                                });
                                            } else if !comp_names.is_empty() {
                                                ui.menu_button("Pick comp ▾", |ui| {
                                                    egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                                                        for c in comp_names {
                                                            if ui.button(c).clicked() {
                                                                *channel = c.clone();
                                                                edited = true;
                                                                ui.close();
                                                            }
                                                        }
                                                    });
                                                });
                                            }
                                        }
                                    });
                                }
                                SensorTarget::PdeFieldPoint { comp, x, y } => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("PDE comp:");
                                        if pde_comps.is_empty() {
                                            if ui.add(egui::TextEdit::singleline(comp).desired_width(130.0)).changed() {
                                                edited = true;
                                            }
                                        } else {
                                            egui::ComboBox::from_id_salt("pde_comp_sel")
                                                .selected_text(if comp.is_empty() { "(first)" } else { comp.as_str() })
                                                .show_ui(ui, |ui| {
                                                    for pc in pde_comps {
                                                        if ui.selectable_value(comp, pc.clone(), pc).changed() {
                                                            edited = true;
                                                        }
                                                    }
                                                });
                                        }
                                        ui.label("x [m]:");
                                        if ui.add(egui::DragValue::new(x).speed(0.01)).changed() {
                                            edited = true;
                                        }
                                        ui.label("y [m]:");
                                        if ui.add(egui::DragValue::new(y).speed(0.01)).changed() {
                                            edited = true;
                                        }
                                    });
                                }
                                SensorTarget::SpatialPoint { coords, channel } => {
                                    ui.horizontal_wrapped(|ui| {
                                        let mut is_2d = coords.len() >= 2;
                                        if ui.checkbox(&mut is_2d, "2D coords (x, y/t)").changed() {
                                            if is_2d {
                                                coords.resize(2, 0.5);
                                            } else {
                                                coords.truncate(1);
                                                if coords.is_empty() {
                                                    coords.push(0.5);
                                                }
                                            }
                                            edited = true;
                                        }
                                        if coords.is_empty() {
                                            coords.push(0.5);
                                        }
                                        ui.label("x:");
                                        if ui.add(egui::DragValue::new(&mut coords[0]).speed(0.01)).changed() {
                                            edited = true;
                                        }
                                        if coords.len() >= 2 {
                                            ui.label("y / t:");
                                            if ui.add(egui::DragValue::new(&mut coords[1]).speed(0.01)).changed() {
                                                edited = true;
                                            }
                                        }
                                        ui.label("Ch:");
                                        if ui.add(egui::DragValue::new(channel).range(0..=16)).changed() {
                                            edited = true;
                                        }
                                    });
                                }
                            }

                            // Samples (t, value) inline table + bulk editor
                            ui.add_space(4.0);
                            if s.times.len() != s.values.len() && !s.times.is_empty() {
                                s.times.resize(s.values.len(), 0.0);
                            }
                            let n_samp = s.values.len();
                            let header = format!("Samples ({n_samp})");
                            egui::CollapsingHeader::new(RichText::new(header).small())
                                .id_salt(("sens_samples", i))
                                .default_open(n_samp <= 6)
                                .show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        if ui.small_button("+ Add sample").clicked() {
                                            let next_t = s.times.last().copied().unwrap_or(0.0)
                                                + if s.values.is_empty() { 0.0 } else { 0.1 };
                                            if s.times.is_empty() && !s.values.is_empty() {
                                                s.times = vec![0.0; s.values.len()];
                                            }
                                            s.times.push(next_t);
                                            s.values.push(s.values.last().copied().unwrap_or(0.0));
                                            edited = true;
                                        }
                                        let bulk_open = st.bulk_sensor_idx == Some(i);
                                        if ui
                                            .small_button(if bulk_open { "Close paste editor" } else { "Paste t, val…" })
                                            .clicked()
                                        {
                                            if bulk_open {
                                                st.bulk_sensor_idx = None;
                                                st.bulk_error = None;
                                            } else {
                                                st.bulk_sensor_idx = Some(i);
                                                st.bulk_error = None;
                                                st.bulk_text = (0..s.values.len())
                                                    .map(|k| {
                                                        let tk = s.times.get(k).copied().unwrap_or(0.0);
                                                        format!("{tk}, {}", s.values[k])
                                                    })
                                                    .collect::<Vec<_>>()
                                                    .join("\n");
                                            }
                                        }
                                    });

                                    if st.bulk_sensor_idx == Some(i) {
                                        ui.add(
                                            egui::TextEdit::multiline(&mut st.bulk_text)
                                                .desired_rows(4)
                                                .desired_width(f32::INFINITY)
                                                .font(egui::TextStyle::Monospace)
                                                .hint_text("One 't, value' pair (or single value) per line"),
                                        );
                                        if ui.small_button("Apply pasted samples").clicked() {
                                            let (ts, vs, bad_lines) = parse_sample_pairs_checked(&st.bulk_text);
                                            if !vs.is_empty() && bad_lines == 0 {
                                                s.times = ts;
                                                s.values = vs;
                                                st.bulk_sensor_idx = None;
                                                st.bulk_error = None;
                                                edited = true;
                                            } else if !vs.is_empty() {
                                                s.times = ts;
                                                s.values = vs;
                                                st.bulk_error = Some(format!(
                                                    "Applied {} sample(s); skipped {} invalid line(s). Use 't, value' or a single number per line.",
                                                    s.values.len(),
                                                    bad_lines
                                                ));
                                                edited = true;
                                            } else {
                                                st.bulk_error = Some(format!(
                                                    "No valid numeric samples found ({} invalid line(s)). Enter one 't, value' pair or value per line.",
                                                    bad_lines
                                                ));
                                            }
                                        }
                                        if let Some(err) = &st.bulk_error {
                                            viewkit::status_banner(ui, Severity::Warn, err);
                                        }
                                    } else {
                                        let mut del_row: Option<usize> = None;
                                        let show_max = s.values.len().min(32);
                                        egui::Grid::new(("sens_tbl", i)).num_columns(3).spacing(vec2(8.0, 3.0)).show(
                                            ui,
                                            |ui| {
                                                ui.label(RichText::new("t [s]").small().color(theme::ink_muted(dark)));
                                                ui.label(RichText::new("value").small().color(theme::ink_muted(dark)));
                                                ui.label("");
                                                ui.end_row();
                                                for k in 0..show_max {
                                                    let mut tk = s.times.get(k).copied().unwrap_or(0.0);
                                                    if ui.add(egui::DragValue::new(&mut tk).speed(0.01)).changed() {
                                                        if s.times.len() < s.values.len() {
                                                            s.times.resize(s.values.len(), 0.0);
                                                        }
                                                        s.times[k] = tk;
                                                        edited = true;
                                                    }
                                                    if ui.add(egui::DragValue::new(&mut s.values[k]).speed(0.05)).changed()
                                                    {
                                                        edited = true;
                                                    }
                                                    if s.values.len() > 1 && viewkit::row_action(ui, ic::CLOSE, "Delete row").clicked() {
                                                        del_row = Some(k);
                                                    }
                                                    ui.end_row();
                                                }
                                            },
                                        );
                                        if s.values.len() > show_max {
                                            ui.label(
                                                RichText::new(format!(
                                                    "Showing first {show_max} of {} samples (use Paste editor to view/edit all).",
                                                    s.values.len()
                                                ))
                                                .small()
                                                .color(theme::ink_muted(dark)),
                                            );
                                        }
                                        if let Some(dr) = del_row {
                                            s.values.remove(dr);
                                            if dr < s.times.len() {
                                                s.times.remove(dr);
                                            }
                                            edited = true;
                                        }
                                    }
                                });
                        });
                });
                ui.add_space(4.0);
            }

            if let Some(idx) = remove_idx {
                setup.sensors.remove(idx);
                if st.bulk_sensor_idx == Some(idx) {
                    st.bulk_sensor_idx = None;
                }
                edited = true;
            }
        },
    );
    edited
}

fn parse_sample_pairs_checked(text: &str) -> (Vec<f64>, Vec<f64>, usize) {
    let mut ts = Vec::new();
    let mut vs = Vec::new();
    let mut bad = 0usize;
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = l.split(|c: char| c == ',' || c == ';' || c == '\t' || c.is_whitespace()).filter(|s| !s.is_empty()).collect();
        if parts.len() >= 2
            && let (Ok(t), Ok(v)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>())
            && t.is_finite()
            && v.is_finite()
        {
            ts.push(t);
            vs.push(v);
        } else if parts.len() == 1
            && let Ok(v) = parts[0].parse::<f64>()
            && v.is_finite()
        {
            ts.push(0.0);
            vs.push(v);
        } else {
            bad += 1;
        }
    }
    (ts, vs, bad)
}

fn show_unknowns_card(
    ui: &mut egui::Ui,
    project: &Project,
    setup: &mut InverseSetup,
    case_params: &[String],
    comp_names: &[String],
) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut edited = false;

    viewkit::card(
        ui,
        "3. Unknown Boundary / Initial Conditions & Parameters",
        Some("Quantities to recover along with bounds and optional Gaussian priors"),
        |ui| {
            if ui.add(icons::button(ic::PLUS, "Add unknown")).clicked() {
                let idx = setup.unknowns.len() + 1;
                let (role, target) = if setup.pde.is_some() {
                    (
                        UnknownRole::BoundaryCondition,
                        UnknownTarget::BoundaryProfile {
                            side: BoundarySide::Right,
                            bc_kind: BcKind::Dirichlet,
                            n_knots: 2,
                            domain: (0.0, 1.0),
                        },
                    )
                } else if let Some(first_p) = case_params.first() {
                    (UnknownRole::Parameter, UnknownTarget::CaseParam(first_p.clone()))
                } else if let Some(first_c) = comp_names.first() {
                    (
                        UnknownRole::Parameter,
                        UnknownTarget::ComponentAttr { comp: first_c.clone(), attr: String::new() },
                    )
                } else {
                    (
                        UnknownRole::Parameter,
                        UnknownTarget::ComponentAttr { comp: String::new(), attr: String::new() },
                    )
                };
                let mut unk = InverseUnknown {
                    name: format!("U{idx}"),
                    role,
                    target,
                    lo: 0.0,
                    hi: 100.0,
                    initial: Some(50.0),
                    prior_mean: None,
                    prior_std: None,
                    unit: String::new(),
                };
                if let UnknownTarget::CaseParam(ref pn) = unk.target
                    && let Some((nom, unit)) = lookup_case_param_nominal(project, pn)
                {
                    seed_bounds_from_value(&mut unk, nom, &unit);
                }
                setup.unknowns.push(unk);
                edited = true;
            }

            if setup.unknowns.is_empty() {
                ui.add_space(theme::SP_XS);
                ui.label(
                    RichText::new("No unknowns defined yet. Add an unknown boundary condition, initial condition, or parameter.")
                        .small()
                        .color(theme::ink_muted(dark)),
                );
                return;
            }

            ui.add_space(theme::SP_XS);
            let mut remove_idx: Option<usize> = None;

            for i in 0..setup.unknowns.len() {
                let u = &mut setup.unknowns[i];
                ui.push_id(("inv_unk", i), |ui| {
                    egui::Frame::new()
                        .fill(theme::well_fill(dark))
                        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                        .corner_radius(CornerRadius::same(theme::r_md()))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            // Row 1: name, role, target kind, unit, delete
                            ui.horizontal_wrapped(|ui| {
                                ui.label(theme::semibold(format!("#{}", i + 1)).color(theme::ink_muted(dark)));
                                if ui.add(egui::TextEdit::singleline(&mut u.name).desired_width(115.0).hint_text("Name")).changed() {
                                    edited = true;
                                }
                                egui::ComboBox::from_id_salt("unk_role")
                                    .selected_text(role_label(u.role))
                                    .show_ui(ui, |ui| {
                                        for r in ALL_ROLES {
                                            if ui.selectable_value(&mut u.role, r, role_label(r)).changed() {
                                                edited = true;
                                            }
                                        }
                                    });

                                let cur_tag = UnknownTargetTag::of(&u.target);
                                let mut next_tag = cur_tag;
                                egui::ComboBox::from_id_salt("unk_target_kind")
                                    .selected_text(cur_tag.label())
                                    .show_ui(ui, |ui| {
                                        for t in [
                                            UnknownTargetTag::CaseParam,
                                            UnknownTargetTag::ComponentAttr,
                                            UnknownTargetTag::BoundaryProfile,
                                            UnknownTargetTag::InitialProfile,
                                            UnknownTargetTag::PdeCoeff,
                                        ] {
                                            ui.selectable_value(&mut next_tag, t, t.label());
                                        }
                                    });
                                if next_tag != cur_tag {
                                    u.target = match next_tag {
                                        UnknownTargetTag::CaseParam => {
                                            UnknownTarget::CaseParam(case_params.first().cloned().unwrap_or_default())
                                        }
                                        UnknownTargetTag::ComponentAttr => UnknownTarget::ComponentAttr {
                                            comp: comp_names.first().cloned().unwrap_or_default(),
                                            attr: String::new(),
                                        },
                                        UnknownTargetTag::BoundaryProfile => UnknownTarget::BoundaryProfile {
                                            side: BoundarySide::Right,
                                            bc_kind: BcKind::Dirichlet,
                                            n_knots: 2,
                                            domain: (0.0, 1.0),
                                        },
                                        UnknownTargetTag::InitialProfile => {
                                            UnknownTarget::InitialProfile { n_knots: 4, domain: (0.0, 1.0) }
                                        }
                                        UnknownTargetTag::PdeCoeff => UnknownTarget::PdeCoeff("k".into()),
                                    };
                                    edited = true;
                                }

                                ui.label("Unit:");
                                if ui.add(egui::TextEdit::singleline(&mut u.unit).desired_width(52.0).hint_text("K")).changed() {
                                    edited = true;
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if viewkit::row_action(ui, ic::TRASH, "Remove unknown").clicked() {
                                        remove_idx = Some(i);
                                    }
                                });
                            });

                            // Row 2: Contextual target inputs
                            ui.add_space(4.0);
                            match &mut u.target {
                                UnknownTarget::CaseParam(pname) => {
                                    let mut picked_cp: Option<String> = None;
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Case param:");
                                        if !case_params.is_empty() {
                                            egui::ComboBox::from_id_salt("cp_pick")
                                                .selected_text(if pname.is_empty() { "(select)" } else { pname.as_str() })
                                                .show_ui(ui, |ui| {
                                                    for cp in case_params {
                                                        if ui.selectable_value(pname, cp.clone(), cp).changed() {
                                                            picked_cp = Some(cp.clone());
                                                            edited = true;
                                                        }
                                                    }
                                                });
                                        }
                                        if ui.add(egui::TextEdit::singleline(pname).desired_width(140.0).hint_text("param_name")).changed() {
                                            edited = true;
                                        }
                                    });
                                    if let Some(cp) = picked_cp
                                        && let Some((nom, unit)) = lookup_case_param_nominal(project, &cp)
                                    {
                                        seed_bounds_from_value(u, nom, &unit);
                                    }
                                }
                                UnknownTarget::ComponentAttr { comp, attr } => {
                                    let mut picked_attr: Option<(String, String)> = None;
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Component:");
                                        if !comp_names.is_empty() {
                                            egui::ComboBox::from_id_salt("ca_comp")
                                                .selected_text(if comp.is_empty() { "(select)" } else { comp.as_str() })
                                                .show_ui(ui, |ui| {
                                                    for cn in comp_names {
                                                        if ui.selectable_value(comp, cn.clone(), cn).changed() {
                                                            edited = true;
                                                        }
                                                    }
                                                });
                                        } else if ui.add(egui::TextEdit::singleline(comp).desired_width(120.0)).changed() {
                                            edited = true;
                                        }

                                        let mut attr_keys: BTreeSet<String> = BTreeSet::new();
                                        if let Some(c) = project.components.iter().find(|c| c.name == *comp) {
                                            for k in c.params.keys() {
                                                attr_keys.insert(k.clone());
                                            }
                                            if let Some(def) = omp::library::def(&c.kind) {
                                                for p in &def.params {
                                                    attr_keys.insert(p.key.to_string());
                                                }
                                            }
                                        }
                                        ui.label("Attr:");
                                        if !attr_keys.is_empty() {
                                            egui::ComboBox::from_id_salt("ca_attr")
                                                .selected_text(if attr.is_empty() { "(select)" } else { attr.as_str() })
                                                .show_ui(ui, |ui| {
                                                    for ak in &attr_keys {
                                                        if ui.selectable_value(attr, ak.clone(), ak).changed() {
                                                            picked_attr = Some((comp.clone(), ak.clone()));
                                                            edited = true;
                                                        }
                                                    }
                                                });
                                        }
                                        if ui.add(egui::TextEdit::singleline(attr).desired_width(110.0).hint_text("attribute")).changed() {
                                            edited = true;
                                        }
                                    });
                                    if let Some((cn, ak)) = picked_attr
                                        && let Some((nom, unit)) = lookup_comp_attr_nominal(project, &cn, &ak)
                                    {
                                        seed_bounds_from_value(u, nom, &unit);
                                    }
                                }
                                UnknownTarget::BoundaryProfile { side, bc_kind, n_knots, domain } => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Side:");
                                        egui::ComboBox::from_id_salt("bp_side")
                                            .selected_text(side_label(*side))
                                            .show_ui(ui, |ui| {
                                                for s in ALL_SIDES {
                                                    if ui.selectable_value(side, s, side_label(s)).changed() {
                                                        edited = true;
                                                    }
                                                }
                                            });
                                        ui.label("BC:");
                                        egui::ComboBox::from_id_salt("bp_kind")
                                            .selected_text(bc_kind_label(*bc_kind))
                                            .show_ui(ui, |ui| {
                                                for bk in ALL_BC_KINDS {
                                                    if ui.selectable_value(bc_kind, bk, bc_kind_label(bk)).changed() {
                                                        edited = true;
                                                    }
                                                }
                                            });
                                        ui.label("Knots:");
                                        if ui.add(egui::DragValue::new(n_knots).range(2..=64)).changed() {
                                            edited = true;
                                        }
                                        ui.label("Domain:");
                                        if ui.add(egui::DragValue::new(&mut domain.0).speed(0.05)).changed() {
                                            edited = true;
                                        }
                                        ui.label("..");
                                        if ui.add(egui::DragValue::new(&mut domain.1).speed(0.05)).changed() {
                                            edited = true;
                                        }
                                    });
                                }
                                UnknownTarget::InitialProfile { n_knots, domain } => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Knots:");
                                        if ui.add(egui::DragValue::new(n_knots).range(2..=64)).changed() {
                                            edited = true;
                                        }
                                        ui.label("Domain:");
                                        if ui.add(egui::DragValue::new(&mut domain.0).speed(0.05)).changed() {
                                            edited = true;
                                        }
                                        ui.label("..");
                                        if ui.add(egui::DragValue::new(&mut domain.1).speed(0.05)).changed() {
                                            edited = true;
                                        }
                                    });
                                }
                                UnknownTarget::PdeCoeff(coeff) => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Coefficient:");
                                        egui::ComboBox::from_id_salt("pde_coeff_pick")
                                            .selected_text(if coeff.is_empty() { "(select)" } else { coeff.as_str() })
                                            .show_ui(ui, |ui| {
                                                for k in [
                                                    "k", "diffusivity", "alpha", "q", "source", "nu", "c", "damping",
                                                    "omega_n", "zeta", "forcing",
                                                ] {
                                                    if ui.selectable_value(coeff, k.to_string(), k).changed() {
                                                        edited = true;
                                                    }
                                                }
                                            });
                                        if ui.add(egui::TextEdit::singleline(coeff).desired_width(100.0)).changed() {
                                            edited = true;
                                        }
                                    });
                                }
                            }

                            // Row 3: Bounds, initial guess, Gaussian prior
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Bounds [lo, hi]:");
                                if ui.add(egui::DragValue::new(&mut u.lo).speed(0.1)).changed() {
                                    edited = true;
                                }
                                ui.label("..");
                                if ui.add(egui::DragValue::new(&mut u.hi).speed(0.1)).changed() {
                                    edited = true;
                                }

                                let mut has_init = u.initial.is_some();
                                if ui.checkbox(&mut has_init, "Initial:").changed() {
                                    u.initial = has_init.then_some(0.5 * (u.lo + u.hi));
                                    edited = true;
                                }
                                if let Some(init) = &mut u.initial
                                    && ui.add(egui::DragValue::new(init).speed(0.1)).changed()
                                {
                                    edited = true;
                                }

                                let mut has_prior = u.prior_mean.is_some();
                                if ui.checkbox(&mut has_prior, "Prior N(mu, sig):").changed() {
                                    if has_prior {
                                        u.prior_mean = Some(0.5 * (u.lo + u.hi));
                                        u.prior_std = Some(((u.hi - u.lo).abs() * 0.25).max(1e-3));
                                    } else {
                                        u.prior_mean = None;
                                        u.prior_std = None;
                                    }
                                    edited = true;
                                }
                                if let Some(pm) = &mut u.prior_mean {
                                    if ui.add(egui::DragValue::new(pm).speed(0.1)).changed() {
                                        edited = true;
                                    }
                                    let ps = u.prior_std.get_or_insert(1.0);
                                    ui.label("±");
                                    if numfield::bounded_sci(ui, ps, 1e-12, 1e12, 0.1).changed() {
                                        edited = true;
                                    }
                                }
                            });
                        });
                });
                ui.add_space(4.0);
            }

            if let Some(idx) = remove_idx {
                setup.unknowns.remove(idx);
                edited = true;
            }
        },
    );
    edited
}

fn show_method_card(ui: &mut egui::Ui, setup: &mut InverseSetup) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut edited = false;

    viewkit::card(
        ui,
        "4. Method & Regularization",
        Some("Choose inverse solver family, Tikhonov/Sobolev regularization, and budgets"),
        |ui| {
            viewkit::form_row(ui, "Inverse method", "Solver family (Auto selects based on problem type)", "", |ui| {
                egui::ComboBox::from_id_salt("inv_method_combo")
                    .selected_text(setup.settings.method.label())
                    .show_ui(ui, |ui| {
                        for m in ALL_METHODS {
                            if ui.selectable_value(&mut setup.settings.method, m, m.label()).changed() {
                                edited = true;
                            }
                        }
                    });
            });

            ui.add_space(theme::SP_SM);
            ui.separator();
            ui.add_space(theme::SP_XS);

            // Regularization & solver budgets in two clean columns
            ui.columns(2, |cols| {
                let c0 = &mut cols[0];
                c0.label(theme::semibold("Regularization").size(12.0).color(theme::ink_primary(dark)));
                viewkit::form_row(c0, "Tikhonov L2", "Quadratic penalty weight (lambda_l2)", "", |ui| {
                    if numfield::bounded_sci(ui, &mut setup.regularization.lambda_l2, 0.0, 1e6, 1e-4).changed() {
                        edited = true;
                    }
                });
                viewkit::form_row(c0, "Sobolev H1", "Smoothness penalty weight on distributed profiles (lambda_h1)", "", |ui| {
                    if numfield::bounded_sci(ui, &mut setup.regularization.lambda_h1, 0.0, 1e6, 1e-3).changed() {
                        edited = true;
                    }
                });
                if c0.checkbox(&mut setup.regularization.use_prior, "Use Gaussian priors when specified").changed() {
                    edited = true;
                }
                if c0.checkbox(&mut setup.regularization.discrepancy_check, "Morozov discrepancy principle check").changed() {
                    edited = true;
                }

                c0.add_space(theme::SP_XS);
                c0.label(theme::semibold("PINO Operator").size(12.0).color(theme::ink_primary(dark)));
                c0.horizontal_wrapped(|ui| {
                    let lbl = setup
                        .settings
                        .pino_rom_path
                        .as_deref()
                        .unwrap_or("(train PINO on the fly)");
                    ui.label(RichText::new(lbl).small().monospace().color(theme::ink_secondary(dark)));
                    if ui.small_button("Browse .omprom…").clicked()
                        && let Some(p) = rfd::FileDialog::new()
                            .add_filter("PINO / ROM file", &["omprom", "json"])
                            .pick_file()
                    {
                        setup.settings.pino_rom_path = Some(p.display().to_string());
                        edited = true;
                    }
                    if setup.settings.pino_rom_path.is_some() && ui.small_button("Clear").clicked() {
                        setup.settings.pino_rom_path = None;
                        edited = true;
                    }
                });
                if c0.checkbox(&mut setup.settings.pino_tto, "Enable Test-Time Optimization (TTO)").changed() {
                    edited = true;
                }

                let c1 = &mut cols[1];
                c1.label(theme::semibold("Solver Budgets").size(12.0).color(theme::ink_primary(dark)));
                viewkit::form_row(c1, "Max evaluations", "Forward evaluation budget for MAP / Adjoint", "", |ui| {
                    if numfield::bounded_drag(ui, &mut setup.settings.max_evals, 5.0, 5000.0, |dv| dv.speed(5.0)).changed() {
                        edited = true;
                    }
                });
                viewkit::form_row(c1, "PINN epochs", "AdamW epochs for PINN inverse solver", "", |ui| {
                    if numfield::bounded_drag(ui, &mut setup.settings.pinn_epochs, 20.0, 10000.0, |dv| dv.speed(20.0)).changed() {
                        edited = true;
                    }
                });
                viewkit::form_row(c1, "PINO epochs", "On-the-fly PINO operator training epochs", "", |ui| {
                    if numfield::bounded_drag(ui, &mut setup.settings.pino_epochs, 20.0, 5000.0, |dv| dv.speed(10.0)).changed() {
                        edited = true;
                    }
                });
                viewkit::form_row(c1, "ES-MDA ensemble", "Ensemble size for derivative-free ES-MDA", "", |ui| {
                    if numfield::bounded_drag(ui, &mut setup.settings.esmda_ensemble, 6.0, 256.0, |dv| dv.speed(2.0)).changed() {
                        edited = true;
                    }
                });
                viewkit::form_row(c1, "Wall-clock limit", "Cooperative time budget", "s", |ui| {
                    if numfield::bounded_drag(ui, &mut setup.settings.max_wall_s, 5.0, 3600.0, |dv| dv.speed(5.0)).changed() {
                        edited = true;
                    }
                });
            });
        },
    );
    edited
}

#[allow(clippy::too_many_arguments)]
fn show_solve_card(
    ui: &mut egui::Ui,
    project: &Project,
    setup: &InverseSetup,
    running: bool,
    progress: Option<(usize, usize, Option<f64>, &str)>,
    error: Option<&str>,
    on_solve_clicked: &mut impl FnMut(),
    ui_action: &mut InverseUiAction,
) {
    let dark = ui.visuals().dark_mode;
    let val = validate_inverse_setup(Some(project), setup);

    viewkit::card(ui, "5. Validate & Solve", None, |ui| {
        match &val {
            Ok(()) => {
                let n_dof: usize = setup.unknowns.iter().map(|u| u.dof_count()).sum();
                let n_obs: usize = setup.sensors.iter().map(|s| s.values.len()).sum();
                viewkit::status_banner(
                    ui,
                    Severity::Info,
                    &format!(
                        "Setup valid: {} ({n_obs} observations) and {} ({n_dof} unknown DOFs). Method: {}.",
                        viewkit::plural(setup.sensors.len(), "sensor"),
                        viewkit::plural(setup.unknowns.len(), "unknown"),
                        setup.settings.method.label(),
                    ),
                );
            }
            Err(msg) => {
                viewkit::status_banner(ui, Severity::Warn, msg);
            }
        }
        if let Some(err) = error {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(ui, Severity::Error, err);
        }

        ui.add_space(theme::SP_SM);
        ui.horizontal_wrapped(|ui| {
            let can_run = val.is_ok() && !running;
            let bg = theme::solid_accent_bg(dark);
            let ink = theme::on_solid(bg);
            let solve_btn = egui::Button::new((icons::atom_colored(vi::TARGET, 14.0, ink), theme::semibold("Solve inverse problem").color(ink)))
                .fill(bg)
                .corner_radius(theme::r_sm());
            if ui
                .add_enabled(can_run, solve_btn)
                .on_disabled_hover_text(if running {
                    "An inverse solve is currently running (use Stop in the ribbon)"
                } else {
                    "Fix validation issues above before solving"
                })
                .clicked()
            {
                on_solve_clicked();
            }

            if running {
                let err_bg = theme::solid_error_bg(dark);
                let err_ink = theme::on_solid(err_bg);
                if ui
                    .add(
                        egui::Button::new((
                            icons::atom_colored(ic::STOP, 13.0, err_ink),
                            theme::semibold("Stop").color(err_ink),
                        ))
                        .fill(err_bg)
                        .corner_radius(theme::r_sm()),
                    )
                    .on_hover_text("Request cancellation of the running inverse solve")
                    .clicked()
                {
                    *ui_action = InverseUiAction::StopSolve;
                }
                ui.spinner();
                if let Some((done, total, loss, stage)) = progress {
                    let frac = if total > 0 { (done as f32 / total as f32).clamp(0.0, 1.0) } else { 0.0 };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(180.0)
                            .text(format!("{stage} ({done}/{total})")),
                    );
                    if let Some(lv) = loss {
                        ui.label(
                            RichText::new(format!("loss = {lv:.3e}"))
                                .monospace()
                                .small()
                                .color(theme::ink_secondary(dark)),
                        );
                    }
                } else {
                    ui.label(RichText::new("Solving inverse problem…").small().color(theme::ink_secondary(dark)));
                }
            }
        });
    });
}

// =================================================================================================
// 2. Inverse Results View (Estimates, Apply, Identifiability, Sensor Fits, Profiles)
// =================================================================================================

/// Renders the Inverse results page (`Workspace::Inverse` -> `InverseSubView::Results`).
/// Returns `(applied_changed, ui_action)`.
pub fn show_results(
    ui: &mut egui::Ui,
    doc_id: u64,
    project: &mut Project,
    result: Option<&InverseResult>,
) -> (bool, InverseUiAction) {
    let mut ui_action = InverseUiAction::None;
    let gates = inverse_gates(project, None, result);
    let Some(res) = result else {
        egui::ScrollArea::vertical().id_salt("inverse_results_empty_scroll").auto_shrink([false, false]).show(ui, |ui| {
            viewkit::page_column(ui, |ui| {
                show_workflow_bar(ui, 1, &gates, None, &mut ui_action);
                viewkit::empty_state(
                    ui,
                    vi::TARGET,
                    "No inverse results yet",
                    "Configure sensors and unknown boundary/initial conditions in Setup, then click Solve inverse problem (F5).",
                );
                ui.add_space(theme::SP_SM);
                ui.horizontal_wrapped(|ui| {
                    if ui.add(icons::button(vi::TARGET, "← Go to Sensors & unknowns")).clicked() {
                        ui_action = InverseUiAction::GoSetup;
                    }
                    if ui.add(icons::button(vi::WAVE, "Open PINO & BC Lab →")).clicked() {
                        ui_action = InverseUiAction::ExploreInPino;
                    }
                });
            });
        });
        return (false, ui_action);
    };

    let dark = ui.visuals().dark_mode;
    let mut applied_changed = false;

    STATE.with(|cell| {
        let mut map = cell.borrow_mut();
        let st = map.entry(doc_id).or_default();

        egui::ScrollArea::vertical().id_salt("inverse_results_scroll").auto_shrink([false, false]).show(ui, |ui| {
            viewkit::page_column(ui, |ui| {
                show_workflow_bar(ui, 1, &gates, Some(res), &mut ui_action);

                viewkit::page_header(
                    ui,
                    "Inverse Estimates & Sensor Fits",
                    "Recovered boundary/initial conditions, posterior uncertainties, identifiability diagnostics, and measurement residuals.",
                );

                // --- Summary KPI Header ---
                let conv_note = if res.converged {
                    ("Converged", Some(theme::success(dark)))
                } else {
                    (res.stopped_reason.as_deref().unwrap_or("Not converged"), Some(theme::warn(dark)))
                };
                let chi2_col = if (0.2..=3.0).contains(&res.chi2_reduced) {
                    Some(theme::success(dark))
                } else {
                    Some(theme::warn(dark))
                };
                let mut kpis = vec![
                    KpiItem::new("Method", res.method_used.as_str(), "").with_note(conv_note.0, conv_note.1),
                    KpiItem::new("Wall time", format!("{:.2}", res.wall_time), "s"),
                    KpiItem::new("Evaluations", format!("{}", res.evals), ""),
                    KpiItem::new("Total misfit", format!("{:.3e}", res.total_misfit), ""),
                    KpiItem::new("Morozov chi2/M", format!("{:.3}", res.chi2_reduced), "")
                        .with_note("target ~ 1.0", chi2_col),
                ];
                if let Some(pr) = res.pde_rmse {
                    kpis.push(KpiItem::new("PDE RMSE", format!("{pr:.3e}"), ""));
                }
                viewkit::kpi_strip(ui, &kpis);
                ui.add_space(theme::SP_SM);

                // --- Estimated BCs / ICs Table + Apply Button ---
                viewkit::card(
                    ui,
                    "Estimated Boundary / Initial Conditions & Parameters",
                    Some("Posterior MAP/mean estimates, +/- 1 sigma uncertainty, and 95% credible intervals"),
                    |ui| {
                        egui::ScrollArea::horizontal().id_salt("inv_est_tbl_scroll").show(ui, |ui| {
                            egui::Grid::new("inv_est_grid")
                                .num_columns(7)
                                .striped(true)
                                .spacing(vec2(14.0, 6.0))
                                .show(ui, |ui| {
                                    for h in ["Name", "Role", "Estimate", "+/- 1 sigma", "95% Credible Interval", "Prior", "Status"] {
                                        ui.label(theme::semibold(h).size(11.5).color(theme::ink_muted(dark)));
                                    }
                                    ui.end_row();
                                    for e in &res.estimates {
                                        let u_sfx = if e.unit.is_empty() { String::new() } else { format!(" {}", e.unit) };
                                        ui.label(theme::medium(e.name.as_str()));
                                        ui.label(RichText::new(role_label(e.role)).small().color(theme::ink_secondary(dark)));
                                        ui.label(RichText::new(format!("{:.5e}{u_sfx}", e.value)).monospace());
                                        ui.label(RichText::new(format!("{:.2e}", e.std_err)).monospace().color(theme::ink_secondary(dark)));
                                        ui.label(
                                            RichText::new(format!("[{:.4e}, {:.4e}]", e.ci95_lo, e.ci95_hi))
                                                .monospace()
                                                .small(),
                                        );
                                        match e.prior_mean {
                                            Some(pm) => ui.label(RichText::new(format!("{pm:.4e}")).monospace().small()),
                                            None => ui.label(RichText::new("—").color(theme::ink_muted(dark))),
                                        };
                                        if e.at_bound {
                                            badge_pill(ui, "at bound", theme::warn(dark), theme::warn_bg(dark));
                                        } else {
                                            badge_pill(ui, "interior", theme::success(dark), theme::success_bg(dark));
                                        }
                                        ui.end_row();
                                    }
                                });
                        });

                        ui.add_space(theme::SP_SM);
                        ui.horizontal_wrapped(|ui| {
                            let bg = theme::solid_accent_bg(dark);
                            let ink = theme::on_solid(bg);
                            let apply_btn = egui::Button::new((
                                icons::atom_colored(ic::CHECK, 14.0, ink),
                                theme::semibold("Apply recovered BCs / ICs to model").color(ink),
                            ))
                            .fill(bg)
                            .corner_radius(theme::r_sm());
                            let apply_resp = ui
                                .add_enabled(gates.apply_err.is_none(), apply_btn)
                                .on_hover_text("Write recovered estimates back to case parameters, component attributes, or PDE BCs/ICs");
                            if let Some(reason) = gates.apply_err {
                                apply_resp.on_disabled_hover_text(reason);
                            } else if apply_resp.clicked() {
                                match res.apply_to_project_report(project) {
                                    Ok((notes, mutated)) => {
                                        if mutated {
                                            applied_changed = true;
                                        }
                                        st.apply_notes = Some(Ok(notes));
                                    }
                                    Err(e) => st.apply_notes = Some(Err(e)),
                                }
                            }

                            if ui
                                .add(icons::button(vi::FIELD, "View reconstructed field →"))
                                .on_hover_text("Inspect the full reconstructed spatial field and 1D cross-sections")
                                .clicked()
                            {
                                ui_action = InverseUiAction::GoField;
                            }
                            if ui
                                .add(icons::button(vi::SURFACE, "Explore ROM & BCs (3D) →"))
                                .on_hover_text("Morph the reconstructed field live in 3D by dragging boundary/initial condition sliders")
                                .clicked()
                            {
                                ui_action = InverseUiAction::ExploreInRom;
                            }
                            if ui
                                .add(icons::button(vi::WAVE, "Play with BCs in PINO →"))
                                .on_hover_text("Compare modified BCs against the recovered baseline and train a PINO neural operator")
                                .clicked()
                            {
                                ui_action = InverseUiAction::ExploreInPino;
                            }
                        });

                        if let Some(notes_res) = &st.apply_notes {
                            ui.add_space(theme::SP_XS);
                            match notes_res {
                                Ok(notes) => {
                                    let txt = if notes.is_empty() {
                                        "Applied recovered estimates to model.".to_string()
                                    } else {
                                        format!("Applied to model: {}", notes.join("  |  "))
                                    };
                                    viewkit::status_banner(ui, Severity::Success, &txt);
                                }
                                Err(e) => {
                                    viewkit::status_banner(ui, Severity::Error, &format!("Apply failed: {e}"));
                                }
                            }
                        }
                    },
                );

                // --- Compact Reconstructed Field Preview Card ---
                if !res.field_values.is_empty() && !res.field_grid_x.is_empty() {
                    ui.add_space(theme::SP_SM);
                    let sensors_preview = collect_sensor_coords(project.inverse.as_ref());
                    let (mut flo, mut fhi, mut fsum, mut fcnt) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
                    for &v in &res.field_values {
                        if v.is_finite() {
                            flo = flo.min(v);
                            fhi = fhi.max(v);
                            fsum += v;
                            fcnt += 1;
                        }
                    }
                    let fmean = if fcnt > 0 { fsum / fcnt as f64 } else { 0.0 };
                    viewkit::card(
                        ui,
                        "Reconstructed Field Preview",
                        Some("Inferred spatial field with sensor locations overlaid — expand for cross-sections or vary BCs live"),
                        |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "min {}  |  mean {}  |  max {}",
                                        viewkit::fmt2(flo),
                                        viewkit::fmt2(fmean),
                                        viewkit::fmt2(fhi)
                                    ))
                                    .monospace()
                                    .small()
                                    .color(theme::ink_secondary(dark)),
                                );
                                ui.separator();
                                if ui.add(icons::button(vi::FIELD, "Expand full field view →")).clicked() {
                                    ui_action = InverseUiAction::GoField;
                                }
                                if ui.add(icons::button(vi::WAVE, "Play with different BCs in PINO →")).clicked() {
                                    ui_action = InverseUiAction::ExploreInPino;
                                }
                                if ui.add(icons::button(vi::SURFACE, "Explore in 3D ROM →")).clicked() {
                                    ui_action = InverseUiAction::ExploreInRom;
                                }
                            });
                            ui.add_space(theme::SP_XS);
                            if res.field_grid_y.is_empty() {
                                paint_reconstructed_1d(ui, &res.field_grid_x, &res.field_values, &sensors_preview, 185.0, dark);
                            } else {
                                paint_reconstructed_2d(
                                    ui,
                                    st,
                                    &res.field_grid_x,
                                    &res.field_grid_y,
                                    &res.field_values,
                                    &sensors_preview,
                                    None,
                                    230.0,
                                    dark,
                                );
                            }
                        },
                    );
                }

                // --- Recovered BC / IC Profile Plot (with +/- 2 sigma band) ---
                let profile_ests: Vec<&EstimatedUnknown> = res
                    .estimates
                    .iter()
                    .filter(|e| e.profile_coords.len() >= 2 && e.profile_coords.len() == e.profile_values.len())
                    .collect();
                if !profile_ests.is_empty() {
                    ui.add_space(theme::SP_SM);
                    if st.selected_profile >= profile_ests.len() {
                        st.selected_profile = 0;
                    }
                    viewkit::card(
                        ui,
                        "Recovered Boundary / Initial Profile",
                        Some("Distributed estimate with +/- 2 sigma uncertainty band"),
                        |ui| {
                            if profile_ests.len() > 1 {
                                ui.horizontal(|ui| {
                                    ui.label("Profile:");
                                    egui::ComboBox::from_id_salt("inv_prof_sel")
                                        .selected_text(&profile_ests[st.selected_profile].name)
                                        .show_ui(ui, |ui| {
                                            for (pi, pe) in profile_ests.iter().enumerate() {
                                                ui.selectable_value(&mut st.selected_profile, pi, &pe.name);
                                            }
                                        });
                                });
                                ui.add_space(theme::SP_XS);
                            }
                            paint_profile_curve(ui, profile_ests[st.selected_profile], dark);
                        },
                    );
                }

                // --- Identifiability & Discrepancy Card ---
                ui.add_space(theme::SP_SM);
                let id = &res.identifiability;
                viewkit::card(
                    ui,
                    "Identifiability & Discrepancy",
                    Some("SVD conditioning of the whitened sensitivity Jacobian"),
                    |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(theme::semibold("Condition number:"));
                            ui.label(RichText::new(format!("{:.3e}", id.condition_number)).monospace());
                            ui.add_space(12.0);
                            ui.label(theme::semibold("Effective rank:"));
                            ui.label(
                                RichText::new(format!("{} / {}", id.effective_rank, id.singular_values.len()))
                                    .monospace(),
                            );
                        });
                        if !id.singular_values.is_empty() {
                            ui.add_space(4.0);
                            let sv_txt: Vec<String> =
                                id.singular_values.iter().take(12).map(|v| format!("{v:.2e}")).collect();
                            let suffix = if id.singular_values.len() > 12 { ", …" } else { "" };
                            ui.label(
                                RichText::new(format!("Singular values: {}{suffix}", sv_txt.join(", ")))
                                    .small()
                                    .monospace()
                                    .color(theme::ink_secondary(dark)),
                            );
                        }
                        if !id.weakly_identifiable.is_empty() {
                            ui.add_space(theme::SP_XS);
                            viewkit::status_banner(
                                ui,
                                Severity::Warn,
                                &format!(
                                    "Weakly identifiable unknown(s): {}. Consider adding sensors near the affected boundary or strengthening priors.",
                                    id.weakly_identifiable.join(", ")
                                ),
                            );
                        }
                        for note in &id.notes {
                            ui.add_space(2.0);
                            ui.label(RichText::new(format!("• {note}")).small().color(theme::ink_secondary(dark)));
                        }
                    },
                );

                // --- Sensor Fits Table + Interactive Measured vs Predicted & Residuals Plot ---
                if !res.sensor_fits.is_empty() {
                    ui.add_space(theme::SP_SM);
                    if st.selected_sensor >= res.sensor_fits.len() {
                        st.selected_sensor = 0;
                    }
                    viewkit::card(
                        ui,
                        "Sensor Fits & Residuals",
                        Some("Select a sensor row to inspect Measured vs Predicted and residuals"),
                        |ui| {
                            egui::ScrollArea::horizontal().id_salt("inv_sfit_tbl_scroll").show(ui, |ui| {
                                egui::Grid::new("inv_sfit_grid")
                                    .num_columns(6)
                                    .striped(true)
                                    .spacing(vec2(14.0, 5.0))
                                    .show(ui, |ui| {
                                        for h in ["Sensor", "Samples", "RMSE", "NRMSE", "R^2", "Max |e|"] {
                                            ui.label(theme::semibold(h).size(11.5).color(theme::ink_muted(dark)));
                                        }
                                        ui.end_row();
                                        for (si, sf) in res.sensor_fits.iter().enumerate() {
                                            let sel = st.selected_sensor == si;
                                            let u_sfx = if sf.unit.is_empty() { String::new() } else { format!(" {}", sf.unit) };
                                            if ui.selectable_label(sel, &sf.name).clicked() {
                                                st.selected_sensor = si;
                                            }
                                            ui.label(RichText::new(format!("{}", sf.n_samples)).monospace());
                                            ui.label(RichText::new(format!("{:.3e}{u_sfx}", sf.rmse)).monospace());
                                            ui.label(RichText::new(format!("{:.3e}", sf.nrmse)).monospace());
                                            ui.label(RichText::new(format!("{:.5}", sf.r2)).monospace());
                                            ui.label(RichText::new(format!("{:.3e}", sf.max_abs_err)).monospace());
                                            ui.end_row();
                                        }
                                    });
                            });

                            ui.add_space(theme::SP_SM);
                            paint_sensor_fit_plot(ui, &res.sensor_fits[st.selected_sensor], dark);
                        },
                    );
                }

                // --- V&V Engineering Disclaimer Footer ---
                ui.add_space(theme::SP_SM);
                show_disclaimer_footer(ui, &res.disclaimer, dark);
            });
        });
    });

    (applied_changed, ui_action)
}

// =================================================================================================
// 3. Reconstructed Field View (1D Curve or 2D Heatmap + Cross-Section Slice + Sensor Overlay)
// =================================================================================================

/// Renders the reconstructed 1D or 2D field (`Workspace::Inverse` -> `InverseSubView::Field`).
pub fn show_field(
    ui: &mut egui::Ui,
    doc_id: u64,
    _project_name: &str,
    result: Option<&InverseResult>,
    setup: Option<&InverseSetup>,
) -> InverseUiAction {
    let mut ui_action = InverseUiAction::None;
    let has_pde = setup.is_some_and(|s| s.pde.is_some())
        || result.is_some_and(|r| !r.field_values.is_empty() && !r.field_grid_x.is_empty());
    let field_gates = InvGates {
        results_err: result.is_none().then_some("Solve the inverse problem first"),
        field_err: result
            .filter(|r| !r.field_values.is_empty() && !r.field_grid_x.is_empty())
            .is_none()
            .then_some("No reconstructed field available"),
        explore_err: (!has_pde || result.is_none()).then_some("Solve a PDE-based inverse problem first"),
        apply_err: None,
    };
    let Some(res) = result else {
        egui::ScrollArea::vertical().id_salt("inverse_field_empty_scroll").auto_shrink([false, false]).show(ui, |ui| {
            viewkit::page_column(ui, |ui| {
                show_workflow_bar(ui, 2, &field_gates, None, &mut ui_action);
                viewkit::empty_state(
                    ui,
                    vi::FIELD,
                    "No reconstructed field yet",
                    "Solve a PINN, PINO, or PDE-field inverse problem to view the reconstructed spatial field.",
                );
                ui.add_space(theme::SP_SM);
                ui.horizontal_wrapped(|ui| {
                    if ui.add(icons::button(vi::TARGET, "← Go to Sensors & unknowns")).clicked() {
                        ui_action = InverseUiAction::GoSetup;
                    }
                    if ui.add(icons::button(vi::WAVE, "Play with BCs in PINO & BC Lab →")).clicked() {
                        ui_action = InverseUiAction::ExploreInPino;
                    }
                });
            });
        });
        return ui_action;
    };
    if res.field_values.is_empty() || res.field_grid_x.is_empty() {
        egui::ScrollArea::vertical().id_salt("inverse_field_nodata_scroll").auto_shrink([false, false]).show(ui, |ui| {
            viewkit::page_column(ui, |ui| {
                show_workflow_bar(ui, 2, &field_gates, Some(res), &mut ui_action);
                viewkit::empty_state(
                    ui,
                    vi::FIELD,
                    "No spatial field in this inverse result",
                    "Spatial field reconstruction is populated by PINN, PINO, and 2D PDE inverse solves. You can still play with PDE BCs in PINO & BC Lab or inspect scalar estimates.",
                );
                ui.add_space(theme::SP_SM);
                ui.horizontal_wrapped(|ui| {
                    if ui.add(icons::button(vi::PLOT, "← Back to estimates & sensor fits")).clicked() {
                        ui_action = InverseUiAction::GoResults;
                    }
                    if ui.add(icons::button(vi::WAVE, "Play with BCs in PINO & BC Lab →")).clicked() {
                        ui_action = InverseUiAction::ExploreInPino;
                    }
                    if ui.add(icons::button(vi::SURFACE, "Explore ROM & BCs (3D) →")).clicked() {
                        ui_action = InverseUiAction::ExploreInRom;
                    }
                });
            });
        });
        return ui_action;
    }

    let dark = ui.visuals().dark_mode;
    STATE.with(|cell| {
        let mut map = cell.borrow_mut();
        let st = map.entry(doc_id).or_default();

        egui::ScrollArea::vertical().id_salt("inverse_field_scroll").auto_shrink([false, false]).show(ui, |ui| {
            viewkit::page_column(ui, |ui| {
                show_workflow_bar(ui, 2, &field_gates, Some(res), &mut ui_action);

                viewkit::page_header(
                    ui,
                    "Reconstructed Physical Field",
                    "Spatial field inferred from sparse sensor observations with sensor coordinates overlaid.",
                );

                // Summary stats
                let (mut lo, mut hi, mut sum, mut cnt) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
                for &v in &res.field_values {
                    if v.is_finite() {
                        lo = lo.min(v);
                        hi = hi.max(v);
                        sum += v;
                        cnt += 1;
                    }
                }
                let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
                let is_2d = res.field_grid_y.len() >= 2 && res.field_grid_x.len() >= 2 && res.field_values.len() >= res.field_grid_x.len() * res.field_grid_y.len();

                viewkit::card(ui, "Field Visualization", None, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if is_2d {
                            ui.label("Colormap:");
                            egui::ComboBox::from_id_salt("inv_field_cmap")
                                .selected_text(st.field_cmap.label())
                                .show_ui(ui, |ui| {
                                    for cm in Colormap::ALL {
                                        ui.selectable_value(&mut st.field_cmap, cm, cm.label());
                                    }
                                });
                            ui.add_space(10.0);
                        }
                        ui.checkbox(&mut st.show_sensors_on_field, "Overlay sensor locations");
                        ui.separator();
                        ui.label(
                            RichText::new(format!("min {}  |  mean {}  |  max {}", viewkit::fmt2(lo), viewkit::fmt2(mean), viewkit::fmt2(hi)))
                                .monospace()
                                .small()
                                .color(theme::ink_secondary(dark)),
                        );
                    });
                    ui.add_space(theme::SP_SM);

                    let sensors_2d = collect_sensor_coords(setup);
                    let show_sens = st.show_sensors_on_field;
                    let slice_ov = Some((st.slice_horizontal, st.slice_frac));
                    if !is_2d {
                        paint_reconstructed_1d(
                            ui,
                            &res.field_grid_x,
                            &res.field_values,
                            if show_sens { &sensors_2d } else { &[] },
                            280.0,
                            dark,
                        );
                    } else {
                        paint_reconstructed_2d(
                            ui,
                            st,
                            &res.field_grid_x,
                            &res.field_grid_y,
                            &res.field_values,
                            if show_sens { &sensors_2d } else { &[] },
                            slice_ov,
                            340.0,
                            dark,
                        );
                    }
                });

                // Interactive 1D Cross-Section Slice inspector for 2D fields
                if is_2d {
                    ui.add_space(theme::SP_SM);
                    let nx = res.field_grid_x.len();
                    let ny = res.field_grid_y.len();
                    viewkit::card(
                        ui,
                        "1D Cross-Section Slice",
                        Some("Inspect a horizontal (y = const) or vertical (x = const) profile cut across the reconstructed 2D field"),
                        |ui| {
                            ui.horizontal_wrapped(|ui| {
                                viewkit::segmented(
                                    ui,
                                    &mut st.slice_horizontal,
                                    &[(true, "Horizontal (y = const)"), (false, "Vertical (x = const)")],
                                );
                                ui.add_space(10.0);
                                let (axis_lbl, coord_val) = if st.slice_horizontal {
                                    let iy = ((st.slice_frac.clamp(0.0, 1.0)) * (ny - 1) as f64).round() as usize;
                                    ("y", res.field_grid_y[iy])
                                } else {
                                    let ix = ((st.slice_frac.clamp(0.0, 1.0)) * (nx - 1) as f64).round() as usize;
                                    ("x", res.field_grid_x[ix])
                                };
                                ui.label(format!("{axis_lbl} slice:"));
                                ui.add(
                                    egui::Slider::new(&mut st.slice_frac, 0.0..=1.0)
                                        .show_value(false)
                                        .clamping(egui::SliderClamping::Always),
                                );
                                ui.label(
                                    RichText::new(format!("{axis_lbl} = {}", viewkit::fmt2(coord_val)))
                                        .monospace()
                                        .small()
                                        .color(theme::ink_primary(dark)),
                                );
                            });
                            ui.add_space(theme::SP_XS);
                            let (slice_coords, slice_vals, slice_axis): (Vec<f64>, Vec<f64>, &str) = if st.slice_horizontal {
                                let iy = ((st.slice_frac.clamp(0.0, 1.0)) * (ny - 1) as f64).round() as usize;
                                let vals: Vec<f64> = (0..nx).map(|ix| res.field_values[ix * ny + iy]).collect();
                                (res.field_grid_x.clone(), vals, "x")
                            } else {
                                let ix = ((st.slice_frac.clamp(0.0, 1.0)) * (nx - 1) as f64).round() as usize;
                                let vals: Vec<f64> = (0..ny).map(|iy| res.field_values[ix * ny + iy]).collect();
                                (res.field_grid_y.clone(), vals, "y")
                            };
                            paint_slice_1d(ui, &slice_coords, &slice_vals, slice_axis, dark);
                        },
                    );
                }

                // Next Steps / Explore Hints card
                ui.add_space(theme::SP_SM);
                viewkit::card(
                    ui,
                    "Next Steps — Explore BCs & ROM",
                    Some("Play with different boundary/initial conditions, watch sensor misfit respond live, or morph this field in 3D"),
                    |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let bg = theme::solid_accent_bg(dark);
                            let ink = theme::on_solid(bg);
                            let pino_btn = egui::Button::new((
                                icons::atom_colored(vi::WAVE, 14.0, ink),
                                theme::semibold("Play with different BCs in PINO & BC Lab →").color(ink),
                            ))
                            .fill(bg)
                            .corner_radius(theme::r_sm());
                            if ui
                                .add(pino_btn)
                                .on_hover_text("Interactively vary BCs/ICs, compare Delta vs. recovered baseline, and train a PINO neural operator")
                                .clicked()
                            {
                                ui_action = InverseUiAction::ExploreInPino;
                            }
                            if ui
                                .add(icons::button(vi::SURFACE, "Explore reconstructed field in 3D ROM →"))
                                .on_hover_text("Send this field and BC sliders to the interactive 3D ROM Explorer")
                                .clicked()
                            {
                                ui_action = InverseUiAction::ExploreInRom;
                            }
                            if ui
                                .add(icons::button(vi::PLOT, "← Back to estimates & sensor fits"))
                                .on_hover_text("Return to posterior estimates, credible intervals, and sensor residual plots")
                                .clicked()
                            {
                                ui_action = InverseUiAction::GoResults;
                            }
                        });
                    },
                );

                ui.add_space(theme::SP_SM);
                show_disclaimer_footer(ui, &res.disclaimer, dark);
            });
        });
    });

    ui_action
}

fn collect_sensor_coords(setup: Option<&InverseSetup>) -> Vec<(String, f64, Option<f64>, Option<f64>)> {
    let mut out = Vec::new();
    let Some(setup) = setup else { return out };
    for s in &setup.sensors {
        let first_val = s.values.first().copied();
        match &s.target {
            SensorTarget::SpatialPoint { coords, .. } if !coords.is_empty() => {
                let x = coords[0];
                let y = coords.get(1).copied().or_else(|| s.times.first().copied().filter(|_| s.times.len() == 1));
                out.push((s.name.clone(), x, y, first_val));
            }
            SensorTarget::PdeFieldPoint { x, y, .. } => {
                out.push((s.name.clone(), *x, Some(*y), first_val));
            }
            SensorTarget::Channel { .. } => {}
            SensorTarget::SpatialPoint { .. } => {}
        }
    }
    out
}

// =================================================================================================
// Custom egui Painter Plots & Helpers
// =================================================================================================

fn badge_pill(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.gamma_multiply(0.45)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.5).color(fg));
        });
}

fn show_disclaimer_footer(ui: &mut egui::Ui, disclaimer: &str, dark: bool) {
    let text = if disclaimer.trim().is_empty() {
        "Engineering V&V Notice: Inverse estimates and uncertainty bounds depend on model fidelity, sensor calibration, and regularization choices; verify independently before engineering or PE sign-off."
    } else {
        disclaimer
    };
    egui::Frame::new()
        .fill(theme::well_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
        .corner_radius(CornerRadius::same(theme::r_md()))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_top(|ui| {
                icons::show(ui, ic::INFO, 13.0, theme::ink_muted(dark));
                ui.add(egui::Label::new(RichText::new(text).small().color(theme::ink_muted(dark))).wrap());
            });
        });
}

fn paint_profile_curve(ui: &mut egui::Ui, est: &EstimatedUnknown, dark: bool) {
    let xs = &est.profile_coords;
    let ys = &est.profile_values;
    let n = xs.len().min(ys.len());
    if n < 2 {
        return;
    }
    let has_std = est.profile_std.len() == n;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for i in 0..n {
        let s2 = if has_std { 2.0 * est.profile_std[i].abs() } else { 0.0 };
        if ys[i].is_finite() {
            y_min = y_min.min(ys[i] - s2);
            y_max = y_max.max(ys[i] + s2);
        }
    }
    if !y_min.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -1.0;
        y_max = 1.0;
    } else {
        let pad = 0.1 * (y_max - y_min);
        y_min -= pad;
        y_max += pad;
    }
    let x0 = xs[0];
    let x1 = xs[n - 1];
    let dx = (x1 - x0).max(1e-12);

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(220.0), 190.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let plot = Rect::from_min_max(pos2(rect.left() + 56.0, rect.top() + 18.0), pos2(rect.right() - 16.0, rect.bottom() - 24.0));
    if plot.width() < 20.0 || plot.height() < 20.0 {
        return;
    }

    let to_pos = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / dx) as f32;
        let ty = ((y - y_min) / (y_max - y_min)) as f32;
        pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height())
    };

    let ink_m = theme::ink_muted(dark);
    for k in 0..=3 {
        let f = k as f32 / 3.0;
        let y = plot.bottom() - f * plot.height();
        p.hline(plot.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
        let v = y_min + f as f64 * (y_max - y_min);
        p.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, viewkit::fmt2(v), FontId::monospace(10.0), ink_m);
    }
    p.text(pos2(plot.left(), plot.bottom() + 5.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.right(), plot.bottom() + 5.0), Align2::RIGHT_TOP, viewkit::fmt2(x1), FontId::monospace(10.0), ink_m);

    let accent = theme::accent(dark);
    if has_std {
        let band_fill = accent.gamma_multiply(0.22);
        // Draw per-segment quads so non-convex bands fill accurately without triangulation artifacts.
        for i in 0..(n - 1) {
            let q = vec![
                to_pos(xs[i], ys[i] + 2.0 * est.profile_std[i].abs()),
                to_pos(xs[i + 1], ys[i + 1] + 2.0 * est.profile_std[i + 1].abs()),
                to_pos(xs[i + 1], ys[i + 1] - 2.0 * est.profile_std[i + 1].abs()),
                to_pos(xs[i], ys[i] - 2.0 * est.profile_std[i].abs()),
            ];
            p.add(egui::Shape::convex_polygon(q, band_fill, Stroke::NONE));
        }
    }
    let pts: Vec<Pos2> = (0..n).map(|i| to_pos(xs[i], ys[i])).collect();
    p.add(egui::Shape::line(pts.clone(), Stroke::new(2.0, accent)));
    for pt in &pts {
        p.circle_filled(*pt, 2.5, accent);
    }

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let idx = ((fx as f64) * (n - 1) as f64).round() as usize;
        let pt = to_pos(xs[idx], ys[idx]);
        p.vline(pt.x, plot.y_range(), Stroke::new(1.0, ink_m));
        p.circle_filled(pt, 4.0, accent);
        let txt = if has_std {
            format!("s={}  val={} +/- {} (1 sig)", viewkit::fmt2(xs[idx]), viewkit::fmt2(ys[idx]), viewkit::fmt2(est.profile_std[idx]))
        } else {
            format!("s={}  val={}", viewkit::fmt2(xs[idx]), viewkit::fmt2(ys[idx]))
        };
        viewkit::tip(p, rect, hover, &txt, dark);
    }
}

fn paint_sensor_fit_plot(ui: &mut egui::Ui, sf: &SensorFit, dark: bool) {
    let n = sf.measured.len().min(sf.predicted.len());
    if n == 0 {
        return;
    }
    let xs: Vec<f64> = if sf.times.len() == n {
        sf.times.clone()
    } else {
        (0..n).map(|i| i as f64).collect()
    };
    let mut x0 = xs[0];
    let mut x1 = xs[n - 1];
    for &x in &xs {
        x0 = x0.min(x);
        x1 = x1.max(x);
    }
    if (x1 - x0).abs() < 1e-12 {
        x0 -= 0.5;
        x1 += 0.5;
    }
    let dx = x1 - x0;

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for i in 0..n {
        if sf.measured[i].is_finite() {
            y_min = y_min.min(sf.measured[i]);
            y_max = y_max.max(sf.measured[i]);
        }
        if sf.predicted[i].is_finite() {
            y_min = y_min.min(sf.predicted[i]);
            y_max = y_max.max(sf.predicted[i]);
        }
    }
    if !y_min.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -1.0;
        y_max = 1.0;
    } else {
        let pad = 0.1 * (y_max - y_min);
        y_min -= pad;
        y_max += pad;
    }

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(240.0), 250.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    // Top 65% = Measured vs Predicted; Bottom 35% = Residuals
    let main_plot = Rect::from_min_max(pos2(rect.left() + 58.0, rect.top() + 24.0), pos2(rect.right() - 16.0, rect.top() + 158.0));
    let res_plot = Rect::from_min_max(pos2(rect.left() + 58.0, rect.top() + 174.0), pos2(rect.right() - 16.0, rect.bottom() - 22.0));
    if main_plot.width() < 20.0 {
        return;
    }

    let to_main = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / dx) as f32;
        let ty = ((y - y_min) / (y_max - y_min)) as f32;
        pos2(main_plot.left() + tx * main_plot.width(), main_plot.bottom() - ty * main_plot.height())
    };

    let ink_m = theme::ink_muted(dark);
    let grid_c = theme::border_subtle(dark);
    for k in 0..=3 {
        let f = k as f32 / 3.0;
        let y = main_plot.bottom() - f * main_plot.height();
        p.hline(main_plot.x_range(), y, Stroke::new(1.0, grid_c));
        let v = y_min + f as f64 * (y_max - y_min);
        p.text(pos2(main_plot.left() - 6.0, y), Align2::RIGHT_CENTER, viewkit::fmt2(v), FontId::monospace(10.0), ink_m);
    }

    let col_pred = theme::accent(dark);
    let col_meas = theme::warn(dark);
    if n >= 2 {
        let pred_pts: Vec<Pos2> = (0..n).map(|i| to_main(xs[i], sf.predicted[i])).collect();
        p.add(egui::Shape::line(pred_pts, Stroke::new(2.0, col_pred)));
    } else {
        p.circle_filled(to_main(xs[0], sf.predicted[0]), 4.5, col_pred);
    }
    let dot_stride = (n / 120).max(1);
    for i in (0..n).step_by(dot_stride) {
        p.circle_filled(to_main(xs[i], sf.measured[i]), 3.0, col_meas);
    }

    // Legend
    p.text(
        pos2(main_plot.left() + 4.0, rect.top() + 11.0),
        Align2::LEFT_CENTER,
        format!("{} — Measured (dots) vs Predicted (line)", sf.name),
        FontId::proportional(11.0),
        theme::ink_secondary(dark),
    );

    // Residuals panel
    let max_res = sf
        .residuals
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v.abs())
        .fold(0.0f64, f64::max)
        .max(1e-12);
    let mid_y = res_plot.center().y;
    p.hline(res_plot.x_range(), mid_y, Stroke::new(1.0, grid_c));
    p.text(pos2(res_plot.left() - 6.0, res_plot.top()), Align2::RIGHT_TOP, format!("+{max_res:.2e}"), FontId::monospace(9.5), ink_m);
    p.text(pos2(res_plot.left() - 6.0, res_plot.bottom()), Align2::RIGHT_BOTTOM, format!("-{max_res:.2e}"), FontId::monospace(9.5), ink_m);
    p.text(pos2(res_plot.left(), res_plot.bottom() + 4.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(pos2(res_plot.right(), res_plot.bottom() + 4.0), Align2::RIGHT_TOP, viewkit::fmt2(x1), FontId::monospace(10.0), ink_m);
    for i in (0..n).step_by(dot_stride) {
        let r = sf.residuals.get(i).copied().unwrap_or(sf.predicted[i] - sf.measured[i]);
        let tx = ((xs[i] - x0) / dx) as f32;
        let px = res_plot.left() + tx * res_plot.width();
        let py = mid_y - ((r / max_res).clamp(-1.0, 1.0) as f32) * (res_plot.height() * 0.45);
        p.line_segment([pos2(px, mid_y), pos2(px, py)], Stroke::new(1.4, col_meas));
        p.circle_filled(pos2(px, py), 2.0, col_meas);
    }

    if let Some(hover) = resp.hover_pos()
        && (main_plot.contains(hover) || res_plot.contains(hover))
    {
        let fx = ((hover.x - main_plot.left()) / main_plot.width()).clamp(0.0, 1.0);
        let qx = x0 + fx as f64 * dx;
        let best = (0..n)
            .min_by(|&a, &b| (xs[a] - qx).abs().total_cmp(&(xs[b] - qx).abs()))
            .unwrap_or(0);
        let px = main_plot.left() + (((xs[best] - x0) / dx) as f32) * main_plot.width();
        p.vline(px, main_plot.top()..=res_plot.bottom(), Stroke::new(1.0, ink_m));
        let r = sf.residuals.get(best).copied().unwrap_or(sf.predicted[best] - sf.measured[best]);
        viewkit::tip(
            p,
            rect,
            hover,
            &format!("t={}  meas={}  pred={}  res={:+.2e}", viewkit::fmt2(xs[best]), viewkit::fmt2(sf.measured[best]), viewkit::fmt2(sf.predicted[best]), r),
            dark,
        );
    }
}

fn paint_reconstructed_1d(
    ui: &mut egui::Ui,
    xs: &[f64],
    vals: &[f64],
    sensors: &[(String, f64, Option<f64>, Option<f64>)],
    height: f32,
    dark: bool,
) {
    let n = xs.len().min(vals.len());
    if n < 2 {
        return;
    }
    let x0 = xs[0];
    let x1 = xs[n - 1];
    let dx = (x1 - x0).max(1e-12);
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &v in &vals[..n] {
        if v.is_finite() {
            y_min = y_min.min(v);
            y_max = y_max.max(v);
        }
    }
    for (_, _, _, mv) in sensors {
        if let Some(v) = mv
            && v.is_finite()
        {
            y_min = y_min.min(*v);
            y_max = y_max.max(*v);
        }
    }
    if !y_min.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -1.0;
        y_max = 1.0;
    } else {
        let pad = 0.1 * (y_max - y_min);
        y_min -= pad;
        y_max += pad;
    }

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(260.0), height), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let plot = Rect::from_min_max(pos2(rect.left() + 58.0, rect.top() + 20.0), pos2(rect.right() - 18.0, rect.bottom() - 28.0));
    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }

    let to_pos = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / dx) as f32;
        let ty = ((y - y_min) / (y_max - y_min)) as f32;
        pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height())
    };

    let ink_m = theme::ink_muted(dark);
    for k in 0..=4 {
        let f = k as f32 / 4.0;
        let y = plot.bottom() - f * plot.height();
        p.hline(plot.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
        let v = y_min + f as f64 * (y_max - y_min);
        p.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, viewkit::fmt2(v), FontId::monospace(10.0), ink_m);
    }
    p.text(pos2(plot.left(), plot.bottom() + 6.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.right(), plot.bottom() + 6.0), Align2::RIGHT_TOP, format!("x = {}", viewkit::fmt2(x1)), FontId::monospace(10.0), ink_m);

    let pts: Vec<Pos2> = (0..n).map(|i| to_pos(xs[i], vals[i])).collect();
    p.add(egui::Shape::line(pts, Stroke::new(2.2, theme::accent(dark))));

    // Overlay sensors
    for (name, sx, _, mv) in sensors {
        let sy = mv.unwrap_or_else(|| {
            let idx = (0..n).min_by(|&a, &b| (xs[a] - *sx).abs().total_cmp(&(xs[b] - *sx).abs())).unwrap_or(0);
            vals[idx]
        });
        let pt = to_pos(*sx, sy);
        if plot.expand(4.0).contains(pt) {
            p.circle_filled(pt, 5.5, Color32::WHITE);
            p.circle_filled(pt, 3.8, theme::error(dark));
            p.text(
                pos2(pt.x, pt.y - 9.0),
                Align2::CENTER_BOTTOM,
                name.as_str(),
                FontId::proportional(10.5),
                theme::ink_primary(dark),
            );
        }
    }

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let idx = ((fx as f64) * (n - 1) as f64).round() as usize;
        let pt = to_pos(xs[idx], vals[idx]);
        p.vline(pt.x, plot.y_range(), Stroke::new(1.0, ink_m));
        p.circle_filled(pt, 3.5, theme::accent(dark));
        viewkit::tip(p, rect, hover, &format!("x={}  u={}", viewkit::fmt2(xs[idx]), viewkit::fmt2(vals[idx])), dark);
    }
}

fn paint_reconstructed_2d(
    ui: &mut egui::Ui,
    st: &mut InvUiState,
    xs: &[f64],
    ys: &[f64],
    vals: &[f64],
    sensors: &[(String, f64, Option<f64>, Option<f64>)],
    slice_overlay: Option<(bool, f64)>,
    height: f32,
    dark: bool,
) {
    let nx = xs.len();
    let ny = ys.len();
    if nx < 2 || ny < 2 || vals.len() < nx * ny {
        return;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in &vals[..(nx * ny)] {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || (hi - lo).abs() < 1e-12 {
        lo = 0.0;
        hi = 1.0;
    }

    let tex_key = viewkit::hash_with(|h| {
        use std::hash::Hash;
        nx.hash(h);
        ny.hash(h);
        st.field_cmap.hash(h);
        lo.to_bits().hash(h);
        hi.to_bits().hash(h);
        for &v in &vals[..(nx * ny)] {
            v.to_bits().hash(h);
        }
    });
    if st.field_tex_key != tex_key || st.field_tex.is_none() {
        st.field_tex_rev = st.field_tex_rev.wrapping_add(1);
        let mut rgba = vec![0u8; nx * ny * 4];
        for row in 0..ny {
            let iy = ny - 1 - row;
            for ix in 0..nx {
                let v = vals[ix * ny + iy];
                let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32;
                let c = View3D::eval_colormap(st.field_cmap, t);
                let off = (row * nx + ix) * 4;
                rgba[off] = c.r();
                rgba[off + 1] = c.g();
                rgba[off + 2] = c.b();
                rgba[off + 3] = 255;
            }
        }
        let img = ColorImage::from_rgba_unmultiplied([nx, ny], &rgba);
        st.field_tex = Some(ui.ctx().load_texture(
            format!("inv_2d_{tex_key}_{}", st.field_tex_rev),
            img,
            TextureOptions::LINEAR,
        ));
        st.field_tex_key = tex_key;
    }

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(280.0), height), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let plot = Rect::from_min_max(pos2(rect.left() + 54.0, rect.top() + 16.0), pos2(rect.right() - 82.0, rect.bottom() - 28.0));
    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }

    if let Some(tex) = &st.field_tex {
        p.image(tex.id(), plot, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    }
    p.rect_stroke(plot, 0.0, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Outside);

    // Optional 1D cross-section slice indicator line
    if let Some((horiz, frac)) = slice_overlay {
        let f = frac.clamp(0.0, 1.0) as f32;
        let line_col = Color32::from_rgba_unmultiplied(255, 255, 255, 220);
        let halo_col = Color32::from_rgba_unmultiplied(0, 0, 0, 140);
        if horiz {
            let y = plot.bottom() - f * plot.height();
            p.hline(plot.x_range(), y, Stroke::new(3.0, halo_col));
            p.hline(plot.x_range(), y, Stroke::new(1.4, line_col));
        } else {
            let x = plot.left() + f * plot.width();
            p.vline(x, plot.y_range(), Stroke::new(3.0, halo_col));
            p.vline(x, plot.y_range(), Stroke::new(1.4, line_col));
        }
    }

    let x0 = xs[0];
    let x1 = xs[nx - 1];
    let y0 = ys[0];
    let y1 = ys[ny - 1];
    let dx = (x1 - x0).max(1e-12);
    let dy = (y1 - y0).max(1e-12);
    let ink_m = theme::ink_muted(dark);
    p.text(pos2(plot.left(), plot.bottom() + 6.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.right(), plot.bottom() + 6.0), Align2::RIGHT_TOP, viewkit::fmt2(x1), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.left() - 6.0, plot.bottom()), Align2::RIGHT_BOTTOM, viewkit::fmt2(y0), FontId::monospace(10.0), ink_m);
    p.text(pos2(plot.left() - 6.0, plot.top()), Align2::RIGHT_TOP, viewkit::fmt2(y1), FontId::monospace(10.0), ink_m);

    // High-contrast sensor markers
    for (name, sx, sy_opt, _) in sensors {
        let Some(sy) = sy_opt else { continue };
        let tx = ((*sx - x0) / dx) as f32;
        let ty = ((*sy - y0) / dy) as f32;
        let pt = pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height());
        if plot.expand(4.0).contains(pt) {
            p.circle_filled(pt, 6.0, Color32::WHITE);
            p.circle_stroke(pt, 6.0, Stroke::new(1.2, Color32::BLACK));
            p.circle_filled(pt, 3.2, Color32::from_rgb(220, 40, 40));
            let g = p.layout_no_wrap(name.clone(), FontId::proportional(10.5), Color32::WHITE);
            let pill = Rect::from_min_size(pos2(pt.x + 8.0, pt.y - g.size().y * 0.5 - 2.0), g.size() + vec2(8.0, 4.0));
            p.rect_filled(pill, 3.0, Color32::from_black_alpha(185));
            p.galley(pos2(pill.left() + 4.0, pill.top() + 2.0), g, Color32::WHITE);
        }
    }

    // Colorbar legend
    let bar = Rect::from_min_max(pos2(plot.right() + 12.0, plot.top()), pos2(plot.right() + 26.0, plot.bottom()));
    let n_seg = 48;
    for k in 0..n_seg {
        let t0 = k as f32 / n_seg as f32;
        let t1 = (k + 1) as f32 / n_seg as f32;
        let c = View3D::eval_colormap(st.field_cmap, 0.5 * (t0 + t1));
        let seg = Rect::from_min_max(
            pos2(bar.left(), bar.bottom() - t1 * bar.height()),
            pos2(bar.right(), bar.bottom() - t0 * bar.height()),
        );
        p.rect_filled(seg, 0.0, c);
    }
    p.rect_stroke(bar, 0.0, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Outside);
    p.text(pos2(bar.right() + 5.0, bar.top()), Align2::LEFT_TOP, viewkit::fmt2(hi), FontId::monospace(10.0), ink_m);
    p.text(
        pos2(bar.right() + 5.0, bar.center().y),
        Align2::LEFT_CENTER,
        viewkit::fmt2(0.5 * (lo + hi)),
        FontId::monospace(10.0),
        ink_m,
    );
    p.text(pos2(bar.right() + 5.0, bar.bottom()), Align2::LEFT_BOTTOM, viewkit::fmt2(lo), FontId::monospace(10.0), ink_m);

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let fy = ((plot.bottom() - hover.y) / plot.height()).clamp(0.0, 1.0);
        let ix = ((fx as f64) * (nx - 1) as f64).round() as usize;
        let iy = ((fy as f64) * (ny - 1) as f64).round() as usize;
        viewkit::tip(
            p,
            rect,
            hover,
            &format!("({}, {}) = {}", viewkit::fmt2(xs[ix]), viewkit::fmt2(ys[iy]), viewkit::fmt2(vals[ix * ny + iy])),
            dark,
        );
    }
}

fn paint_slice_1d(ui: &mut egui::Ui, coords: &[f64], vals: &[f64], axis_label: &str, dark: bool) {
    let n = coords.len().min(vals.len());
    if n < 2 {
        return;
    }
    let x0 = coords[0];
    let x1 = coords[n - 1];
    let dx = (x1 - x0).max(1e-12);
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &v in &vals[..n] {
        if v.is_finite() {
            y_min = y_min.min(v);
            y_max = y_max.max(v);
        }
    }
    if !y_min.is_finite() || (y_max - y_min).abs() < 1e-12 {
        y_min = -1.0;
        y_max = 1.0;
    } else {
        let pad = 0.1 * (y_max - y_min);
        y_min -= pad;
        y_max += pad;
    }

    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(240.0), 175.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, theme::r_sm() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_subtle(dark)), StrokeKind::Inside);

    let plot = Rect::from_min_max(pos2(rect.left() + 58.0, rect.top() + 14.0), pos2(rect.right() - 18.0, rect.bottom() - 24.0));
    if plot.width() < 24.0 || plot.height() < 24.0 {
        return;
    }
    let to_pos = |x: f64, y: f64| -> Pos2 {
        let tx = ((x - x0) / dx) as f32;
        let ty = ((y - y_min) / (y_max - y_min)) as f32;
        pos2(plot.left() + tx * plot.width(), plot.bottom() - ty * plot.height())
    };
    let ink_m = theme::ink_muted(dark);
    for k in 0..=3 {
        let f = k as f32 / 3.0;
        let y = plot.bottom() - f * plot.height();
        p.hline(plot.x_range(), y, Stroke::new(1.0, theme::border_subtle(dark)));
        let v = y_min + f as f64 * (y_max - y_min);
        p.text(pos2(plot.left() - 6.0, y), Align2::RIGHT_CENTER, viewkit::fmt2(v), FontId::monospace(10.0), ink_m);
    }
    p.text(pos2(plot.left(), plot.bottom() + 5.0), Align2::LEFT_TOP, viewkit::fmt2(x0), FontId::monospace(10.0), ink_m);
    p.text(
        pos2(plot.right(), plot.bottom() + 5.0),
        Align2::RIGHT_TOP,
        format!("{axis_label} = {}", viewkit::fmt2(x1)),
        FontId::monospace(10.0),
        ink_m,
    );
    let pts: Vec<Pos2> = (0..n).map(|i| to_pos(coords[i], vals[i])).collect();
    p.add(egui::Shape::line(pts, Stroke::new(2.0, theme::accent(dark))));

    if let Some(hover) = resp.hover_pos()
        && plot.contains(hover)
    {
        let fx = ((hover.x - plot.left()) / plot.width()).clamp(0.0, 1.0);
        let idx = ((fx as f64) * (n - 1) as f64).round() as usize;
        let pt = to_pos(coords[idx], vals[idx]);
        p.vline(pt.x, plot.y_range(), Stroke::new(1.0, ink_m));
        p.circle_filled(pt, 3.5, theme::accent(dark));
        viewkit::tip(
            p,
            rect,
            hover,
            &format!("{axis_label}={}  u={}", viewkit::fmt2(coords[idx]), viewkit::fmt2(vals[idx])),
            dark,
        );
    }
}

// =================================================================================================
// Built-in Quick-Start Presets (for one-click setup testing)
// =================================================================================================

fn preset_steady_heat_bc() -> InverseSetup {
    // 1D rod L=1, k=1, q=0, T(0)=300 K, true T(1)=400 K -> T(x) = 300 + 100 x
    let mut s = InverseSetup::default();
    s.pde = Some(InversePdeSpec::SteadyHeat1d { length: 1.0, k: 1.0, q: 0.0 });
    s.known_bcs = vec![InverseKnownBc {
        side: BoundarySide::Left,
        bc_kind: BcKind::Dirichlet,
        value: 300.0,
        robin_h: 0.0,
        is_initial: false,
        profile: Vec::new(),
    }];
    s.sensors = [0.2, 0.4, 0.6, 0.8]
        .iter()
        .enumerate()
        .map(|(i, &x)| InverseSensor {
            name: format!("TC_{}", i + 1),
            target: SensorTarget::SpatialPoint { coords: vec![x], channel: 0 },
            times: vec![0.0],
            values: vec![300.0 + 100.0 * x],
            noise_std: 0.5,
            weight: 1.0,
            unit: "K".into(),
        })
        .collect();
    s.unknowns = vec![InverseUnknown {
        name: "T_right".into(),
        role: UnknownRole::BoundaryCondition,
        target: UnknownTarget::BoundaryProfile {
            side: BoundarySide::Right,
            bc_kind: BcKind::Dirichlet,
            n_knots: 2,
            domain: (0.0, 1.0),
        },
        lo: 250.0,
        hi: 600.0,
        initial: Some(340.0),
        prior_mean: None,
        prior_std: None,
        unit: "K".into(),
    }];
    s.settings.method = InverseMethod::Pinn;
    s.settings.pinn_epochs = 400;
    s
}

fn preset_damped_oscillator() -> InverseSetup {
    let wn = 3.2f64;
    let zeta = 0.18f64;
    let wd = wn * (1.0 - zeta * zeta).sqrt();
    let ts: Vec<f64> = (0..=25).map(|i| i as f64 * 0.16).collect();
    let vs: Vec<f64> = ts
        .iter()
        .map(|&t| (-zeta * wn * t).exp() * ((wd * t).cos() + (zeta * wn / wd) * (wd * t).sin()))
        .collect();
    let mut s = InverseSetup::default();
    s.pde = Some(InversePdeSpec::DampedOscillator { t_end: 4.0, omega_n: 2.5, zeta: 0.1 });
    s.sensors = vec![InverseSensor {
        name: "Disp_x".into(),
        target: SensorTarget::Channel { channel: "x".into() },
        times: ts,
        values: vs,
        noise_std: 0.01,
        weight: 1.0,
        unit: "m".into(),
    }];
    s.unknowns = vec![
        InverseUnknown {
            name: "omega_n".into(),
            role: UnknownRole::Parameter,
            target: UnknownTarget::PdeCoeff("omega_n".into()),
            lo: 0.5,
            hi: 10.0,
            initial: Some(2.2),
            prior_mean: None,
            prior_std: None,
            unit: "rad/s".into(),
        },
        InverseUnknown {
            name: "zeta".into(),
            role: UnknownRole::Parameter,
            target: UnknownTarget::PdeCoeff("zeta".into()),
            lo: 0.01,
            hi: 0.9,
            initial: Some(0.1),
            prior_mean: None,
            prior_std: None,
            unit: "".into(),
        },
    ];
    s.settings.method = InverseMethod::MapGaussNewton;
    s
}

fn preset_poisson_2d_bc() -> InverseSetup {
    // 2D Laplace/Poisson on [0,1]^2 with u=0 on Left/Right/Bottom, u(x,1)=100*sin(pi*x)
    // Analytic harmonic solution: u(x, y) = 100 * sin(pi*x) * sinh(pi*y) / sinh(pi)
    let sinh_pi = std::f64::consts::PI.sinh();
    let mut s = InverseSetup::default();
    s.pde = Some(InversePdeSpec::Poisson2d { lx: 1.0, ly: 1.0, k: 1.0, source: 0.0 });
    s.known_bcs = vec![
        InverseKnownBc { side: BoundarySide::Left, bc_kind: BcKind::Dirichlet, value: 0.0, robin_h: 0.0, is_initial: false, profile: Vec::new() },
        InverseKnownBc { side: BoundarySide::Right, bc_kind: BcKind::Dirichlet, value: 0.0, robin_h: 0.0, is_initial: false, profile: Vec::new() },
        InverseKnownBc { side: BoundarySide::Bottom, bc_kind: BcKind::Dirichlet, value: 0.0, robin_h: 0.0, is_initial: false, profile: Vec::new() },
    ];
    let mut idx = 1usize;
    for &x in &[0.25, 0.5, 0.75] {
        for &y in &[0.4, 0.75] {
            let val = 100.0 * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sinh() / sinh_pi;
            s.sensors.push(InverseSensor {
                name: format!("P{idx}"),
                target: SensorTarget::SpatialPoint { coords: vec![x, y], channel: 0 },
                times: vec![0.0],
                values: vec![val],
                noise_std: 0.5,
                weight: 1.0,
                unit: "K".into(),
            });
            idx += 1;
        }
    }
    s.unknowns = vec![InverseUnknown {
        name: "T_top".into(),
        role: UnknownRole::BoundaryCondition,
        target: UnknownTarget::BoundaryProfile {
            side: BoundarySide::Top,
            bc_kind: BcKind::Dirichlet,
            n_knots: 5,
            domain: (0.0, 1.0),
        },
        lo: 0.0,
        hi: 150.0,
        initial: Some(40.0),
        prior_mean: None,
        prior_std: None,
        unit: "K".into(),
    }];
    s.settings.method = InverseMethod::Pinn;
    s.settings.pinn_epochs = 400;
    s
}
