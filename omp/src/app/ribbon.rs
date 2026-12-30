//! Workflow ribbon, workspace/sub-view model, shared command registry, and bottom status bar.
//!
//! Layout structure:
//! - Left: 100 px Workflow selector block + 92 px Study Type selector block (both always visible)
//! - Center: 24 px workflow-filtered tab strip (short tab names: `Geometry`, `Model`, `Study`,
//!   `Case Setup`, `Optimization`, `Lifecycle`, `ROM`, `Integrate`, `Results`, `Live`, plus
//!   contextual `Sub-assembly` tab and `Search app ⌘K`) over a responsive command-groups row
//!   (72 px full, 32 px compact, 0 px tabs-only; collapses groups from the right into dropdown
//!   buttons without ever crowding the Run group)
//! - Right: Run / Stop split button with case count & time-span readout (never collapses)
//! - Bottom: 26 px status bar with Model check / Log / Jobs drawer triggers, live progress bar,
//!   contextual one-line hint, unit system, and hardware summary.

use super::availability::{Availability, Gate};
use super::canvas::{MapColorMode, Selection};
use super::doc::{Doc, RunMode};
use super::export_menu::ExportKind;
use super::icons::{self, Icon, ui as ic, views as vi};
use super::results::RTab;
use super::{BottomTab, PrefsTab, theme, viewkit};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Layout, Margin, Rect, RichText, Sense, Stroke,
    StrokeKind, UiBuilder, Vec2, pos2, vec2,
};
use omp::model::{StudyKind, WorkflowKind};

/// Temp-data key of the empty groups area that the ribbon leaves for the Geometry switchers and tools.
pub const GEOM_GROUPS_RECT: &str = "omp_geom_groups_rect";

/// A shortcut with the platform command key.
macro_rules! cmd {
    ($key:literal) => {
        if cfg!(target_os = "macos") { concat!("⌘", $key) } else { concat!("Ctrl+", $key) }
    };
}

/// Width of the leftmost Workflow switcher block in the ribbon.
pub const W_WORKFLOW_BLOCK: f32 = 100.0;

/// High-level engineering workflow selected from the leftmost ribbon dropdown.
/// Tailors visible ribbon tabs, command groups, and quick-setup controls to the active task.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Workflow {
    #[default]
    Analysis,
    Realtime,
    Optimization,
    Lifecycle,
    Rom,
    Inverse,
    Integration,
}

impl Workflow {
    pub const ALL: [Workflow; 7] = [
        Workflow::Analysis,
        Workflow::Realtime,
        Workflow::Optimization,
        Workflow::Lifecycle,
        Workflow::Rom,
        Workflow::Inverse,
        Workflow::Integration,
    ];

    pub const fn to_model(self) -> WorkflowKind {
        match self {
            Workflow::Analysis => WorkflowKind::Analysis,
            Workflow::Realtime => WorkflowKind::Realtime,
            Workflow::Optimization => WorkflowKind::Optimization,
            Workflow::Lifecycle => WorkflowKind::Lifecycle,
            Workflow::Rom => WorkflowKind::Rom,
            Workflow::Inverse => WorkflowKind::Inverse,
            Workflow::Integration => WorkflowKind::Integration,
        }
    }

    pub const fn from_model(k: WorkflowKind) -> Self {
        match k {
            WorkflowKind::Analysis => Workflow::Analysis,
            WorkflowKind::Realtime => Workflow::Realtime,
            WorkflowKind::Optimization => Workflow::Optimization,
            WorkflowKind::Lifecycle => Workflow::Lifecycle,
            WorkflowKind::Rom => Workflow::Rom,
            WorkflowKind::Inverse => Workflow::Inverse,
            WorkflowKind::Integration => Workflow::Integration,
        }
    }

    /// The one display name of the workflow.
    pub const fn title(self) -> &'static str {
        match self {
            Workflow::Analysis => "Analysis",
            Workflow::Realtime => "Live",
            Workflow::Optimization => "Optimize",
            Workflow::Lifecycle => "Lifecycle",
            Workflow::Rom => "ROM / PINN",
            Workflow::Inverse => "Inverse",
            Workflow::Integration => "Integrate",
        }
    }

    /// Concise one-line description shown in the Workflow dropdown menu for discoverability.
    pub const fn description(self) -> &'static str {
        match self {
            Workflow::Analysis => "Multiphysics modeling, simulation studies, sweeps & results",
            Workflow::Realtime => "Interactive live simulation, controls, gamepad, sensors & HIL",
            Workflow::Optimization => "Parametric & topology optimization, DOE & Monte Carlo UQ",
            Workflow::Lifecycle => "Fatigue & bearing life, ASME structural codes & reliability",
            Workflow::Rom => "PINO / PINNs, 3D field ROMs (POD/DMD/OpInf), surrogates & DOE training",
            Workflow::Inverse => "Estimate boundary & initial conditions from sensor measurements via PINN, PINO, adjoint or MAP",
            Workflow::Integration => "FMU co-sim, SPICE/Touchstone, DAQ calibration, code & workers",
        }
    }

    pub const fn icon(self) -> Icon {
        match self {
            Workflow::Analysis => vi::ANIMATION,
            Workflow::Realtime => ic::GAMEPAD,
            Workflow::Optimization => vi::OPTIMIZE,
            Workflow::Lifecycle => vi::LOOP,
            Workflow::Rom => vi::SURFACE,
            Workflow::Inverse => vi::TARGET,
            Workflow::Integration => ic::LINK,
        }
    }

    pub fn accent(self, dark: bool) -> Color32 {
        match self {
            Workflow::Analysis => theme::accent(dark),
            Workflow::Realtime => theme::success(dark),
            Workflow::Optimization => theme::domain_color(omp::library::Domain::Acoustic, dark),
            Workflow::Lifecycle => theme::domain_color(omp::library::Domain::Heat, dark),
            Workflow::Rom => theme::domain_color(omp::library::Domain::Gas, dark),
            Workflow::Inverse => theme::domain_color(omp::library::Domain::Duct, dark),
            Workflow::Integration => theme::domain_color(omp::library::Domain::Shaft, dark),
        }
    }

    /// Ordered workspace tabs applicable to this workflow (before model-specific `Geometry` filtering).
    pub const fn workspaces(self) -> &'static [Workspace] {
        match self {
            Workflow::Analysis => &[
                Workspace::Geometry,
                Workspace::Model,
                Workspace::Study,
                Workspace::CaseSetup,
                Workspace::Results,
            ],
            Workflow::Realtime => &[
                Workspace::Geometry,
                Workspace::Model,
                Workspace::Study,
                Workspace::Live,
                Workspace::Results,
            ],
            Workflow::Optimization => &[
                Workspace::Geometry,
                Workspace::Model,
                Workspace::Study,
                Workspace::CaseSetup,
                Workspace::Optimize,
                Workspace::Results,
            ],
            Workflow::Lifecycle => &[
                Workspace::Geometry,
                Workspace::Model,
                Workspace::Study,
                Workspace::CaseSetup,
                Workspace::Lifecycle,
                Workspace::Results,
            ],
            Workflow::Rom => &[
                Workspace::Geometry,
                Workspace::Model,
                Workspace::Study,
                Workspace::CaseSetup,
                Workspace::Rom,
                Workspace::Results,
            ],
            Workflow::Inverse => &[
                Workspace::Geometry,
                Workspace::Model,
                Workspace::Study,
                Workspace::CaseSetup,
                Workspace::Inverse,
                Workspace::Results,
            ],
            Workflow::Integration => &[
                Workspace::Geometry,
                Workspace::Model,
                Workspace::Study,
                Workspace::CaseSetup,
                Workspace::Integrate,
                Workspace::Results,
            ],
        }
    }

    /// Run modes offered in the Run split-button dropdown for this workflow.
    pub const fn allowed_run_modes(self) -> &'static [RunMode] {
        match self {
            Workflow::Analysis => &[RunMode::Study],
            Workflow::Realtime => &[RunMode::Live, RunMode::Study],
            Workflow::Optimization => &[RunMode::Optimization, RunMode::Doe, RunMode::MonteCarlo, RunMode::Study],
            Workflow::Lifecycle => &[RunMode::Study, RunMode::MonteCarlo],
            Workflow::Rom => &[RunMode::Study, RunMode::Doe, RunMode::MonteCarlo, RunMode::Optimization],
            Workflow::Inverse => &[RunMode::Inverse, RunMode::Study],
            Workflow::Integration => &[RunMode::Study],
        }
    }

    pub fn includes(self, ws: Workspace) -> bool {
        self.workspaces().contains(&ws)
    }

    /// Primary setup tab opened when switching to this workflow.
    pub const fn default_workspace(self) -> Workspace {
        match self {
            Workflow::Analysis => Workspace::Model,
            Workflow::Realtime => Workspace::Live,
            Workflow::Optimization => Workspace::Optimize,
            Workflow::Lifecycle => Workspace::Lifecycle,
            Workflow::Rom => Workspace::Rom,
            Workflow::Inverse => Workspace::Inverse,
            Workflow::Integration => Workspace::Integrate,
        }
    }

    /// Natural owning workflow when jumping directly to a workspace (e.g. from Command Palette or tree).
    pub const fn for_workspace(ws: Workspace) -> Workflow {
        match ws {
            Workspace::Live => Workflow::Realtime,
            Workspace::Optimize => Workflow::Optimization,
            Workspace::Lifecycle => Workflow::Lifecycle,
            Workspace::Rom => Workflow::Rom,
            Workspace::Inverse => Workflow::Inverse,
            Workspace::Integrate => Workflow::Integration,
            Workspace::Geometry
            | Workspace::Model
            | Workspace::Study
            | Workspace::CaseSetup
            | Workspace::Results => Workflow::Analysis,
        }
    }
}

/// Top-level workspace tabs (short labels; filtered per active [`Workflow`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Workspace {
    Geometry,
    #[default]
    Model,
    Study,
    CaseSetup,
    Optimize,
    Lifecycle,
    Rom,
    Inverse,
    Integrate,
    Results,
    Live,
}

impl Workspace {
    pub const fn label(self) -> &'static str {
        match self {
            Workspace::Geometry => "Geometry",
            Workspace::Model => "Model",
            Workspace::Study => "Study",
            Workspace::CaseSetup => "Case setup",
            Workspace::Optimize => "Optimize",
            Workspace::Lifecycle => "Lifecycle",
            Workspace::Rom => "ROM / PINN",
            Workspace::Inverse => "Inverse",
            Workspace::Integrate => "Integrate",
            Workspace::Results => "Results",
            Workspace::Live => "Live",
        }
    }
}

/// Ordered ribbon tabs currently visible for `d` (filtered by active workflow and model capabilities).
pub fn visible_workspaces(d: &Doc) -> Vec<Workspace> {
    let show_geom = d.has_geometry() || d.workspace == Workspace::Geometry || d.geom_editor.cad_ui.scratch;
    d.workflow
        .workspaces()
        .iter()
        .copied()
        .filter(|&ws| match ws {
            Workspace::Geometry => show_geom,
            // Live stays visible inside the Realtime workflow (shows "Switch to Transient" guidance when Static)
            Workspace::Live => true,
            _ => true,
        })
        .collect()
}

/// Sub-view inside the `Geometry` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GeomSubView {
    #[default]
    Cad,
    Sketch,
    Assembly,
    Interfaces,
    Mesh,
}

/// Sub-view inside the `Model` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ModelSubView {
    #[default]
    Map,
    Split,
    View3d,
    Subassembly,
}

/// Sub-view inside the `Study` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StudySubView {
    #[default]
    Run,
    Outputs,
}

/// Sub-view inside the `Case Setup` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CaseSubView {
    #[default]
    Cases,
    Outputs,
}

/// Sub-view inside the `Optimization` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OptSubView {
    #[default]
    Problem,
    McSetup,
    Calibrate,
    Designs,
    Compare,
    Surface,
    Topology,
    Convergence,
    Sensitivity,
    Matrix,
    Uncertainty,
}

/// Sub-view inside the `Lifecycle` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LifeSubView {
    #[default]
    Fatigue,
    ComponentLife,
    Codes,
    Reliability,
    UqSetup,
}

/// Sub-view inside the `ROM` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RomSubView {
    #[default]
    Explorer,
    Pino,
    Surrogates,
    Training,
}

/// Sub-view inside the `Inverse` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InverseSubView {
    #[default]
    Setup,
    Results,
    Field,
}

/// Sub-view inside the `Integrate` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IntegrateSubView {
    #[default]
    Calibrate,
    Code,
    Scripts,
    Workers,
}

/// Content shown inside the single floating/docked right-hand inspector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InspectorPage {
    #[default]
    None,
    /// Active selection properties (map component/connection, CAD feature, or Results 3D/channels).
    Selection,
    /// Component library browser.
    Library,
    /// Built-in AI assistant chat & MCP setup.
    Assistant,
    /// Model overview & description.
    ModelInfo,
}

/// Full-height modal-free sheet covering the workspace beside the project tree (`Esc` closes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ActiveSheet {
    #[default]
    None,
    Materials,
    Tables,
    Code,
    PcbReview,
    Export,
    Preferences,
    Manual,
}

/// Unified action emitted by the workflow ribbon, command palette, or status bar.
#[derive(Clone, Debug)]
pub enum RibbonAction {
    SetWorkflow(Workflow),
    SwitchWorkspace(Workspace),
    SetGeomSub(GeomSubView),
    SetModelSub(ModelSubView),
    SetStudySub(StudySubView),
    SetCaseSub(CaseSubView),
    SetOptSub(OptSubView),
    SetLifeSub(LifeSubView),
    SetRomSub(RomSubView),
    SetInverseSub(InverseSubView),
    SetIntegrateSub(IntegrateSubView),
    ExploreInverseInRom,
    ExploreInverseInPino,
    ApplyInverseToModel,
    OpenPinoBcLab,
    SetResultsTab(RTab),
    SetDesignSpaceTab(super::opt_view::DsTab),
    OpenDesignExplorer,
    ApplySelectedCandidate,
    AddSelectedCandidateAsCase,
    InspectSelectedCandidateFull,
    SetStudyKind(StudyKind),
    OpenSheet(ActiveSheet),
    ToggleInspector(InspectorPage),
    OpenCommandPalette,
    ToggleDrawer(BottomTab),
    // Run actions
    RunSelected,
    RunStudy,
    RunLive,
    RunOptimization,
    RunDoe,
    RunMonteCarlo,
    RunInverse,
    StopRun,
    // Model map actions
    ToggleConnectMode,
    ToggleEditRoutes,
    AutoConnect,
    DisconnectSelected,
    TidyMap,
    AlignSelected,
    ZoomFitMap,
    ToggleSnap,
    AddNote,
    EnterSubassembly,
    FinishSubassembly,
    OpenSubExposure,
    SetMapColorMode(MapColorMode),
    // Study & automation actions
    AddCase,
    AddParameter,
    ToggleRecordScript,
    OpenScriptDialog,
    OpenHardware,
    OpenRemoteWorkers,
    // Geometry / CAD actions
    AddGeometry,
    CadCommand(&'static str),
    ImportGeometry,
    GenerateMesh,
    AddGeomInterface,
    AddGeomToMap,
    ToggleGeomModelPreview,
    // Results 3D filters & plot actions
    ToggleResultFilter(&'static str),
    OpenRenderExport,
    CopyScreenshot,
    // Dialogs
    OpenRobotImport,
    OpenExport(ExportKind),
    Preferences(PrefsTab),
    // File, edit and view commands
    NewModel,
    OpenModel,
    Save,
    SaveAs,
    SaveWithResults,
    CloseTab,
    GoHome,
    Undo,
    Redo,
    CopySelected,
    PasteClipboard,
    DuplicateSelected,
    ToggleModelPreview,
    // Live session controls
    LiveTogglePause,
    LiveReset,
    LiveToggleRecord,
    LiveToggleOption(&'static str),
}

const NEEDS_TRANSIENT: &str = "Needs a transient study";

fn transient(d: &Doc) -> bool {
    d.project.study.kind == StudyKind::Transient
}

/// One ribbon button descriptor.
#[derive(Clone)]
struct RItem {
    icon: Icon,
    label: &'static str,
    tip: &'static str,
    shortcut: Option<&'static str>,
    small: bool,
    selected: bool,
    enabled: bool,
    disabled_reason: Option<&'static str>,
    action: Option<RibbonAction>,
    accent_override: Option<Color32>,
    menu_kind: Option<ItemMenu>,
}

#[derive(Clone, Copy)]
enum ItemMenu {
    ColorBy,
    ResultsViewers,
}

impl RItem {
    fn large(icon: Icon, label: &'static str, tip: &'static str, action: RibbonAction) -> Self {
        Self {
            icon,
            label,
            tip,
            shortcut: None,
            small: false,
            selected: false,
            enabled: true,
            disabled_reason: None,
            action: Some(action),
            accent_override: None,
            menu_kind: None,
        }
    }

    fn small(icon: Icon, label: &'static str, tip: &'static str, action: RibbonAction) -> Self {
        Self { small: true, ..Self::large(icon, label, tip, action) }
    }

    fn sel(mut self, on: bool) -> Self {
        self.selected = on;
        self
    }

    fn key(mut self, k: &'static str) -> Self {
        self.shortcut = Some(k);
        self
    }

    fn enabled_or(mut self, ok: bool, reason: &'static str) -> Self {
        self.enabled = ok;
        if !ok {
            self.disabled_reason = Some(reason);
        }
        self
    }

    /// Pressed state of a live view option; needs a session.
    fn live_option(self, d: &Doc, key: &str) -> Self {
        self.sel(d.rt.option_on(key)).enabled_or(d.rt.has_session(), "Start a live session first")
    }

    /// Disabled with the reason when the command does not apply to the model or lacks a setup or result.
    fn gated(self, avail: &Availability) -> Self {
        match self.action.as_ref().map(|a| avail.gate(a)) {
            Some(Gate::Blocked(reason) | Gate::Irrelevant(reason)) => self.enabled_or(false, reason),
            Some(Gate::Ready) | None => self,
        }
    }

    /// Disabled with the reason when the results have nothing for this 3D filter.
    fn filter_of(self, d: &Doc, filter: &str) -> Self {
        match d.rview.filter_support(&d.results, filter) {
            Ok(()) => self,
            Err(reason) => self.enabled_or(false, reason),
        }
    }

    fn tint(mut self, col: Color32) -> Self {
        self.accent_override = Some(col);
        self
    }

    fn with_menu(mut self, mk: ItemMenu) -> Self {
        self.menu_kind = Some(mk);
        self.action = None;
        self
    }
}

struct RGroup {
    name: &'static str,
    more: bool,
    finish_accent: Option<Color32>,
    items: Vec<RItem>,
    viewers_menu: bool,
}

impl RGroup {
    fn new(name: &'static str, items: Vec<RItem>) -> Self {
        Self { name, more: false, finish_accent: None, items, viewers_menu: false }
    }

    fn with_more(mut self) -> Self {
        self.more = true;
        self
    }

    fn finish(mut self, col: Color32) -> Self {
        self.finish_accent = Some(col);
        self
    }

    fn estimated_width(&self, p: &egui::Painter) -> f32 {
        let large_w: f32 = self.items.iter().filter(|i| !i.small).map(|i| large_item_width(p, i) + 2.0).sum();
        let smalls: Vec<&RItem> = self.items.iter().filter(|i| i.small).collect();
        let small_w: f32 = smalls.chunks(3).map(|col| small_column_width(p, col.iter().copied()) + 2.0).sum();
        let title = text_width(p, &format!("{} ▾", self.name)) + 8.0;
        (large_w + small_w + 4.0).max(title).max(48.0)
    }

    fn collapsed_width(&self, p: &egui::Painter) -> f32 {
        (text_width(p, &format!("{} ▾", self.name)) + 14.0).max(52.0)
    }
}

fn text_width(p: &egui::Painter, text: &str) -> f32 {
    p.layout_no_wrap(text.into(), FontId::proportional(11.0), Color32::WHITE).size().x
}

fn large_item_width(p: &egui::Painter, item: &RItem) -> f32 {
    let w = item.label.split('\n').map(|l| text_width(p, l)).fold(0.0, f32::max);
    (w + 10.0).clamp(48.0, 96.0)
}

fn small_column_width<'a>(p: &egui::Painter, items: impl Iterator<Item = &'a RItem>) -> f32 {
    let w = items.map(|i| text_width(p, &i.label.replace('\n', " "))).fold(0.0, f32::max);
    (w + 26.0).clamp(64.0, 150.0)
}

/// Human-friendly name and icon for every `RTab` in the Results ribbon `Viewers` group.
pub fn rtab_meta(tab: RTab) -> (&'static str, Icon) {
    match tab {
        RTab::Plots => ("Plots", vi::PLOT),
        RTab::Animation => ("3D view", ic::CUBE),
        RTab::Cfd => ("CFD traces", ic::PHYS_CFD),
        RTab::Nozzle => ("Nozzle", vi::NOZZLE),
        RTab::Fields => ("Fields", vi::FIELD),
        RTab::Modes => ("Modes", vi::MODES),
        RTab::Spectra => ("Spectra", vi::SPECTRUM),
        RTab::Curves => ("Curves", vi::CURVES),
        RTab::Rf => ("RF", vi::SPECTRUM),
        RTab::Flow => ("Flow", vi::FLOW),
        RTab::Engine => ("Engine", vi::ENGINE),
        RTab::PdeField => ("PDE", vi::FIELD),
        RTab::Magnetics => ("Magnetics", vi::MAGNET),
        RTab::Circuit => ("Circuit", vi::BOLT),
        RTab::Timing => ("Timing", vi::TIMING),
        RTab::Plc => ("PLC", ic::SLIDERS),
        RTab::Motor => ("Motor", vi::MOTOR),
        RTab::Mechanics => ("Mechanics", vi::MECHANICS),
        RTab::Thermal => ("Thermal", vi::THERMOMETER),
        RTab::Chemistry => ("Chemistry", ic::PHYS_CHEMISTRY),
        RTab::Vehicle => ("Vehicle", vi::VEHICLE),
        RTab::Sensors => ("Sensors", vi::TARGET),
        RTab::Audio => ("Audio", vi::SPEAKER),
        RTab::Table => ("Summary", vi::TABLE),
        RTab::Log => ("Log", vi::LOG),
        RTab::DesignSpace => ("Designs", vi::PARETO),
    }
}

/// Selects the Result viewer tabs displayed directly in the ribbon's `Viewers` group.
/// Caps the inline strip to `max_inline` buttons while always keeping `RTab::Log` visible
/// (even when many domain viewers are available at the end of a run) and keeping the active
/// tab visible if it was chosen from the overflow menu.
fn ribbon_result_tabs(avail: &[RTab], active: RTab, max_inline: usize) -> Vec<RTab> {
    let mut shown: Vec<RTab> = avail.iter().copied().take(max_inline).collect();
    if !shown.contains(&RTab::Log) {
        if shown.len() >= max_inline && max_inline > 0 {
            shown.truncate(max_inline - 1);
        }
        shown.push(RTab::Log);
    }
    if active != RTab::Log && avail.contains(&active) && !shown.contains(&active) {
        if shown.len() >= max_inline {
            if let Some(pos) = shown.iter().rposition(|&t| t != RTab::Log) {
                shown[pos] = active;
            }
        } else {
            shown.push(active);
        }
    }
    shown
}

/// Returns the ordered list of Results viewers that have data in `d`'s current run.
pub fn available_result_tabs(d: &Doc) -> Vec<RTab> {
    let has_opt_mc =
        !d.opt_results.is_empty() || !d.mc_results.is_empty() || d.results.iter().any(|r| r.topopt.is_some());
    if d.results.is_empty() && !has_opt_mc {
        return vec![RTab::Plots, RTab::Animation, RTab::Table, RTab::Log];
    }
    ALL_RESULT_TABS
        .iter()
        .copied()
        .filter(|&tab| super::results::tab_available_full(tab, &d.results, has_opt_mc))
        .collect()
}

const ALL_RESULT_TABS: &[RTab] = &[
    RTab::Plots,
    RTab::DesignSpace,
    RTab::Animation,
    RTab::Cfd,
    RTab::Nozzle,
    RTab::Fields,
    RTab::Modes,
    RTab::Spectra,
    RTab::Curves,
    RTab::Rf,
    RTab::Flow,
    RTab::Engine,
    RTab::PdeField,
    RTab::Magnetics,
    RTab::Circuit,
    RTab::Timing,
    RTab::Plc,
    RTab::Motor,
    RTab::Mechanics,
    RTab::Thermal,
    RTab::Chemistry,
    RTab::Vehicle,
    RTab::Sensors,
    RTab::Audio,
    RTab::Table,
    RTab::Log,
];

/// The parts of the view state that decide which command groups a workspace shows.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Page {
    ws: Workspace,
    geom_sub: GeomSubView,
    /// Results shows the 3D filters instead of the plot commands
    result_3d: bool,
}

impl Page {
    fn current(d: &Doc) -> Page {
        Page { ws: d.workspace, geom_sub: d.geom_sub, result_3d: matches!(d.rview.tab, RTab::Animation | RTab::Modes) }
    }
}

/// Every page of the visible workspaces, the shown one first.
fn pages(d: &Doc) -> Vec<Page> {
    let current = Page::current(d);
    let mut pages = vec![current];
    for ws in visible_workspaces(d) {
        let base = Page { ws, ..current };
        let variants = match ws {
            Workspace::Geometry => [GeomSubView::Cad, GeomSubView::Assembly, GeomSubView::Interfaces, GeomSubView::Mesh]
                .into_iter()
                .map(|geom_sub| Page { geom_sub, ..base })
                .collect(),
            Workspace::Results => vec![Page { result_3d: true, ..base }, Page { result_3d: false, ..base }],
            _ => vec![base],
        };
        for page in variants {
            if !pages.contains(&page) {
                pages.push(page);
            }
        }
    }
    pages
}

/// The ribbon command groups of `page` for this model: commands that do not fit its physics are left out
/// (except the page that is open), those that lack a setup or result are disabled with the reason.
fn build_groups(d: &Doc, page: Page, inspector: InspectorPage, dark: bool) -> Vec<RGroup> {
    let avail = Availability::of(d);
    let mut groups = page_groups(d, page, inspector, dark);
    groups.retain_mut(|g| {
        g.items.retain(|it| {
            it.selected || !it.action.as_ref().is_some_and(|a| matches!(avail.gate(a), Gate::Irrelevant(_)))
        });
        g.items = std::mem::take(&mut g.items).into_iter().map(|it| it.gated(&avail)).collect();
        !g.items.is_empty()
    });
    groups
}

/// All command groups of `page`, before the commands are matched to the model.
fn page_groups(d: &Doc, page: Page, inspector: InspectorPage, dark: bool) -> Vec<RGroup> {
    match page.ws {
        Workspace::Geometry => {
            // the stages (Design, Physics setup, Mesh) are in the strip under the ribbon
            let exchange_group = RGroup::new(
                "Exchange",
                vec![
                    RItem::large(ic::IMPORT, "Import", "Import a STEP, IGES, FreeCAD, Rhino or mesh file", RibbonAction::ImportGeometry),
                    RItem::large(ic::EXPORT, "Export…", "Export geometry, mesh, or glTF", RibbonAction::OpenSheet(ActiveSheet::Export)),
                ],
            );
            match page.geom_sub {
                GeomSubView::Cad | GeomSubView::Sketch => vec![exchange_group],
                GeomSubView::Assembly => vec![
                    RGroup::new(
                        "Assign",
                        vec![
                            RItem::large(ic::BRUSH, "Materials", "Open Materials sheet", RibbonAction::OpenSheet(ActiveSheet::Materials)),
                            RItem::large(ic::PHYS_MECHANICS, "Physics\nrole", "Cycle body physics role (rigid, FE, thermal, CFD)", RibbonAction::CadCommand("asm.role")),
                            RItem::large(ic::PIN, "Ground", "Fix selected body to world frame", RibbonAction::CadCommand("asm.ground")),
                        ],
                    ),
                    RGroup::new(
                        "Mates",
                        vec![
                            RItem::large(ic::LINK, "Joint", "Add a joint between two parts in Design", RibbonAction::CadCommand("asm.joint")),
                            RItem::small(ic::PLUS, "Insert part", "Add a STEP, IGES, FreeCAD, Rhino or mesh file to the design", RibbonAction::CadCommand("asm.insert")),
                            RItem::small(ic::WARNING, "Interference", "Find bodies that overlap", RibbonAction::CadCommand("asm.interference")),
                        ],
                    )
                    .with_more(),
                    RGroup::new(
                        "Prepare",
                        vec![
                            RItem::small(ic::EYE_OFF, "Defeature", "Remove small fillets and holes for simulation", RibbonAction::CadCommand("prep.defeature")),
                            RItem::small(ic::SHELL, "Mid-surface", "Extract shell mid-surface", RibbonAction::CadCommand("prep.midsurface")),
                            RItem::small(ic::MINUS, "Beam", "Extract 1D beam centerline", RibbonAction::CadCommand("prep.beam")),
                            RItem::small(ic::PHYS_CFD, "Fluid\nenclosure", "Create negative fluid volume around body", RibbonAction::CadCommand("prep.enclosure")),
                        ],
                    ),
                    RGroup::new(
                        "Model",
                        vec![
                            RItem::large(ic::MAP, "Model\nmap", "Switch to the Model workspace", RibbonAction::AddGeomToMap),
                            RItem::small(ic::EYE, "Model preview", "Overlay the full 3D model preview alongside the active geometry", RibbonAction::ToggleGeomModelPreview)
                                .sel(d.geom_editor.show_model_preview),
                        ],
                    ),
                    exchange_group,
                ],
                GeomSubView::Interfaces => vec![
                    RGroup::new(
                        "Interfaces",
                        {
                            let is_3d = d.geom_editor.selected_asset
                                .and_then(|id| d.project.geometry(id))
                                .is_some_and(|g| g.dim == omp::geom::GeomDim::D3);
                            vec![
                                RItem::large(ic::LINK, "Add\ninterface", "Create named face/edge/node interface for model map", RibbonAction::AddGeomInterface),
                                RItem::small(ic::CUBE, "Pick faces", "Select boundary faces", RibbonAction::CadCommand("mesh.pick.faces"))
                                    .enabled_or(is_3d, "Face picking applies to 3D geometries")
                                    .sel(d.geom_editor.pick_mode == super::geom_editor::GeomPickMode::PickFace),
                                RItem::small(ic::EDIT, "Pick edges", "Select boundary edges", RibbonAction::CadCommand("mesh.pick.edges"))
                                    .sel(d.geom_editor.pick_mode == super::geom_editor::GeomPickMode::PickEdge),
                                RItem::small(ic::DOT, "Pick points", "Select vertices or node points", RibbonAction::CadCommand("mesh.pick.points"))
                                    .sel(d.geom_editor.pick_mode == super::geom_editor::GeomPickMode::PickPoint),
                            ]
                        },
                    ),
                    RGroup::new(
                        "Regions",
                        vec![
                            RItem::large(ic::CUBE, "Region", "Partition geometry into material/excitation regions", RibbonAction::CadCommand("mesh.region")),
                            RItem::large(ic::BRUSH, "Materials", "Assign material to geometry regions", RibbonAction::OpenSheet(ActiveSheet::Materials)),
                        ],
                    ),
                    RGroup::new(
                        "View",
                        vec![
                            RItem::small(ic::EYE, "Model preview", "Overlay the full 3D model preview alongside the active geometry", RibbonAction::ToggleGeomModelPreview)
                                .sel(d.geom_editor.show_model_preview),
                            RItem::small(ic::MESH, "Mesh edges", "Show element and face edges", RibbonAction::CadCommand("inspect.edges"))
                                .sel(d.geom_editor.show_edges),
                        ],
                    ),
                    exchange_group,
                ],
                GeomSubView::Mesh => vec![
                    RGroup::new(
                        "Mesh",
                        vec![
                            RItem::large(ic::MESH, "Generate\nmesh", "Build tetrahedral/hexahedral mesh", RibbonAction::GenerateMesh),
                            RItem::small(ic::SLIDERS, "Size field", "Edit the element size", RibbonAction::CadCommand("mesh.size")),
                            RItem::small(vi::ISO, "Automatic sizing", "Replace the size field with sizing from curvature and gaps. Faces refined with \"Refine mesh here\" are kept.", RibbonAction::CadCommand("mesh.auto_size")),
                            RItem::small(ic::CHART, "Quality", "Open the mesh quality histograms", RibbonAction::CadCommand("mesh.quality")),
                        ],
                    ),
                    RGroup::new(
                        "Check",
                        vec![
                            RItem::small(ic::WARNING, "Bad elements", "Highlight skewed or inverted elements", RibbonAction::CadCommand("mesh.check"))
                                .sel(d.geom_editor.show_bad_elements),
                            RItem::small(ic::MESH, "Mesh edges", "Show element and face edges", RibbonAction::CadCommand("inspect.edges"))
                                .sel(d.geom_editor.show_edges),
                            RItem::small(vi::SECTION, "Section cut", "Cut the mesh view to look at the elements inside", RibbonAction::CadCommand("mesh.section"))
                                .sel(d.geom_editor.section.on),
                            RItem::small(ic::EYE, "Model preview", "Overlay the full 3D model preview alongside the active geometry", RibbonAction::ToggleGeomModelPreview)
                                .sel(d.geom_editor.show_model_preview),
                        ],
                    ),
                    exchange_group,
                ],
            }
        }
        Workspace::Model => {
            if !d.project.nav.is_empty() || d.model_sub == ModelSubView::Subassembly {
                vec![
                    RGroup::new(
                        "Expose",
                        vec![
                            RItem::large(ic::LINK, "Interface", "Expose internal interface on the sub-assembly block", RibbonAction::OpenSubExposure),
                            RItem::large(ic::PARAM, "Parameter", "Expose parameter to parent model", RibbonAction::OpenSubExposure),
                        ],
                    ),
                    RGroup::new(
                        "Insert",
                        vec![
                            RItem::large(ic::LIBRARY, "Components", "Open component library in inspector", RibbonAction::ToggleInspector(InspectorPage::Library))
                                .sel(inspector == InspectorPage::Library),
                            RItem::large(ic::WIRE, "Connect", "Wire interfaces together", RibbonAction::ToggleConnectMode),
                        ],
                    )
                    .with_more(),
                    RGroup::new(
                        "Arrange",
                        vec![
                            RItem::large(ic::TIDY, "Tidy map", "Auto-arrange components left-to-right", RibbonAction::TidyMap),
                            RItem::small(ic::FIT, "Zoom to fit", "Fit sub-assembly in view (F)", RibbonAction::ZoomFitMap).key("F"),
                        ],
                    ),
                    RGroup::new(
                        "Finish",
                        vec![RItem::large(ic::CHECK, "Finish", "Return to parent model map", RibbonAction::FinishSubassembly)],
                    )
                    .finish(theme::subassembly(dark)),
                ]
            } else {
                let mut data_items = vec![
                    RItem::large(ic::BRUSH, "Materials", "Open Materials sheet", RibbonAction::OpenSheet(ActiveSheet::Materials)),
                    RItem::large(vi::TABLE, "Tables", "Open Lookup Tables sheet", RibbonAction::OpenSheet(ActiveSheet::Tables)),
                    RItem::small(
                        ic::PHYS_ELECTRIC,
                        "PCB Review",
                        "Review KiCad / IPC-2581 PCB layout, PDN, thermal, and yield",
                        RibbonAction::OpenSheet(ActiveSheet::PcbReview),
                    ),
                ];
                data_items.push(RItem::large(
                    ic::SLIDERS,
                    "PLC and code",
                    "Open PLC programs & scripts sheet",
                    RibbonAction::OpenSheet(ActiveSheet::Code),
                ));
                if d.workflow.includes(Workspace::CaseSetup) {
                    data_items.push(RItem::large(
                        ic::PARAM,
                        "Parameters",
                        "Edit case parameters and sweeps",
                        RibbonAction::SetCaseSub(CaseSubView::Cases),
                    ));
                }
                let mut groups = vec![
                    RGroup::new(
                        "View",
                        if d.has_geometry() {
                            vec![
                                RItem::large(ic::MAP, "Map", "2D system diagram canvas", RibbonAction::SetModelSub(ModelSubView::Map))
                                    .sel(d.model_sub == ModelSubView::Map),
                                RItem::large(ic::SPLIT, "Split", "Side-by-side model map and live 3D preview", RibbonAction::SetModelSub(ModelSubView::Split))
                                    .sel(d.model_sub == ModelSubView::Split),
                                RItem::large(ic::CUBE, "3D", "Full-canvas 3D assembly preview", RibbonAction::SetModelSub(ModelSubView::View3d))
                                    .sel(d.model_sub == ModelSubView::View3d),
                            ]
                        } else {
                            vec![
                                RItem::large(ic::MAP, "Map", "2D system diagram canvas", RibbonAction::SetModelSub(ModelSubView::Map))
                                    .sel(d.model_sub == ModelSubView::Map),
                                RItem::large(
                                    icons::GEOM,
                                    "Add\ngeometry",
                                    "Create or import 3D CAD geometry in the Geometry workspace",
                                    RibbonAction::AddGeometry,
                                ),
                            ]
                        },
                    ),
                    RGroup::new(
                        "Insert",
                        vec![
                            RItem::large(ic::LIBRARY, "Components", "Browse and drag components onto the map", RibbonAction::ToggleInspector(InspectorPage::Library))
                                .sel(inspector == InspectorPage::Library),
                            RItem::large(ic::COPY, "Sub-assembly", "Group selection into or edit a sub-assembly", RibbonAction::EnterSubassembly),
                            RItem::small(ic::IMPORT, "Import robot", "Import MJCF, URDF, or UsdPhysics robot model", RibbonAction::OpenRobotImport),
                            RItem::small(ic::EDIT, "Note", "Place an annotation note on the map", RibbonAction::AddNote),
                        ],
                    )
                    .with_more(),
                    RGroup::new(
                        "Connect",
                        vec![
                            RItem::large(ic::WIRE, "Connect", "Drag between interfaces to connect", RibbonAction::ToggleConnectMode)
                                .sel(!d.canvas.edit_conn),
                            RItem::small(ic::EDIT, "Edit routes", "Drag wire segments to reshape routes", RibbonAction::ToggleEditRoutes)
                                .sel(d.canvas.edit_conn),
                            RItem::small(ic::LINK, "Auto route", "Route wires cleanly to facing sides", RibbonAction::AutoConnect)
                                .sel(d.canvas.tidy_lines),
                            RItem::small(ic::CLOSE, "Disconnect", "Remove selected connection", RibbonAction::DisconnectSelected)
                                .enabled_or(matches!(d.canvas.selected, Some(Selection::Conn(_))), "Select a connection first"),
                        ],
                    ),
                    RGroup::new(
                        "Arrange",
                        vec![
                            RItem::large(ic::TIDY, "Tidy map", "Auto-layout components to reduce overlaps and crossings", RibbonAction::TidyMap),
                            RItem::small(ic::MENU, "Align", "Align selected components", RibbonAction::AlignSelected)
                                .enabled_or(d.canvas.multi.len() > 1, "Shift-select two or more components"),
                            RItem::small(ic::FIT, "Zoom to fit", "Fit model map into the free canvas area (F)", RibbonAction::ZoomFitMap).key("F"),
                            RItem::small(vi::DOT_CROSS, "Snap", "Toggle alignment guide snapping", RibbonAction::ToggleSnap)
                                .sel(d.canvas.snap),
                        ],
                    ),
                    RGroup::new("Data", data_items).with_more(),
                    RGroup::new(
                        "Review",
                        vec![
                            RItem::small(ic::CHECK, "Model check", "Inspect errors and warnings", RibbonAction::ToggleDrawer(BottomTab::Checks)),
                            RItem::small(ic::INFO, "Model info", "Show model description and stats in inspector", RibbonAction::ToggleInspector(InspectorPage::ModelInfo))
                                .sel(inspector == InspectorPage::ModelInfo),
                            RItem::small(ic::BRUSH, "Color by…", "Color map components by category, physics, dimension, or solver", RibbonAction::SetMapColorMode(MapColorMode::PartType))
                                .with_menu(ItemMenu::ColorBy),
                        ],
                    ),
                ];
                // Workflow-tailored quick-setup shortcut group in Model
                match d.workflow {
                    Workflow::Analysis => {}
                    Workflow::Realtime => groups.push(RGroup::new(
                        "Live",
                        vec![
                            RItem::small(ic::PLAY, "Start live", "Launch interactive real-time simulation", RibbonAction::RunLive)
                                .enabled_or(d.live_supported(), "Requires a Transient study with real-time compatible physics"),
                            RItem::small(ic::GAMEPAD, "Live view", "Open the Live real-time cockpit", RibbonAction::SwitchWorkspace(Workspace::Live))
                                .enabled_or(transient(d), NEEDS_TRANSIENT),
                            RItem::small(vi::TIMING, "Time step", "Configure transient real-time step size", RibbonAction::SetStudySub(StudySubView::Run)),
                        ],
                    )),
                    Workflow::Optimization => groups.push(RGroup::new(
                        "Optimize",
                        vec![
                            RItem::small(vi::OPTIMIZE, "Opt setup", "Define design variables, objectives & constraints", RibbonAction::SetOptSub(OptSubView::Problem)),
                            RItem::small(vi::HIST, "UQ setup", "Configure Monte Carlo uncertain variables", RibbonAction::SetOptSub(OptSubView::McSetup)),
                            RItem::small(vi::TOPOLOGY, "Topology", "Structural topology optimization", RibbonAction::SetOptSub(OptSubView::Topology)),
                        ],
                    )),
                    Workflow::Lifecycle => groups.push(RGroup::new(
                        "Lifecycle",
                        vec![
                            RItem::small(vi::LOOP, "Fatigue", "Rainflow & spectral fatigue analysis", RibbonAction::SetLifeSub(LifeSubView::Fatigue)),
                            RItem::small(ic::CHECK, "Codes", "ASME stress linearization & load combinations", RibbonAction::SetLifeSub(LifeSubView::Codes)),
                            RItem::small(ic::WARNING, "Reliability", "FORM / SORM failure probability", RibbonAction::SetLifeSub(LifeSubView::Reliability)),
                        ],
                    )),
                    Workflow::Rom => groups.push(RGroup::new(
                        "ROM / PINN",
                        vec![
                            RItem::small(vi::SURFACE, "PINN & ROM", "Explore PINO/PINNs, 3D field ROMs, and GP response surfaces", RibbonAction::SetRomSub(RomSubView::Explorer)),
                            RItem::small(vi::WAVE, "PINO operator", "Train and inspect Physics-Informed Neural Operators with super-resolution & TTO", RibbonAction::SetRomSub(RomSubView::Pino)),
                            RItem::small(ic::PATTERN, "Train PINN", "Configure PINN & DOE surrogate training", RibbonAction::SetRomSub(RomSubView::Training)),
                        ],
                    )),
                    Workflow::Inverse => groups.push(RGroup::new(
                        "Inverse",
                        vec![
                            RItem::small(vi::TARGET, "Sensors & unknowns", "Define sensor measurements and unknown BCs/ICs", RibbonAction::SetInverseSub(InverseSubView::Setup)),
                            RItem::small(vi::PLOT, "Estimates & fits", "Inspect recovered BCs/ICs, uncertainties & sensor fits", RibbonAction::SetInverseSub(InverseSubView::Results)),
                            RItem::small(vi::FIELD, "Reconstructed field", "View reconstructed 1D/2D field with sensor overlays", RibbonAction::SetInverseSub(InverseSubView::Field)),
                            RItem::small(vi::SURFACE, "Explore ROM & BCs", "Explore the reconstructed field and drag boundary/initial condition sliders live in the 3D ROM Explorer", RibbonAction::ExploreInverseInRom),
                        ],
                    )),
                    Workflow::Integration => groups.push(RGroup::new(
                        "Integrate",
                        vec![
                            RItem::small(ic::EXPORT, "Export FMU…", "Package model as FMI 2.0 / 3.0 Co-Simulation FMU", RibbonAction::OpenExport(ExportKind::Fmu)),
                            RItem::small(vi::CALIB, "DAQ calibrate", "Fit parameters to experimental measurements", RibbonAction::SetIntegrateSub(IntegrateSubView::Calibrate)),
                            RItem::small(ic::SEND, "Workers", "Configure remote omp-worker cluster pool", RibbonAction::SetIntegrateSub(IntegrateSubView::Workers)),
                        ],
                    )),
                }
                groups
            }
        }
        Workspace::Study => {
            let mut groups = vec![RGroup::new(
                "Setup",
                vec![
                    RItem::large(vi::TIMING, "Solver and\ntime", "Time span, integrator, tolerances, and physics solvers", RibbonAction::SetStudySub(StudySubView::Run))
                        .sel(d.study_sub == StudySubView::Run),
                    RItem::large(ic::CHART, "Outputs", "Output sampling, channels, and field storage", RibbonAction::SetStudySub(StudySubView::Outputs))
                        .sel(d.study_sub == StudySubView::Outputs),
                ],
            )];
            if d.workflow == Workflow::Realtime {
                groups.push(RGroup::new(
                    "Live",
                    vec![
                        RItem::large(ic::GAMEPAD, "Live\ncockpit", "Switch to interactive real-time simulation view", RibbonAction::SwitchWorkspace(Workspace::Live))
                            .enabled_or(transient(d), NEEDS_TRANSIENT),
                        RItem::small(vi::TIMING, "Transient", "Live mode requires a transient study", RibbonAction::SetStudyKind(StudyKind::Transient))
                            .sel(transient(d)),
                        RItem::small(ic::PLAY, "Start live", "Launch live real-time session", RibbonAction::RunLive)
                            .enabled_or(d.live_supported(), "Requires a Transient study with real-time compatible physics"),
                    ],
                ));
            }
            if d.workflow == Workflow::Lifecycle {
                groups.push(RGroup::new(
                    "Duty cycle",
                    vec![
                        RItem::small(vi::TIMING, "Transient", "Time-history load cycle for rainflow fatigue", RibbonAction::SetStudyKind(StudyKind::Transient))
                            .sel(d.project.study.kind == StudyKind::Transient),
                        RItem::small(vi::SPECTRUM, "Random vib.", "PSD random vibration for Steinberg / Dirlik fatigue", RibbonAction::SetStudyKind(StudyKind::RandomVibration))
                            .sel(d.project.study.kind == StudyKind::RandomVibration),
                        RItem::small(vi::MODES, "Modal", "Natural frequencies and mode shapes", RibbonAction::SetStudyKind(StudyKind::Modal))
                            .sel(d.project.study.kind == StudyKind::Modal),
                    ],
                ));
            }
            groups.push(RGroup::new(
                "Compute",
                vec![
                    RItem::large(ic::COMPUTE, "Hardware", "Configure local CPU, GPU, and memory compute settings", RibbonAction::OpenHardware),
                    RItem::large(ic::SEND, "Remote\nworkers", "Configure remote omp-worker pool", RibbonAction::OpenRemoteWorkers),
                    RItem::large(ic::EXPORT, "Export…", "Open the Export sheet", RibbonAction::OpenSheet(ActiveSheet::Export)),
                ],
            ));
            groups.push(RGroup::new(
                "Automate",
                vec![
                    RItem::large(
                        if d.recorder.recording { ic::STOP } else { ic::RECORD },
                        if d.recorder.recording { "Stop\nrecording" } else { "Record\nscript" },
                        "Record GUI edits and runs to a pyomp Python script",
                        RibbonAction::ToggleRecordScript,
                    )
                    .sel(d.recorder.recording)
                    .tint(if d.recorder.recording { theme::error(dark) } else { theme::ink_primary(dark) }),
                    RItem::large(ic::BOOK, "View script", "Inspect, copy, or save recorded script", RibbonAction::OpenScriptDialog),
                ],
            ));
            groups
        }
        Workspace::CaseSetup => {
            let mut groups = vec![
                RGroup::new(
                    "Cases",
                    vec![
                        RItem::large(ic::CASES, "Sweep\ntable", "Parametric cases, parameters, and expressions", RibbonAction::SetCaseSub(CaseSubView::Cases))
                            .sel(d.case_sub == CaseSubView::Cases),
                        RItem::large(ic::PLUS, "Add case", "Append a new simulation case", RibbonAction::AddCase),
                        RItem::large(ic::PARAM, "Add\nparameter", "Add a sweep parameter to the case table", RibbonAction::AddParameter),
                    ],
                ),
                RGroup::new(
                    "Data",
                    vec![
                        RItem::large(vi::TABLE, "Tables", "Open Lookup Tables sheet", RibbonAction::OpenSheet(ActiveSheet::Tables)),
                        RItem::large(ic::BRUSH, "Materials", "Open Materials sheet", RibbonAction::OpenSheet(ActiveSheet::Materials)),
                        RItem::large(ic::CHART, "Outputs", "Output sampling, channels, and field storage", RibbonAction::SetCaseSub(CaseSubView::Outputs))
                            .sel(d.case_sub == CaseSubView::Outputs),
                    ],
                ),
            ];
            match d.workflow {
                Workflow::Optimization => groups.push(RGroup::new(
                    "Next step",
                    vec![
                        RItem::large(vi::OPTIMIZE, "Opt setup", "Define design variables, objectives, and constraints", RibbonAction::SetOptSub(OptSubView::Problem)),
                        RItem::large(vi::HIST, "UQ setup", "Configure Monte Carlo uncertain variables", RibbonAction::SetOptSub(OptSubView::McSetup)),
                    ],
                )),
                Workflow::Rom => groups.push(RGroup::new(
                    "Next step",
                    vec![
                        RItem::large(vi::WAVE, "PINO\noperator", "Train Physics-Informed Neural Operator on snapshots or PDE presets", RibbonAction::SetRomSub(RomSubView::Pino)),
                        RItem::large(ic::PATTERN, "Train\nPINN / DOE", "Configure PINN and DOE surrogate training", RibbonAction::SetRomSub(RomSubView::Training)),
                        RItem::large(vi::SURFACE, "PINN &\nROM view", "Inspect PINO/PINNs, 3D field ROMs, and GP response surfaces", RibbonAction::SetRomSub(RomSubView::Explorer)),
                    ],
                )),
                Workflow::Inverse => groups.push(RGroup::new(
                    "Next step",
                    vec![
                        RItem::large(vi::TARGET, "Sensors &\nunknowns", "Configure sensor observations and unknown boundary/initial conditions", RibbonAction::SetInverseSub(InverseSubView::Setup)),
                        RItem::large(vi::PLOT, "Estimates &\nfits", "Inspect recovered BCs/ICs, identifiability & sensor fits", RibbonAction::SetInverseSub(InverseSubView::Results)),
                        RItem::small(vi::FIELD, "Reconstructed field", "View reconstructed 1D/2D field with sensor overlays", RibbonAction::SetInverseSub(InverseSubView::Field)),
                        RItem::small(vi::SURFACE, "Explore ROM & BCs", "Explore the reconstructed field and drag boundary/initial condition sliders live in the 3D ROM Explorer", RibbonAction::ExploreInverseInRom),
                    ],
                )),
                _ => groups.push(RGroup::new(
                    "Compute",
                    vec![
                        RItem::large(vi::TIMING, "Solver and\ntime", "Configure study time span and solver tolerances", RibbonAction::SetStudySub(StudySubView::Run)),
                        RItem::large(ic::COMPUTE, "Hardware", "Configure local CPU, GPU, and memory settings", RibbonAction::OpenHardware),
                    ],
                )),
            }
            groups
        }
        Workspace::Optimize => {
            let mut groups = vec![
            RGroup::new(
                "Define",
                vec![
                    RItem::large(vi::OPTIMIZE, "Opt setup", "Design variables, objectives, constraints, and DOE sampler", RibbonAction::SetOptSub(OptSubView::Problem))
                        .sel(d.opt_sub == OptSubView::Problem),
                    RItem::large(vi::HIST, "UQ setup", "Uncertain variables, probability distributions, and Monte Carlo constraints", RibbonAction::SetOptSub(OptSubView::McSetup))
                        .sel(d.opt_sub == OptSubView::McSetup),
                    RItem::large(vi::TOPOLOGY, "Topology", "SIMP / level-set structural topology optimization", RibbonAction::SetOptSub(OptSubView::Topology))
                        .sel(d.opt_sub == OptSubView::Topology),
                    RItem::small(vi::CALIB, "Calibrate", "Fit model parameters to experimental data", RibbonAction::SetOptSub(OptSubView::Calibrate))
                        .sel(d.opt_sub == OptSubView::Calibrate),
                    RItem::small(ic::CASES, "Cases", "Edit base parametric cases and expressions", RibbonAction::SetCaseSub(CaseSubView::Cases)),
                ],
            ),
            RGroup::new(
                "Explore",
                vec![
                    RItem::large(vi::PARETO, "Designs", "Pareto scatter, 3D candidate, and parallel coordinates", RibbonAction::SetOptSub(OptSubView::Designs))
                        .sel(d.opt_sub == OptSubView::Designs),
                    RItem::large(vi::COMPARE, "Compare", "Side-by-side candidate comparison with synced cameras", RibbonAction::SetOptSub(OptSubView::Compare))
                        .sel(d.opt_sub == OptSubView::Compare),
                    RItem::large(vi::SURFACE, "Response\nsurface", "Surrogate / GP live response surface explorer", RibbonAction::SetOptSub(OptSubView::Surface))
                        .sel(d.opt_sub == OptSubView::Surface),
                ],
            ),
                RGroup::new(
                    "Analyze",
                    vec![
                        RItem::large(vi::CURVES, "Convergence", "Objective and constraint convergence history", RibbonAction::SetOptSub(OptSubView::Convergence))
                            .sel(d.opt_sub == OptSubView::Convergence),
                        RItem::large(vi::PARALLEL, "Sensitivity", "Global sensitivity indices and parameter ranking", RibbonAction::SetOptSub(OptSubView::Sensitivity))
                            .sel(d.opt_sub == OptSubView::Sensitivity),
                        RItem::large(ic::PATTERN, "Pair matrix", "Correlation and scatter matrix", RibbonAction::SetOptSub(OptSubView::Matrix))
                            .sel(d.opt_sub == OptSubView::Matrix),
                        RItem::large(vi::HIST, "UQ results", "Monte Carlo UQ distributions and quantiles", RibbonAction::SetOptSub(OptSubView::Uncertainty))
                            .sel(d.opt_sub == OptSubView::Uncertainty),
                    ],
                ),
            ];
            if !d.opt_results.is_empty() {
                let has_cand = d.rview.opt_view.active_candidate(&d.opt_results).is_some();
                let need_cand = "Select a candidate in a plot or enter its ID first";
                groups.push(RGroup::new(
                    "Candidate",
                    vec![
                        RItem::large(ic::CUBE, "3D\nexplorer", "Open the live 3D GP response surface explorer with interactive parameter sliders", RibbonAction::OpenDesignExplorer),
                        RItem::large(ic::CHECK, "Apply\ndesign", "Write the selected candidate's design variables into case parameters (undoable)", RibbonAction::ApplySelectedCandidate)
                            .enabled_or(has_cand, need_cand),
                        RItem::small(ic::PLUS, "Add as case", "Append a new case with the selected candidate's design parameters", RibbonAction::AddSelectedCandidateAsCase)
                            .enabled_or(has_cand, need_cand),
                        RItem::small(ic::PLAY, "Inspect 3D / CFD", "Re-run the selected design with full 3D animation, fields, and CFD outputs", RibbonAction::InspectSelectedCandidateFull)
                            .enabled_or(has_cand, need_cand),
                    ],
                ));
            }
            groups
        }
        Workspace::Lifecycle => vec![
            RGroup::new(
                "Durability",
                vec![
                    RItem::large(vi::LOOP, "Fatigue", "Rainflow + S-N, Dirlik, narrow-band, and Steinberg fatigue damage", RibbonAction::SetLifeSub(LifeSubView::Fatigue))
                        .sel(d.life_sub == LifeSubView::Fatigue),
                    RItem::large(ic::PHYS_MECHANICS, "Component\nlife", "ISO 281 bearing L10, Coffin-Manson thermal cycling, and Arrhenius aging", RibbonAction::SetLifeSub(LifeSubView::ComponentLife))
                        .sel(d.life_sub == LifeSubView::ComponentLife),
                ],
            ),
            RGroup::new(
                "Codes",
                vec![
                    RItem::large(ic::CHECK, "Structural\ncodes", "ASME Sec. VIII Div. 2 stress linearization, load combinations, and MAC", RibbonAction::SetLifeSub(LifeSubView::Codes))
                        .sel(d.life_sub == LifeSubView::Codes),
                ],
            ),
            RGroup::new(
                "Reliability",
                vec![
                    RItem::large(ic::WARNING, "FORM /\nSORM", "Limit-state reliability (FORM/SORM, importance, directional & subset sampling)", RibbonAction::SetLifeSub(LifeSubView::Reliability))
                        .sel(d.life_sub == LifeSubView::Reliability),
                    RItem::large(vi::HIST, "UQ inputs", "Define uncertain variables, distributions, and limit-state constraints", RibbonAction::SetLifeSub(LifeSubView::UqSetup))
                        .sel(d.life_sub == LifeSubView::UqSetup),
                ],
            ),
            RGroup::new(
                "Share",
                vec![
                    RItem::large(ic::BRUSH, "Materials", "Inspect or edit S-N curves and material properties", RibbonAction::OpenSheet(ActiveSheet::Materials)),
                    RItem::small(ic::EXPORT, "Export…", "Open the Export sheet", RibbonAction::OpenSheet(ActiveSheet::Export)),
                ],
            ),
        ],
        Workspace::Rom => vec![
            RGroup::new(
                "Explore",
                vec![
                    RItem::large(vi::SURFACE, "PINN &\nROM view", "Interactive PINO/PINN, 3D field ROM (POD/DMD/OpInf), and GP response surface viewer", RibbonAction::SetRomSub(RomSubView::Explorer))
                        .sel(d.rom_sub == RomSubView::Explorer),
                    RItem::large(vi::WAVE, "PINO\noperator", "Train, super-resolve, and test-time-optimize Physics-Informed Neural Operators", RibbonAction::SetRomSub(RomSubView::Pino))
                        .sel(d.rom_sub == RomSubView::Pino),
                    RItem::large(vi::COMPARE, "Surrogate\ntournament", "Cross-validated surrogate tournament comparing PINN, GP, PCE, and RBF surrogates", RibbonAction::SetRomSub(RomSubView::Surrogates))
                        .sel(d.rom_sub == RomSubView::Surrogates),
                ],
            ),
            RGroup::new(
                "BCs & Inverse",
                vec![
                    RItem::large(
                        vi::FIELD,
                        "BC & field\nlab",
                        "Interactively vary boundary/initial conditions, compare against the reconstructed field, and train a PINO over BC ranges",
                        RibbonAction::OpenPinoBcLab,
                    ),
                    RItem::small(
                        vi::FIELD,
                        "Reconstructed field",
                        "Jump to the Inverse Reconstructed Field view",
                        RibbonAction::SetInverseSub(InverseSubView::Field),
                    ),
                    RItem::small(
                        vi::TARGET,
                        "Inverse setup",
                        "Estimate unknown BCs/ICs from sensor measurements in the Inverse workflow",
                        RibbonAction::SetInverseSub(InverseSubView::Setup),
                    ),
                ],
            ),
            RGroup::new(
                "Train",
                vec![
                    RItem::large(ic::PATTERN, "PINN &\nsurrogates", "Configure design variables, DOE snapshots, and Physics-Informed Neural Network (PINN) / surrogate kernels", RibbonAction::SetRomSub(RomSubView::Training))
                        .sel(d.rom_sub == RomSubView::Training),
                    RItem::small(ic::CASES, "Cases", "Edit base parametric sweep cases", RibbonAction::SetCaseSub(CaseSubView::Cases)),
                    RItem::small(ic::SEND, "Remote workers", "Distribute PINN / DOE evaluations across omp-worker pool", RibbonAction::OpenRemoteWorkers),
                ],
            ),
            RGroup::new(
                "Deploy",
                vec![
                    RItem::large(ic::EXPORT, "Export\nROM…", "Export a reduced-order model, ONNX / PINN network, or dataset", RibbonAction::OpenExport(ExportKind::Rom)),
                    RItem::small(ic::COMPUTE, "Hardware", "Configure local CPU/GPU settings for PINN / PINO training", RibbonAction::OpenHardware),
                ],
            ),
        ],
        Workspace::Inverse => {
            let has_res = d.inverse_result.is_some();
            let has_field = d.inverse_result.as_ref().is_some_and(|r| !r.field_values.is_empty());
            let mut est_item = RItem::large(
                vi::PLOT,
                "Estimates &\nfits",
                if has_res {
                    "Inverse estimates & sensor fits are ready — inspect recovered BCs/ICs, credible intervals, and residuals"
                } else {
                    "Inspect recovered boundary/initial conditions, credible intervals, identifiability, and sensor fits"
                },
                RibbonAction::SetInverseSub(InverseSubView::Results),
            )
            .sel(d.inverse_sub == InverseSubView::Results);
            if has_res && d.inverse_sub != InverseSubView::Results {
                est_item = est_item.tint(theme::success(dark));
            }
            let mut field_item = RItem::large(
                vi::FIELD,
                "Reconstructed\nfield",
                if has_field {
                    "Reconstructed 1D/2D spatial field is ready — view field, cross-sections, and sensor overlays"
                } else {
                    "View reconstructed 1D curve or 2D heatmap with sensor locations overlaid"
                },
                RibbonAction::SetInverseSub(InverseSubView::Field),
            )
            .sel(d.inverse_sub == InverseSubView::Field);
            if has_field && d.inverse_sub != InverseSubView::Field {
                field_item = field_item.tint(theme::success(dark));
            }
            vec![
                RGroup::new(
                    "Define",
                    vec![
                        RItem::large(vi::TARGET, "Sensors &\nunknowns", "Configure sensor measurements, unknown BCs/ICs, PDE model, and solver method", RibbonAction::SetInverseSub(InverseSubView::Setup))
                            .sel(d.inverse_sub == InverseSubView::Setup),
                        RItem::large(ic::CASES, "Cases", "Edit base parametric cases, parameters, and expressions", RibbonAction::SetCaseSub(CaseSubView::Cases)),
                    ],
                ),
                RGroup::new("Analyze", vec![est_item, field_item]),
                RGroup::new(
                    "Explore & ROM",
                    vec![
                        RItem::large(
                            vi::SURFACE,
                            "Explore\nROM & BCs",
                            "Explore the reconstructed field and drag boundary/initial condition sliders live in the 3D ROM Explorer",
                            RibbonAction::ExploreInverseInRom,
                        ),
                        RItem::large(
                            vi::WAVE,
                            "PINO &\nBC lab",
                            "Play with different BCs/ICs on the reconstructed field, compare against baseline, and train a PINO neural operator",
                            RibbonAction::ExploreInverseInPino,
                        ),
                        RItem::small(
                            ic::CHECK,
                            "Apply BCs\nto model",
                            "Write recovered inverse BCs/ICs and parameters directly to the model",
                            RibbonAction::ApplyInverseToModel,
                        ),
                    ],
                ),
            ]
        }
        Workspace::Integrate => vec![
            RGroup::new(
                "Co-sim",
                vec![
                    RItem::large(ic::EXPORT, "Export…", "FMU package, SPICE netlist, Touchstone, VTU / ParaView, glTF or HTML 3D", RibbonAction::OpenExport(ExportKind::Fmu)),
                ],
            ),
            RGroup::new(
                "Data & HIL",
                vec![
                    RItem::large(vi::CALIB, "DAQ\ncalibrate", "Load TDMS / MDF4 / HDF5 / CSV measurements and calibrate parameters", RibbonAction::SetIntegrateSub(IntegrateSubView::Calibrate))
                        .sel(d.int_sub == IntegrateSubView::Calibrate),
                    RItem::large(ic::SLIDERS, "PLC &\ncode", "Edit Structured Text, Ladder, SFC, JSON, and custom scripts", RibbonAction::SetIntegrateSub(IntegrateSubView::Code))
                        .sel(d.int_sub == IntegrateSubView::Code),
                    RItem::small(ic::IMPORT, "Import robot", "Import MJCF, URDF, or UsdPhysics robot model", RibbonAction::OpenRobotImport),
                    RItem::small(vi::TABLE, "Tables", "Manage lookup & measured data tables", RibbonAction::OpenSheet(ActiveSheet::Tables)),
                    RItem::small(
                        ic::PHYS_ELECTRIC,
                        "PCB Review",
                        "Open PCB Review sheet (KiCad / IPC-2581 physics checks & thermal bridge)",
                        RibbonAction::OpenSheet(ActiveSheet::PcbReview),
                    ),
                ],
            ),
            RGroup::new(
                "Automate",
                vec![
                    RItem::large(ic::BOOK, "pyomp &\nCLI", "Inspect, copy, or save reproducible Python / CLI scripts", RibbonAction::SetIntegrateSub(IntegrateSubView::Scripts))
                        .sel(d.int_sub == IntegrateSubView::Scripts),
                    RItem::large(
                        if d.recorder.recording { ic::STOP } else { ic::RECORD },
                        if d.recorder.recording { "Stop\nrecording" } else { "Record\nscript" },
                        "Record GUI actions to a pyomp Python script",
                        RibbonAction::ToggleRecordScript,
                    )
                    .sel(d.recorder.recording)
                    .tint(if d.recorder.recording { theme::error(dark) } else { theme::ink_primary(dark) }),
                    RItem::large(ic::SEND, "Remote\nworkers", "Monitor and configure distributed omp-worker daemons", RibbonAction::SetIntegrateSub(IntegrateSubView::Workers))
                        .sel(d.int_sub == IntegrateSubView::Workers),
                ],
            ),
        ],
        Workspace::Results => {
            let avail = available_result_tabs(d);
            let shown = ribbon_result_tabs(&avail, d.rview.tab, 8);
            let hidden_count = avail.len().saturating_sub(shown.len());
            let mut viewer_items: Vec<RItem> = shown
                .into_iter()
                .map(|tab| {
                    let (lbl, icon) = rtab_meta(tab);
                    RItem::large(icon, lbl, lbl, RibbonAction::SetResultsTab(tab)).sel(d.rview.tab == tab)
                })
                .collect();
            if hidden_count > 0 {
                let more_lbl: &'static str = match hidden_count {
                    1 => "+1 more ▾",
                    2 => "+2 more ▾",
                    3 => "+3 more ▾",
                    4 => "+4 more ▾",
                    5 => "+5 more ▾",
                    6 => "+6 more ▾",
                    7 => "+7 more ▾",
                    8 => "+8 more ▾",
                    9 => "+9 more ▾",
                    10 => "+10 more ▾",
                    11 => "+11 more ▾",
                    12 => "+12 more ▾",
                    _ => "More ▾",
                };
                viewer_items.push(
                    RItem::small(ic::CHEVRON_DOWN, more_lbl, "Browse all result viewers", RibbonAction::SetResultsTab(d.rview.tab))
                        .with_menu(ItemMenu::ResultsViewers),
                );
            }
            let mut viewers_grp = RGroup::new("Viewers", viewer_items).with_more();
            viewers_grp.viewers_menu = true;

            let is_3d = page.result_3d;
            let mut groups = vec![viewers_grp];
            if d.rview.tab == RTab::DesignSpace {
                use super::opt_view::DsTab;
                let has_opt = !d.opt_results.is_empty();
                let has_mc = !d.mc_results.is_empty();
                let has_topopt = d.results.iter().any(|r| r.topopt.is_some());
                let cur_tab = d.rview.opt_view.tab;
                let mut ds_items = Vec::new();
                if has_opt {
                    ds_items.push(
                        RItem::small(vi::CURVES, "Convergence", "Objective and constraint convergence history", RibbonAction::SetDesignSpaceTab(DsTab::Convergence))
                            .sel(cur_tab == DsTab::Convergence),
                    );
                    ds_items.push(
                        RItem::small(vi::PARETO, "Pareto front", "Trade-off Pareto scatter and feasibility plot", RibbonAction::SetDesignSpaceTab(DsTab::Pareto))
                            .sel(cur_tab == DsTab::Pareto),
                    );
                    ds_items.push(
                        RItem::small(vi::PARALLEL, "Parallel coords", "Parallel coordinates design-space brushing", RibbonAction::SetDesignSpaceTab(DsTab::Parallel))
                            .sel(cur_tab == DsTab::Parallel),
                    );
                    ds_items.push(
                        RItem::small(ic::PATTERN, "Pair matrix", "Variable and objective scatter / correlation matrix", RibbonAction::SetDesignSpaceTab(DsTab::PairMatrix))
                            .sel(cur_tab == DsTab::PairMatrix),
                    );
                }
                if has_opt || has_mc {
                    ds_items.push(
                        RItem::small(vi::HIST, "Sensitivity", "Global sensitivity indices and parameter ranking", RibbonAction::SetDesignSpaceTab(DsTab::Sensitivity))
                            .sel(cur_tab == DsTab::Sensitivity),
                    );
                }
                if has_opt {
                    ds_items.push(
                        RItem::small(vi::SURFACE, "Response surface", "Surrogate / GP response surface plot", RibbonAction::SetDesignSpaceTab(DsTab::ResponseSurface))
                            .sel(cur_tab == DsTab::ResponseSurface),
                    );
                }
                if has_mc {
                    ds_items.push(
                        RItem::small(vi::HIST, "Monte Carlo", "Monte Carlo UQ distributions and quantiles", RibbonAction::SetDesignSpaceTab(DsTab::MonteCarlo))
                            .sel(cur_tab == DsTab::MonteCarlo),
                    );
                }
                if has_topopt {
                    ds_items.push(
                        RItem::small(vi::TOPOLOGY, "Topology morph", "Topology optimization density and iteration morphing", RibbonAction::SetDesignSpaceTab(DsTab::TopologyMorph))
                            .sel(cur_tab == DsTab::TopologyMorph),
                    );
                }
                if has_opt {
                    ds_items.push(RItem::large(
                        ic::CUBE,
                        "3D\nexplorer",
                        "Open the live Design-Space Explorer window with a 3D GP response surface, interactive parameter sliders, and uncertainty overlay",
                        RibbonAction::OpenDesignExplorer,
                    ));
                }
                if !ds_items.is_empty() {
                    groups.push(RGroup::new("Design views", ds_items));
                }
                if has_opt {
                    let has_cand = d.rview.opt_view.active_candidate(&d.opt_results).is_some();
                    let need_cand = "Select a candidate in a plot or enter its ID first";
                    groups.push(RGroup::new(
                        "Candidate",
                        vec![
                            RItem::large(
                                ic::CHECK,
                                "Apply\ndesign",
                                "Write the selected candidate's design variables into case parameters (undoable)",
                                RibbonAction::ApplySelectedCandidate,
                            )
                            .enabled_or(has_cand, need_cand),
                            RItem::small(
                                ic::PLUS,
                                "Add as case",
                                "Append a new case with the selected candidate's design parameters",
                                RibbonAction::AddSelectedCandidateAsCase,
                            )
                            .enabled_or(has_cand, need_cand),
                            RItem::small(
                                ic::PLAY,
                                "Inspect 3D / CFD",
                                "Re-run the selected design with full 3D animation, fields, and CFD outputs",
                                RibbonAction::InspectSelectedCandidateFull,
                            )
                            .enabled_or(has_cand, need_cand),
                        ],
                    ));
                }
            }
            if is_3d {
                let cfd = d.rview.cfd3.as_deref().map(|c| &c.cfg);
                let has_slices = cfd.is_some_and(|c| !c.slices.is_empty());
                let has_iso = cfd.is_some_and(|c| c.vol_mode == super::cfd3d::VolMode::Iso);
                let has_vectors = cfd.is_some_and(|c| c.arrows) || d.rview.forces.forces || d.rview.forces.moments || d.rview.forces.contacts;
                let has_streams = cfd.is_some_and(|c| c.streams);
                let has_particles = cfd.is_some_and(|c| c.particles || c.lag_particles);
                groups.push(
                    RGroup::new(
                        "Filters",
                        vec![
                            RItem::large(vi::SECTION, "Section", "Toggle 3D section cut plane", RibbonAction::ToggleResultFilter("section"))
                                .filter_of(d, "section"),
                            RItem::large(vi::SLICE_SQUARE, "Slices", "Add or manage 3D CFD slice planes", RibbonAction::ToggleResultFilter("slices"))
                                .filter_of(d, "slices")
                                .sel(has_slices),
                            RItem::large(vi::ISO, "Iso-surface", "Toggle 3D volume isosurface", RibbonAction::ToggleResultFilter("iso"))
                                .filter_of(d, "iso")
                                .sel(has_iso),
                            RItem::large(vi::VECTOR, "Vectors", "Toggle 3D force / velocity vectors", RibbonAction::ToggleResultFilter("vectors"))
                                .filter_of(d, "vectors")
                                .sel(has_vectors),
                            RItem::small(vi::STREAM, "Streamlines", "Toggle 3D flow streamlines", RibbonAction::ToggleResultFilter("streamlines"))
                                .filter_of(d, "streamlines")
                                .sel(has_streams),
                            RItem::small(ic::DOT, "Particles", "Toggle tracer / Lagrangian particles", RibbonAction::ToggleResultFilter("particles"))
                                .filter_of(d, "particles")
                                .sel(has_particles),
                            RItem::small(vi::DEFORM, "Deformation", "Toggle FEA deformation amplification", RibbonAction::ToggleResultFilter("deform"))
                                .filter_of(d, "deform"),
                            RItem::small(ic::MEASURE, "Probe", "Pick a point on the 3D model to inspect values", RibbonAction::ToggleResultFilter("probe"))
                                .filter_of(d, "probe"),
                        ],
                    )
                    .with_more(),
                );
            }
            match d.workflow {
                Workflow::Lifecycle => groups.push(RGroup::new(
                    "Lifecycle",
                    vec![
                        RItem::small(vi::LOOP, "Fatigue & life", "Rainflow fatigue and bearing life analysis", RibbonAction::SetLifeSub(LifeSubView::Fatigue)),
                        RItem::small(ic::CHECK, "Structural codes", "ASME stress linearization and load combinations", RibbonAction::SetLifeSub(LifeSubView::Codes)),
                        RItem::small(ic::WARNING, "Reliability", "FORM / SORM limit-state reliability", RibbonAction::SetLifeSub(LifeSubView::Reliability)),
                    ],
                )),
                Workflow::Optimization => groups.push(RGroup::new(
                    "Optimize",
                    vec![
                        RItem::small(vi::PARETO, "Design space", "Inspect Pareto front and candidates", RibbonAction::SetOptSub(OptSubView::Designs)),
                        RItem::small(vi::SURFACE, "Response surface", "Open live GP response surface", RibbonAction::SetOptSub(OptSubView::Surface)),
                        RItem::small(vi::CALIB, "Calibrate", "Fit parameters to measured data", RibbonAction::SetOptSub(OptSubView::Calibrate)),
                    ],
                )),
                Workflow::Rom => groups.push(RGroup::new(
                    "ROM / PINN",
                    vec![
                        RItem::small(vi::SURFACE, "PINN & ROM view", "Explore PINO/PINNs, 3D field ROMs, and response surfaces", RibbonAction::SetRomSub(RomSubView::Explorer)),
                        RItem::small(vi::WAVE, "PINO operator", "Train and evaluate Physics-Informed Neural Operators", RibbonAction::SetRomSub(RomSubView::Pino)),
                        RItem::small(vi::COMPARE, "Surrogates", "Run cross-validated surrogate tournament", RibbonAction::SetRomSub(RomSubView::Surrogates)),
                    ],
                )),
                Workflow::Inverse => groups.push(RGroup::new(
                    "Inverse",
                    vec![
                        RItem::small(vi::TARGET, "Sensors & unknowns", "Edit inverse sensors, unknown BCs/ICs, and solver settings", RibbonAction::SetInverseSub(InverseSubView::Setup)),
                        RItem::small(vi::PLOT, "Estimates & fits", "Inspect recovered BCs/ICs and sensor fits", RibbonAction::SetInverseSub(InverseSubView::Results)),
                        RItem::small(vi::FIELD, "Reconstructed field", "Inspect reconstructed 1D/2D field", RibbonAction::SetInverseSub(InverseSubView::Field)),
                        RItem::small(vi::SURFACE, "Explore ROM & BCs", "Explore the reconstructed field and drag boundary/initial condition sliders live in the 3D ROM Explorer", RibbonAction::ExploreInverseInRom),
                    ],
                )),
                Workflow::Integration => groups.push(RGroup::new(
                    "Integrate",
                    vec![
                        RItem::small(vi::CALIB, "DAQ calibrate", "Calibrate against experimental data", RibbonAction::SetIntegrateSub(IntegrateSubView::Calibrate)),
                    ],
                )),
                Workflow::Realtime => groups.push(RGroup::new(
                    "Live",
                    vec![
                        RItem::small(ic::GAMEPAD, "Live cockpit", "Return to interactive real-time simulation", RibbonAction::SwitchWorkspace(Workspace::Live))
                            .enabled_or(transient(d), NEEDS_TRANSIENT),
                        RItem::small(ic::PLAY, "Start live", "Launch a new interactive live session", RibbonAction::RunLive)
                            .enabled_or(d.live_supported(), "Requires a Transient study with real-time compatible physics"),
                    ],
                )),
                Workflow::Analysis => {}
            }
            groups.push(RGroup::new(
                "Share",
                vec![
                    RItem::large(ic::EXPORT, "Export…", "Results, report, image or video, and model files", RibbonAction::OpenSheet(ActiveSheet::Export)),
                    RItem::small(ic::CAMERA, "Screenshot", "Copy the window to the clipboard and save it to Pictures", RibbonAction::CopyScreenshot),
                ],
            ));
            groups
        }
        Workspace::Live => vec![
            RGroup::new(
                "Session",
                vec![
                    RItem::large(
                        if d.rt.paused { ic::PLAY } else { ic::PAUSE },
                        if d.rt.paused { "Resume" } else { "Pause" },
                        "Pause or resume live simulation (P)",
                        RibbonAction::LiveTogglePause,
                    )
                    .sel(d.rt.paused)
                    .enabled_or(d.rt.has_session(), "Start a live session from Run → Run live"),
                    RItem::large(ic::RESET, "Reset", "Reset live simulation to t = 0 (R)", RibbonAction::LiveReset)
                        .enabled_or(d.rt.has_session(), "Start a live session first"),
                    RItem::large(
                        ic::RECORD,
                        if d.rt.recording { "Recording" } else { "Record" },
                        "Toggle recording of live frames for Results",
                        RibbonAction::LiveToggleRecord,
                    )
                    .sel(d.rt.recording)
                    .enabled_or(d.rt.has_session(), "Start a live session first"),
                ],
            ),
            RGroup::new(
                "Input",
                vec![
                    RItem::large(vi::MOTOR, "Controls", "On-screen live actuators and sliders", RibbonAction::LiveToggleOption("controls")).live_option(d, "controls"),
                    RItem::small(ic::GAMEPAD, "Gamepad", "Controller input (not available in this build)", RibbonAction::LiveToggleOption("gamepad"))
                        .enabled_or(false, "Gamepad polling is not available in this build"),
                    RItem::small(ic::VEHICLE, "Driver model", "Autonomous path-following driver", RibbonAction::LiveToggleOption("driver")).live_option(d, "driver"),
                ],
            ),
            RGroup::new(
                "Show",
                vec![
                    RItem::large(ic::CHART, "Live plots", "Toggle live telemetry plot strip", RibbonAction::LiveToggleOption("plots")).live_option(d, "plots"),
                    RItem::small(ic::CAMERA, "Chase camera", "Follow active vehicle or body", RibbonAction::LiveToggleOption("chase")).live_option(d, "chase"),
                    RItem::small(vi::TARGET, "Magnetic field", "Overlay magnetic field vectors", RibbonAction::LiveToggleOption("sensors"))
                        .live_option(d, "sensors")
                        .enabled_or(d.rt.has_magnetic_overlay(), "No magnetic field data in this model"),
                    RItem::small(vi::VECTOR, "Forces", "Overlay contact and joint force vectors", RibbonAction::LiveToggleOption("forces")).live_option(d, "forces"),
                ],
            ),
        ],
    }
}

/// Renders the Geometry workspace command groups inside `rect` (used beside the unified
/// Geometry Workspace and Part switcher buttons in Physics setup, Mesh, and fallback Design).
pub fn draw_geometry_groups(
    ui: &mut egui::Ui,
    rect: Rect,
    d: &Doc,
    inspector: InspectorPage,
    dark: bool,
    actions: &mut Vec<RibbonAction>,
) {
    let groups = build_groups(d, Page::current(d), inspector, dark);
    let compact = theme::prefs().ribbon == theme::RibbonMode::Compact || rect.height() < 50.0;
    draw_groups_row(ui, rect, d, &groups, compact, dark, actions);
}

/// Renders the four-part workflow ribbon (Workflow block | Study type block | Tabs + Groups | Run group).
pub fn show_ribbon(
    ui: &mut egui::Ui,
    d: &Doc,
    inspector: InspectorPage,
    has_wgpu: bool,
    actions: &mut Vec<RibbonAction>,
) {
    let dark = ui.visuals().dark_mode;
    let prefs = theme::prefs();
    // Geometry draws its switchers and tools into the groups area of this ribbon, so that all tabs
    // have the same height. Where SolidCraft's own ribbon sits below, only the tab strip is kept.
    let geometry = d.workspace == Workspace::Geometry;
    let cad_ribbon = super::cad_workspace::uses_embedded_cad_ribbon(d, has_wgpu);
    let groups_h = if cad_ribbon {
        0.0
    } else if geometry {
        theme::ribbon_groups_h().max(omp_ui::theme::H_GROUPS_COMPACT)
    } else {
        theme::ribbon_groups_h()
    };
    ui.ctx().data_mut(|m| m.remove::<Rect>(egui::Id::unique(GEOM_GROUPS_RECT)));
    let total_h = theme::H_TABS + groups_h + 1.0;
    let panel_bg = theme::panel_fill(dark);
    let border = theme::border_default(dark);

    egui::Panel::top("workflow_ribbon")
        .exact_size(total_h)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(panel_bg))
        .show(ui, |ui| {
            let full = ui.max_rect();
            // Bottom hairline separating ribbon from workspace.
            ui.painter().hline(full.x_range(), full.bottom() - 0.5, Stroke::new(1.0, border));

            let run_w = 136.0;
            let left_end = if geometry {
                full.left()
            } else {
                let wf_w = W_WORKFLOW_BLOCK;
                let study_w = theme::W_STUDY_BLOCK;
                let wf_rect = Rect::from_min_max(full.min, pos2((full.left() + wf_w).min(full.right()), full.bottom() - 1.0));
                let study_rect = Rect::from_min_max(pos2(wf_rect.right(), full.top()), pos2((wf_rect.right() + study_w).min(full.right()), full.bottom() - 1.0));
                ui.painter().vline(wf_rect.right(), full.y_range(), Stroke::new(1.0, theme::border_subtle(dark)));
                ui.painter().vline(study_rect.right(), full.y_range(), Stroke::new(1.0, theme::border_subtle(dark)));

                // 1) Far-left: Workflow switcher block
                draw_workflow_block(ui, wf_rect, d, dark, actions);

                // 2) Left: Study type block
                draw_study_block(ui, study_rect, d, dark, actions);

                study_rect.right()
            };
            let run_rect = Rect::from_min_max(pos2((full.right() - run_w).max(left_end), full.top()), pos2(full.right(), full.bottom() - 1.0));
            let center_rect = Rect::from_min_max(pos2(left_end, full.top()), pos2(run_rect.left(), full.bottom() - 1.0));

            // Vertical separator framing the right Run block.
            ui.painter().vline(run_rect.left(), full.y_range(), Stroke::new(1.0, theme::border_subtle(dark)));

            // 3) Right: Run / Stop split button + cases/time metadata (never collapses)
            draw_run_block(ui, run_rect, d, dark, actions);

            // 4) Center: Tab strip (24 px) + Groups row (72 / 32 / 0 px)
            let tabs_rect = Rect::from_min_max(center_rect.min, pos2(center_rect.right(), (center_rect.top() + theme::H_TABS).min(center_rect.bottom())));
            draw_tabs_row(ui, tabs_rect, d, dark, actions);

            if groups_h > 1.0 {
                ui.painter().hline(center_rect.x_range(), tabs_rect.bottom(), Stroke::new(1.0, theme::border_subtle(dark)));
                let grp_rect = Rect::from_min_max(pos2(center_rect.left(), tabs_rect.bottom() + 1.0), center_rect.max);
                if geometry {
                    ui.ctx().data_mut(|m| m.insert_temp(egui::Id::unique(GEOM_GROUPS_RECT), grp_rect));
                } else {
                    let groups = build_groups(d, Page::current(d), inspector, dark);
                    draw_groups_row(ui, grp_rect, d, &groups, prefs.ribbon == theme::RibbonMode::Compact, dark, actions);
                }
            }
        });
}

fn draw_workflow_block(ui: &mut egui::Ui, rect: Rect, d: &Doc, dark: bool, actions: &mut Vec<RibbonAction>) {
    let child = ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::centered_and_justified(egui::Direction::TopDown)));
    let compact = rect.height() < 70.0;
    let id = egui::Id::unique("ribbon_workflow_menu");
    let resp = child.interact(rect.shrink(4.0), id, Sense::click());
    let wf = d.workflow;
    let wf_acc = wf.accent(dark);

    if resp.hovered() {
        child.painter().rect_filled(rect.shrink(4.0), theme::r_sm() as f32, theme::hover_fill(dark));
    }
    // Subtle left accent indicator when a specialized workflow is active.
    if wf != Workflow::Analysis {
        let bar = Rect::from_min_max(pos2(rect.left(), rect.top() + 3.0), pos2(rect.left() + 2.5, rect.bottom() - 3.0));
        child.painter().rect_filled(bar, 1.0, wf_acc);
    }

    let ink = theme::ink_primary(dark);
    let muted = theme::ink_muted(dark);
    if compact {
        let lbl = format!("{} ▾", wf.title());
        let g = child.painter().layout_no_wrap(lbl, theme::font_medium(11.0), ink);
        let icon_sz = 12.0;
        let gap = 4.0;
        let tot = icon_sz + gap + g.size().x;
        let x0 = rect.center().x - tot * 0.5;
        icons::paint_duotone(
            child.painter(),
            Rect::from_center_size(pos2(x0 + icon_sz * 0.5, rect.center().y), Vec2::splat(icon_sz)),
            wf.icon(),
            wf_acc,
        );
        child.painter().galley(pos2(x0 + icon_sz + gap, rect.center().y - g.size().y * 0.5), g, ink);
    } else {
        let icon_r = Rect::from_center_size(pos2(rect.center().x, rect.center().y - 16.0), Vec2::splat(22.0));
        icons::paint_duotone(child.painter(), icon_r, wf.icon(), wf_acc);
        let g1 = child.painter().layout_no_wrap(wf.title().to_string(), theme::font_semibold(11.5), ink);
        child.painter().galley(pos2(rect.center().x - g1.size().x * 0.5, rect.center().y + 1.0), g1, ink);
        let g2 = child.painter().layout_no_wrap("Workflow ▾".to_string(), FontId::proportional(11.0), muted);
        child.painter().galley(pos2(rect.center().x - g2.size().x * 0.5, rect.center().y + 16.0), g2, muted);
    }

    let resp = resp
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(format!("{} — switch engineering workflow", wf.title()));
    egui::Popup::menu(&resp).show(|ui| {
        ui.set_min_width(292.0);
        ui.label(theme::semibold("Workflow").size(12.0).color(theme::ink_primary(dark)));
        ui.label(RichText::new("Tailors visible ribbon tabs and setup tools to your task").size(11.0).color(theme::ink_muted(dark)));
        ui.add_space(4.0);
        ui.separator();
        ui.add_space(2.0);
        for candidate in Workflow::ALL {
            let sel = d.workflow == candidate;
            let acc = candidate.accent(dark);
            let (row_r, row_resp) = ui.allocate_exact_size(vec2(288.0, 40.0), Sense::click());
            let bg = if sel {
                theme::sel_bg(dark)
            } else if row_resp.hovered() {
                theme::hover_fill(dark)
            } else {
                Color32::TRANSPARENT
            };
            let stroke = if sel { Stroke::new(1.0, theme::sel_line(dark)) } else { Stroke::NONE };
            ui.painter().rect(row_r, theme::r_sm() as f32, bg, stroke, StrokeKind::Inside);

            let ir = Rect::from_center_size(pos2(row_r.left() + 18.0, row_r.center().y), Vec2::splat(16.0));
            icons::paint_duotone(ui.painter(), ir, candidate.icon(), acc);

            let text_x = row_r.left() + 34.0;
            let text_max_w = (row_r.right() - text_x - if sel { 24.0 } else { 8.0 }).max(80.0);
            let title_col = if sel { acc } else { theme::ink_primary(dark) };
            let gt = ui.painter().layout_no_wrap(candidate.title().into(), theme::font_semibold(12.0), title_col);
            ui.painter().galley(pos2(text_x, row_r.top() + 5.0), gt, title_col);

            let mut desc_job = egui::text::LayoutJob::simple_singleline(
                candidate.description().into(),
                FontId::proportional(11.0),
                theme::ink_muted(dark),
            );
            desc_job.wrap = egui::text::TextWrapping::truncate_at_width(text_max_w);
            let gd = ui.painter().layout_job(desc_job);
            ui.painter().galley(pos2(text_x, row_r.top() + 22.0), gd, theme::ink_muted(dark));

            if sel {
                let cr = Rect::from_center_size(pos2(row_r.right() - 12.0, row_r.center().y), Vec2::splat(12.0));
                icons::paint(ui.painter(), cr, ic::CHECK, acc);
            }
            if row_resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                actions.push(RibbonAction::SetWorkflow(candidate));
                ui.close();
            }
        }
    });
}

fn draw_study_block(ui: &mut egui::Ui, rect: Rect, d: &Doc, dark: bool, actions: &mut Vec<RibbonAction>) {
    let child = ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::centered_and_justified(egui::Direction::TopDown)));
    let compact = rect.height() < 70.0;
    let id = egui::Id::unique("ribbon_study_menu");
    let resp = child.interact(rect.shrink(4.0), id, Sense::click());
    let hov = resp.hovered();
    if hov {
        child.painter().rect_filled(rect.shrink(4.0), theme::r_sm() as f32, theme::hover_fill(dark));
    }
    let ink = theme::ink_primary(dark);
    let muted = theme::ink_muted(dark);
    let acc = theme::accent(dark);
    let kind_icon = study_kind_icon(d.project.study.kind);
    if compact {
        let lbl = format!("{} ▾", short_study_name(d.project.study.kind));
        let g = child.painter().layout_no_wrap(lbl, theme::font_medium(11.0), ink);
        let icon_sz = 12.0;
        let gap = 4.0;
        let tot = icon_sz + gap + g.size().x;
        let x0 = rect.center().x - tot * 0.5;
        icons::paint_duotone(
            child.painter(),
            Rect::from_center_size(pos2(x0 + icon_sz * 0.5, rect.center().y), Vec2::splat(icon_sz)),
            kind_icon,
            acc,
        );
        child.painter().galley(pos2(x0 + icon_sz + gap, rect.center().y - g.size().y * 0.5), g, ink);
    } else {
        let icon_r = Rect::from_center_size(pos2(rect.center().x, rect.center().y - 16.0), Vec2::splat(22.0));
        icons::paint_duotone(child.painter(), icon_r, kind_icon, acc);
        let name = short_study_name(d.project.study.kind);
        let g1 = child.painter().layout_no_wrap(name.to_string(), theme::font_semibold(11.5), ink);
        child.painter().galley(pos2(rect.center().x - g1.size().x * 0.5, rect.center().y + 1.0), g1, ink);
        let g2 = child.painter().layout_no_wrap("Study ▾".to_string(), FontId::proportional(11.0), muted);
        child.painter().galley(pos2(rect.center().x - g2.size().x * 0.5, rect.center().y + 16.0), g2, muted);
    }
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Change study type or open Study settings");
    egui::Popup::menu(&resp).show(|ui| {
        ui.label(theme::semibold("Study type").size(11.5).color(theme::ink_muted(dark)));
        ui.separator();
        let scope = omp::scope::RunScope::of(&d.project);
        let allowed = scope.study_kinds();
        let kinds: &[StudyKind] = if allowed.is_empty() { &StudyKind::ALL } else { &allowed };
        for &kind in kinds {
            let sel = d.project.study.kind == kind;
            if ui.add(icons::selectable(sel, study_kind_icon(kind), kind.name())).clicked() {
                actions.push(RibbonAction::SetStudyKind(kind));
                ui.close();
            }
        }
        ui.separator();
        if ui.button("Study settings…").clicked() {
            actions.push(RibbonAction::SwitchWorkspace(Workspace::Study));
            actions.push(RibbonAction::SetStudySub(StudySubView::Run));
            ui.close();
        }
    });
}

fn study_kind_icon(k: StudyKind) -> Icon {
    match k {
        StudyKind::Transient => vi::TIMING,
        StudyKind::Static => ic::PIN,
        StudyKind::Modal => vi::MODES,
        StudyKind::Frequency => vi::WAVE,
        StudyKind::RandomVibration => vi::SPECTRUM,
        StudyKind::DcSweep => vi::CURVES,
        StudyKind::Buckling => vi::DEFORM,
    }
}

fn short_study_name(k: StudyKind) -> &'static str {
    match k {
        StudyKind::Transient => "Transient",
        StudyKind::Static => "Static",
        StudyKind::Modal => "Modal",
        StudyKind::Frequency => "Frequency",
        StudyKind::RandomVibration => "Random vib.",
        StudyKind::DcSweep => "DC sweep",
        StudyKind::Buckling => "Buckling",
    }
}

fn topopt_only(d: &Doc) -> bool {
    !omp::scope::RunScope::of(&d.project).has_study()
        && d.project.components.iter().any(|c| {
            omp::topopt::comps::is_topopt_comp(&c.kind)
                || c.kind == omp::pde::rf_topopt_comps::TOPOPT_SIMP_2D
        })
}

fn run_study_label(d: &Doc) -> &'static str {
    if topopt_only(d) {
        return "Run topology study";
    }
    match d.project.study.kind {
        StudyKind::Transient => "Run transient study",
        StudyKind::Static => "Run static study",
        StudyKind::Modal => "Run modal study",
        StudyKind::Frequency => "Run frequency study",
        StudyKind::RandomVibration => "Run random vibration study",
        StudyKind::DcSweep => "Run DC sweep",
        StudyKind::Buckling => "Run buckling study",
    }
}

/// The run modes of the workflow.
fn run_mode_items(d: &Doc) -> Vec<(RunMode, RItem)> {
    let avail = Availability::of(d);
    d.workflow
        .allowed_run_modes()
        .iter()
        .map(|&m| {
            let item = match m {
                RunMode::Study => RItem::large(ic::PLAY, run_study_label(d), "Run the study", RibbonAction::RunStudy),
                RunMode::Live => RItem::large(ic::GAMEPAD, "Run live", "Run a live session", RibbonAction::RunLive)
                    .enabled_or(d.live_supported(), "Requires a Transient study with real-time compatible physics"),
                RunMode::Optimization => RItem::large(
                    vi::OPTIMIZE,
                    "Run optimization",
                    "Run the parametric optimization",
                    RibbonAction::RunOptimization,
                ),
                RunMode::Doe => {
                    let label = if d.workflow == Workflow::Rom { "Run DOE (train PINN / ROM)" } else { "Run DOE" };
                    RItem::large(ic::PATTERN, label, "Run the design of experiments", RibbonAction::RunDoe)
                }
                RunMode::MonteCarlo => RItem::large(
                    vi::HIST,
                    "Run Monte Carlo",
                    "Run Monte Carlo uncertainty quantification",
                    RibbonAction::RunMonteCarlo,
                ),
                RunMode::Inverse => RItem::large(
                    vi::TARGET,
                    "Solve inverse problem",
                    "Estimate unknown boundary & initial conditions from sensor measurements",
                    RibbonAction::RunInverse,
                ),
            };
            (m, item.gated(&avail))
        })
        .collect()
}

fn draw_run_block(ui: &mut egui::Ui, rect: Rect, d: &Doc, dark: bool, actions: &mut Vec<RibbonAction>) {
    let running = d.running() || d.rt_running();
    let compact = rect.height() < 70.0;
    let pad = 8.0;
    let btn_h = if compact { (rect.height() - 4.0).clamp(18.0, 24.0) } else { 28.0 };
    let btn_y = if compact { rect.center().y - btn_h * 0.5 } else { (rect.center().y - 31.0).max(rect.top() + 8.0) };
    let split_w = 24.0;
    let full_w = (rect.width() - 2.0 * pad).max(60.0);
    let main_rect = Rect::from_min_size(pos2(rect.left() + pad, btn_y), vec2((full_w - split_w).max(40.0), btn_h));
    let drop_rect = Rect::from_min_size(pos2(main_rect.right(), btn_y), vec2(split_w, btn_h));

    let main_resp = ui.interact(main_rect, egui::Id::unique("ribbon_run_main"), Sense::click());
    let drop_resp = ui.interact(drop_rect, egui::Id::unique("ribbon_run_drop"), Sense::click());

    let run_frac = if running && !d.rt_running() {
        d.run_progress_fraction().map(|f| f.clamp(0.0, 1.0))
    } else {
        None
    };

    let bg = if running {
        if main_resp.hovered() {
            theme::solid_error_bg(dark)
        } else {
            theme::solid_error_bg(dark).gamma_multiply(0.74)
        }
    } else if main_resp.hovered() {
        theme::solid_success_hover(dark)
    } else {
        theme::solid_success_bg(dark)
    };
    let drop_bg = if running {
        theme::solid_error_bg(dark).gamma_multiply(0.86)
    } else if drop_resp.hovered() {
        theme::solid_success_hover(dark)
    } else {
        theme::solid_success_bg(dark)
    };
    let ink = theme::on_solid(if running { theme::solid_error_bg(dark) } else { bg });
    let r = theme::r_sm();
    ui.painter().rect_filled(main_rect, CornerRadius { nw: r, sw: r, ne: 0, se: 0 }, bg);
    if running {
        let clip_p = ui.painter().with_clip_rect(main_rect);
        let t = ui.input(|i| i.time) as f32;
        if let Some(frac) = run_frac
            && frac > 0.001
        {
            // Determinate progress fill advancing across the button
            let fill_w = (main_rect.width() * frac).max(3.0);
            let prog_rect = Rect::from_min_size(main_rect.min, vec2(fill_w, main_rect.height()));
            clip_p.rect_filled(prog_rect, CornerRadius { nw: r, sw: r, ne: 0, se: 0 }, theme::solid_error_bg(dark));
            // Subtle animated shimmer sweeping across the completed progress region
            let phase = (t * 0.75) % 1.0;
            let band_w = (main_rect.width() * 0.34).max(20.0);
            let cx = main_rect.left() - band_w + phase * (fill_w + band_w * 2.0);
            let shimmer = Rect::from_min_size(pos2(cx, main_rect.top()), vec2(band_w, main_rect.height()))
                .intersect(prog_rect);
            if shimmer.is_positive() {
                clip_p.rect_filled(shimmer, 0.0, Color32::from_white_alpha(32));
            }
            // Crisp bottom progress track highlight
            let track_r = Rect::from_min_max(
                pos2(main_rect.left(), main_rect.bottom() - 2.5),
                pos2(main_rect.left() + fill_w, main_rect.bottom()),
            );
            clip_p.rect_filled(track_r, 0.0, Color32::from_white_alpha(150));
        } else {
            // Indeterminate / live animated sweep band across the button
            let phase = (t * 0.70) % 1.0;
            let band_w = (main_rect.width() * 0.42).max(26.0);
            let cx = main_rect.left() - band_w + phase * (main_rect.width() + band_w * 2.0);
            let band = Rect::from_min_size(pos2(cx, main_rect.top()), vec2(band_w, main_rect.height()));
            clip_p.rect_filled(band, 0.0, Color32::from_white_alpha(38));
        }
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
    }
    ui.painter().rect_filled(drop_rect, CornerRadius { nw: 0, sw: 0, ne: r, se: r }, drop_bg);
    ui.painter().vline(main_rect.right(), (main_rect.top() + 4.0)..=(main_rect.bottom() - 4.0), Stroke::new(1.0, ink.gamma_multiply(0.32)));

    // Horizontally centered icon + label inside main_rect
    let label = if running { "Stop" } else { "Run" };
    let g = ui.painter().layout_no_wrap(label.into(), theme::font_semibold(12.5), ink);
    let icon_sz = 12.0;
    let gap = 6.0;
    let total_w = icon_sz + gap + g.size().x;
    let start_x = main_rect.center().x - total_w * 0.5;
    let icon_rect = Rect::from_center_size(pos2(start_x + icon_sz * 0.5, main_rect.center().y), Vec2::splat(icon_sz));
    icons::paint(ui.painter(), icon_rect, if running { ic::STOP } else { ic::PLAY }, ink);
    ui.painter().galley(pos2(start_x + icon_sz + gap, main_rect.center().y - g.size().y * 0.5), g, ink);
    icons::paint(ui.painter(), Rect::from_center_size(drop_rect.center(), Vec2::splat(11.0)), ic::CHEVRON_DOWN, ink);

    let mode = d.effective_run_mode();
    let avail = Availability::of(d);
    let mode_action = match mode {
        super::doc::RunMode::Study => RibbonAction::RunStudy,
        super::doc::RunMode::Live => RibbonAction::RunLive,
        super::doc::RunMode::Optimization => RibbonAction::RunOptimization,
        super::doc::RunMode::Doe => RibbonAction::RunDoe,
        super::doc::RunMode::MonteCarlo => RibbonAction::RunMonteCarlo,
        super::doc::RunMode::Inverse => RibbonAction::RunInverse,
    };
    let blocked_reason = match avail.gate(&mode_action) {
        Gate::Blocked(r) => Some(r),
        _ => None,
    };
    let study_name = short_study_name(d.project.study.kind);
    let has_topopt_only = topopt_only(d);
    let study_mode_label = if has_topopt_only { "Topology" } else { study_name };
    let mode_title = match mode {
        super::doc::RunMode::Study => study_mode_label,
        super::doc::RunMode::Live => "Live",
        super::doc::RunMode::Optimization => "Optimization",
        super::doc::RunMode::Doe => "DOE",
        super::doc::RunMode::MonteCarlo => "Monte Carlo",
        super::doc::RunMode::Inverse => "Inverse",
    };

    let main_tip = if running {
        "Stop active run".to_string()
    } else if let Some(reason) = blocked_reason {
        format!("{reason} (click to open setup)")
    } else {
        match mode {
            super::doc::RunMode::Study => format!("Run {study_mode_label} study (F5)"),
            super::doc::RunMode::Live => "Run live real-time simulation (F5)".into(),
            super::doc::RunMode::Optimization => "Run parametric optimization (F5)".into(),
            super::doc::RunMode::Doe => "Run design of experiments (F5)".into(),
            super::doc::RunMode::MonteCarlo => "Run Monte Carlo UQ (F5)".into(),
            super::doc::RunMode::Inverse => "Solve inverse problem (F5)".into(),
        }
    };
    let main_resp = main_resp
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(main_tip);
    if main_resp.clicked() {
        if running {
            actions.push(RibbonAction::StopRun);
        } else if blocked_reason.is_some() {
            match mode {
                super::doc::RunMode::Optimization | super::doc::RunMode::Doe => {
                    actions.push(RibbonAction::SetOptSub(OptSubView::Problem));
                }
                super::doc::RunMode::MonteCarlo => {
                    actions.push(RibbonAction::SetOptSub(OptSubView::McSetup));
                }
                super::doc::RunMode::Inverse => {
                    actions.push(RibbonAction::SetInverseSub(InverseSubView::Setup));
                }
                super::doc::RunMode::Live => {
                    actions.push(RibbonAction::SwitchWorkspace(Workspace::Live));
                }
                super::doc::RunMode::Study => actions.push(RibbonAction::RunSelected),
            }
        } else {
            actions.push(RibbonAction::RunSelected);
        }
    }
    let drop_resp = drop_resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Select run mode for this workflow");
    egui::Popup::menu(&drop_resp).show(|ui| {
        for (m, item) in run_mode_items(d) {
            let mut b = icons::button(item.icon, item.label);
            if mode == m {
                b = b.shortcut_text("F5").selected(true);
            }
            let resp = ui.add_enabled(item.enabled, b);
            let resp = match item.disabled_reason {
                Some(reason) => resp.on_disabled_hover_text(reason),
                None => resp,
            };
            if resp.clicked() {
                actions.extend(item.action);
                ui.close();
            }
        }
        ui.separator();
        if ui.add(icons::button(ic::COMPUTE, "Hardware settings…")).clicked() {
            actions.push(RibbonAction::OpenHardware);
            ui.close();
        }
        if ui.add(icons::button(ic::SEND, "Remote workers…")).clicked() {
            actions.push(RibbonAction::OpenRemoteWorkers);
            ui.close();
        }
    });

    if !compact {
        use super::doc::RunMode;
        let max_w = (rect.width() - 10.0).max(40.0);
        let active_cases = d.project.cases.cases.iter().filter(|c| c.active).count().max(1);
        let cases_short = viewkit::plural(active_cases, "case");

        let (dot_col, line1) = if d.rt_running() {
            (
                theme::success(dark),
                if d.rt.paused { "Live · paused".to_string() } else { "Live running".to_string() },
            )
        } else if d.opt_rx.is_some() {
            let txt = match &d.opt_progress {
                Some((a, b, _)) if *b > 0 => format!("Opt · {a}/{b}"),
                _ => "Optimizing…".to_string(),
            };
            (theme::info(dark), txt)
        } else if d.mc_rx.is_some() {
            let txt = match &d.mc_progress {
                Some((a, b, _)) if *b > 0 => format!("MC · {a}/{b}"),
                _ => "Monte Carlo…".to_string(),
            };
            (theme::info(dark), txt)
        } else if d.inverse_rx.is_some() {
            let txt = match &d.inverse_progress {
                Some((a, b, _, _)) if *b > 0 => format!("Inverse · {a}/{b}"),
                _ => "Inverse…".to_string(),
            };
            (theme::info(dark), txt)
        } else if running {
            let txt = match run_frac.filter(|&f| f > 0.001) {
                Some(frac) => format!("{study_mode_label} · {:.0}%", frac * 100.0),
                None => format!("{study_mode_label}…"),
            };
            (theme::info(dark), txt)
        } else {
            let col = match mode {
                RunMode::Study => theme::accent(dark),
                RunMode::Live => theme::success(dark),
                RunMode::Optimization | RunMode::Doe => theme::domain_color(omp::library::Domain::Acoustic, dark),
                RunMode::MonteCarlo => theme::domain_color(omp::library::Domain::Gas, dark),
                RunMode::Inverse => Workflow::Inverse.accent(dark),
            };
            (col, mode_title.to_string())
        };

        let line2 = match mode {
            RunMode::Study => match d.project.study.kind {
                _ if has_topopt_only => cases_short,
                StudyKind::Transient => format!("{cases_short} · 0–{} s", super::viewkit::fmt2(d.project.study.t_end)),
                StudyKind::Frequency => format!(
                    "{cases_short} · {}–{} Hz",
                    super::viewkit::fmt2(d.project.study.f_min),
                    super::viewkit::fmt2(d.project.study.f_max),
                ),
                StudyKind::Modal | StudyKind::Buckling => {
                    format!("{cases_short} · {} modes", d.project.study.n_modes)
                }
                StudyKind::RandomVibration => format!(
                    "{cases_short} · {}–{} Hz",
                    super::viewkit::fmt2(d.project.study.psd_f_min),
                    super::viewkit::fmt2(d.project.study.psd_f_max),
                ),
                StudyKind::DcSweep => format!("{cases_short} · {} pts", d.project.study.dc_sweep.steps),
                StudyKind::Static => cases_short,
            },
            RunMode::Live => "Real-time".to_string(),
            RunMode::Optimization => match d.project.opt.as_ref() {
                Some(opt) if !opt.vars.is_empty() => {
                    format!("{} vars · {} obj", opt.vars.len(), opt.objectives.len())
                }
                _ => "Setup required".to_string(),
            },
            RunMode::Doe => match d.project.opt.as_ref() {
                Some(opt) if !opt.vars.is_empty() => format!("{} samples", opt.settings.doe_samples),
                _ => "Setup required".to_string(),
            },
            RunMode::MonteCarlo => match d.project.mc.as_ref() {
                Some(mc) if !mc.vars.is_empty() => format!("{} samples", mc.settings.n_samples),
                _ => "Setup required".to_string(),
            },
            RunMode::Inverse => match d.project.inverse.as_ref() {
                Some(inv) if !inv.sensors.is_empty() && !inv.unknowns.is_empty() => {
                    format!("{} sens · {} unk", inv.sensors.len(), inv.unknowns.len())
                }
                _ => "Setup required".to_string(),
            },
        };

        let dot_r = 2.8;
        let dot_gap = 5.0;
        let mut job1 = egui::text::LayoutJob::simple_singleline(line1, theme::font_semibold(11.0), theme::ink_primary(dark));
        job1.wrap = egui::text::TextWrapping::truncate_at_width((max_w - dot_r * 2.0 - dot_gap).max(24.0));
        let g1 = ui.painter().layout_job(job1);

        let mut job2 = egui::text::LayoutJob::simple_singleline(line2, FontId::proportional(11.0), theme::ink_muted(dark));
        job2.wrap = egui::text::TextWrapping::truncate_at_width(max_w);
        let g2 = ui.painter().layout_job(job2);

        let y1 = main_rect.bottom() + 6.0;
        let row1_w = dot_r * 2.0 + dot_gap + g1.size().x;
        let row1_x = rect.center().x - row1_w * 0.5;
        ui.painter().circle_filled(pos2(row1_x + dot_r, y1 + g1.size().y * 0.5), dot_r, dot_col);
        ui.painter().galley(pos2(row1_x + dot_r * 2.0 + dot_gap, y1), g1, theme::ink_primary(dark));
        ui.painter().galley(pos2(rect.center().x - g2.size().x * 0.5, y1 + 14.0), g2, theme::ink_muted(dark));
    }
}

fn draw_tabs_row(ui: &mut egui::Ui, rect: Rect, d: &Doc, dark: bool, actions: &mut Vec<RibbonAction>) {
    let mut child = ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Center)));
    child.set_clip_rect(rect);
    let m = viewkit::cmd_key();

    // Reserve right side for Search Commands pill when width allows.
    let search_w = if rect.width() > 700.0 { 184.0 } else if rect.width() > 540.0 { 32.0 } else { 0.0 };
    let tabs_right = rect.right() - search_w - 8.0;

    let mut x = rect.left() + 8.0;
    let in_subasm = d.workspace == Workspace::Model && (!d.project.nav.is_empty() || d.model_sub == ModelSubView::Subassembly);
    let visible = visible_workspaces(d);

    for (idx, ws) in visible.into_iter().enumerate() {
        let active = d.workspace == ws && !(ws == Workspace::Model && in_subasm);
        let live_on = ws == Workspace::Live && d.rt_running();
        let dot_extra = if live_on { 12.0 } else { 0.0 };
        let font = if active { theme::font_semibold(12.0) } else { theme::font_medium(12.0) };
        let col = if active { theme::accent(dark) } else { theme::ink_secondary(dark) };
        let g = child.painter().layout_no_wrap(ws.label().into(), font, col);
        let tab_w = g.size().x + 18.0 + dot_extra;
        if x + tab_w > tabs_right {
            break;
        }
        let tr = Rect::from_min_max(pos2(x, rect.top() + 1.0), pos2(x + tab_w, rect.bottom()));
        let resp = child.interact(tr, egui::Id::unique(("rtab", ws)), Sense::click());
        if resp.hovered() && !active {
            child.painter().rect_filled(tr.shrink2(vec2(0.0, 1.5)), theme::r_sm() as f32, theme::hover_fill(dark));
        }
        let mut tx = tr.left() + 9.0;
        if live_on {
            child.painter().circle_filled(pos2(tx + 3.0, tr.center().y), 3.5, theme::success(dark));
            tx += 12.0;
        }
        let fg = if active { theme::accent(dark) } else if resp.hovered() { theme::ink_primary(dark) } else { col };
        let g2 = child.painter().layout_no_wrap(ws.label().into(), if active { theme::font_semibold(12.0) } else { theme::font_medium(12.0) }, fg);
        child.painter().galley(pos2(tx, tr.center().y - g2.size().y * 0.5), g2, fg);
        if active {
            child.painter().rect_filled(
                Rect::from_min_max(pos2(tr.left() + 6.0, tr.bottom() - 2.0), pos2(tr.right() - 6.0, tr.bottom())),
                1.0,
                theme::accent(dark),
            );
        }
        let shortcut_num = idx + 1;
        let tip = if shortcut_num <= 6 {
            format!("{} ({m}{shortcut_num}) · Double-click to collapse ribbon", ws.label())
        } else {
            format!("{} · Double-click to collapse ribbon", ws.label())
        };
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip);
        if resp.double_clicked() {
            let ctx = child.ctx().clone();
            theme::update_prefs(&ctx, |p| {
                p.ribbon = if p.ribbon == theme::RibbonMode::Full {
                    theme::RibbonMode::TabsOnly
                } else {
                    theme::RibbonMode::Full
                };
            });
        } else if resp.clicked() {
            actions.push(RibbonAction::SwitchWorkspace(ws));
        }
        x += tab_w + 2.0;
    }

    // Contextual tab: Sub-assembly (violet)
    let ctx_tab = if in_subasm {
        Some(("Sub-assembly", theme::subassembly(dark), theme::ctx_expr_bg(dark)))
    } else {
        None
    };
    if let Some((lbl, fg, bg)) = ctx_tab {
        let g = child.painter().layout_no_wrap(lbl.into(), theme::font_semibold(12.0), fg);
        let tw = g.size().x + 18.0;
        if x + tw <= tabs_right {
            let tr = Rect::from_min_max(pos2(x + 4.0, rect.top() + 2.0), pos2(x + 4.0 + tw, rect.bottom()));
            child.painter().rect_filled(tr, CornerRadius { nw: theme::r_sm(), ne: theme::r_sm(), sw: 0, se: 0 }, bg);
            child.painter().galley(pos2(tr.center().x - g.size().x * 0.5, tr.center().y - g.size().y * 0.5), g, fg);
            child.painter().rect_filled(
                Rect::from_min_max(pos2(tr.left(), tr.bottom() - 2.0), pos2(tr.right(), tr.bottom())),
                0.0,
                fg,
            );
        }
    }

    // Search commands pill at right end of tab row.
    if search_w > 0.0 {
        let sr = Rect::from_center_size(pos2(rect.right() - search_w * 0.5 - 6.0, rect.center().y), vec2(search_w, 18.0));
        let sresp = child.interact(sr, egui::Id::unique("ribbon_search_pill"), Sense::click());
        let sbg = if sresp.hovered() { theme::hover_fill(dark) } else { theme::well_fill(dark) };
        child.painter().rect(sr, theme::r_sm() as f32, sbg, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Inside);
        icons::paint(child.painter(), Rect::from_center_size(pos2(sr.left() + 11.0, sr.center().y), Vec2::splat(12.0)), ic::SEARCH, theme::ink_muted(dark));
        if search_w > 100.0 {
            let g = child.painter().layout_no_wrap("Search app".into(), FontId::proportional(11.0), theme::ink_muted(dark));
            child.painter().galley(pos2(sr.left() + 23.0, sr.center().y - g.size().y * 0.5), g, theme::ink_muted(dark));
            let k = child.painter().layout_no_wrap(format!("{m}K"), FontId::monospace(11.0), theme::ink_muted(dark));
            child.painter().galley(pos2(sr.right() - k.size().x - 7.0, sr.center().y - k.size().y * 0.5), k, theme::ink_muted(dark));
        }
        if sresp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(format!("Search commands, components, and settings ({m}K)")).clicked() {
            actions.push(RibbonAction::OpenCommandPalette);
        }
    }
}

fn draw_groups_row(
    ui: &mut egui::Ui,
    rect: Rect,
    d: &Doc,
    groups: &[RGroup],
    compact_mode: bool,
    dark: bool,
    actions: &mut Vec<RibbonAction>,
) {
    let mut child = ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::left_to_right(Align::Min)));
    child.set_clip_rect(rect);

    if compact_mode {
        draw_compact_groups(&mut child, rect, d, groups, dark, actions);
        return;
    }

    // Full 72 px ribbon: collapse groups from the right one at a time until everything fits.
    let avail_w = (rect.width() - 12.0).max(60.0);
    let mut collapsed = vec![false; groups.len()];
    let widths: Vec<(f32, f32)> = {
        let p = child.painter();
        groups.iter().map(|g| (g.estimated_width(p), g.collapsed_width(p))).collect()
    };
    let total_w = |coll: &[bool]| -> f32 {
        widths.iter().zip(coll).map(|(&(full, short), &c)| if c { short } else { full } + 9.0).sum()
    };
    for i in (0..groups.len()).rev() {
        if total_w(&collapsed) <= avail_w {
            break;
        }
        collapsed[i] = true;
    }

    let mut x = rect.left() + 6.0;
    for (gi, g) in groups.iter().enumerate() {
        let gw = if collapsed[gi] { widths[gi].1 } else { widths[gi].0 };
        let gr = Rect::from_min_max(pos2(x, rect.top() + 1.0), pos2((x + gw).min(rect.right()), rect.bottom() - 1.0));
        if collapsed[gi] {
            draw_collapsed_group(&mut child, gr, g, d, dark, actions, gi);
        } else {
            draw_expanded_group(&mut child, gr, g, d, dark, actions, gi);
        }
        x += gw + 4.0;
        if gi + 1 < groups.len() && x < rect.right() - 4.0 {
            child.painter().vline(x, (rect.top() + 6.0)..=(rect.bottom() - 6.0), Stroke::new(1.0, theme::border_subtle(dark)));
            x += 5.0;
        }
    }
}

/// Compact 32 px single-row strip: icon and short label per command. A group that does not fit
/// ends in a menu button that lists all of its commands.
fn draw_compact_groups(
    ui: &mut egui::Ui,
    rect: Rect,
    d: &Doc,
    groups: &[RGroup],
    dark: bool,
    actions: &mut Vec<RibbonAction>,
) {
    const GAP: f32 = 3.0;
    const SEP: f32 = 8.0;
    const ARROW_W: f32 = 22.0;
    let (names, widths): (Vec<f32>, Vec<Vec<f32>>) = {
        let p = ui.painter();
        groups
            .iter()
            .map(|g| {
                let name = text_width(p, &format!("{} ▾", g.name)) + 14.0;
                let items =
                    g.items.iter().map(|i| (text_width(p, &i.label.replace('\n', " ")) + 28.0).min(160.0)).collect();
                (name, items)
            })
            .unzip()
    };
    let max_x = rect.right() - 6.0;
    let mut x = rect.left() + 6.0;
    // room kept for the groups still to come: their menu buttons, by name where that fits
    let named = names.iter().sum::<f32>() + SEP * groups.len() as f32 <= max_x - x;
    let mins: Vec<f32> = names.iter().map(|&w| if named { w } else { ARROW_W }).collect();
    for (gi, g) in groups.iter().enumerate() {
        if gi > 0 {
            ui.painter().vline(
                x + 2.0,
                (rect.top() + 5.0)..=(rect.bottom() - 5.0),
                Stroke::new(1.0, theme::border_subtle(dark)),
            );
            x += SEP;
        }
        let reserve: f32 = mins[gi + 1..].iter().map(|w| w + SEP).sum();
        let room = max_x - x - reserve;
        let all: f32 = widths[gi].iter().map(|w| w + GAP).sum();
        let fits_all = all <= room;
        let mut used = 0.0;
        let mut drawn = 0;
        for (ii, item) in g.items.iter().enumerate() {
            let w = widths[gi][ii];
            if !fits_all && used + w + GAP + ARROW_W > room {
                break;
            }
            let br = Rect::from_center_size(pos2(x + used + w * 0.5, rect.center().y), vec2(w, 24.0));
            draw_small_ribbon_btn(ui, br, item, d, dark, actions, ("rcmp", gi, ii));
            used += w + GAP;
            drawn += 1;
        }
        x += used;
        if drawn < g.items.len() {
            let w = if drawn == 0 { mins[gi] } else { ARROW_W };
            let br = Rect::from_center_size(pos2(x + w * 0.5, rect.center().y), vec2(w, 24.0));
            let resp = ui.interact(br, egui::Id::unique(("rcmp_more", gi, g.name)), Sense::click());
            if resp.hovered() {
                ui.painter().rect_filled(br, theme::r_sm() as f32, theme::hover_fill(dark));
            }
            let text = if drawn == 0 && named { format!("{} ▾", g.name) } else { "▾".to_string() };
            let ink = theme::ink_primary(dark);
            let galley = ui.painter().layout_no_wrap(text, FontId::proportional(11.0), ink);
            ui.painter().galley(br.center() - galley.size() * 0.5, galley, ink);
            let resp = resp
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(format!("All {} commands", g.name.to_lowercase()));
            egui::Popup::menu(&resp).show(|ui| show_group_menu(ui, g, d, dark, actions));
            x += w + GAP;
        }
    }
}

fn draw_expanded_group(
    ui: &mut egui::Ui,
    rect: Rect,
    g: &RGroup,
    d: &Doc,
    dark: bool,
    actions: &mut Vec<RibbonAction>,
    gi: usize,
) {
    let label_h = 12.0;
    let items_rect = Rect::from_min_max(rect.min, pos2(rect.right(), rect.bottom() - label_h));
    let label_rect = Rect::from_min_max(pos2(rect.left(), items_rect.bottom()), rect.max);

    let mut x = items_rect.left() + 2.0;
    for (ii, item) in g.items.iter().enumerate() {
        if item.small {
            continue;
        }
        let bw = large_item_width(ui.painter(), item);
        let br = Rect::from_min_max(pos2(x, items_rect.top() + 1.0), pos2(x + bw, items_rect.bottom() - 1.0));
        draw_large_ribbon_btn(ui, br, item, g.finish_accent, d, dark, actions, ("rlg", gi, ii));
        x += bw + 2.0;
    }

    let smalls: Vec<(usize, &RItem)> = g.items.iter().enumerate().filter(|(_, i)| i.small).collect();
    let row_h = ((items_rect.height() - 2.0) / 3.0).floor().clamp(17.0, 20.0);
    for (col_idx, chunk) in smalls.chunks(3).enumerate() {
        let cw = small_column_width(ui.painter(), chunk.iter().map(|(_, i)| *i));
        for (ri, (ii, item)) in chunk.iter().enumerate() {
            let y0 = items_rect.top() + 1.0 + ri as f32 * row_h;
            let br = Rect::from_min_size(pos2(x, y0), vec2(cw, row_h - 1.0));
            draw_small_ribbon_btn(ui, br, item, d, dark, actions, ("rsm", gi, col_idx * 10 + *ii));
        }
        x += cw + 2.0;
    }

    // Group label below (opens dropdown menu when `g.more || g.viewers_menu`)
    let lcol = theme::ink_muted(dark);
    if g.more || g.viewers_menu {
        let resp = ui.interact(label_rect, egui::Id::unique(("rgrp_lbl", gi, g.name)), Sense::click());
        if resp.hovered() {
            ui.painter().rect_filled(label_rect.shrink(1.0), 3.0, theme::hover_fill(dark));
        }
        let txt = format!("{} ▾", g.name);
        let gl = ui.painter().layout_no_wrap(txt, FontId::proportional(11.0), if resp.hovered() { theme::ink_primary(dark) } else { lcol });
        ui.painter().galley(pos2(label_rect.center().x - gl.size().x * 0.5, label_rect.center().y - gl.size().y * 0.5), gl, lcol);
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(format!("All {} commands", g.name.to_lowercase()));
        egui::Popup::menu(&resp).show(|ui| {
            show_group_menu(ui, g, d, dark, actions);
        });
    } else {
        let gl = ui.painter().layout_no_wrap(g.name.into(), FontId::proportional(11.0), lcol);
        ui.painter().galley(pos2(label_rect.center().x - gl.size().x * 0.5, label_rect.center().y - gl.size().y * 0.5), gl, lcol);
    }
}

fn draw_collapsed_group(
    ui: &mut egui::Ui,
    rect: Rect,
    g: &RGroup,
    d: &Doc,
    dark: bool,
    actions: &mut Vec<RibbonAction>,
    gi: usize,
) {
    let rep = g.items.iter().find(|i| i.selected).or_else(|| g.items.first());
    let br = rect.shrink2(vec2(2.0, 2.0));
    let resp = ui.interact(br, egui::Id::unique(("rgrp_coll", gi, g.name)), Sense::click());
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    let bg = if open {
        theme::sel_bg(dark)
    } else if resp.hovered() {
        theme::hover_fill(dark)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if open { Stroke::new(1.0, theme::sel_line(dark)) } else { Stroke::NONE };
    ui.painter().rect(br, theme::r_sm() as f32, bg, stroke, StrokeKind::Inside);

    let accent = g.finish_accent.unwrap_or_else(|| theme::accent(dark));
    let icon_col = if open { accent } else { theme::ink_primary(dark) };
    if let Some(it) = rep {
        icons::paint_duotone(ui.painter(), Rect::from_center_size(pos2(br.center().x, br.top() + 17.0), Vec2::splat(20.0)), it.icon, icon_col);
    }
    let lbl = format!("{} ▾", g.name);
    let gl = ui.painter().layout_no_wrap(lbl, FontId::proportional(11.0), if open { accent } else { theme::ink_secondary(dark) });
    ui.painter().galley(pos2(br.center().x - gl.size().x * 0.5, br.bottom() - gl.size().y - 4.0), gl, icon_col);

    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(g.name);
    egui::Popup::menu(&resp).show(|ui| {
        show_group_menu(ui, g, d, dark, actions);
    });
}

fn show_results_viewers_menu(ui: &mut egui::Ui, d: &Doc, dark: bool, actions: &mut Vec<RibbonAction>) {
    let avail = available_result_tabs(d);
    ui.label(theme::semibold("In this run").size(11.0).color(theme::ink_muted(dark)));
    for &tab in &avail {
        let (lbl, icon) = rtab_meta(tab);
        if ui.add(icons::selectable(d.rview.tab == tab, icon, lbl)).clicked() {
            actions.push(RibbonAction::SetResultsTab(tab));
            ui.close();
        }
    }
    let others: Vec<RTab> = ALL_RESULT_TABS.iter().copied().filter(|t| !avail.contains(t)).collect();
    if !others.is_empty() {
        ui.separator();
        ui.label(theme::semibold("Needs other components").size(11.0).color(theme::ink_muted(dark)));
        egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
            for tab in others {
                let (lbl, icon) = rtab_meta(tab);
                if ui.add(icons::selectable(d.rview.tab == tab, icon, RichText::new(lbl).weak())).clicked() {
                    actions.push(RibbonAction::SetResultsTab(tab));
                    ui.close();
                }
            }
        });
    }
}

fn show_group_menu(ui: &mut egui::Ui, g: &RGroup, d: &Doc, dark: bool, actions: &mut Vec<RibbonAction>) {
    if g.viewers_menu {
        show_results_viewers_menu(ui, d, dark, actions);
        return;
    }
    for item in &g.items {
        let lbl = item.label.replace('\n', " ");
        if let Some(ItemMenu::ColorBy) = item.menu_kind {
            ui.menu_button(lbl, |ui| color_by_menu(ui, d, actions));
            continue;
        }
        let mut btn = icons::selectable(item.selected, item.icon, lbl);
        if let Some(k) = item.shortcut {
            btn = btn.shortcut_text(k);
        }
        let resp = ui.add_enabled(item.enabled, btn);
        let resp = if let Some(reason) = item.disabled_reason {
            resp.on_disabled_hover_text(reason)
        } else {
            resp.on_hover_text(item.tip)
        };
        if resp.clicked() {
            if let Some(act) = &item.action {
                actions.push(act.clone());
            }
            ui.close();
        }
    }
}

fn color_by_menu(ui: &mut egui::Ui, d: &Doc, actions: &mut Vec<RibbonAction>) {
    for mode in MapColorMode::ALL {
        if ui.selectable_label(d.canvas.color_mode == mode, mode.name()).clicked() {
            actions.push(RibbonAction::SetMapColorMode(mode));
            ui.close();
        }
    }
}

fn draw_large_ribbon_btn(
    ui: &mut egui::Ui,
    rect: Rect,
    item: &RItem,
    group_accent: Option<Color32>,
    d: &Doc,
    dark: bool,
    actions: &mut Vec<RibbonAction>,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
) {
    let sense = if item.enabled { Sense::click() } else { Sense::hover() };
    let resp = ui.interact(rect, egui::Id::unique(id_salt), sense);
    let accent = item.accent_override.or(group_accent).unwrap_or_else(|| theme::accent(dark));
    let bg = if item.selected {
        theme::sel_bg(dark)
    } else if item.enabled && resp.hovered() {
        theme::hover_fill(dark)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if item.selected { Stroke::new(1.0, theme::sel_line(dark)) } else { Stroke::NONE };
    ui.painter().rect(rect, theme::r_sm() as f32, bg, stroke, StrokeKind::Inside);

    let icon_col = if !item.enabled {
        theme::ink_muted(dark).gamma_multiply(0.55)
    } else if item.selected || group_accent.is_some() || item.accent_override.is_some() {
        accent
    } else {
        theme::accent(dark)
    };
    let text_col = if !item.enabled {
        theme::ink_muted(dark).gamma_multiply(0.65)
    } else if item.selected {
        accent
    } else {
        theme::ink_primary(dark)
    };

    let icon_rect = Rect::from_center_size(pos2(rect.center().x, rect.top() + 14.0), Vec2::splat(20.0));
    icons::paint_duotone(ui.painter(), icon_rect, item.icon, icon_col);

    // Label: up to 2 centered lines in 10.5 pt
    let mut lines = item.label.split('\n');
    let l1 = lines.next().unwrap_or("");
    let l2 = lines.next();
    let font = if item.selected { theme::font_medium(11.0) } else { FontId::proportional(11.0) };
    if let Some(second) = l2 {
        let g1 = ui.painter().layout_no_wrap(l1.into(), font.clone(), text_col);
        let g2 = ui.painter().layout_no_wrap(second.into(), font, text_col);
        let y0 = rect.top() + 26.0;
        ui.painter().galley(pos2(rect.center().x - g1.size().x * 0.5, y0), g1, text_col);
        ui.painter().galley(pos2(rect.center().x - g2.size().x * 0.5, y0 + 11.5), g2, text_col);
    } else {
        let g1 = ui.painter().layout_no_wrap(l1.into(), font, text_col);
        let y0 = rect.top() + 33.0;
        ui.painter().galley(pos2(rect.center().x - g1.size().x * 0.5, y0), g1, text_col);
    }

    let resp = if item.enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    };
    let resp = attach_rich_tooltip(resp, item, dark);
    handle_ribbon_item_click(resp, item, d, actions);
}

fn draw_small_ribbon_btn(
    ui: &mut egui::Ui,
    rect: Rect,
    item: &RItem,
    d: &Doc,
    dark: bool,
    actions: &mut Vec<RibbonAction>,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
) {
    let sense = if item.enabled { Sense::click() } else { Sense::hover() };
    let resp = ui.interact(rect, egui::Id::unique(id_salt), sense);
    let bg = if item.selected {
        theme::sel_bg(dark)
    } else if item.enabled && resp.hovered() {
        theme::hover_fill(dark)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if item.selected { Stroke::new(1.0, theme::sel_line(dark)) } else { Stroke::NONE };
    ui.painter().rect(rect, theme::r_sm() as f32, bg, stroke, StrokeKind::Inside);

    let icon_col = if !item.enabled {
        theme::ink_muted(dark).gamma_multiply(0.55)
    } else if item.selected {
        theme::accent(dark)
    } else {
        theme::ink_secondary(dark)
    };
    let text_col = if !item.enabled {
        theme::ink_muted(dark).gamma_multiply(0.65)
    } else if item.selected {
        theme::accent(dark)
    } else {
        theme::ink_primary(dark)
    };

    icons::paint(ui.painter(), Rect::from_center_size(pos2(rect.left() + 10.0, rect.center().y), Vec2::splat(13.0)), item.icon, icon_col);
    let lbl = item.label.replace('\n', " ");
    let mut job = egui::text::LayoutJob::simple_singleline(lbl, FontId::proportional(11.0), text_col);
    job.wrap = egui::text::TextWrapping::truncate_at_width((rect.width() - 22.0).max(16.0));
    let g = ui.painter().layout_job(job);
    ui.painter().galley(pos2(rect.left() + 20.0, rect.center().y - g.size().y * 0.5), g, text_col);

    let resp = if item.enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        resp
    };
    let resp = attach_rich_tooltip(resp, item, dark);
    handle_ribbon_item_click(resp, item, d, actions);
}

fn attach_rich_tooltip(resp: egui::Response, item: &RItem, dark: bool) -> egui::Response {
    let title = item.label.replace('\n', " ");
    let tip = item.disabled_reason.unwrap_or(item.tip);
    let key = item.shortcut;
    resp.on_hover_ui(move |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::semibold(&title).size(12.5));
            if let Some(k) = key {
                egui::Frame::new()
                    .fill(theme::well_fill(dark))
                    .stroke(Stroke::new(1.0, theme::border_default(dark)))
                    .corner_radius(3)
                    .inner_margin(Margin::symmetric(4, 1))
                    .show(ui, |ui| {
                        ui.label(RichText::new(k).monospace().size(11.0).color(theme::ink_muted(dark)));
                    });
            }
        });
        ui.label(RichText::new(tip).size(11.5).color(if item.disabled_reason.is_some() { theme::warn(dark) } else { theme::ink_secondary(dark) }));
    })
}

fn handle_ribbon_item_click(resp: egui::Response, item: &RItem, d: &Doc, actions: &mut Vec<RibbonAction>) {
    if let Some(mk) = item.menu_kind {
        egui::Popup::menu(&resp).show(|ui| match mk {
            ItemMenu::ColorBy => color_by_menu(ui, d, actions),
            ItemMenu::ResultsViewers => {
                show_results_viewers_menu(ui, d, ui.visuals().dark_mode, actions);
            }
        });
    } else if item.enabled && resp.clicked() {
        if let Some(act) = &item.action {
            actions.push(act.clone());
        }
    }
}

/// Contextual one-line hint for the bottom status bar. The 3D views draw their own navigation hint.
fn status_hint(d: &Doc) -> String {
    use viewkit::{NavMode, nav_hint};
    let m = viewkit::cmd_key();
    // the macOS symbol has no separator of its own
    let plus = if m.ends_with('+') { "" } else { "+" };
    match d.workspace {
        Workspace::Geometry => match d.geom_sub {
            GeomSubView::Sketch => "Click to place sketch entities · Esc finishes the active tool · D adds a dimension".into(),
            GeomSubView::Interfaces => "Click faces, edges, or points to bind interfaces".into(),
            GeomSubView::Mesh => "Generate and inspect the FE mesh".into(),
            GeomSubView::Cad if d.geom_editor.embedded_doc_id.is_some() || d.geom_editor.cad_ui.scratch => {
                nav_hint(NavMode::Cad).into()
            }
            _ => "Build and prepare the geometry".into(),
        },
        Workspace::Model => match d.model_sub {
            ModelSubView::Map | ModelSubView::Subassembly => format!(
                "Drag from one interface to another to connect · Shift-drag selects · Scroll pans, {m}{plus}scroll zooms"
            ),
            ModelSubView::Split => "Selection is shared between the model map and the 3D view".into(),
            ModelSubView::View3d => "Click a part to select it".into(),
        },
        Workspace::Study => "Configure study time span, solver tolerances, and output sampling".into(),
        Workspace::CaseSetup => "Values accept expressions and units, such as 2.5[mm] or [param] * 2".into(),
        Workspace::Optimize => "Define design variables or inspect Pareto candidates, sensitivity, and uncertainty".into(),
        Workspace::Lifecycle => "Evaluate fatigue damage, bearing and thermal life, ASME codes, and FORM/SORM reliability".into(),
        Workspace::Rom => match d.rom_sub {
            RomSubView::Explorer => {
                "Drag BC / IC or design sliders to morph the 3D field live · Open PINO & BC Lab to compare against baseline or train a neural operator".into()
            }
            RomSubView::Pino => {
                "Vary boundary/initial conditions in BC & Field Lab, compare Live vs. Baseline, or train a PINO operator for 2x/4x super-resolution & TTO".into()
            }
            RomSubView::Surrogates => {
                "Compare cross-validated PINN, GP, PCE, and RBF surrogates · Jump to BC & Field Lab or 3D ROM Explorer anytime".into()
            }
            RomSubView::Training => {
                "Configure DOE snapshots & PINN kernels · Switch to BC & Field Lab or PINO operator for PDE-informed operator training".into()
            }
        },
        Workspace::Inverse => match d.inverse_sub {
            InverseSubView::Setup if d.inverse_result.is_some() => {
                "Inverse estimates ready · Inspect Estimates & fits, view Reconstructed field, or explore BCs in 3D ROM / PINO Lab".into()
            }
            InverseSubView::Setup => {
                "Define sensor measurements & unknown BCs/ICs, press F5 to solve, then explore the Reconstructed field & BCs in 3D ROM or PINO Lab".into()
            }
            InverseSubView::Results => {
                "Review recovered BCs/ICs & sensor fits · Jump to Reconstructed field, play with BCs in PINO & BC Lab, or drag sliders in 3D ROM Explorer".into()
            }
            InverseSubView::Field => {
                "Inspect the reconstructed field & 1D cross-sections · Click PINO & BC Lab to vary BCs or Explore ROM & BCs for live 3D morphing".into()
            }
        },
        Workspace::Integrate => "Export FMU, SPICE or Touchstone, calibrate against DAQ data, edit PLC code, or manage workers".into(),
        Workspace::Results => "Space plays · Double-click a plot or view to fit".into(),
        Workspace::Live => "Drive with arrow keys or W A S D · Space pauses or brakes".into(),
    }
}

/// Renders the 26 px bottom status bar (Model check, Log, Jobs, run progress, one-line hint, SI units, hardware).
pub fn show_status_bar(
    ui: &mut egui::Ui,
    d: &Doc,
    home: bool,
    drawer_open: bool,
    drawer_tab: BottomTab,
    hw_label: &str,
    unseen_errors: usize,
    cad_problem: Option<&str>,
    actions: &mut Vec<RibbonAction>,
) {
    let dark = ui.visuals().dark_mode;
    egui::Panel::bottom("status_bar")
        .exact_size(theme::H_STATUS)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(theme::panel_alt_fill(dark)))
        .show(ui, |ui| {
            let r = ui.max_rect();
            ui.painter().hline(r.x_range(), r.top() + 0.5, Stroke::new(1.0, theme::border_default(dark)));

            ui.horizontal_centered(|ui| {
                ui.add_space(6.0);
                ui.spacing_mut().item_spacing.x = 4.0;
                if !home {
                    let nerr = d.issues.iter().filter(|i| i.error).count();
                    let nwarn = d.issues.len() - nerr;
                    let empty_model = d.project.components.is_empty() && !d.has_geometry();
                    let (check_ic, check_col, check_lbl) = if empty_model {
                        (ic::INFO, theme::ink_muted(dark), "Empty model".to_string())
                    } else if nerr > 0 {
                        (ic::ERROR, theme::error(dark), viewkit::plural(nerr, "error"))
                    } else if nwarn > 0 {
                        (ic::WARNING, theme::warn(dark), viewkit::plural(nwarn, "warning"))
                    } else if let Some(text) = cad_problem {
                        (ic::WARNING, theme::warn(dark), text.to_string())
                    } else {
                        (ic::CHECK, theme::success(dark), "Model ready".to_string())
                    };
                    let sel_chk = drawer_open && drawer_tab == BottomTab::Checks;
                    if ui
                        .add(
                            egui::Button::selectable(sel_chk, (icons::atom_colored(check_ic, 13.0, check_col), RichText::new(check_lbl).size(11.5).color(check_col)))
                                .frame_when_inactive(false),
                        )
                        .on_hover_text("Toggle Model check drawer")
                        .clicked()
                    {
                        actions.push(RibbonAction::ToggleDrawer(BottomTab::Checks));
                    }

                    let sel_log = drawer_open && drawer_tab == BottomTab::Messages;
                    let (log_text, log_tip) = if unseen_errors == 0 {
                        (RichText::new("Log").size(11.5), "Toggle Run log drawer".to_string())
                    } else {
                        (
                            theme::semibold(&format!("Log ({unseen_errors})")).size(11.5).color(theme::error(dark)),
                            format!("Toggle Run log drawer · {}", viewkit::plural(unseen_errors, "new error")),
                        )
                    };
                    let log_icon = if unseen_errors == 0 {
                        icons::atom_sized(vi::LOG, 13.0)
                    } else {
                        icons::atom_colored(vi::LOG, 13.0, theme::error(dark))
                    };
                    if ui
                        .add(egui::Button::selectable(sel_log, (log_icon, log_text)).frame_when_inactive(false))
                        .on_hover_text(log_tip)
                        .clicked()
                    {
                        actions.push(RibbonAction::ToggleDrawer(BottomTab::Messages));
                    }

                    let sel_jobs = drawer_open && drawer_tab == BottomTab::Jobs;
                    if ui
                        .add(
                            egui::Button::selectable(sel_jobs, (icons::atom_sized(vi::TIMING, 13.0), RichText::new("Jobs").size(11.5)))
                                .frame_when_inactive(false),
                        )
                        .on_hover_text("Toggle Jobs & runs drawer")
                        .clicked()
                    {
                        actions.push(RibbonAction::ToggleDrawer(BottomTab::Jobs));
                    }

                    if d.running() {
                        ui.add_space(6.0);
                        ui.spinner();
                        let frac = d.run_progress_fraction().unwrap_or(0.0).clamp(0.0, 1.0);
                        let (bar_r, _) = ui.allocate_exact_size(vec2(96.0, 6.0), Sense::hover());
                        ui.painter().rect_filled(bar_r, 3.0, theme::well_fill(dark));
                        let fill_r = Rect::from_min_size(bar_r.min, vec2(bar_r.width() * frac, bar_r.height()));
                        ui.painter().rect_filled(fill_r, 3.0, theme::solid_accent_bg(dark));
                        if frac > 0.0 {
                            ui.label(RichText::new(format!("{:.0} %", frac * 100.0)).monospace().size(11.0).color(theme::ink_muted(dark)));
                        }
                    }
                }

                // Right-aligned metadata + centered hint
                let avail_w = ui.available_width();
                let right_txt = if hw_label.is_empty() {
                    "SI units".to_string()
                } else {
                    format!("SI units  ·  {hw_label}")
                };
                let right_g = ui.painter().layout_no_wrap(right_txt.clone(), FontId::proportional(11.0), theme::ink_muted(dark));
                let right_w = right_g.size().x + 14.0;
                let hint_w = (avail_w - right_w - 12.0).max(0.0);
                if !home && hint_w > 120.0 {
                    let hint = status_hint(d);
                    let mut job = egui::text::LayoutJob::simple_singleline(hint, FontId::proportional(11.5), theme::ink_muted(dark));
                    job.wrap = egui::text::TextWrapping::truncate_at_width(hint_w);
                    let hg = ui.painter().layout_job(job);
                    let hx = ui.cursor().left() + ((hint_w - hg.size().x) * 0.5).max(8.0);
                    ui.painter().galley(pos2(hx, r.center().y - hg.size().y * 0.5), hg, theme::ink_muted(dark));
                }
                let right_pos = pos2(r.right() - right_g.size().x - 10.0, r.center().y - right_g.size().y * 0.5);
                let hw_rect = Rect::from_min_size(pos2(right_pos.x - 4.0, r.top() + 2.0), vec2(right_g.size().x + 8.0, r.height() - 4.0));
                let hw_resp = ui
                    .interact(hw_rect, egui::Id::unique("status_hw_btn"), Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .on_hover_text("Open Hardware & Compute settings");
                if hw_resp.hovered() {
                    ui.painter().rect_filled(hw_rect, theme::r_sm() as f32, theme::hover_fill(dark));
                }
                let right_col = if hw_resp.hovered() { theme::ink_primary(dark) } else { theme::ink_muted(dark) };
                ui.painter().galley(right_pos, right_g, right_col);
                if hw_resp.clicked() {
                    actions.push(RibbonAction::OpenHardware);
                }
            });
        });
}

/// One command palette row, taken from the ribbon's own descriptors.
pub struct PaletteCommand {
    pub group: &'static str,
    pub icon: Icon,
    pub label: String,
    /// where the command lives
    pub detail: &'static str,
    pub shortcut: Option<&'static str>,
    /// why the command cannot be used now
    pub disabled: Option<&'static str>,
    /// what picking the row dispatches, in order
    pub actions: Vec<RibbonAction>,
}

/// File, edit, run and view commands, which do not belong to one ribbon page.
fn app_commands(d: &Doc) -> Vec<(&'static str, RItem)> {
    use RibbonAction as A;
    let item = RItem::large;
    let toggle = A::ToggleInspector;
    let drawer = A::ToggleDrawer;
    let saving = "Saving in the background";
    let mut v = vec![
        ("File", item(ic::PLUS, "New model", "", A::NewModel).key(cmd!("N"))),
        ("File", item(ic::FOLDER_OPEN, "Open…", "", A::OpenModel).key(cmd!("O"))),
        ("File", item(ic::SAVE, "Save", "", A::Save).key(cmd!("S")).enabled_or(!d.saving(), saving)),
        ("File", item(ic::SAVE, "Save as…", "", A::SaveAs).key(cmd!("⇧S")).enabled_or(!d.saving(), saving)),
        (
            "File",
            item(ic::SAVE, "Save with results…", "", A::SaveWithResults)
                .enabled_or(!d.saving() && d.has_saveable_results(), "Run the model first"),
        ),
        ("File", item(ic::IMPORT, "Import robot", "", A::OpenRobotImport)),
        ("File", item(ic::PHYS_ELECTRIC, "PCB Review (KiCad / IPC-2581)…", "", A::OpenSheet(ActiveSheet::PcbReview))),
        ("File", item(ic::EXPORT, "Export…", "", A::OpenSheet(ActiveSheet::Export))),
        ("File", item(ic::REPORT, "Export report…", "", A::OpenExport(ExportKind::Report))),
        ("File", item(ic::VIDEO, "Render image or video…", "", A::OpenRenderExport)),
        ("File", item(ic::CLOSE, "Close tab", "", A::CloseTab).key(cmd!("W"))),
        ("File", item(ic::HOME, "Home", "", A::GoHome)),
        ("Edit", item(ic::UNDO, "Undo", "", A::Undo).key(cmd!("Z")).enabled_or(d.can_undo_flag, "Nothing to undo")),
        ("Edit", item(ic::REDO, "Redo", "", A::Redo).key(cmd!("⇧Z")).enabled_or(!d.redo.is_empty(), "Nothing to redo")),
        (
            "Edit",
            item(ic::COPY, "Copy components", "", A::CopySelected)
                .key(cmd!("C"))
                .enabled_or(d.canvas.has_component_selection(), "Select a component first"),
        ),
        ("Edit", item(ic::COPY, "Paste components", "", A::PasteClipboard).key(cmd!("V"))),
        (
            "Edit",
            item(ic::COPY, "Duplicate components", "", A::DuplicateSelected)
                .key(cmd!("D"))
                .enabled_or(d.canvas.has_component_selection(), "Select a component first"),
        ),
        ("Run", item(ic::STOP, "Stop", "", A::StopRun).enabled_or(d.running() || d.rt_running(), "No run is active")),
        ("View", item(ic::LIBRARY, "Components", "", toggle(InspectorPage::Library))),
        ("View", item(ic::ASSISTANT, "Assistant", "", toggle(InspectorPage::Assistant))),
        ("View", item(ic::CUBE, "3D model preview window", "", A::ToggleModelPreview)),
        ("View", item(ic::CHECK, "Model check", "", drawer(BottomTab::Checks))),
        ("View", item(vi::LOG, "Run log", "", drawer(BottomTab::Messages))),
        ("View", item(vi::TIMING, "Jobs", "", drawer(BottomTab::Jobs))),
        ("View", item(ic::CASES, "All models log", "", drawer(BottomTab::AllModels))),
        ("Tools", item(ic::SETTINGS, "Preferences…", "", A::Preferences(PrefsTab::Appearance))),
        ("Tools", item(ic::COMPUTE, "Hardware", "", A::OpenHardware)),
        ("Tools", item(ic::SEND, "Remote workers", "", A::OpenRemoteWorkers)),
        ("Help", item(ic::HELP, "Keyboard shortcuts…", "", A::Preferences(PrefsTab::Shortcuts))),
        ("Help", item(ic::BOOK, "Documentation", "", A::OpenSheet(ActiveSheet::Manual))),
    ];
    v.extend(run_mode_items(d).into_iter().map(|(m, it)| {
        let it = if m == d.effective_run_mode() { it.key("F5") } else { it };
        ("Run", it)
    }));
    v
}

/// Commands that act on the page they are listed on: picking one from elsewhere goes there first.
fn needs_page(action: &RibbonAction) -> bool {
    use RibbonAction as A;
    matches!(
        action,
        A::ToggleConnectMode
            | A::ToggleEditRoutes
            | A::AutoConnect
            | A::DisconnectSelected
            | A::TidyMap
            | A::AlignSelected
            | A::ZoomFitMap
            | A::ToggleSnap
            | A::AddNote
            | A::EnterSubassembly
            | A::FinishSubassembly
            | A::OpenSubExposure
            | A::SetMapColorMode(_)
            | A::ToggleResultFilter(_)
            | A::ToggleGeomModelPreview
    )
}

/// Every command of the palette: the app commands, workflows, tabs, study types, and the commands of
/// every ribbon page of the visible workspaces, one row per action. Commands that the ribbon leaves out
/// for this model are listed disabled with the reason.
pub fn palette_commands(d: &Doc, inspector: InspectorPage, dark: bool) -> Vec<PaletteCommand> {
    let avail = Availability::of(d);
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut add = |group: &'static str, detail: &'static str, it: RItem, before: Vec<RibbonAction>| {
        let it = it.gated(&avail);
        let Some(action) = it.action else { return };
        if !seen.insert(format!("{action:?}")) {
            return;
        }
        let mut actions = before;
        actions.push(action);
        out.push(PaletteCommand {
            group,
            icon: it.icon,
            label: it.label.replace('\n', " "),
            detail,
            shortcut: it.shortcut,
            disabled: if it.enabled { None } else { it.disabled_reason },
            actions,
        });
    };
    for (group, it) in app_commands(d) {
        add(group, "", it, Vec::new());
    }
    // Cross-workflow Inverse & ROM/PINO shortcuts always reachable via Command Palette
    add(
        "Inverse",
        "Inverse",
        RItem::large(
            vi::FIELD,
            "Inverse: Reconstructed field",
            "View reconstructed 1D/2D field with sensor overlays",
            RibbonAction::SetInverseSub(InverseSubView::Field),
        ),
        Vec::new(),
    );
    add(
        "Inverse",
        "ROM / PINN",
        RItem::large(
            vi::SURFACE,
            "Inverse: Explore reconstructed field & BCs in 3D ROM",
            "Explore the reconstructed field and drag boundary/initial condition sliders live in the 3D ROM Explorer",
            RibbonAction::ExploreInverseInRom,
        ),
        Vec::new(),
    );
    add(
        "ROM / PINN",
        "ROM / PINN",
        RItem::large(
            vi::FIELD,
            "ROM / PINN: Interactive BC & field lab",
            "Interactively vary boundary/initial conditions, compare against the reconstructed field, and train a PINO over BC ranges",
            RibbonAction::OpenPinoBcLab,
        ),
        Vec::new(),
    );
    for wf in Workflow::ALL {
        let it = RItem::large(wf.icon(), wf.title(), "", RibbonAction::SetWorkflow(wf));
        add("Workflow", "", it, Vec::new());
    }
    let visible = visible_workspaces(d);
    for &ws in &visible {
        let icon = match ws {
            Workspace::Geometry => icons::GEOM,
            Workspace::Model => ic::MAP,
            Workspace::Study => vi::TIMING,
            Workspace::CaseSetup => ic::CASES,
            Workspace::Optimize => vi::OPTIMIZE,
            Workspace::Lifecycle => vi::LOOP,
            Workspace::Rom => vi::SURFACE,
            Workspace::Inverse => vi::TARGET,
            Workspace::Integrate => ic::LINK,
            Workspace::Results => ic::CHART,
            Workspace::Live => ic::GAMEPAD,
        };
        add("Tab", "", RItem::large(icon, ws.label(), "", RibbonAction::SwitchWorkspace(ws)), Vec::new());
    }
    if !visible.contains(&Workspace::Geometry) {
        add("Tab", "", RItem::large(icons::GEOM, "Add geometry", "", RibbonAction::AddGeometry), Vec::new());
    }
    let allowed = omp::scope::RunScope::of(&d.project).study_kinds();
    for &kind in if allowed.is_empty() { &StudyKind::ALL[..] } else { &allowed[..] } {
        let it = RItem::large(study_kind_icon(kind), kind.name(), "", RibbonAction::SetStudyKind(kind));
        add("Study type", "", it, Vec::new());
    }
    let shown = Page::current(d);
    for page in pages(d) {
        for group in page_groups(d, page, inspector, dark) {
            for it in group.items {
                let mut before = Vec::new();
                if it.action.as_ref().is_some_and(needs_page) && page != shown {
                    if page.ws != shown.ws {
                        before.push(RibbonAction::SwitchWorkspace(page.ws));
                    }
                    if page.ws == Workspace::Geometry {
                        before.push(RibbonAction::SetGeomSub(page.geom_sub));
                    }
                }
                if let Some(ItemMenu::ColorBy) = it.menu_kind {
                    for mode in MapColorMode::ALL {
                        let it = RItem::large(it.icon, mode.name(), "", RibbonAction::SetMapColorMode(mode));
                        let go = if shown.ws == page.ws {
                            Vec::new()
                        } else {
                            vec![RibbonAction::SwitchWorkspace(page.ws)]
                        };
                        add("Color by", page.ws.label(), it, go);
                    }
                } else {
                    add(group.name, page.ws.label(), it, before);
                }
            }
        }
    }
    if visible.contains(&Workspace::Results) {
        for tab in available_result_tabs(d) {
            let (label, icon) = rtab_meta(tab);
            let it = RItem::large(icon, label, "", RibbonAction::SetResultsTab(tab));
            add("Viewers", Workspace::Results.label(), it, Vec::new());
        }
    }
    out
}

/// Keys that are not commands of the palette: map, viewport, Geometry and Live keys.
fn other_keys() -> [(&'static str, &'static str); 20] {
    [
        ("Command palette", cmd!("K")),
        ("Next / previous model tab", "Ctrl+Tab / Ctrl+⇧Tab"),
        ("Workspace tabs, in the order shown", cmd!("1 … 6")),
        ("Filter the project tree", cmd!("F")),
        ("Model map: fit to view", "F"),
        ("Model map: group into sub-assembly", cmd!("G")),
        ("Model map: select all", cmd!("A")),
        ("Model map: delete selection", "Delete / Backspace"),
        ("Model map: cancel placement or selection", "Esc"),
        ("Model map: drag without snapping", "Alt"),
        ("3D views: fit", "F"),
        ("Results: play or pause", "Space"),
        ("Results: previous / next frame, first / last frame", "Left / Right, Home / End"),
        ("Results: previous / next viewer", "Alt+[ / Alt+]"),
        ("Geometry: finish the active tool", "Esc"),
        ("Sketch: add a dimension", "D"),
        ("Live: drive", "Arrow keys or W A S D"),
        ("Live: pause or brake", "Space"),
        ("Live: pause the session / reset", "P / R"),
        ("Live: release the controls", "X"),
    ]
}

/// Rows of the shortcuts page: (action, keys).
pub fn shortcut_rows(d: &Doc) -> Vec<(&'static str, &'static str)> {
    let mut rows: Vec<(&'static str, &'static str)> =
        app_commands(d).into_iter().filter_map(|(_, it)| Some((it.label, it.shortcut?))).collect();
    rows.extend(other_keys());
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_ribbon_action_is_in_the_palette() {
        let mut d = Doc::new(omp::model::Project::default(), None);
        for wf in Workflow::ALL {
            d.set_workflow(wf);
            let listed: std::collections::HashSet<String> = palette_commands(&d, InspectorPage::None, false)
                .iter()
                .filter_map(|c| c.actions.last().map(|a| format!("{a:?}")))
                .collect();
            for page in pages(&d) {
                for group in build_groups(&d, page, InspectorPage::None, false) {
                    for item in &group.items {
                        if let Some(action) = &item.action {
                            let key = format!("{action:?}");
                            assert!(listed.contains(&key), "{} is missing: {key}", item.label);
                        }
                    }
                }
            }
        }
    }

    fn doc_with(kinds: &[&str]) -> Doc {
        let mut p = omp::model::Project::default();
        for k in kinds {
            p.add(k, [0.0, 0.0]);
        }
        Doc::new(p, None)
    }

    /// `None` when the ribbon of the workflow's own tab leaves the command out, otherwise whether it is enabled.
    fn shown(d: &mut Doc, wf: Workflow, action: RibbonAction) -> Option<bool> {
        d.set_workflow(wf);
        let key = format!("{action:?}");
        build_groups(d, Page::current(d), InspectorPage::None, false)
            .iter()
            .flat_map(|g| &g.items)
            .find(|i| i.action.as_ref().is_some_and(|a| format!("{a:?}") == key))
            .map(|i| i.enabled)
    }

    #[test]
    fn optimize_commands_follow_the_results() {
        use omp::opt::schema::{Candidate, MonteCarloResult, OptimizationResult};
        let mut d = doc_with(&["body"]);
        let opt = |d: &mut Doc, sub| shown(d, Workflow::Optimization, RibbonAction::SetOptSub(sub));
        assert_eq!(opt(&mut d, OptSubView::Problem), Some(true));
        assert_eq!(opt(&mut d, OptSubView::Designs), Some(false));
        assert_eq!(opt(&mut d, OptSubView::Uncertainty), Some(false));
        assert_eq!(opt(&mut d, OptSubView::Topology), Some(true), "manual topology setup always reachable");

        let one = OptimizationResult { candidates: vec![Candidate::default()], ..Default::default() };
        d.opt_results = vec![std::sync::Arc::new(one)];
        assert_eq!(opt(&mut d, OptSubView::Designs), Some(true));
        assert_eq!(opt(&mut d, OptSubView::Compare), Some(false), "one candidate has nothing to compare with");
        assert_eq!(opt(&mut d, OptSubView::Uncertainty), Some(false));

        d.mc_results = vec![std::sync::Arc::new(MonteCarloResult::default())];
        assert_eq!(opt(&mut d, OptSubView::Uncertainty), Some(true));
    }

    #[test]
    fn topology_is_offered_for_models_with_a_topology_component() {
        let mut d = doc_with(&[omp::pde::rf_topopt_comps::TOPOPT_SIMP_2D]);
        let topology = RibbonAction::SetOptSub(OptSubView::Topology);
        assert_eq!(shown(&mut d, Workflow::Optimization, topology), Some(true));
        assert_eq!(d.run_mode, RunMode::Study);
    }

    #[test]
    fn lifecycle_commands_follow_the_physics() {
        let codes = || RibbonAction::SetLifeSub(LifeSubView::Codes);
        let fatigue = RibbonAction::SetLifeSub(LifeSubView::Fatigue);
        let mut circuit = doc_with(&["el_resistor"]);
        assert_eq!(shown(&mut circuit, Workflow::Lifecycle, codes()), None);
        assert_eq!(shown(&mut circuit, Workflow::Lifecycle, fatigue), Some(false), "no time history yet");
        let mut body = doc_with(&["body"]);
        assert_eq!(shown(&mut body, Workflow::Lifecycle, codes()), Some(true));
    }

    #[test]
    fn inverse_and_rom_commands_need_a_field_and_a_solution() {
        use omp::opt::inverse::{InversePdeSpec, InverseSetup};
        let mut d = doc_with(&["body"]);
        let field = || RibbonAction::SetInverseSub(InverseSubView::Field);
        assert_eq!(shown(&mut d, Workflow::Inverse, field()), Some(false));
        assert_eq!(shown(&mut d, Workflow::Inverse, RibbonAction::ApplyInverseToModel), Some(false));
        assert_eq!(shown(&mut d, Workflow::Rom, RibbonAction::OpenPinoBcLab), Some(true));
        assert_eq!(shown(&mut d, Workflow::Rom, RibbonAction::OpenExport(ExportKind::Rom)), Some(false));
        let pde = InversePdeSpec::SteadyHeat1d { length: 1.0, k: 20.0, q: 0.0 };
        d.project.inverse = Some(InverseSetup { pde: Some(pde), ..Default::default() });
        assert_eq!(shown(&mut d, Workflow::Rom, RibbonAction::OpenPinoBcLab), Some(true));
    }

    #[test]
    fn the_palette_explains_commands_that_the_ribbon_leaves_out() {
        let mut d = doc_with(&["body"]);
        d.set_workflow(Workflow::Optimization);
        let key = format!("{:?}", RibbonAction::SetOptSub(OptSubView::Designs));
        let rows = palette_commands(&d, InspectorPage::None, false);
        let row = rows.iter().find(|c| c.actions.last().is_some_and(|a| format!("{a:?}") == key));
        assert!(row.is_some_and(|c| c.disabled.is_some()));
    }
}
