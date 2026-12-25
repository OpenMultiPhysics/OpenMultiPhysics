//! Workflow ribbon, workspace/sub-view model, shared command registry, and bottom status bar.
//!
//! Layout structure:
//! - Left: 92 px Study Type selector block (always visible, opens study kind menu)
//! - Center: 24 px tab strip (`Geometry`, `Model`, `Study`, `Optimize`, `Results`, `Live`, plus
//!   contextual `Sketch` / `Sub-assembly` tabs and `Search commands ⌘K`) over a responsive
//!   command-groups row (72 px full, 32 px compact, 0 px tabs-only; collapses groups from the right
//!   into dropdown buttons without ever crowding the Run group)
//! - Right: Run / Stop split button with case count & time-span readout (never collapses)
//! - Bottom: 26 px status bar with Model check / Log / Jobs drawer triggers, live progress bar,
//!   contextual one-line hint, unit system, and hardware summary.

use super::canvas::MapColorMode;
use super::doc::Doc;
use super::icons::{self, Icon, ui as ic, views as vi};
use super::results::RTab;
use super::{BottomTab, theme};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Layout, Margin, Rect, RichText, Sense, Stroke,
    StrokeKind, UiBuilder, Vec2, pos2, vec2,
};
use omp::model::StudyKind;

/// Top-level workflow tabs in workflow order (`Cmd/Ctrl+1..6`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Workspace {
    Geometry,
    #[default]
    Model,
    Study,
    Optimize,
    Results,
    Live,
}

impl Workspace {
    pub const ALL: [Workspace; 6] = [
        Workspace::Geometry,
        Workspace::Model,
        Workspace::Study,
        Workspace::Optimize,
        Workspace::Results,
        Workspace::Live,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Workspace::Geometry => "Geometry",
            Workspace::Model => "Model",
            Workspace::Study => "Study",
            Workspace::Optimize => "Case Setup & Optimization",
            Workspace::Results => "Results",
            Workspace::Live => "Live",
        }
    }

    pub const fn shortcut_num(self) -> &'static str {
        match self {
            Workspace::Geometry => "1",
            Workspace::Model => "2",
            Workspace::Study => "3",
            Workspace::Optimize => "4",
            Workspace::Results => "5",
            Workspace::Live => "6",
        }
    }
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
    Cases,
    Outputs,
}

/// Sub-view inside the `Optimize` workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OptSubView {
    #[default]
    Problem,
    Designs,
    Compare,
    Surface,
    Topology,
    Convergence,
    Sensitivity,
    Matrix,
    Uncertainty,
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
    Export,
    Preferences,
    Manual,
}

/// Unified action emitted by the workflow ribbon, command palette, or status bar.
#[derive(Clone, Debug)]
pub enum RibbonAction {
    SwitchWorkspace(Workspace),
    SetGeomSub(GeomSubView),
    SetModelSub(ModelSubView),
    SetStudySub(StudySubView),
    SetOptSub(OptSubView),
    SetResultsTab(RTab),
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
    TogglePlotFft,
    OpenRenderExport,
    CopyScreenshot,
    ExportReport,
    // Dialogs
    OpenCalibration,
    OpenFatigue,
    OpenReliability,
    OpenStructuralCodes,
    OpenRobotImport,
    // Live session controls
    LiveTogglePause,
    LiveReset,
    LiveToggleRecord,
    LiveToggleOption(&'static str),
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

    fn estimated_width(&self) -> f32 {
        let large_w: f32 = self
            .items
            .iter()
            .filter(|i| !i.small)
            .map(|i| (i.label.len() as f32 * 5.2 + 22.0).clamp(54.0, 82.0) + 2.0)
            .sum();
        let smalls: Vec<&RItem> = self.items.iter().filter(|i| i.small).collect();
        let small_cols = smalls.len().div_ceil(3);
        let mut small_w = 0.0f32;
        for col in 0..small_cols {
            let max_l = smalls
                .iter()
                .skip(col * 3)
                .take(3)
                .map(|i| i.label.len())
                .max()
                .unwrap_or(6);
            small_w += (max_l as f32 * 6.2 + 30.0).clamp(76.0, 128.0) + 2.0;
        }
        (large_w + small_w + 14.0).max(66.0)
    }

    fn collapsed_width(&self) -> f32 {
        (self.name.len() as f32 * 5.8 + 26.0).clamp(58.0, 86.0)
    }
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

/// Builds the ribbon command groups for the active workspace and sub-view.
fn build_groups(d: &Doc, inspector: InspectorPage, dark: bool) -> Vec<RGroup> {
    match d.workspace {
        Workspace::Geometry => {
            // the stages (Design, Physics setup, Mesh) are in the strip under the ribbon
            let exchange_group = RGroup::new(
                "Exchange",
                vec![
                    RItem::large(ic::IMPORT, "Import", "Import a STEP, IGES, FreeCAD, Rhino or mesh file", RibbonAction::ImportGeometry),
                    RItem::large(ic::EXPORT, "Export", "Export geometry, mesh, or glTF", RibbonAction::OpenSheet(ActiveSheet::Export)),
                ],
            );
            match d.geom_sub {
                GeomSubView::Cad | GeomSubView::Sketch => vec![exchange_group],
                GeomSubView::Assembly => vec![
                    RGroup::new(
                        "Assign",
                        vec![
                            RItem::large(ic::BRUSH, "Material", "Open Materials sheet", RibbonAction::OpenSheet(ActiveSheet::Materials)),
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
                            RItem::small(vi::SECTION, "Ortho view", "Toggle orthographic inspection view", RibbonAction::CadCommand("inspect.section")),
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
                        vec![
                            RItem::large(ic::LINK, "Add\ninterface", "Create named face/edge/node interface for model map", RibbonAction::AddGeomInterface),
                            RItem::small(vi::TARGET, "Pick faces", "Select boundary faces", RibbonAction::CadCommand("mesh.pick.faces"))
                                .sel(d.geom_editor.pick_mode == super::geom_editor::GeomPickMode::PickFace),
                            RItem::small(ic::EDIT, "Pick edges", "Select boundary edges", RibbonAction::CadCommand("mesh.pick.edges"))
                                .sel(d.geom_editor.pick_mode == super::geom_editor::GeomPickMode::PickEdge),
                            RItem::small(ic::DOT, "Pick points", "Select vertices or node points", RibbonAction::CadCommand("mesh.pick.points"))
                                .sel(d.geom_editor.pick_mode == super::geom_editor::GeomPickMode::PickPoint),
                        ],
                    ),
                    RGroup::new(
                        "Regions",
                        vec![
                            RItem::large(ic::CUBE, "Region", "Partition geometry into material/excitation regions", RibbonAction::CadCommand("mesh.region")),
                            RItem::large(ic::BRUSH, "Material", "Assign material to geometry regions", RibbonAction::OpenSheet(ActiveSheet::Materials)),
                        ],
                    ),
                    RGroup::new(
                        "View",
                        vec![
                            RItem::small(ic::EYE, "Model preview", "Overlay the full 3D model preview alongside the active geometry", RibbonAction::ToggleGeomModelPreview)
                                .sel(d.geom_editor.show_model_preview),
                            RItem::small(vi::SECTION, "Mesh edges", "Toggle boundary edge overlay", RibbonAction::CadCommand("inspect.section"))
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
                            RItem::small(ic::SLIDERS, "Size field", "Configure global element size", RibbonAction::CadCommand("mesh.size")),
                            RItem::small(vi::ISO, "Refinement", "Add local mesh refinement box or face", RibbonAction::CadCommand("mesh.refine")),
                            RItem::small(ic::CHART, "Quality", "Inspect Jacobian and aspect-ratio histogram", RibbonAction::CadCommand("mesh.quality")),
                        ],
                    ),
                    RGroup::new(
                        "Check",
                        vec![
                            RItem::small(ic::WARNING, "Bad elements", "Highlight skewed or inverted elements", RibbonAction::CadCommand("mesh.check"))
                                .sel(d.geom_editor.show_bad_elements),
                            RItem::small(vi::SECTION, "Mesh edges", "Toggle boundary edge overlay", RibbonAction::CadCommand("inspect.section"))
                                .sel(d.geom_editor.show_edges),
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
                vec![
                    RGroup::new(
                        "View",
                        if d.has_geometry() {
                            vec![
                                RItem::large(ic::MAP, "Map", "2D system diagram canvas", RibbonAction::SetModelSub(ModelSubView::Map))
                                    .sel(d.model_sub == ModelSubView::Map),
                                RItem::large(ic::SPLIT, "Split", "Side-by-side Model Map and live 3D preview", RibbonAction::SetModelSub(ModelSubView::Split))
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
                            RItem::small(ic::LINK, "Auto-connect", "Route wires cleanly to facing sides", RibbonAction::AutoConnect)
                                .sel(d.canvas.tidy_lines),
                            RItem::small(ic::CLOSE, "Disconnect", "Remove selected connection", RibbonAction::DisconnectSelected)
                                .enabled_or(d.canvas.selected.is_some(), "Select a connection first"),
                        ],
                    ),
                    RGroup::new(
                        "Arrange",
                        vec![
                            RItem::large(ic::TIDY, "Tidy map", "Auto-layout components to reduce overlaps and crossings", RibbonAction::TidyMap),
                            RItem::small(ic::SLIDERS, "Align", "Align selected components", RibbonAction::AlignSelected)
                                .enabled_or(d.canvas.multi.len() > 1, "Shift-select two or more components"),
                            RItem::small(ic::FIT, "Zoom to fit", "Fit model map into the free canvas area (F)", RibbonAction::ZoomFitMap).key("F"),
                            RItem::small(vi::TARGET, "Snap", "Toggle alignment guide snapping", RibbonAction::ToggleSnap)
                                .sel(d.canvas.snap),
                        ],
                    ),
                    RGroup::new(
                        "Data",
                        vec![
                            RItem::large(ic::BRUSH, "Materials", "Open Materials sheet", RibbonAction::OpenSheet(ActiveSheet::Materials)),
                            RItem::large(vi::TABLE, "Tables", "Open Lookup Tables sheet", RibbonAction::OpenSheet(ActiveSheet::Tables)),
                            RItem::large(ic::SLIDERS, "PLC and code", "Open PLC programs & scripts sheet", RibbonAction::OpenSheet(ActiveSheet::Code)),
                            RItem::large(ic::PARAM, "Parameters", "Edit case parameters", RibbonAction::SetStudySub(StudySubView::Cases)),
                        ],
                    )
                    .with_more(),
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
                ]
            }
        }
        Workspace::Study => vec![
            RGroup::new(
                "Setup",
                vec![
                    RItem::large(ic::SLIDERS, "Solver and\ntime", "Time span, integrator, tolerances, and physics solvers", RibbonAction::SetStudySub(StudySubView::Run))
                        .sel(d.study_sub == StudySubView::Run),
                    RItem::large(ic::CASES, "Cases", "Parametric cases and sweep table", RibbonAction::SetStudySub(StudySubView::Cases))
                        .sel(d.study_sub == StudySubView::Cases),
                    RItem::large(ic::CHART, "Outputs", "Output sampling, channels, and field storage", RibbonAction::SetStudySub(StudySubView::Outputs))
                        .sel(d.study_sub == StudySubView::Outputs),
                ],
            ),
            RGroup::new(
                "Cases",
                vec![
                    RItem::large(ic::PLUS, "Add case", "Append a new simulation case", RibbonAction::AddCase),
                    RItem::small(ic::PARAM, "Add parameter", "Add a parametric sweep variable", RibbonAction::AddParameter),
                    RItem::small(ic::IMPORT, "Import table", "Open Tables sheet", RibbonAction::OpenSheet(ActiveSheet::Tables)),
                    RItem::small(ic::PATTERN, "Full factorial", "Switch to Cases to generate parameter combinations", RibbonAction::SetStudySub(StudySubView::Cases)),
                ],
            ),
            RGroup::new(
                "Compute",
                vec![
                    RItem::large(ic::COMPUTE, "Hardware", "Configure local CPU, GPU, and memory compute settings", RibbonAction::OpenHardware),
                    RItem::large(ic::SEND, "Remote\nworkers", "Configure remote omp-worker pool", RibbonAction::OpenRemoteWorkers),
                    RItem::large(ic::SAVE, "Export", "Export model or solver input", RibbonAction::OpenSheet(ActiveSheet::Export)),
                ],
            ),
            RGroup::new(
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
            ),
        ],
        Workspace::Optimize => vec![
            RGroup::new(
                "Define",
                vec![
                    RItem::large(ic::SLIDERS, "Problem", "Case setup, parameters, design variables, objectives, and constraints", RibbonAction::SetOptSub(OptSubView::Problem))
                        .sel(d.opt_sub == OptSubView::Problem),
                    RItem::large(vi::TOPOLOGY, "Topology", "SIMP / level-set structural topology optimization", RibbonAction::SetOptSub(OptSubView::Topology))
                        .sel(d.opt_sub == OptSubView::Topology),
                ],
            ),
            RGroup::new(
                "Explore",
                vec![
                    RItem::large(vi::PARETO, "Designs", "Pareto scatter, 3D candidate, and parallel coordinates", RibbonAction::SetOptSub(OptSubView::Designs))
                        .sel(d.opt_sub == OptSubView::Designs),
                    RItem::large(vi::COMPARE, "Compare", "Side-by-side candidate comparison with synced cameras", RibbonAction::SetOptSub(OptSubView::Compare))
                        .sel(d.opt_sub == OptSubView::Compare),
                    RItem::large(vi::SURFACE, "Response\nsurface", "Surrogate / ROM live response explorer", RibbonAction::SetOptSub(OptSubView::Surface))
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
                    RItem::large(vi::HIST, "Uncertainty", "Monte Carlo UQ distributions and quantiles", RibbonAction::SetOptSub(OptSubView::Uncertainty))
                        .sel(d.opt_sub == OptSubView::Uncertainty),
                ],
            ),
            RGroup::new(
                "Assess",
                vec![
                    RItem::large(vi::CALIB, "Calibrate", "Fit model parameters to experimental data", RibbonAction::OpenCalibration),
                    RItem::large(vi::TARGET, "Reliability", "FORM / SORM failure probability and MOP surrogates", RibbonAction::OpenReliability),
                ],
            ),
            RGroup::new(
                "Apply",
                vec![
                    RItem::large(ic::PLAY, "Run\noptimization", "Execute optimization or DOE study", RibbonAction::RunOptimization),
                    RItem::small(ic::CUBE, "Export", "Export optimized geometry or results", RibbonAction::OpenSheet(ActiveSheet::Export)),
                    RItem::small(ic::PLAY, "Verify model", "Run full physics verification", RibbonAction::RunStudy),
                    RItem::small(ic::REPORT, "Report", "Generate HTML/Markdown V&V report", RibbonAction::ExportReport),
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

            let is_3d = matches!(d.rview.tab, RTab::Animation | RTab::Modes);
            let mut groups = vec![viewers_grp];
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
                            RItem::large(vi::SECTION, "Section", "Toggle 3D section cut plane", RibbonAction::ToggleResultFilter("section")),
                            RItem::large(vi::SLICE_SQUARE, "Slices", "Add or manage 3D CFD slice planes", RibbonAction::ToggleResultFilter("slices"))
                                .sel(has_slices),
                            RItem::large(vi::ISO, "Iso-surface", "Toggle 3D volume isosurface", RibbonAction::ToggleResultFilter("iso"))
                                .sel(has_iso),
                            RItem::large(vi::VECTOR, "Vectors", "Toggle 3D force / velocity vectors", RibbonAction::ToggleResultFilter("vectors"))
                                .sel(has_vectors),
                            RItem::small(vi::STREAM, "Streamlines", "Toggle 3D flow streamlines", RibbonAction::ToggleResultFilter("streamlines"))
                                .sel(has_streams),
                            RItem::small(ic::DOT, "Particles", "Toggle tracer / Lagrangian particles", RibbonAction::ToggleResultFilter("particles"))
                                .sel(has_particles),
                            RItem::small(vi::DEFORM, "Deformation", "Toggle FEA deformation amplification", RibbonAction::ToggleResultFilter("deform")),
                            RItem::small(vi::TARGET, "Probe", "Pick a point on the 3D model to inspect values", RibbonAction::ToggleResultFilter("probe")),
                        ],
                    )
                    .with_more(),
                );
            } else {
                let has_spectra = d.results.iter().any(|r| !r.spectra.is_empty());
                let has_curves = super::curves::has_curves(&d.results);
                let fft_sel = if has_spectra {
                    d.rview.tab == RTab::Spectra
                } else {
                    d.rview.tab == RTab::Plots && d.rview.fft
                };
                groups.push(RGroup::new(
                    "Plot",
                    vec![
                        RItem::small(vi::SPECTRUM, "FFT", if has_spectra { "Switch to FFT spectrum view" } else { "Toggle FFT on Plots" }, RibbonAction::TogglePlotFft)
                            .sel(fft_sel),
                        RItem::small(vi::TABLE, "Summary", "Channel min / max / RMS table", RibbonAction::SetResultsTab(RTab::Table))
                            .sel(d.rview.tab == RTab::Table),
                        RItem::small(vi::CURVES, "Curves", "Parametric curves and maps", RibbonAction::SetResultsTab(RTab::Curves))
                            .sel(d.rview.tab == RTab::Curves)
                            .enabled_or(has_curves, "No curve data in the current results"),
                    ],
                ));
            }
            groups.push(RGroup::new(
                "Assess",
                vec![
                    RItem::small(vi::TIMING, "Fatigue & life", "Rainflow fatigue and bearing life analysis", RibbonAction::OpenFatigue),
                    RItem::small(ic::CHECK, "Structural codes", "ASME stress linearization and load combinations", RibbonAction::OpenStructuralCodes),
                    RItem::small(vi::TARGET, "Reliability", "Reliability & surrogate evaluation", RibbonAction::OpenReliability),
                ],
            ));
            groups.push(RGroup::new(
                "Share",
                vec![
                    RItem::large(ic::VIDEO, "Render", "Offline high-quality image / video renderer", RibbonAction::OpenRenderExport),
                    RItem::small(ic::CAMERA, "Screenshot", "Copy or save current viewport image", RibbonAction::CopyScreenshot),
                    RItem::small(ic::EXPORT, "Export data…", "Open Export Center (CSV, VTU, glTF, HTML 3D, FMU)", RibbonAction::OpenSheet(ActiveSheet::Export)),
                    RItem::small(ic::REPORT, "Report…", "Export verification report", RibbonAction::ExportReport),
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
                    RItem::large(ic::PHYS_MECHANICS, "Controls", "On-screen live actuators and sliders", RibbonAction::LiveToggleOption("controls")).sel(true),
                    RItem::small(ic::GAMEPAD, "Gamepad", "Use connected controller for steering/throttle", RibbonAction::LiveToggleOption("gamepad")),
                    RItem::small(ic::VEHICLE, "Driver model", "Autonomous path-following driver", RibbonAction::LiveToggleOption("driver")),
                ],
            ),
            RGroup::new(
                "Show",
                vec![
                    RItem::large(ic::CHART, "Live plots", "Toggle live telemetry plot strip", RibbonAction::LiveToggleOption("plots")),
                    RItem::small(ic::CAMERA, "Chase camera", "Follow active vehicle or body", RibbonAction::LiveToggleOption("chase")),
                    RItem::small(vi::TARGET, "Sensors", "Overlay LiDAR / camera sensors", RibbonAction::LiveToggleOption("sensors")),
                    RItem::small(vi::VECTOR, "Forces", "Overlay contact and joint force vectors", RibbonAction::LiveToggleOption("forces")),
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
    let groups = build_groups(d, inspector, dark);
    draw_groups_row(ui, rect, d, &groups, false, dark, actions);
}

/// Renders the three-part workflow ribbon (Study type block | Tabs + Groups | Run group).
pub fn show_ribbon(
    ui: &mut egui::Ui,
    d: &Doc,
    inspector: InspectorPage,
    _has_wgpu: bool,
    actions: &mut Vec<RibbonAction>,
) {
    let dark = ui.visuals().dark_mode;
    let prefs = theme::prefs();
    // In Geometry, keep the top workflow bar as a single tab strip across Design, Physics setup,
    // and Mesh so the Geometry ribbon (Workspace | Part | stage tools) stays in the same place.
    let collapse_for_geometry = d.workspace == Workspace::Geometry;
    let groups_h = if collapse_for_geometry { 0.0 } else { theme::ribbon_groups_h() };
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

            let study_w = theme::W_STUDY_BLOCK;
            let run_w = 136.0;
            let study_rect = Rect::from_min_max(full.min, pos2((full.left() + study_w).min(full.right()), full.bottom() - 1.0));
            let run_rect = Rect::from_min_max(pos2((full.right() - run_w).max(study_rect.right()), full.top()), pos2(full.right(), full.bottom() - 1.0));
            let center_rect = Rect::from_min_max(pos2(study_rect.right(), full.top()), pos2(run_rect.left(), full.bottom() - 1.0));

            // Vertical separators framing left Study block and right Run block.
            ui.painter().vline(study_rect.right(), full.y_range(), Stroke::new(1.0, theme::border_subtle(dark)));
            ui.painter().vline(run_rect.left(), full.y_range(), Stroke::new(1.0, theme::border_subtle(dark)));

            // 1) Left: Study type block
            draw_study_block(ui, study_rect, d, dark, actions);

            // 2) Right: Run / Stop split button + cases/time metadata (never collapses)
            draw_run_block(ui, run_rect, d, dark, actions);

            // 3) Center: Tab strip (24 px) + Groups row (72 / 32 / 0 px)
            let tabs_rect = Rect::from_min_max(center_rect.min, pos2(center_rect.right(), (center_rect.top() + theme::H_TABS).min(center_rect.bottom())));
            draw_tabs_row(ui, tabs_rect, d, dark, actions);

            if groups_h > 1.0 {
                ui.painter().hline(center_rect.x_range(), tabs_rect.bottom(), Stroke::new(1.0, theme::border_subtle(dark)));
                let grp_rect = Rect::from_min_max(pos2(center_rect.left(), tabs_rect.bottom() + 1.0), center_rect.max);
                let groups = build_groups(d, inspector, dark);
                draw_groups_row(ui, grp_rect, d, &groups, prefs.ribbon == theme::RibbonMode::Compact, dark, actions);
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
    if compact {
        let lbl = format!("{} ▾", short_study_name(d.project.study.kind));
        let g = child.painter().layout_no_wrap(lbl, theme::font_medium(11.0), ink);
        child.painter().galley(pos2(rect.center().x - g.size().x * 0.5, rect.center().y - g.size().y * 0.5), g, ink);
    } else {
        let icon_r = Rect::from_center_size(pos2(rect.center().x, rect.center().y - 16.0), Vec2::splat(22.0));
        icons::paint_duotone(child.painter(), icon_r, vi::TIMING, acc);
        let name = short_study_name(d.project.study.kind);
        let g1 = child.painter().layout_no_wrap(name.to_string(), theme::font_semibold(11.5), ink);
        child.painter().galley(pos2(rect.center().x - g1.size().x * 0.5, rect.center().y + 1.0), g1, ink);
        let g2 = child.painter().layout_no_wrap("Study ▾".to_string(), FontId::proportional(10.5), muted);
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
            if ui.selectable_label(sel, kind.name()).clicked() {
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
    let study_name = short_study_name(d.project.study.kind);
    let has_topopt_only = !omp::scope::RunScope::of(&d.project).has_study()
        && d.project.components.iter().any(|c| omp::topopt::comps::is_topopt_comp(&c.kind));
    let study_mode_label = if has_topopt_only { "Topology" } else { study_name };
    let mode_title = match mode {
        super::doc::RunMode::Study => study_mode_label,
        super::doc::RunMode::Live => "Live",
        super::doc::RunMode::Optimization => "Optimization",
        super::doc::RunMode::Doe => "DOE",
        super::doc::RunMode::MonteCarlo => "Monte Carlo",
    };

    let main_tip = if running {
        "Stop active run".to_string()
    } else {
        match mode {
            super::doc::RunMode::Study => format!("Run {study_mode_label} study (F5)"),
            super::doc::RunMode::Live => "Run live real-time simulation (F5)".into(),
            super::doc::RunMode::Optimization => "Run parametric optimization (F5)".into(),
            super::doc::RunMode::Doe => "Run design of experiments (F5)".into(),
            super::doc::RunMode::MonteCarlo => "Run Monte Carlo UQ (F5)".into(),
        }
    };
    let main_resp = main_resp
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(main_tip);
    if main_resp.clicked() {
        actions.push(if running { RibbonAction::StopRun } else { RibbonAction::RunSelected });
    }
    let drop_resp = drop_resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Select study run mode");
    egui::Popup::menu(&drop_resp).show(|ui| {
        use super::doc::RunMode;
        let mut mode_btn = |ui: &mut egui::Ui, m: RunMode, icon: icons::Icon, label: String, act: RibbonAction| {
            let sel = mode == m;
            let mut b = icons::button(icon, label);
            if sel {
                b = b.shortcut_text("F5").selected(true);
            }
            if ui.add(b).clicked() {
                actions.push(act);
                ui.close();
            }
        };
        mode_btn(ui, RunMode::Study, ic::PLAY, format!("Run {study_mode_label} study"), RibbonAction::RunStudy);
        if d.live_supported() {
            mode_btn(ui, RunMode::Live, ic::VEHICLE, "Run live".into(), RibbonAction::RunLive);
        }
        mode_btn(ui, RunMode::Optimization, vi::OPTIMIZE, "Run optimization".into(), RibbonAction::RunOptimization);
        mode_btn(ui, RunMode::Doe, ic::PATTERN, "Run DOE".into(), RibbonAction::RunDoe);
        mode_btn(ui, RunMode::MonteCarlo, vi::HIST, "Run Monte Carlo".into(), RibbonAction::RunMonteCarlo);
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
        let cases_short = format!("{active_cases} {}", if active_cases == 1 { "case" } else { "cases" });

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
                Some(opt) => format!("{} samples", opt.settings.doe_samples),
                None => "Design sweep".to_string(),
            },
            RunMode::MonteCarlo => match d.project.mc.as_ref() {
                Some(mc) => format!("{} samples", mc.settings.n_samples),
                None => "Uncertainty".to_string(),
            },
        };

        let dot_r = 2.8;
        let dot_gap = 5.0;
        let mut job1 = egui::text::LayoutJob::simple_singleline(line1, theme::font_semibold(11.0), theme::ink_primary(dark));
        job1.wrap = egui::text::TextWrapping::truncate_at_width((max_w - dot_r * 2.0 - dot_gap).max(24.0));
        let g1 = ui.painter().layout_job(job1);

        let mut job2 = egui::text::LayoutJob::simple_singleline(line2, FontId::proportional(10.0), theme::ink_muted(dark));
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
    let m = if cfg!(target_os = "macos") { "⌘" } else { "Ctrl+" };

    // Reserve right side for Search Commands pill when width allows.
    let search_w = if rect.width() > 700.0 { 184.0 } else if rect.width() > 540.0 { 32.0 } else { 0.0 };
    let tabs_right = rect.right() - search_w - 8.0;

    let mut x = rect.left() + 8.0;
    let in_subasm = d.workspace == Workspace::Model && (!d.project.nav.is_empty() || d.model_sub == ModelSubView::Subassembly);

    let show_geom_tab = d.has_geometry() || d.workspace == Workspace::Geometry || d.geom_editor.cad_ui.scratch;
    let show_live_tab = d.live_supported() || d.rt_running();

    for ws in Workspace::ALL {
        if ws == Workspace::Geometry && !show_geom_tab {
            continue;
        }
        if ws == Workspace::Live && !show_live_tab {
            continue;
        }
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
        let resp = resp
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(format!("{} ({m}{}) · Double-click to collapse ribbon", ws.label(), ws.shortcut_num()));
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
            let k = child.painter().layout_no_wrap(format!("{m}K"), FontId::monospace(10.0), theme::ink_muted(dark));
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
        // Compact 32 px single-row strip: icon + short label per command, collapsing right groups.
        let mut x = rect.left() + 6.0;
        let max_x = rect.right() - 6.0;
        for (gi, g) in groups.iter().enumerate() {
            if gi > 0 && x + 8.0 < max_x {
                child.painter().vline(x + 2.0, (rect.top() + 5.0)..=(rect.bottom() - 5.0), Stroke::new(1.0, theme::border_subtle(dark)));
                x += 8.0;
            }
            let overflow_item = g
                .items
                .iter()
                .enumerate()
                .find(|(_, it)| matches!(it.menu_kind, Some(ItemMenu::ResultsViewers)));
            let overflow_w = overflow_item.map(|(_, it)| (it.label.len() as f32 * 5.8 + 30.0).clamp(72.0, 112.0)).unwrap_or(0.0);
            let mut overflow_drawn = false;
            for (ii, item) in g.items.iter().enumerate() {
                let is_overflow = matches!(item.menu_kind, Some(ItemMenu::ResultsViewers));
                if is_overflow && overflow_drawn {
                    continue;
                }
                let lbl = item.label.replace('\n', " ");
                let tw = if is_overflow {
                    overflow_w
                } else {
                    (lbl.len() as f32 * 5.8 + 30.0).clamp(62.0, 124.0)
                };
                let limit_x = if !is_overflow && overflow_item.is_some() { max_x - overflow_w - 3.0 } else { max_x };
                if x + tw > limit_x {
                    if let Some((oi, oit)) = overflow_item
                        && !overflow_drawn
                        && x + overflow_w <= max_x
                    {
                        let br = Rect::from_center_size(pos2(x + overflow_w * 0.5, rect.center().y), vec2(overflow_w, 24.0));
                        draw_small_ribbon_btn(&mut child, br, oit, d, dark, actions, ("rcmp", gi, oi));
                        x += overflow_w + 3.0;
                    }
                    break;
                }
                let br = Rect::from_center_size(pos2(x + tw * 0.5, rect.center().y), vec2(tw, 24.0));
                draw_small_ribbon_btn(&mut child, br, item, d, dark, actions, ("rcmp", gi, ii));
                x += tw + 3.0;
                if is_overflow {
                    overflow_drawn = true;
                }
            }
        }
        return;
    }

    // Full 72 px ribbon: collapse groups from the right one at a time until everything fits.
    let avail_w = (rect.width() - 12.0).max(60.0);
    let mut collapsed = vec![false; groups.len()];
    let total_w = |coll: &[bool]| -> f32 {
        groups
            .iter()
            .enumerate()
            .map(|(i, g)| if coll[i] { g.collapsed_width() } else { g.estimated_width() } + 8.0)
            .sum()
    };
    for i in (0..groups.len()).rev() {
        if total_w(&collapsed) <= avail_w {
            break;
        }
        collapsed[i] = true;
    }

    let mut x = rect.left() + 6.0;
    for (gi, g) in groups.iter().enumerate() {
        let gw = if collapsed[gi] { g.collapsed_width() } else { g.estimated_width() };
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
        let bw = (item.label.len() as f32 * 5.2 + 22.0).clamp(54.0, 82.0);
        let br = Rect::from_min_max(pos2(x, items_rect.top() + 1.0), pos2(x + bw, items_rect.bottom() - 1.0));
        draw_large_ribbon_btn(ui, br, item, g.finish_accent, d, dark, actions, ("rlg", gi, ii));
        x += bw + 2.0;
    }

    let smalls: Vec<(usize, &RItem)> = g.items.iter().enumerate().filter(|(_, i)| i.small).collect();
    let row_h = ((items_rect.height() - 2.0) / 3.0).floor().clamp(17.0, 20.0);
    for (col_idx, chunk) in smalls.chunks(3).enumerate() {
        let max_l = chunk.iter().map(|(_, i)| i.label.len()).max().unwrap_or(6);
        let cw = (max_l as f32 * 6.2 + 30.0).clamp(76.0, 128.0);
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
        let gl = ui.painter().layout_no_wrap(txt, FontId::proportional(10.0), if resp.hovered() { theme::ink_primary(dark) } else { lcol });
        ui.painter().galley(pos2(label_rect.center().x - gl.size().x * 0.5, label_rect.center().y - gl.size().y * 0.5), gl, lcol);
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(format!("All {} commands", g.name.to_lowercase()));
        egui::Popup::menu(&resp).show(|ui| {
            show_group_menu(ui, g, d, dark, actions);
        });
    } else {
        let gl = ui.painter().layout_no_wrap(g.name.into(), FontId::proportional(10.0), lcol);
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
    let any_sel = g.items.iter().any(|i| i.selected);
    let rep = g.items.iter().find(|i| i.selected).or_else(|| g.items.first());
    let br = rect.shrink2(vec2(2.0, 2.0));
    let resp = ui.interact(br, egui::Id::unique(("rgrp_coll", gi, g.name)), Sense::click());
    let bg = if any_sel {
        theme::sel_bg(dark)
    } else if resp.hovered() {
        theme::hover_fill(dark)
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if any_sel { Stroke::new(1.0, theme::sel_line(dark)) } else { Stroke::NONE };
    ui.painter().rect(br, theme::r_sm() as f32, bg, stroke, StrokeKind::Inside);

    let accent = g.finish_accent.unwrap_or_else(|| theme::accent(dark));
    let icon_col = if any_sel { accent } else { theme::ink_primary(dark) };
    if let Some(it) = rep {
        icons::paint_duotone(ui.painter(), Rect::from_center_size(pos2(br.center().x, br.top() + 17.0), Vec2::splat(20.0)), it.icon, icon_col);
    }
    let lbl = format!("{} ▾", g.name);
    let gl = ui.painter().layout_no_wrap(lbl, FontId::proportional(10.5), if any_sel { accent } else { theme::ink_secondary(dark) });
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
    let font = if item.selected { theme::font_medium(10.5) } else { FontId::proportional(10.5) };
    if let Some(second) = l2 {
        let g1 = ui.painter().layout_no_wrap(l1.into(), font.clone(), text_col);
        let g2 = ui.painter().layout_no_wrap(second.into(), font, text_col);
        let y0 = rect.top() + 27.0;
        ui.painter().galley(pos2(rect.center().x - g1.size().x * 0.5, y0), g1, text_col);
        ui.painter().galley(pos2(rect.center().x - g2.size().x * 0.5, y0 + 12.0), g2, text_col);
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
            ItemMenu::ColorBy => {
                for mode in MapColorMode::ALL {
                    if ui.selectable_label(d.canvas.color_mode == mode, mode.name()).clicked() {
                        actions.push(RibbonAction::SetMapColorMode(mode));
                        ui.close();
                    }
                }
            }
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

/// Contextual one-line hint for the bottom status bar.
fn status_hint(d: &Doc) -> &'static str {
    match d.workspace {
        Workspace::Geometry => match d.geom_sub {
            GeomSubView::Sketch => "Click to place sketch entities · Esc finishes active tool · D adds dimension",
            GeomSubView::Interfaces => "Click faces, edges, or points to bind interfaces · Drag orbits, Shift-drag pans",
            GeomSubView::Mesh => "Generate and inspect the FE mesh · Drag orbits, Shift-drag pans, scroll zooms",
            GeomSubView::Cad if d.geom_editor.embedded_doc_id.is_some() || d.geom_editor.cad_ui.scratch => {
                "Click selects, drag selects a box · Middle or right drag orbits, Shift+middle drag pans, scroll zooms"
            }
            _ => "Click a face or edge to select · Drag orbits, Shift-drag pans, scroll zooms",
        },
        Workspace::Model => match d.model_sub {
            ModelSubView::Map | ModelSubView::Subassembly => {
                "Drag from one interface to another to connect · Shift-drag selects · Scroll pans, ⌘/Ctrl+scroll zooms"
            }
            ModelSubView::Split => "Selection is shared between the model map and the 3D view",
            ModelSubView::View3d => "Click a part to select it · Double-click fits the scene",
        },
        Workspace::Study => "Values accept expressions and units, such as 2.5[mm] or [param] * 2",
        Workspace::Optimize => "Click a design to inspect it across scatter, 3D preview, and parallel coordinates",
        Workspace::Results => "Space plays · Click a legend bound to type a custom range",
        Workspace::Live => "Drive with arrow keys or W A S D · Space pauses or brakes",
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
                    let (check_ic, check_col, check_lbl) = if nerr > 0 {
                        (ic::ERROR, theme::error(dark), format!("{nerr} {}", if nerr == 1 { "error" } else { "errors" }))
                    } else if nwarn > 0 {
                        (ic::WARNING, theme::warn(dark), format!("{nwarn} {}", if nwarn == 1 { "warning" } else { "warnings" }))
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
                    if ui
                        .add(
                            egui::Button::selectable(sel_log, (icons::atom_sized(vi::LOG, 13.0), RichText::new("Log").size(11.5)))
                                .frame_when_inactive(false),
                        )
                        .on_hover_text("Toggle Run log drawer")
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
                    let mut job = egui::text::LayoutJob::simple_singleline(hint.to_string(), FontId::proportional(11.5), theme::ink_muted(dark));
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
