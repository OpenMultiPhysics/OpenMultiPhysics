//! Component Library sidebar of the model map: search, filter chips and a tree.
//!
//! Three tree arrangements, switched with the selector under the search box:
//! * **Physics**: dimension filters (0D / 1D / 2D / 3D) and a tree of physics, then component type
//! * **Dimension**: physics filters and a tree of dimension, then component type
//! * **Workflow**: dimension & physics filters and a tree of analysis workflow types (Topology
//!   Optimization, Structural & FEA, Multibody, CFD, Thermal, Acoustics, Electromagnetics, ...)
//!
//! Dedicated standalone / specialized analysis modules (Topology Optimization, Additive
//! Manufacturing & Welding, Fatigue & Durability, Reduced-Order Models, Continuum PDE / Fracture)
//! are also surfaced in a dedicated **Analysis Modules** section in Physics and Dimension modes so
//! they are never buried inside generic folders.
//!
//! A component type is the role of a component (body, connection, boundary condition, source,
//! controller, probe, analysis, ...), derived from the library category and the kind name.

use super::doc::Doc;
use super::icons::{self, ui as ic};
use super::{OmpApp, View, subasm, theme, viewkit};
use eframe::egui::{self, RichText};
use omp::library::{self, Cat, CompDef, Dim, Domain, Physics};
use std::collections::BTreeSet;
use std::sync::OnceLock;

/// Role of a component in a model (third level of the library tree; shared with `home.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum CompType {
    Body,
    Device,
    Connection,
    Source,
    Boundary,
    Control,
    Sensor,
    Analysis,
}

impl CompType {
    /// Order of the groups in the tree.
    pub(super) const ALL: [CompType; 8] = [
        CompType::Body,
        CompType::Device,
        CompType::Connection,
        CompType::Source,
        CompType::Boundary,
        CompType::Control,
        CompType::Sensor,
        CompType::Analysis,
    ];
    pub(super) fn name(self) -> &'static str {
        match self {
            CompType::Body => "Bodies",
            CompType::Device => "Elements & devices",
            CompType::Connection => "Connections",
            CompType::Source => "Sources",
            CompType::Boundary => "Boundary conditions & loads",
            CompType::Control => "Controllers",
            CompType::Sensor => "Probes & sensors",
            CompType::Analysis => "Analysis & setup",
        }
    }
}

/// Dedicated standalone / specialized analysis modules surfaced prominently in the Component
/// Library in Physics and Dimension tree modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum AnalysisModule {
    TopologyOpt,
    AdditiveWelding,
    FatigueLife,
    Rom,
    RfMicrowave,
    ContinuumPde,
}

impl AnalysisModule {
    pub(super) const ALL: [AnalysisModule; 6] = [
        AnalysisModule::TopologyOpt,
        AnalysisModule::AdditiveWelding,
        AnalysisModule::FatigueLife,
        AnalysisModule::Rom,
        AnalysisModule::RfMicrowave,
        AnalysisModule::ContinuumPde,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            AnalysisModule::TopologyOpt => "Topology optimization",
            AnalysisModule::AdditiveWelding => "Additive manufacturing & welding",
            AnalysisModule::FatigueLife => "Fatigue & durability",
            AnalysisModule::Rom => "Reduced-order models (ROM)",
            AnalysisModule::RfMicrowave => "RF & microwave",
            AnalysisModule::ContinuumPde => "Continuum PDE & fracture",
        }
    }
}

/// High-level analysis workflow category used by the `Tree: Workflow` organization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum AnalysisWorkflow {
    TopologyOpt,
    StructuralFea,
    Multibody,
    CfdFluids,
    Thermal,
    Acoustics,
    Electromagnetics,
    Chemistry,
    Controls,
    AdditiveWelding,
    FatigueLife,
    Rom,
    Vehicle,
}

impl AnalysisWorkflow {
    /// Display order of workflow groups in the tree.
    pub(super) const ALL: [AnalysisWorkflow; 13] = [
        AnalysisWorkflow::TopologyOpt,
        AnalysisWorkflow::StructuralFea,
        AnalysisWorkflow::Multibody,
        AnalysisWorkflow::CfdFluids,
        AnalysisWorkflow::Thermal,
        AnalysisWorkflow::Acoustics,
        AnalysisWorkflow::Electromagnetics,
        AnalysisWorkflow::Chemistry,
        AnalysisWorkflow::Controls,
        AnalysisWorkflow::AdditiveWelding,
        AnalysisWorkflow::FatigueLife,
        AnalysisWorkflow::Rom,
        AnalysisWorkflow::Vehicle,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            AnalysisWorkflow::TopologyOpt => "Topology optimization",
            AnalysisWorkflow::StructuralFea => "Structural & FEA",
            AnalysisWorkflow::Multibody => "Multibody, mechanisms & driveline",
            AnalysisWorkflow::CfdFluids => "Fluid dynamics & CFD",
            AnalysisWorkflow::Thermal => "Thermal & heat transfer",
            AnalysisWorkflow::Acoustics => "Acoustics & vibroacoustics",
            AnalysisWorkflow::Electromagnetics => "Electromagnetics, circuits & drives",
            AnalysisWorkflow::Chemistry => "Chemistry & electrochemistry",
            AnalysisWorkflow::Controls => "Controls, PLC & co-simulation",
            AnalysisWorkflow::AdditiveWelding => "Additive manufacturing & welding",
            AnalysisWorkflow::FatigueLife => "Fatigue & durability",
            AnalysisWorkflow::Rom => "Reduced-order models (ROM)",
            AnalysisWorkflow::Vehicle => "Vehicle · Chrono::Vehicle",
        }
    }

    /// Small, single-role dedicated workflows list their components directly instead of adding an
    /// extra `CompType` sub-folder level.
    fn is_flat(self) -> bool {
        matches!(
            self,
            AnalysisWorkflow::TopologyOpt
                | AnalysisWorkflow::AdditiveWelding
                | AnalysisWorkflow::FatigueLife
                | AnalysisWorkflow::Rom
        )
    }
}

pub(super) fn analysis_module(d: &CompDef) -> Option<AnalysisModule> {
    let k = d.kind;
    if omp::topopt::comps::is_topopt_comp(k) || k == omp::pde::rf_topopt_comps::TOPOPT_SIMP_2D {
        Some(AnalysisModule::TopologyOpt)
    } else if omp::am::is_am(k) {
        Some(AnalysisModule::AdditiveWelding)
    } else if omp::life::is_life(k) {
        Some(AnalysisModule::FatigueLife)
    } else if omp::rom::couple::is_rom_coupled(k) || k == "ctl_rom" {
        Some(AnalysisModule::Rom)
    } else if omp::rf::comps::is_rf(k) || k == omp::pde::rf_topopt_comps::RF_WAVEGUIDE_2D {
        Some(AnalysisModule::RfMicrowave)
    } else if omp::pde::field2d::is_pde(k)
        || omp::pde::solid::model::is_solid(k)
        || omp::pde::vibroacoustic_cavity::is_cavity(k)
    {
        Some(AnalysisModule::ContinuumPde)
    } else {
        None
    }
}

pub(super) fn analysis_workflow(d: &CompDef) -> AnalysisWorkflow {
    let k = d.kind;
    if omp::topopt::comps::is_topopt_comp(k) || k == omp::pde::rf_topopt_comps::TOPOPT_SIMP_2D {
        return AnalysisWorkflow::TopologyOpt;
    }
    if omp::am::is_am(k) {
        return AnalysisWorkflow::AdditiveWelding;
    }
    if omp::life::is_life(k) {
        return AnalysisWorkflow::FatigueLife;
    }
    if omp::rom::couple::is_rom_coupled(k) || k == "ctl_rom" {
        return AnalysisWorkflow::Rom;
    }
    if d.cat == Cat::Vehicle {
        return AnalysisWorkflow::Vehicle;
    }
    if omp::wbm_link::is_wbm(k)
        || omp::wbm_link::is_acoustic(k)
        || omp::acoustics1d::is_acoustics1d(k)
        || omp::pde::vibroacoustic_cavity::is_cavity(k)
    {
        return AnalysisWorkflow::Acoustics;
    }
    if omp::electrochem::comps::is_echem(k) || d.is_family("chem") {
        return AnalysisWorkflow::Chemistry;
    }
    if omp::cfd::is_cfd(k)
        || omp::sph::is_sph(k)
        || omp::pde::fvm::model::is_fvm(k)
        || omp::pde::fvm::twofluid_model::is_twofluid(k)
        || omp::hydro::is_hydro(k)
        || k == "hydro_added_mass"
        || omp::hyd::is_hyd(k)
        || omp::gas::is_gas(k)
        || omp::refrig::is_refrig(k)
    {
        return AnalysisWorkflow::CfdFluids;
    }
    if omp::thermal_net::is_thermal(k)
        || omp::delphi_dc::is_delphi(k)
        || omp::radiation::is_s2s(k)
        || omp::mhd::comps::is_mhd(k)
        || matches!(k, "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source")
    {
        return AnalysisWorkflow::Thermal;
    }
    if omp::mag::is_magnetic(k)
        || omp::rf::comps::is_rf(k)
        || k == omp::pde::rf_topopt_comps::RF_WAVEGUIDE_2D
        || d.is_family("circuit")
        || matches!(k, "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region")
    {
        return AnalysisWorkflow::Electromagnetics;
    }
    if omp::control::is_control(k) || omp::plc::is_plc(k) {
        return AnalysisWorkflow::Controls;
    }
    if omp::pde::solid::model::is_solid(k)
        || omp::pde::field2d::is_pde(k)
        || omp::soft::cavity_link::is_soft(k)
        || omp::mpm::is_mpm(k)
        || k == omp::vbd::VBD_BODY
        || matches!(
            k,
            "fe_line"
                | "fe_shell"
                | "fe_solid"
                | "fe_rbe2"
                | "fe_rbe3"
                | "fe_cyclic_tie"
                | "fe_body_load"
                | "fe_elastic_support"
                | "node_face_tie"
                | "slope_clamp"
                | "bolt_pretension"
                | "beam_sleeve"
                | "beam_stress"
                | "peri_solid"
                | "fixed_support"
                | "prescribed_motion"
                | "force"
                | "pressure"
        )
    {
        return AnalysisWorkflow::StructuralFea;
    }
    AnalysisWorkflow::Multibody
}

pub(super) fn comp_type(d: &CompDef) -> CompType {
    let k = d.kind;
    if omp::control::is_control(k) {
        return CompType::Control;
    }
    if k.contains("probe")
        || k.ends_with("_mic")
        || k.contains("sensor")
        || k.contains("meter")
        || k.contains("scope")
        || k.ends_with("_metrics")
    {
        return CompType::Sensor;
    }
    match d.cat {
        Cat::Analysis => return CompType::Analysis,
        Cat::Boundary => return CompType::Boundary,
        Cat::Connection => return CompType::Connection,
        Cat::Rigid | Cat::Flexible => return CompType::Body,
        _ => {}
    }
    if k.ends_with("_bc")
        || k.contains("ambient")
        || k.contains("inlet")
        || k.contains("outlet")
        || k.ends_with("ground")
        || k.contains("support")
    {
        CompType::Boundary
    } else if k.contains("source") || k.contains("supply") {
        CompType::Source
    } else if k.contains("setup") || k.contains("study") || k.ends_with("_domain") {
        CompType::Analysis
    } else if k.contains("joint") || k.ends_with("_link") || k.contains("coupl") {
        CompType::Connection
    } else {
        CompType::Device
    }
}

/// A library component with the data the filters and the tree need, computed once.
pub(super) struct Entry {
    pub(super) def: &'static CompDef,
    pub(super) phys: Vec<Physics>,
    pub(super) ty: CompType,
    pub(super) workflow: AnalysisWorkflow,
    pub(super) module: Option<AnalysisModule>,
    /// lower-case display name and kind for relevance-ranked search
    pub(super) name_lo: String,
    pub(super) kind_lo: String,
    /// lower-case text the search looks into: name, kind, physics library, description, workflow and module
    pub(super) hay: String,
}

/// Relevance score for a component library search query (`0` = no match).
/// Ranks exact/prefix name matches and kind matches strictly ahead of description-only matches.
pub(super) fn search_score(e: &Entry, query_lo: &str, words: &[&str]) -> u32 {
    if query_lo.is_empty() {
        return 1;
    }
    if e.name_lo == query_lo {
        100
    } else if e.name_lo.starts_with(query_lo) {
        80
    } else if !words.is_empty() && words.iter().all(|w| e.name_lo.contains(w)) {
        60
    } else if e.kind_lo.contains(query_lo) || (!words.is_empty() && words.iter().all(|w| e.kind_lo.contains(w))) {
        50
    } else if e.hay.contains(query_lo) || (!words.is_empty() && words.iter().all(|w| e.hay.contains(w))) {
        10
    } else {
        0
    }
}

/// All library components, sorted by name.
pub(super) fn index() -> &'static [Entry] {
    static IDX: OnceLock<Vec<Entry>> = OnceLock::new();
    IDX.get_or_init(|| {
        let mut v: Vec<Entry> = library::library()
            .iter()
            .map(|d| {
                let wf = analysis_workflow(d);
                let module = analysis_module(d);
                let mod_name = module.map(AnalysisModule::name).unwrap_or("");
                let name_lo = d.name.to_lowercase();
                let kind_lo = d.kind.to_lowercase();
                Entry {
                    def: d,
                    phys: d.physics(),
                    ty: comp_type(d),
                    workflow: wf,
                    module,
                    hay: format!(
                        "{} {} {} {} {} {}",
                        name_lo,
                        kind_lo,
                        d.physics_ref(),
                        d.description,
                        wf.name(),
                        mod_name
                    )
                    .to_lowercase(),
                    name_lo,
                    kind_lo,
                }
            })
            .collect();
        v.sort_by_key(|e| e.name_lo.clone());
        v
    })
}

fn lib_chip(
    ui: &mut egui::Ui,
    selected: bool,
    icon: Option<icons::Icon>,
    text: &str,
    fg_override: Option<egui::Color32>,
) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    let fg = if selected {
        theme::tree_sel_fg(dark)
    } else {
        fg_override.unwrap_or_else(|| theme::ink_primary(dark))
    };
    let font = if selected { theme::font_medium(11.5) } else { egui::FontId::proportional(11.5) };
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font, fg);
    let iw = if icon.is_some() { 15.0 } else { 0.0 };
    let size = egui::vec2(galley.size().x + iw + 12.0, (theme::ctl_h() - 2.0).max(20.0));
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let (fill, stroke) = if selected {
        (theme::sel_bg(dark), egui::Stroke::new(1.0, theme::sel_line(dark)))
    } else if resp.hovered() {
        (theme::hover_fill(dark), egui::Stroke::new(1.0, theme::border_strong(dark)))
    } else {
        (theme::panel_fill(dark), egui::Stroke::new(1.0, theme::border_default(dark)))
    };
    ui.painter().rect(rect, theme::r_sm() as f32, fill, stroke, egui::StrokeKind::Inside);
    let mut x = rect.left() + 6.0;
    if let Some(ic) = icon {
        let ir = egui::Rect::from_center_size(egui::pos2(x + 6.0, rect.center().y), egui::vec2(12.0, 12.0));
        icons::paint(ui.painter(), ir, ic, fg);
        x += iw;
    }
    ui.painter().galley(egui::pos2(x, rect.center().y - galley.size().y * 0.5), galley, fg);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Tree organization mode of the Component Library sidebar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum TreeMode {
    #[default]
    Physics,
    Dimension,
    Workflow,
}

impl TreeMode {
    const ALL: [TreeMode; 3] = [TreeMode::Physics, TreeMode::Dimension, TreeMode::Workflow];

    fn label(self) -> &'static str {
        match self {
            TreeMode::Physics => "Physics",
            TreeMode::Dimension => "Dimension",
            TreeMode::Workflow => "Workflow",
        }
    }

    fn tooltip(self) -> &'static str {
        match self {
            TreeMode::Physics => {
                "Organize the tree by physics domain, then component role; filter chips select dimension."
            }
            TreeMode::Dimension => {
                "Organize the tree by model dimension (0D–3D), then component role; filter chips select physics."
            }
            TreeMode::Workflow => {
                "Organize the tree by analysis workflow type (Topology Optimization, Structural & FEA, Multibody, CFD, Thermal, ...); filter chips select dimension and physics."
            }
        }
    }
}

/// Arrangement of the sidebar (kept in the egui memory, not saved).
#[derive(Clone, Copy, Default)]
struct LibState {
    mode: TreeMode,
    /// dimension filter (bit i set: `Dim::ALL[i]` shown; 0: all)
    dims: u8,
}

impl OmpApp {
    /// Collapsible "CMOS Standard Cells" palette in the Component Library sidebar (shown when
    /// Electrical or All physics is selected).
    fn stdcells_library_section(
        ui: &mut egui::Ui,
        doc: &mut Doc,
        filter: &str,
        dims: u8,
        phys: &BTreeSet<Physics>,
        auto_expand: bool,
    ) {
        if dims != 0 && dims & (1u8 << 0) == 0 {
            return;
        }
        if !phys.is_empty() && !phys.contains(&Physics::Electric) {
            return;
        }
        let entries: Vec<(&'static str, &'static str, &'static str)> = omp::circuit::stdcells::STDCELL_NAMES
            .iter()
            .copied()
            .map(|name| {
                let (label, summary) = Self::stdcell_meta(name);
                (name, label, summary)
            })
            .filter(|(name, label, summary)| {
                filter.is_empty()
                    || name.contains(filter)
                    || label.to_lowercase().contains(filter)
                    || summary.to_lowercase().contains(filter)
                    || "cmos standard cells stdcell".contains(filter)
            })
            .collect();
        if entries.is_empty() {
            return;
        }
        let accent = super::theme::subassembly(ui.visuals().dark_mode);
        egui::CollapsingHeader::new(RichText::new(format!("CMOS standard cells ({})", entries.len())).strong().color(accent))
            .id_salt("lib_cmos_stdcells")
            .default_open(auto_expand)
            .open(auto_expand.then_some(true))
            .show(ui, |ui| {
                for (name, label, summary) in entries {
                    let tip = format!("{label} ({name})\n{summary}\n\nDrag onto the map, or click to place a CMOS standard-cell instance on the model map.");
                    let dnd_id = ui.make_persistent_id(("lib_dnd_stdcell", name));
                    let title_dnd = ui.dnd_drag_source(dnd_id, super::canvas::StdCellDrag(name), |ui| {
                        ui.selectable_label(false, (icons::atom(icons::physics(Physics::Electric)), label))
                    });
                    let title_clicked = title_dnd.inner.clicked();
                    title_dnd.response.on_hover_text(&tip);
                    let desc_clicked = ui
                        .horizontal(|ui| {
                            ui.add_space(20.0);
                            ui.add(egui::Label::new(RichText::new(summary).small().weak()).wrap().sense(egui::Sense::click())).on_hover_text(&tip).clicked()
                        })
                        .inner;
                    if title_clicked || desc_clicked {
                        Self::place_stdcell(doc, name);
                    }
                }
            });
    }

    /// Dedicated top-level section surfacing standalone / specialized analysis modules
    /// (Topology Optimization, Additive Manufacturing & Welding, Fatigue & Durability, ROM,
    /// Continuum PDE / Fracture) in Physics and Dimension tree modes.
    fn analysis_modules_section(ui: &mut egui::Ui, doc: &mut Doc, items: &[&Entry], auto_expand: bool, dark: bool) {
        let mod_items: Vec<&Entry> = items.iter().filter(|e| e.module.is_some()).copied().collect();
        if mod_items.is_empty() {
            return;
        }
        let accent = theme::accent(dark);
        egui::CollapsingHeader::new(
            RichText::new(format!("Analysis modules ({})", mod_items.len())).strong().color(accent),
        )
        .id_salt("lib_analysis_modules")
        .default_open(true)
        .open(auto_expand.then_some(true))
        .show(ui, |ui| {
            for module in AnalysisModule::ALL {
                let sub: Vec<&Entry> = mod_items.iter().filter(|e| e.module == Some(module)).copied().collect();
                if sub.is_empty() {
                    continue;
                }
                let title = if module == AnalysisModule::TopologyOpt {
                    RichText::new(format!("{} ({})", module.name(), sub.len())).strong().color(accent)
                } else {
                    RichText::new(format!("{} ({})", module.name(), sub.len())).strong()
                };
                egui::CollapsingHeader::new(title)
                    .id_salt(format!("lib_mod_{module:?}"))
                    .default_open(auto_expand)
                    .open(auto_expand.then_some(true))
                    .show(ui, |ui| {
                        let branch = format!("mod_{module:?}");
                        for e in sub {
                            Self::library_item(ui, doc, &branch, e.def);
                        }
                    });
            }
        });
    }

    /// One draggable / clickable library entry.
    /// `branch` distinguishes components that appear under multiple open physics, dimension,
    /// workflow or module groups (especially when search or filters expand every branch) so their
    /// drag-source IDs never collide.
    fn library_item(ui: &mut egui::Ui, doc: &mut Doc, branch: &str, d: &'static CompDef) {
        let dark = ui.visuals().dark_mode;
        let sel = doc.canvas.placing == Some(d.kind);
        let icon_col = theme::category_color(theme::component_category(d), dark);
        let dnd_id = ui.make_persistent_id(("lib_dnd", branch, d.kind));
        let dnd = ui.dnd_drag_source(dnd_id, d.kind, |ui| {
            let h = theme::row_h();
            let w = ui.available_width();
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::click());
            if sel {
                ui.painter().rect(
                    rect,
                    theme::r_sm() as f32,
                    theme::sel_bg(dark),
                    egui::Stroke::new(1.0, theme::sel_line(dark)),
                    egui::StrokeKind::Inside,
                );
            } else if resp.hovered() {
                ui.painter().rect_filled(rect, theme::r_sm() as f32, theme::hover_fill(dark));
            }
            let ic_rect = egui::Rect::from_center_size(
                egui::pos2(rect.left() + 11.0, rect.center().y),
                egui::vec2(14.0, 14.0),
            );
            icons::paint(ui.painter(), ic_rect, icons::kind(d.kind), icon_col);
            let fg = if sel { theme::tree_sel_fg(dark) } else { theme::ink_primary(dark) };
            let text_x = rect.left() + 23.0;
            let mut job = egui::text::LayoutJob::simple_singleline(
                d.name.to_owned(),
                if sel { theme::font_medium(theme::body_size()) } else { egui::FontId::proportional(theme::body_size()) },
                fg,
            );
            job.wrap = egui::text::TextWrapping::truncate_at_width((rect.right() - text_x - 4.0).max(24.0));
            let galley = ui.painter().layout_job(job);
            ui.painter().galley(egui::pos2(text_x, rect.center().y - galley.size().y * 0.5), galley, fg);
            resp
        });
        let clicked = dnd.inner.clicked();
        let mut doms: Vec<&'static str> = Vec::new();
        for it in &d.interfaces {
            let s = super::canvas::short_domain_name(it.domain);
            if !doms.contains(&s) {
                doms.push(s);
            }
        }
        let iface_summary = if doms.is_empty() {
            String::new()
        } else {
            format!("\nInterfaces: {}", doms.join(", "))
        };
        dnd.response.on_hover_text(format!(
            "{}\n\n{}{iface_summary}\n\nDrag onto the map, or click and then click on the map to place.",
            d.description,
            d.physics_ref()
        ));
        if clicked {
            doc.canvas.placing = if sel { None } else { Some(d.kind) };
            doc.canvas.placing_sub = None;
            doc.view = View::Map;
            if doc.model_sub == super::ribbon::ModelSubView::View3d {
                doc.model_sub = if doc.has_geometry() {
                    super::ribbon::ModelSubView::Split
                } else {
                    super::ribbon::ModelSubView::Map
                };
            }
        }
    }

    /// The components of one tree node, grouped by component type (alphabetical inside a group).
    fn library_types(ui: &mut egui::Ui, doc: &mut Doc, node: &str, items: &[&Entry], auto_expand: bool) {
        for ty in CompType::ALL {
            let sub: Vec<&&Entry> = items.iter().filter(|e| e.ty == ty).collect();
            if sub.is_empty() {
                continue;
            }
            egui::CollapsingHeader::new(RichText::new(format!("{} ({})", ty.name(), sub.len())).strong())
                .id_salt(format!("lct_{node}_{ty:?}"))
                .default_open(auto_expand)
                .open(auto_expand.then_some(true))
                .show(ui, |ui| {
                    for e in sub {
                        Self::library_item(ui, doc, node, e.def);
                    }
                });
        }
    }

    /// Vehicle sub-groups (`Vehicles`, `Subsystems (templates)`, `Terrain & drivers`, `Vehicle analyses`).
    fn vehicle_subgroups(ui: &mut egui::Ui, doc: &mut Doc, branch_prefix: &str, veh: &[&Entry], auto_expand: bool) {
        for g in ["Vehicles", "Subsystems (templates)", "Terrain & drivers", "Vehicle analyses"] {
            let sub: Vec<&&Entry> = veh.iter().filter(|e| omp::vehicle::group(e.def.kind) == g).collect();
            if sub.is_empty() {
                continue;
            }
            let branch = format!("{branch_prefix}_{g}");
            egui::CollapsingHeader::new(RichText::new(format!("{g} ({})", sub.len())).strong())
                .id_salt(format!("vehg_{branch_prefix}_{g}"))
                .default_open(auto_expand || g == "Vehicles")
                .open(auto_expand.then_some(true))
                .show(ui, |ui| {
                    for e in sub {
                        Self::library_item(ui, doc, &branch, e.def);
                    }
                });
        }
    }

    /// Dimension filter chip row (`All`, `0D`, `1D`, `2D`, `3D`).
    fn dim_filter_chips(ui: &mut egui::Ui, idx: &[Entry], dims: &mut u8, dark: bool) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            if lib_chip(ui, *dims == 0, None, "All", None)
                .on_hover_text("Show components of every dimension")
                .clicked()
            {
                *dims = 0;
            }
            for (i, dim) in Dim::ALL.into_iter().enumerate() {
                let bit = 1u8 << i;
                let on = *dims & bit != 0;
                let n = idx.iter().filter(|e| e.def.in_dim(dim)).count();
                let col = theme::dim_color(dim, dark);
                if lib_chip(ui, on, None, dim.short(), Some(col))
                    .on_hover_text(format!(
                        "{}: {n} components; click to toggle (several dimensions can be combined)",
                        dim.name()
                    ))
                    .clicked()
                {
                    *dims ^= bit;
                }
            }
        });
    }

    /// Physics filter chip row (`All`, `Acou`, `LBM`, `Chem`, `Elec`, `Flu`, `Mag`, `Mech`, `Ther`).
    fn physics_filter_chips(ui: &mut egui::Ui, idx: &[Entry], lib_physics: &mut BTreeSet<Physics>) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            if lib_chip(ui, lib_physics.is_empty(), None, "All", None)
                .on_hover_text("Show components of every physics type")
                .clicked()
            {
                lib_physics.clear();
            }
            for ph in Physics::ALL {
                let on = lib_physics.contains(&ph);
                let n = idx.iter().filter(|e| e.phys.contains(&ph)).count();
                if lib_chip(ui, on, Some(icons::physics(ph)), ph.short(), None)
                    .on_hover_text(format!(
                        "{}: {n} components; click to toggle (several types can be combined)",
                        ph.name()
                    ))
                    .clicked()
                {
                    if on {
                        lib_physics.remove(&ph);
                    } else {
                        lib_physics.insert(ph);
                    }
                }
            }
        });
    }

    pub(super) fn library_panel(
        ui: &mut egui::Ui,
        doc: &mut Doc,
        lib_filter: &mut String,
        lib_physics: &mut BTreeSet<Physics>,
        lib_open: &mut bool,
    ) {
        let dark = ui.visuals().dark_mode;
        let state_id = egui::Id::unique("comp_library_state");
        let mut st: LibState = ui.data(|d| d.get_temp(state_id)).unwrap_or_default();
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label(theme::semibold("Component library").size(13.0).color(theme::ink_primary(dark)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 12.0)).frame_when_inactive(false))
                    .on_hover_text("Close component library")
                    .clicked()
                {
                    *lib_open = false;
                }
            });
        });
        let idx = index();
        let f_pre = lib_filter.trim().to_lowercase();
        let pre_words: Vec<&str> = f_pre.split_whitespace().collect();
        let active_phys: BTreeSet<Physics> = match st.mode {
            TreeMode::Dimension | TreeMode::Workflow => lib_physics.clone(),
            TreeMode::Physics => BTreeSet::new(),
        };
        let active_dims = match st.mode {
            TreeMode::Physics | TreeMode::Workflow => st.dims,
            TreeMode::Dimension => 0,
        };
        let pre_matches = |e: &Entry| {
            (active_dims == 0
                || Dim::ALL.iter().enumerate().any(|(i, d)| active_dims & (1u8 << i) != 0 && e.def.in_dim(*d)))
                && (active_phys.is_empty() || e.phys.iter().any(|p| active_phys.contains(p)))
                && (f_pre.is_empty() || search_score(e, &f_pre, &pre_words) > 0)
        };
        let filtering_pre = !f_pre.is_empty() || active_dims != 0 || !active_phys.is_empty();
        let match_label = filtering_pre.then(|| {
            let n = idx.iter().filter(|e| pre_matches(e)).count();
            format!("{n}")
        });
        let search_id = egui::Id::unique("comp_lib_search");
        let search_focused = ui.memory(|m| m.has_focus(search_id));
        viewkit::search_box(
            ui,
            search_id,
            lib_filter,
            "Search components…",
            match_label.as_deref(),
        );
        if search_focused
            && !lib_filter.trim().is_empty()
            && ui.input(|i| i.key_pressed(egui::Key::Enter))
        {
            let f_now = lib_filter.trim().to_lowercase();
            let words_now: Vec<&str> = f_now.split_whitespace().collect();
            let mut ranked: Vec<(u32, &Entry)> = idx
                .iter()
                .filter(|e| {
                    (active_dims == 0
                        || Dim::ALL.iter().enumerate().any(|(i, d)| active_dims & (1u8 << i) != 0 && e.def.in_dim(*d)))
                        && (active_phys.is_empty() || e.phys.iter().any(|p| active_phys.contains(p)))
                })
                .filter_map(|e| {
                    let s = search_score(e, &f_now, &words_now);
                    (s > 0).then_some((s, e))
                })
                .collect();
            ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name_lo.cmp(&b.1.name_lo)));
            if let Some((_, top)) = ranked.first() {
                doc.canvas.placing = Some(top.def.kind);
                doc.canvas.placing_sub = None;
                doc.view = View::Map;
                if doc.model_sub == super::ribbon::ModelSubView::View3d {
                    doc.model_sub = if doc.has_geometry() {
                        super::ribbon::ModelSubView::Split
                    } else {
                        super::ribbon::ModelSubView::Map
                    };
                }
            }
        }
        // 3-way segmented tree organization selector: Physics | Dimension | Workflow
        egui::Frame::new()
            .fill(theme::well_fill(dark))
            .stroke(egui::Stroke::new(1.0, theme::border_subtle(dark)))
            .corner_radius(theme::r_sm())
            .inner_margin(egui::Margin::same(2))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let seg_w = ((ui.available_width() - 4.0) / TreeMode::ALL.len() as f32).max(52.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for mode in TreeMode::ALL {
                        let on = st.mode == mode;
                        let (r, resp) = ui.allocate_exact_size(
                            egui::vec2(seg_w, (theme::ctl_h() - 4.0).max(19.0)),
                            egui::Sense::click(),
                        );
                        if on {
                            ui.painter().rect(
                                r,
                                theme::r_sm() as f32,
                                theme::panel_fill(dark),
                                egui::Stroke::new(1.0, theme::border_default(dark)),
                                egui::StrokeKind::Inside,
                            );
                        } else if resp.hovered() {
                            ui.painter().rect_filled(r, theme::r_sm() as f32, theme::hover_fill(dark));
                        }
                        let fg = if on { theme::ink_primary(dark) } else { theme::ink_muted(dark) };
                        let font = if on { theme::font_medium(11.5) } else { egui::FontId::proportional(11.5) };
                        ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, mode.label(), font, fg);
                        if resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(mode.tooltip()).clicked() {
                            st.mode = mode;
                        }
                    }
                });
            });
        let mode = st.mode;
        // Filter chips (several can be on, none = all)
        match mode {
            TreeMode::Physics => Self::dim_filter_chips(ui, idx, &mut st.dims, dark),
            TreeMode::Dimension => Self::physics_filter_chips(ui, idx, lib_physics),
            TreeMode::Workflow => {
                Self::dim_filter_chips(ui, idx, &mut st.dims, dark);
                Self::physics_filter_chips(ui, idx, lib_physics);
            }
        }
        let sep_r = ui.available_rect_before_wrap();
        ui.painter().hline(sep_r.x_range(), sep_r.top() + 2.0, egui::Stroke::new(1.0, theme::border_subtle(dark)));
        ui.add_space(5.0);
        let f = lib_filter.trim().to_lowercase();
        let words: Vec<&str> = f.split_whitespace().collect();
        let phys: BTreeSet<Physics> = match mode {
            TreeMode::Dimension | TreeMode::Workflow => lib_physics.clone(),
            TreeMode::Physics => BTreeSet::new(),
        };
        let dims = match mode {
            TreeMode::Physics | TreeMode::Workflow => st.dims,
            TreeMode::Dimension => 0,
        };
        let matches = |e: &Entry| {
            (dims == 0 || Dim::ALL.iter().enumerate().any(|(i, d)| dims & (1u8 << i) != 0 && e.def.in_dim(*d)))
                && (phys.is_empty() || e.phys.iter().any(|p| phys.contains(p)))
                && (f.is_empty() || search_score(e, &f, &words) > 0)
        };
        let filtering = !f.is_empty() || dims != 0 || !phys.is_empty();
        // Auto-expand matching levels once when a search/filter changes, then allow manual collapsing.
        let last_filter_id = egui::Id::unique("comp_library_last_filter");
        let filter_key = (mode, f.clone(), dims, phys.clone());
        let prev_key: Option<(TreeMode, String, u8, BTreeSet<Physics>)> = ui.data(|d| d.get_temp(last_filter_id));
        let filter_changed = prev_key.as_ref() != Some(&filter_key);
        if filter_changed {
            ui.data_mut(|d| d.insert_temp(last_filter_id, filter_key));
        }
        let auto_expand = filtering && filter_changed;
        egui::ScrollArea::vertical().id_salt("lib").show(ui, |ui| {
            let total_matches = idx.iter().filter(|e| matches(e)).count();
            if !f.is_empty() {
                let mut ranked: Vec<(u32, &Entry)> = idx
                    .iter()
                    .filter(|e| matches(e))
                    .map(|e| (search_score(e, &f, &words), e))
                    .collect();
                ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name_lo.cmp(&b.1.name_lo)));
                if !ranked.is_empty() {
                    let accent = theme::accent(dark);
                    egui::CollapsingHeader::new(
                        RichText::new(format!("Search results ({})", ranked.len())).strong().color(accent),
                    )
                    .id_salt("lib_search_ranked")
                    .default_open(true)
                    .open(auto_expand.then_some(true))
                    .show(ui, |ui| {
                        for (_, e) in &ranked {
                            Self::library_item(ui, doc, "search_ranked", e.def);
                        }
                    });
                }
            }
            subasm::library_section(ui, doc, &f, auto_expand);
            Self::stdcells_library_section(ui, doc, &f, dims, &phys, auto_expand);
            if total_matches == 0 && filtering {
                viewkit::empty_state(
                    ui,
                    ic::SEARCH,
                    "No matching components",
                    "Try a different search term or clear the active dimension and physics filters.",
                );
            }
            match mode {
                TreeMode::Workflow => {
                    let all_items: Vec<&Entry> = idx.iter().filter(|e| matches(e)).collect();
                    let accent = theme::accent(dark);
                    for wf in AnalysisWorkflow::ALL {
                        let of_wf: Vec<&Entry> = all_items.iter().filter(|e| e.workflow == wf).copied().collect();
                        if of_wf.is_empty() {
                            continue;
                        }
                        if wf == AnalysisWorkflow::Vehicle {
                            let vcol = theme::domain_color(Domain::Vehicle, dark);
                            egui::CollapsingHeader::new(
                                RichText::new(format!("{} ({})", wf.name(), of_wf.len())).strong().color(vcol),
                            )
                            .id_salt("wf_Vehicle")
                            .default_open(auto_expand)
                            .open(auto_expand.then_some(true))
                            .show(ui, |ui| Self::vehicle_subgroups(ui, doc, "wf_veh", &of_wf, auto_expand));
                        } else {
                            let title = if wf == AnalysisWorkflow::TopologyOpt {
                                RichText::new(format!("{} ({})", wf.name(), of_wf.len())).strong().color(accent)
                            } else {
                                RichText::new(format!("{} ({})", wf.name(), of_wf.len())).strong()
                            };
                            let default_open = wf == AnalysisWorkflow::TopologyOpt || auto_expand;
                            egui::CollapsingHeader::new(title)
                                .id_salt(format!("wf_{wf:?}"))
                                .default_open(default_open)
                                .open(auto_expand.then_some(true))
                                .show(ui, |ui| {
                                    let branch = format!("wf_{wf:?}");
                                    if wf.is_flat() {
                                        for e in &of_wf {
                                            Self::library_item(ui, doc, &branch, e.def);
                                        }
                                    } else {
                                        Self::library_types(ui, doc, &branch, &of_wf, auto_expand);
                                    }
                                });
                        }
                    }
                }
                TreeMode::Dimension | TreeMode::Physics => {
                    let items: Vec<&Entry> = idx.iter().filter(|e| e.def.cat != Cat::Vehicle && matches(e)).collect();
                    Self::analysis_modules_section(ui, doc, &items, auto_expand, dark);
                    if mode == TreeMode::Dimension {
                        for dim in Dim::ALL {
                            let of_dim: Vec<&Entry> = items.iter().filter(|e| e.def.in_dim(dim)).copied().collect();
                            if of_dim.is_empty() {
                                continue;
                            }
                            let col = theme::dim_color(dim, dark);
                            egui::CollapsingHeader::new(RichText::new(dim.name()).color(col).strong())
                                .id_salt(format!("dim_{}", dim.short()))
                                .default_open(dim == Dim::D3 || auto_expand)
                                .open(auto_expand.then_some(true))
                                .show(ui, |ui| Self::library_types(ui, doc, dim.short(), &of_dim, auto_expand));
                        }
                    } else {
                        for ph in Physics::ALL {
                            let of_ph: Vec<&Entry> = items.iter().filter(|e| e.phys.contains(&ph)).copied().collect();
                            if of_ph.is_empty() {
                                continue;
                            }
                            egui::CollapsingHeader::new(
                                RichText::new(format!("{} ({})", ph.name(), of_ph.len())).strong(),
                            )
                            .id_salt(format!("phys_{ph:?}"))
                            .default_open(ph == Physics::Mechanics || auto_expand)
                            .open(auto_expand.then_some(true))
                            .show(ui, |ui| Self::library_types(ui, doc, &format!("{ph:?}"), &of_ph, auto_expand));
                        }
                    }
                    // vehicle analysis: its own group (vehicles, subsystem templates, terrain / drivers, analyses)
                    let veh: Vec<&Entry> = idx.iter().filter(|e| e.def.cat == Cat::Vehicle && matches(e)).collect();
                    if !veh.is_empty() {
                        let vcol = theme::domain_color(Domain::Vehicle, dark);
                        let vid = ui.make_persistent_id("veh_group_open");
                        let mut vopen = ui.data(|d| d.get_temp::<bool>(vid)).unwrap_or(false);
                        if auto_expand {
                            vopen = true;
                            ui.data_mut(|d| d.insert_temp(vid, true));
                        }
                        let head = (
                            icons::atom_colored(if vopen { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT }, 12.0, vcol),
                            icons::atom_colored(ic::VEHICLE, 16.0, vcol),
                            RichText::new("Vehicle · Chrono::Vehicle").color(vcol).strong(),
                        );
                        if ui.add(egui::Button::new(head).frame_when_inactive(false)).clicked() {
                            vopen = !vopen;
                            ui.data_mut(|d| d.insert_temp(vid, vopen));
                        }
                        if vopen {
                            ui.indent("veh_group_body", |ui| {
                                Self::vehicle_subgroups(ui, doc, "veh", &veh, auto_expand);
                            });
                        }
                    }
                }
            }
        });
        ui.data_mut(|d| d.insert_temp(state_id, st));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ty(kind: &str) -> CompType {
        comp_type(library::def(kind).unwrap_or_else(|| panic!("library has no kind `{kind}`")))
    }

    fn wf(kind: &str) -> AnalysisWorkflow {
        analysis_workflow(library::def(kind).unwrap_or_else(|| panic!("library has no kind `{kind}`")))
    }

    fn module(kind: &str) -> Option<AnalysisModule> {
        analysis_module(library::def(kind).unwrap_or_else(|| panic!("library has no kind `{kind}`")))
    }

    #[test]
    fn group_names_and_order() {
        let names: Vec<&str> = CompType::ALL.iter().map(|t| t.name()).collect();
        assert_eq!(
            names,
            [
                "Bodies",
                "Elements & devices",
                "Connections",
                "Sources",
                "Boundary conditions & loads",
                "Controllers",
                "Probes & sensors",
                "Analysis & setup"
            ]
        );
    }

    #[test]
    fn bodies_and_connections_follow_the_library_category() {
        assert_eq!(ty("body"), CompType::Body);
        assert_eq!(ty("revolute"), CompType::Connection);
        assert_eq!(ty("tsda"), CompType::Connection);
    }

    #[test]
    fn boundary_conditions_and_loads() {
        assert_eq!(ty("ground"), CompType::Boundary);
        assert_eq!(ty("floor"), CompType::Boundary);
        assert_eq!(ty("force"), CompType::Boundary);
        // by the kind name in the physics domains
        assert_eq!(ty("el_ground"), CompType::Boundary);
        assert_eq!(ty("gas_ambient"), CompType::Boundary);
        assert_eq!(ty("cfd_inlet"), CompType::Boundary);
    }

    #[test]
    fn sources() {
        assert_eq!(ty("el_vsource"), CompType::Source);
        assert_eq!(ty("el_isource"), CompType::Source);
        assert_eq!(ty("th_heat_source"), CompType::Source);
        assert_eq!(ty("gas_source"), CompType::Source);
    }

    #[test]
    fn probes_and_sensors() {
        assert_eq!(ty("el_voltmeter"), CompType::Sensor);
        assert_eq!(ty("cfd_probe"), CompType::Sensor);
    }

    #[test]
    fn controllers_and_analysis_setup() {
        assert_eq!(ty("ctl_pid"), CompType::Control);
        assert_eq!(ty("ctl_gain"), CompType::Control);
        assert_eq!(ty("cfd_domain"), CompType::Analysis);
    }

    #[test]
    fn plain_circuit_and_thermal_parts_are_devices() {
        assert_eq!(ty("el_resistor"), CompType::Device);
        assert_eq!(ty("th_conduction"), CompType::Device);
    }

    /// Whatever the category, a controller kind (`ctl_`) is a controller and a kind named as a probe or
    /// sensor is a sensor; the first rules win over the library category.
    #[test]
    fn name_rules_beat_the_category() {
        for d in library::library() {
            if omp::control::is_control(d.kind) {
                assert_eq!(comp_type(d), CompType::Control, "{}", d.kind);
            } else if d.kind.contains("probe")
                || d.kind.contains("sensor")
                || d.kind.contains("meter")
                || d.kind.contains("scope")
            {
                assert_eq!(comp_type(d), CompType::Sensor, "{}", d.kind);
            }
        }
    }

    #[test]
    fn every_library_kind_is_indexed_once_in_a_group() {
        let idx = index();
        assert_eq!(idx.len(), library::library().len());
        let mut seen = std::collections::BTreeSet::new();
        for e in idx {
            assert!(seen.insert(e.def.kind), "kind {} indexed twice", e.def.kind);
            assert!(CompType::ALL.contains(&e.ty), "{}: type {:?} is not shown in the tree", e.def.kind, e.ty);
            assert!(
                AnalysisWorkflow::ALL.contains(&e.workflow),
                "{}: workflow {:?} is not shown in the tree",
                e.def.kind,
                e.workflow
            );
            assert_eq!(e.ty, comp_type(e.def));
            assert_eq!(e.workflow, analysis_workflow(e.def));
            assert_eq!(e.module, analysis_module(e.def));
            assert!(
                e.hay.contains(e.def.kind) && e.hay == e.hay.to_lowercase(),
                "{}: the search text holds the lower-case kind",
                e.def.kind
            );
        }
        // every group of the tree has members
        for t in CompType::ALL {
            assert!(idx.iter().any(|e| e.ty == t), "no component of type {}", t.name());
        }
        for w in AnalysisWorkflow::ALL {
            assert!(idx.iter().any(|e| e.workflow == w), "no component in workflow {}", w.name());
        }
        for m in AnalysisModule::ALL {
            assert!(idx.iter().any(|e| e.module == Some(m)), "no component in module {}", m.name());
        }
    }

    #[test]
    fn dedicated_analysis_modules_and_workflows_cover_key_domains() {
        for k in [
            "topopt_simp_2d",
            "topopt_solid_adv",
            "topopt_fluid_cht",
            "topopt_implicit_housing",
            "topopt_ipm_motor",
            "topopt_wave",
        ] {
            assert_eq!(module(k), Some(AnalysisModule::TopologyOpt), "{k}");
            assert_eq!(wf(k), AnalysisWorkflow::TopologyOpt, "{k}");
        }
        assert_eq!(module("am_lpbf"), Some(AnalysisModule::AdditiveWelding));
        assert_eq!(wf("weld_process"), AnalysisWorkflow::AdditiveWelding);
        assert_eq!(module("ctl_life_fatigue"), Some(AnalysisModule::FatigueLife));
        assert_eq!(wf("ctl_life_fatigue"), AnalysisWorkflow::FatigueLife);
        assert_eq!(module("rom_thermal"), Some(AnalysisModule::Rom));
        assert_eq!(wf("ctl_rom"), AnalysisWorkflow::Rom);
        assert_eq!(module("pde_field_2d"), Some(AnalysisModule::ContinuumPde));
        assert_eq!(wf("fe_solid"), AnalysisWorkflow::StructuralFea);
        assert_eq!(wf("body"), AnalysisWorkflow::Multibody);
        assert_eq!(wf("cfd_domain"), AnalysisWorkflow::CfdFluids);
        assert_eq!(wf("th_conduction"), AnalysisWorkflow::Thermal);
        assert_eq!(wf("wbm_acoustics"), AnalysisWorkflow::Acoustics);
        assert_eq!(wf("el_resistor"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(module("rf_waveguide_2d"), Some(AnalysisModule::RfMicrowave));
        assert_eq!(module("rf_cavity_3d"), Some(AnalysisModule::RfMicrowave));
        assert_eq!(wf("rf_cavity_3d"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(wf("rf_fdtd_3d"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(wf("rf_em_2d"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(wf("rf_antenna"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(wf("rf_tline"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(wf("rf_microwave_heating"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(wf("rf_waveguide_2d"), AnalysisWorkflow::Electromagnetics);
        assert_eq!(wf("fe_cyclic_tie"), AnalysisWorkflow::StructuralFea);
        assert_eq!(wf("fe_body_load"), AnalysisWorkflow::StructuralFea);
        assert_eq!(wf("fe_elastic_support"), AnalysisWorkflow::StructuralFea);
        assert_eq!(wf("ctl_pid"), AnalysisWorkflow::Controls);
        assert_eq!(wf("vehicle_wheeled"), AnalysisWorkflow::Vehicle);
    }

    #[test]
    fn index_is_sorted_by_name() {
        let names: Vec<String> = index().iter().map(|e| e.def.name.to_lowercase()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
    }

    #[test]
    fn search_ranks_exact_and_prefix_names_before_description_matches() {
        let idx = index();
        for (q, want_kind) in [("resistor", "el_resistor"), ("thermal mass", "th_mass")] {
            let words: Vec<&str> = q.split_whitespace().collect();
            let mut ranked: Vec<(u32, &Entry)> = idx
                .iter()
                .filter_map(|e| {
                    let s = search_score(e, q, &words);
                    (s > 0).then_some((s, e))
                })
                .collect();
            ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name_lo.cmp(&b.1.name_lo)));
            assert_eq!(ranked.first().map(|(_, e)| e.def.kind), Some(want_kind), "query `{q}`");
            assert!(ranked[0].0 >= 80, "exact/prefix score for `{q}`");
        }
    }
}
