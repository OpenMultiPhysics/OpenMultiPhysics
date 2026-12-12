//! Component Library sidebar of the model map: search, a row of filter buttons and a tree.
//!
//! Two arrangements, switched with the button under the search box:
//! * dimension filters (0D / 1D / 2D / 3D) and a tree of physics, then component type
//! * physics filters and a tree of dimension, then component type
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
    pub(super) const ALL: [CompType; 8] = [CompType::Body, CompType::Device, CompType::Connection, CompType::Source, CompType::Boundary, CompType::Control, CompType::Sensor, CompType::Analysis];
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

pub(super) fn comp_type(d: &CompDef) -> CompType {
    let k = d.kind;
    if omp::control::is_control(k) {
        return CompType::Control;
    }
    if k.contains("probe") || k.ends_with("_mic") || k.contains("sensor") || k.contains("meter") || k.contains("scope") || k.ends_with("_metrics") {
        return CompType::Sensor;
    }
    match d.cat {
        Cat::Analysis => return CompType::Analysis,
        Cat::Boundary => return CompType::Boundary,
        Cat::Connection => return CompType::Connection,
        Cat::Rigid | Cat::Flexible => return CompType::Body,
        _ => {}
    }
    if k.ends_with("_bc") || k.contains("ambient") || k.contains("inlet") || k.contains("outlet") || k.ends_with("ground") || k.contains("support") {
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
    /// lower-case text the search looks into: name, kind, physics library and description
    pub(super) hay: String,
}

/// All library components, sorted by name.
pub(super) fn index() -> &'static [Entry] {
    static IDX: OnceLock<Vec<Entry>> = OnceLock::new();
    IDX.get_or_init(|| {
        let mut v: Vec<Entry> = library::library()
            .iter()
            .map(|d| Entry { def: d, phys: d.physics(), ty: comp_type(d), hay: format!("{} {} {} {}", d.name, d.kind, d.physics_ref(), d.description).to_lowercase() })
            .collect();
        v.sort_by_key(|e| e.def.name.to_lowercase());
        v
    })
}

/// Arrangement of the sidebar (kept in the egui memory, not saved).
#[derive(Clone, Copy, Default)]
struct LibState {
    /// false: dimension filters + physics tree; true: physics filters + dimension tree
    by_dim_tree: bool,
    /// dimension filter (bit i set: `Dim::ALL[i]` shown; 0: all)
    dims: u8,
}

impl OmpApp {
    /// Collapsible "CMOS Standard Cells" palette in the Component Library sidebar (shown when
    /// Electrical or All physics is selected).
    fn stdcells_library_section(ui: &mut egui::Ui, doc: &mut Doc, filter: &str, phys: &BTreeSet<Physics>, auto_expand: bool) {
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
            .filter(|(name, label, summary)| filter.is_empty() || name.contains(filter) || label.to_lowercase().contains(filter) || summary.to_lowercase().contains(filter) || "cmos standard cells stdcell".contains(filter))
            .collect();
        if entries.is_empty() {
            return;
        }
        let accent = super::theme::subassembly(ui.visuals().dark_mode);
        egui::CollapsingHeader::new(RichText::new(format!("CMOS Standard Cells ({})", entries.len())).strong().color(accent))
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

    /// One draggable / clickable library entry.
    /// `branch` distinguishes components that appear under multiple open physics or dimension groups
    /// (especially when search or filters expand every branch) so their drag-source IDs never collide.
    fn library_item(ui: &mut egui::Ui, doc: &mut Doc, branch: &str, d: &'static CompDef) {
        let sel = doc.canvas.placing == Some(d.kind);
        let dnd_id = ui.make_persistent_id(("lib_dnd", branch, d.kind));
        let dnd = ui.dnd_drag_source(dnd_id, d.kind, |ui| {
            ui.selectable_label(sel, (icons::atom(icons::kind(d.kind)), d.name))
        });
        let clicked = dnd.inner.clicked();
        dnd.response.on_hover_text(format!("{}\n\n{}\n\nDrag onto the map, or click and then click on the map to place.", d.description, d.physics_ref()));
        if clicked {
            doc.canvas.placing = if sel { None } else { Some(d.kind) };
            doc.view = View::Map;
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

    pub(super) fn library_panel(ui: &mut egui::Ui, doc: &mut Doc, lib_filter: &mut String, lib_physics: &mut BTreeSet<Physics>, lib_open: &mut bool) {
        let dark = ui.visuals().dark_mode;
        let state_id = egui::Id::unique("comp_library_state");
        let mut st: LibState = ui.data(|d| d.get_temp(state_id)).unwrap_or_default();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Component Library").strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new(icons::atom_sized(ic::CHEVRON_LEFT, 13.0)).frame_when_inactive(false)).on_hover_text("Collapse Component Library").clicked() {
                    *lib_open = false;
                }
            });
        });
        let idx = index();
        let f_pre = lib_filter.trim().to_lowercase();
        let match_label = (!f_pre.is_empty()).then(|| {
            let n = idx.iter().filter(|e| e.hay.contains(&f_pre)).count();
            format!("{n}")
        });
        viewkit::search_box(ui, egui::Id::unique("comp_lib_search"), lib_filter, "Search components…", match_label.as_deref());
        // switch between the two arrangements of filters and tree
        ui.horizontal(|ui| {
            let (label, tip) = if st.by_dim_tree {
                ("Tree: Dimension", "The tree is organized by dimension, then component type; the filter buttons select physics.\nClick to switch to dimension filters and a physics tree.")
            } else {
                ("Tree: Physics", "The tree is organized by physics, then component type; the filter buttons select dimension.\nClick to switch to physics filters and a dimension tree.")
            };
            if ui.add(icons::button(ic::FILTER, label)).on_hover_text(tip).clicked() {
                st.by_dim_tree = !st.by_dim_tree;
            }
        });
        let by_dim_tree = st.by_dim_tree;
        // filter buttons (several can be on, none = all)
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if by_dim_tree {
                if ui.selectable_label(lib_physics.is_empty(), "All").on_hover_text("Show components of every physics type").clicked() {
                    lib_physics.clear();
                }
                for ph in Physics::ALL {
                    let on = lib_physics.contains(&ph);
                    let n = idx.iter().filter(|e| e.phys.contains(&ph)).count();
                    if ui.selectable_label(on, (icons::atom(icons::physics(ph)), ph.short())).on_hover_text(format!("{}: {n} components; click to toggle (several types can be combined)", ph.name())).clicked() {
                        if on {
                            lib_physics.remove(&ph);
                        } else {
                            lib_physics.insert(ph);
                        }
                    }
                }
            } else {
                if ui.selectable_label(st.dims == 0, "All").on_hover_text("Show components of every dimension").clicked() {
                    st.dims = 0;
                }
                for (i, dim) in Dim::ALL.into_iter().enumerate() {
                    let bit = 1u8 << i;
                    let on = st.dims & bit != 0;
                    let n = idx.iter().filter(|e| e.def.in_dim(dim)).count();
                    let col = theme::dim_color(dim, dark);
                    if ui.selectable_label(on, RichText::new(dim.short()).color(col).strong()).on_hover_text(format!("{}: {n} components; click to toggle (several dimensions can be combined)", dim.name())).clicked() {
                        st.dims ^= bit;
                    }
                }
            }
        });
        ui.add_space(4.0);
        let f = lib_filter.trim().to_lowercase();
        let phys: BTreeSet<Physics> = if by_dim_tree { lib_physics.clone() } else { BTreeSet::new() };
        let dims = if by_dim_tree { 0 } else { st.dims };
        let matches = |e: &Entry| {
            (dims == 0 || Dim::ALL.iter().enumerate().any(|(i, d)| dims & (1u8 << i) != 0 && e.def.in_dim(*d)))
                && (phys.is_empty() || e.phys.iter().any(|p| phys.contains(p)))
                && (f.is_empty() || e.hay.contains(&f))
        };
        let filtering = !f.is_empty() || dims != 0 || !phys.is_empty();
        // Auto-expand matching levels once when a search/filter changes, then allow manual collapsing.
        let last_filter_id = egui::Id::unique("comp_library_last_filter");
        let filter_key = (by_dim_tree, f.clone(), dims, phys.clone());
        let prev_key: Option<(bool, String, u8, BTreeSet<Physics>)> = ui.data(|d| d.get_temp(last_filter_id));
        let filter_changed = prev_key.as_ref() != Some(&filter_key);
        if filter_changed {
            ui.data_mut(|d| d.insert_temp(last_filter_id, filter_key));
        }
        let auto_expand = filtering && filter_changed;
        egui::ScrollArea::vertical().id_salt("lib").show(ui, |ui| {
            subasm::library_section(ui, doc, &f, auto_expand);
            Self::stdcells_library_section(ui, doc, &f, &phys, auto_expand);
            let items: Vec<&Entry> = idx.iter().filter(|e| e.def.cat != Cat::Vehicle && matches(e)).collect();
            if by_dim_tree {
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
                    egui::CollapsingHeader::new(RichText::new(format!("{} ({})", ph.name(), of_ph.len())).strong())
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
                let head = (icons::atom_colored(if vopen { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT }, 12.0, vcol), icons::atom_colored(ic::VEHICLE, 16.0, vcol), RichText::new("Vehicle · Chrono::Vehicle").color(vcol).strong());
                if ui.add(egui::Button::new(head).frame_when_inactive(false)).clicked() {
                    vopen = !vopen;
                    ui.data_mut(|d| d.insert_temp(vid, vopen));
                }
                if vopen {
                    ui.indent("veh_group_body", |ui| {
                        for g in ["Vehicles", "Subsystems (templates)", "Terrain & drivers", "Vehicle analyses"] {
                            let sub: Vec<&&Entry> = veh.iter().filter(|e| omp::vehicle::group(e.def.kind) == g).collect();
                            if sub.is_empty() {
                                continue;
                            }
                            egui::CollapsingHeader::new(RichText::new(format!("{g} ({})", sub.len())).strong()).id_salt(format!("vehg_{g}")).default_open(auto_expand || g == "Vehicles").open(auto_expand.then_some(true)).show(ui, |ui| {
                                for e in sub {
                                    Self::library_item(ui, doc, g, e.def);
                                }
                            });
                        }
                    });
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

    #[test]
    fn group_names_and_order() {
        let names: Vec<&str> = CompType::ALL.iter().map(|t| t.name()).collect();
        assert_eq!(names, ["Bodies", "Elements & devices", "Connections", "Sources", "Boundary conditions & loads", "Controllers", "Probes & sensors", "Analysis & setup"]);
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
            } else if d.kind.contains("probe") || d.kind.contains("sensor") || d.kind.contains("meter") || d.kind.contains("scope") {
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
            assert_eq!(e.ty, comp_type(e.def));
            assert!(e.hay.contains(e.def.kind) && e.hay == e.hay.to_lowercase(), "{}: the search text holds the lower-case kind", e.def.kind);
        }
        // every group of the tree has members
        for t in CompType::ALL {
            assert!(idx.iter().any(|e| e.ty == t), "no component of type {}", t.name());
        }
    }

    #[test]
    fn index_is_sorted_by_name() {
        let names: Vec<String> = index().iter().map(|e| e.def.name.to_lowercase()).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
    }
}
