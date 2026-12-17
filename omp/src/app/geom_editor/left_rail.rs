//! Geometry Editor left rail: asset list, creation, duplication, import trigger, delete modal, and Used-by links.

use super::start_import_read;
use super::state::*;
use crate::app::icons::{self, ui as ic};
use crate::app::theme;
use eframe::egui::{self, RichText, vec2};
use omp::geom::convert;
use omp::geom::sync::sync_geometries;
use omp::geom::{GeomDim, MeshPreset};
use omp::model::Project;

/// Opens the geometry file picker and starts an async (or direct) import into `project`.
/// Returns `(changed, discrete_commit)` for immediate (non-embedded) imports.
pub(crate) fn trigger_import_dialog(
    ctx: &egui::Context,
    project: &mut Project,
    st: &mut GeomEditorState,
) -> (bool, bool) {
    let Some(path) = rfd::FileDialog::new()
        .add_filter(
            "CAD / Mesh / Points",
            &[
                "step", "stp", "iges", "igs", "brep", "brp", "stl", "obj", "msh", "inp", "node", "ele", "bdf", "nas",
                "dat", "csv",
            ],
        )
        .pick_file()
    else {
        return (false, false);
    };
    if st.embed_imports {
        start_import_read(ctx, st, ImportTarget::NewAsset { path, embed: true });
        (false, false)
    } else {
        let asset = build_imported_asset(&path, project, None);
        add_and_select_asset(project, st, asset);
        st.set_status(format!("Imported '{}'", path.display()));
        note_deck_import(project, st, &path);
        (true, true)
    }
}

#[allow(dead_code)]
pub(super) fn left_rail(
    ui: &mut egui::Ui,
    project: &mut Project,
    st: &mut GeomEditorState,
) -> (bool, bool, Option<u32>) {
    let mut changed = false;
    let mut discrete = false;
    let mut select_comp = None;
    let dark = ui.visuals().dark_mode;

    ui.add_space(4.0);
    ui.label(RichText::new("Geometry assets").strong());
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui.small_button("+ New 1D").on_hover_text("Create a 1D curve / polyline asset").clicked() {
            let mut a = convert::line1d("Line", [0.0; 3], [1.0, 0.0, 0.0]);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(project, st, a);
            changed = true;
            discrete = true;
        }
        if ui.small_button("+ New 2D").on_hover_text("Create a 2D planar sketch / shell asset").clicked() {
            let mut a = convert::rect2d("Sketch2D", [0.0, 0.0], [1.0, 0.5], 0.0);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(project, st, a);
            changed = true;
            discrete = true;
        }
        if ui.small_button("+ New 3D").on_hover_text("Create a 3D solid CAD asset").clicked() {
            let mut a = convert::box3d("Solid3D", [0.0; 3], [0.2, 0.1, 0.1], [0.0; 3]);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(project, st, a);
            changed = true;
            discrete = true;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui
            .add(icons::button(ic::IMPORT, "Import…"))
            .on_hover_text(
                "Import STEP, IGES, BREP, STL, OBJ, Gmsh .msh, Abaqus .inp, Nastran .bdf, TetGen .node, or CSV points",
            )
            .clicked()
        {
            let (ch, dc) = trigger_import_dialog(ui.ctx(), project, st);
            changed |= ch;
            discrete |= dc;
        }
        ui.checkbox(&mut st.embed_imports, "Embed")
            .on_hover_text("Embed imported file bytes inside the model JSON so it stays portable");
    });
    ui.checkbox(&mut st.apply_deck, "Apply constraints, loads and material from the deck")
        .on_hover_text("Nastran (.bdf, .nas, .dat) and Abaqus (.inp) volume imports: also create the fixed supports and forces of the deck and set the material of the FE part bound to the mesh");
    if let Some(sel) = st.selected_asset
        && let Some(path) = deck_path_of(project, sel)
    {
        let part = bound_part(project, sel);
        let resp = ui.add_enabled(part.is_some(), egui::Button::new("Apply deck to bound part").small()).on_hover_text(
            match part {
                Some(_) => "Create the supports and loads of the deck and set the part material",
                None => "Bind an FE part to this geometry first (component properties)",
            },
        );
        if resp.clicked()
            && let Some(part) = part
        {
            match apply_deck_file(project, part, &path) {
                Ok(msg) => {
                    st.set_status(msg);
                    changed = true;
                    discrete = true;
                }
                Err(e) => st.set_status(format!("Deck not applied: {e}")),
            }
        }
    }

    if st.import_job.is_some() {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new("Reading file…").small().weak());
        });
    }

    ui.separator();
    // Sorted alphabetically by name, breaking ties by id
    let mut list: Vec<(u32, String, GeomDim)> =
        project.geometries.iter().map(|g| (g.id, g.name.clone(), g.dim)).collect();
    list.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.0.cmp(&b.0)));

    egui::ScrollArea::vertical().id_salt("geom_asset_list").max_height(260.0).show(ui, |ui| {
        for (id, name, dim) in &list {
            let sel = st.selected_asset == Some(*id);
            let (tag, col) = theme::dim_badge(*dim, dark);
            ui.horizontal(|ui| {
                ui.label(RichText::new(tag).monospace().small().color(col));
                let label = if name.trim().is_empty() { format!("Geometry-{id}") } else { name.clone() };
                if ui.selectable_label(sel, label).clicked() && !sel {
                    st.selected_asset = Some(*id);
                    st.reset_for_asset_switch();
                }
            });
        }
        if list.is_empty() {
            ui.label(RichText::new("No geometry assets").weak());
        }
    });

    if let Some(sel_id) = st.selected_asset {
        ui.horizontal(|ui| {
            if ui
                .add(icons::button(ic::COPY, "Duplicate"))
                .on_hover_text("Duplicate the selected geometry asset")
                .clicked()
                && let Some(mut copy) = project.geometry(sel_id).cloned()
            {
                copy.name = project.unique_geometry_name(&format!("{} Copy", copy.name));
                add_and_select_asset(project, st, copy);
                changed = true;
                discrete = true;
            }
            if ui
                .add(icons::button(ic::TRASH, "Delete"))
                .on_hover_text("Delete this geometry asset (prompts for confirmation)")
                .clicked()
            {
                let name =
                    project.geometry(sel_id).map(|g| g.name.clone()).unwrap_or_else(|| format!("Geometry-{sel_id}"));
                let usage = project.geometry_usage(sel_id);
                st.pending_delete = Some(PendingDeleteModal { asset_id: sel_id, name, usage });
            }
        });

        ui.separator();
        ui.label(RichText::new("Used by:").strong().small());
        let consumers = asset_consumers(project, sel_id);
        let usage = project.geometry_usage(sel_id);
        if consumers.is_empty() && usage.profile_assets.is_empty() {
            ui.label(RichText::new("Unused — bind to a component below.").small().weak());
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                for (cid, kind, cname, in_active) in &consumers {
                    let btn =
                        egui::Button::new((icons::atom_sized(icons::kind(kind), 13.0), RichText::new(cname).small()));
                    let resp = ui.add_enabled(*in_active, btn).on_hover_text(if *in_active {
                        "Click to select this component on the Model Map"
                    } else {
                        "Inside another subassembly level"
                    });
                    if resp.clicked() {
                        select_comp = Some(*cid);
                    }
                }
                for (aid, aname) in &usage.profile_assets {
                    let (tag, col) = theme::dim_badge(GeomDim::D3, dark);
                    let btn = egui::Button::new((
                        RichText::new(tag).monospace().small().color(col),
                        RichText::new(aname).small(),
                    ));
                    if ui.add(btn).on_hover_text("3D asset referencing this 2D profile — click to open").clicked() {
                        st.selected_asset = Some(*aid);
                        st.reset_for_asset_switch();
                    }
                }
            });
        }
        // Actionable one-click "Bind to component…" menu for compatible project components
        if let Some(sel_dim) = project.geometry(sel_id).map(|g| g.dim) {
            let mut bindable: Vec<(u32, String, String, bool)> = project
                .components
                .iter()
                .filter(|c| comp_accepts_geom_dim(c, sel_dim))
                .map(|c| {
                    let already = c.geom.as_ref().is_some_and(|g| g.asset_id == sel_id);
                    (c.id, c.kind.clone(), c.name.clone(), already)
                })
                .collect();
            bindable.sort_by(|a, b| a.2.to_lowercase().cmp(&b.2.to_lowercase()).then_with(|| a.0.cmp(&b.0)));
            let mut bind_cid: Option<u32> = None;
            ui.menu_button(RichText::new("+ Bind to component…").small(), |ui| {
                if bindable.is_empty() {
                    ui.label(
                        RichText::new(format!(
                            "No compatible {} components in the current model yet.",
                            theme::dim_badge(sel_dim, dark).0
                        ))
                        .small()
                        .weak(),
                    );
                } else {
                    for (cid, kind, cname, already) in &bindable {
                        let lbl = if *already { format!("{cname} ({kind}) (bound)") } else { format!("{cname} ({kind})") };
                        if ui.add_enabled(!*already, egui::Button::new(lbl)).clicked() {
                            bind_cid = Some(*cid);
                            ui.close();
                        }
                    }
                }
            });
            if let Some(cid) = bind_cid
                && let Some(c) = project.comp_mut(cid)
            {
                let cname = c.name.clone();
                c.geom =
                    Some(omp::geom::GeomRef { asset_id: sel_id, region: None, profile: None, interfaces: Vec::new() });
                sync_geometries(project);
                st.set_status(format!("Bound geometry to '{cname}'"));
                changed = true;
                discrete = true;
            }
        }
    }

    (changed, discrete, select_comp)
}

/// Compact "Used by" pills + one-click "+ Bind to component…" menu for a geometry asset,
/// embedded inside the unified floating Model Tree and inspector.
pub(crate) fn used_by_and_bind_ui(
    ui: &mut egui::Ui,
    project: &mut Project,
    st: &mut GeomEditorState,
    sel_id: u32,
) -> (bool, bool, Option<u32>) {
    let mut changed = false;
    let mut discrete = false;
    let mut select_comp = None;
    let dark = ui.visuals().dark_mode;

    ui.label(RichText::new("Used by:").strong().small());
    let consumers = asset_consumers(project, sel_id);
    let usage = project.geometry_usage(sel_id);
    if consumers.is_empty() && usage.profile_assets.is_empty() {
        ui.label(RichText::new("Unused — bind to a component below.").small().weak());
    } else {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
            for (cid, kind, cname, in_active) in &consumers {
                let btn = egui::Button::new((icons::atom_sized(icons::kind(kind), 13.0), RichText::new(cname).small()));
                let resp = ui.add_enabled(*in_active, btn).on_hover_text(if *in_active {
                    "Click to select this component on the Model Map"
                } else {
                    "Inside another subassembly level"
                });
                if resp.clicked() {
                    select_comp = Some(*cid);
                }
            }
            for (aid, aname) in &usage.profile_assets {
                let (tag, col) = theme::dim_badge(GeomDim::D3, dark);
                let btn = egui::Button::new((
                    RichText::new(tag).monospace().small().color(col),
                    RichText::new(aname).small(),
                ));
                if ui.add(btn).on_hover_text("3D asset referencing this 2D profile — click to open").clicked() {
                    st.selected_asset = Some(*aid);
                    st.view_target = GeomViewTarget::Asset;
                    st.reset_for_asset_switch();
                }
            }
        });
    }
    if let Some(sel_dim) = project.geometry(sel_id).map(|g| g.dim) {
        let mut bindable: Vec<(u32, String, String, bool)> = project
            .components
            .iter()
            .filter(|c| comp_accepts_geom_dim(c, sel_dim))
            .map(|c| {
                let already = c.geom.as_ref().is_some_and(|g| g.asset_id == sel_id);
                (c.id, c.kind.clone(), c.name.clone(), already)
            })
            .collect();
        bindable.sort_by(|a, b| a.2.to_lowercase().cmp(&b.2.to_lowercase()).then_with(|| a.0.cmp(&b.0)));
        let mut bind_cid: Option<u32> = None;
        ui.menu_button(RichText::new("+ Bind to component…").small(), |ui| {
            if bindable.is_empty() {
                ui.label(
                    RichText::new(format!(
                        "No compatible {} components in the current model yet.",
                        theme::dim_badge(sel_dim, dark).0
                    ))
                    .small()
                    .weak(),
                );
            } else {
                for (cid, kind, cname, already) in &bindable {
                    let lbl = if *already { format!("{cname} ({kind}) (bound)") } else { format!("{cname} ({kind})") };
                    if ui.add_enabled(!*already, egui::Button::new(lbl)).clicked() {
                        bind_cid = Some(*cid);
                        ui.close();
                    }
                }
            }
        });
        if let Some(cid) = bind_cid
            && let Some(c) = project.comp_mut(cid)
        {
            let cname = c.name.clone();
            c.geom = Some(omp::geom::GeomRef { asset_id: sel_id, region: None, profile: None, interfaces: Vec::new() });
            sync_geometries(project);
            st.set_status(format!("Bound geometry to '{cname}'"));
            changed = true;
            discrete = true;
        }
    }
    (changed, discrete, select_comp)
}

pub(crate) fn show_delete_modal(ctx: &egui::Context, project: &mut Project, st: &mut GeomEditorState) -> bool {
    let Some(pending) = st.pending_delete.take() else {
        return false;
    };
    let mut confirmed = false;
    let mut cancelled = false;
    let modal_title = format!("Delete '{}'?", pending.name);
    let closed = crate::app::detach::styled_modal(
        ctx,
        ("confirm_delete_geom", pending.asset_id),
        &modal_title,
        420.0,
        |ui| {
            let dark = ui.visuals().dark_mode;
            let n_comp = pending.usage.components.len();
            let n_prof = pending.usage.profile_assets.len();
            let n_conn = pending.usage.connection_count;
            if n_comp == 0 && n_prof == 0 && n_conn == 0 {
                ui.label("This geometry asset is unused and will be removed.");
            } else {
                ui.label(format!(
                    "Removing this asset will unbind {n_comp} component(s), affect {n_prof} referencing 3D asset(s), and remove {n_conn} connection(s)."
                ));
                if !pending.usage.components.is_empty() {
                    let names: Vec<&str> = pending.usage.components.iter().take(5).map(|(_, n)| n.as_str()).collect();
                    let more = if n_comp > 5 { format!(" (+{} more)", n_comp - 5) } else { String::new() };
                    ui.label(RichText::new(format!("Components: {}{more}", names.join(", "))).small().weak());
                }
                if !pending.usage.profile_assets.is_empty() {
                    let names: Vec<&str> =
                        pending.usage.profile_assets.iter().take(5).map(|(_, n)| n.as_str()).collect();
                    ui.label(RichText::new(format!("3D profile assets: {}", names.join(", "))).small().weak());
                }
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let err_bg = theme::solid_error_bg(dark);
                let err_fg = theme::on_solid(err_bg);
                if ui.add(egui::Button::new(theme::semibold("Delete").color(err_fg)).fill(err_bg)).clicked() {
                    confirmed = true;
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    cancelled = true;
                }
            });
        },
    );
    if closed {
        cancelled = true;
    }

    if confirmed {
        if let Some(report) = project.remove_geometry(pending.asset_id) {
            st.set_status(format!(
                "Deleted '{}': unbound {}, affected {} asset(s), pruned {} connection(s)",
                report.name, report.unbound_components, report.affected_assets, report.pruned_connections
            ));
        }
        if st.solidcraft.part_name == pending.name {
            st.solidcraft.clear_to_empty("Part1");
        }
        st.selected_asset = project.geometries.first().map(|g| g.id);
        st.reset_for_asset_switch();
        return true;
    }
    if !cancelled {
        st.pending_delete = Some(pending);
    }
    false
}
