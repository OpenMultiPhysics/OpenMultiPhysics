//! Geometry Editor panels of the Mesh stage: interfaces and regions, and meshing (with Node Overrides).

use super::op_editors::{geom_op_editor, geom_sel_editor};
use super::state::*;
use super::{length_drag, length_unit, length_unit_selector};
use crate::app::icons::{self, ui as ic, views};
use crate::app::numfield;
use crate::app::props::{ExprCtx, num_edit};
use crate::app::theme;
use crate::app::viewkit;
use eframe::egui::{self, RichText, vec2};
use omp::fe::ElemShape;
use omp::fe::Mesh;
use omp::fe::external::ExternalMesherKind;
use omp::fe::select::{DEFAULT_CREASE_ANGLE, DEFAULT_TANGENT_ANGLE};
use omp::geom::eval::{EvalOutcome, check_unresolved_interfaces};
use omp::geom::mesh::{auto_mesh_params, compute_mesh_quality, invalidate_mesh_cache};
use omp::geom::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomSelector, GeometryAsset,
    MeshBackendOverride, MeshPreset, MeshSpec, ParamEnv, RegionTag, UnresolvedInterface,
};
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

// ============================================================================
// Panels of the Mesh stage
// ============================================================================

/// Text field buffered in `ui.data_mut` that commits on Enter / `lost_focus()` with a non-empty trimmed name.
pub(super) fn buffered_rename_edit(
    ui: &mut egui::Ui,
    id_salt: impl Hash + std::fmt::Debug,
    current: &str,
    width: f32,
) -> Option<String> {
    let id = ui.make_persistent_id(id_salt);
    let mut buf = ui.data_mut(|d| d.get_temp::<String>(id)).unwrap_or_else(|| current.to_string());
    let mut te = egui::TextEdit::singleline(&mut buf);
    if width.is_finite() {
        te = te.desired_width(width);
    } else {
        te = te.desired_width(f32::INFINITY);
    }
    let r = ui.add(te);
    let committed = r.lost_focus() || (r.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
    if committed {
        let trimmed = buf.trim().to_string();
        ui.data_mut(|d| d.remove::<String>(id));
        if !trimmed.is_empty() && trimmed != current {
            return Some(trimmed);
        }
        return None;
    }
    if r.has_focus() || r.changed() {
        ui.data_mut(|d| d.insert_temp(id, buf));
    } else {
        ui.data_mut(|d| d.insert_temp(id, current.to_string()));
    }
    None
}

pub(super) fn migrate_collapse_id(ctx: &egui::Context, old_id: egui::Id, new_id: egui::Id) {
    let old_cs = egui::collapsing_header::CollapsingState::load_with_default_open(ctx, old_id, false);
    let mut new_cs = egui::collapsing_header::CollapsingState::load_with_default_open(ctx, new_id, false);
    new_cs.set_open(old_cs.is_open());
    new_cs.store(ctx);
}

/// Right-docked CAD Inspector contents for editing features of an OMP parametric / imported
/// `GeometryAsset` (1D, 2D, or 3D) directly inside the unified CAD workspace.
pub(crate) fn cad_feature_inspector_contents(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
) -> (bool, Vec<PendingRename>, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let mut actions = Vec::new();
    let asset_id = asset.id;
    let asset_dim = asset.dim;

    step1_eval_summary(ui, asset, st, eval_res);

    if asset_dim == GeomDim::D2 {
        egui::CollapsingHeader::new(RichText::new("Sketch plane (3D placement)").strong().small())
            .id_salt(("geom_plane_cad", asset_id))
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("origin [m]").small());
                    for val in &mut asset.plane.origin {
                        num_edit(ui, val);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("rot [deg]").small());
                    for val in &mut asset.plane.rot {
                        num_edit(ui, val);
                    }
                });
            });
        ui.add_space(4.0);
    }

    let reg_names: Vec<String> = asset.regions.iter().map(|r| r.name.clone()).collect();
    let feat_choices: Vec<(u32, String)> = asset
        .features
        .iter()
        .map(|f| {
            let lbl = if f.name.trim().is_empty() { geom_op_name(&f.shape).to_string() } else { f.name.clone() };
            (f.id, lbl)
        })
        .collect();
    let n_feats = asset.features.len();
    if n_feats == 0 {
        st.selected_feature = None;
    } else if st.selected_feature.is_none_or(|i| i >= n_feats) {
        st.selected_feature = Some(0);
    }
    let mut mv: Option<(usize, isize)> = None;
    let mut del: Option<usize> = None;
    let mut dup: Option<usize> = None;

    if n_feats > 0 {
        ui.label(RichText::new(format!("Features ({n_feats})")).strong().small());
        egui::Frame::group(ui.style()).show(ui, |ui| {
            for (fi, f) in asset.features.iter_mut().enumerate() {
                let is_sel = st.selected_feature == Some(fi);
                let fname = if f.name.trim().is_empty() { geom_op_name(&f.shape) } else { f.name.as_str() };
                let op_badge = if !is_modifier(&f.shape) && asset_dim != GeomDim::D1 {
                    Some(f.op.name())
                } else {
                    None
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    if ui
                        .checkbox(&mut f.enabled, "")
                        .on_hover_text("Enable or suppress feature")
                        .changed()
                    {
                        discrete = true;
                    }
                    let label = if let Some(op) = op_badge {
                        format!("{}. {} [{}]", fi + 1, fname, op)
                    } else {
                        format!("{}. {}", fi + 1, fname)
                    };
                    if ui.selectable_label(is_sel, RichText::new(label).small()).clicked() {
                        st.selected_feature = Some(fi);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if icons::tool_button(ui, ic::TRASH, 12.0, "Delete feature").clicked() {
                            del = Some(fi);
                        }
                        if icons::tool_button(ui, ic::COPY, 12.0, "Duplicate feature").clicked() {
                            dup = Some(fi);
                        }
                        if fi + 1 < n_feats && icons::tool_button(ui, ic::CHEVRON_DOWN, 12.0, "Move feature down").clicked() {
                            mv = Some((fi, 1));
                        }
                        if fi > 0 && icons::tool_button(ui, ic::ARROW_UP, 12.0, "Move feature up").clicked() {
                            mv = Some((fi, -1));
                        }
                    });
                });
            }
        });
        ui.add_space(4.0);
    }

    if let Some(i) = st.selected_feature.filter(|&i| i < n_feats) {
        let feat = &mut asset.features[i];
        ui.horizontal_wrapped(|ui| {
            if ui.checkbox(&mut feat.enabled, "Enabled").changed() {
                discrete = true;
            }
            ui.label(RichText::new(geom_op_name(&feat.shape)).small().weak());
        });
        ui.horizontal(|ui| {
            ui.label("Name");
            if let Some(new) = buffered_rename_edit(ui, ("cad_feat_rename", asset_id, feat.id), &feat.name, 160.0) {
                renames.push(PendingRename::Feature { old: feat.name.clone(), new });
                discrete = true;
            }
        });
        if !is_modifier(&feat.shape) && asset_dim != GeomDim::D1 {
            ui.horizontal_wrapped(|ui| {
                ui.label("Op");
                egui::ComboBox::from_id_salt(("cad_feat_op", feat.id))
                    .selected_text(feat.op.name())
                    .width(105.0)
                    .show_ui(ui, |ui| {
                        for op in [
                            BoolOpOrMod::Union,
                            BoolOpOrMod::Subtract,
                            BoolOpOrMod::Intersect,
                            BoolOpOrMod::Partition,
                        ] {
                            if ui.selectable_value(&mut feat.op, op, op.name()).changed() {
                                discrete = true;
                            }
                        }
                    });
                if !reg_names.is_empty() {
                    ui.label("Region");
                    let cur_r = feat.region.clone().unwrap_or_else(|| "(default)".into());
                    egui::ComboBox::from_id_salt(("cad_feat_reg", feat.id))
                        .selected_text(cur_r)
                        .width(95.0)
                        .show_ui(ui, |ui| {
                            if ui.selectable_label(feat.region.is_none(), "(default)").clicked() {
                                feat.region = None;
                                discrete = true;
                            }
                            for rn in &reg_names {
                                if ui.selectable_label(feat.region.as_deref() == Some(rn.as_str()), rn).clicked() {
                                    feat.region = Some(rn.clone());
                                    discrete = true;
                                }
                            }
                        });
                }
            });
        } else if !reg_names.is_empty() && !is_modifier(&feat.shape) {
            ui.horizontal(|ui| {
                ui.label("Region");
                let cur_r = feat.region.clone().unwrap_or_else(|| "(default)".into());
                egui::ComboBox::from_id_salt(("cad_feat_reg1", feat.id)).selected_text(cur_r).show_ui(ui, |ui| {
                    if ui.selectable_label(feat.region.is_none(), "(default)").clicked() {
                        feat.region = None;
                        discrete = true;
                    }
                    for rn in &reg_names {
                        if ui.selectable_label(feat.region.as_deref() == Some(rn.as_str()), rn).clicked() {
                            feat.region = Some(rn.clone());
                            discrete = true;
                        }
                    }
                });
            });
        }
        ui.add_space(4.0);
        let fid = feat.id;
        let (dc, acts) = geom_op_editor(ui, &mut feat.shape, fid, all_assets, asset_id, &feat_choices, st, ex);
        discrete |= dc;
        actions.extend(acts);
    } else if asset.features.is_empty() {
        ui.label(RichText::new("No features yet. Add a primitive or profile below.").small().weak());
    } else {
        ui.label(RichText::new("Select a feature in the model tree to edit its parameters.").small().weak());
    }

    ui.separator();
    ui.menu_button("+ Add feature", |ui| {
        for (label, shape, op) in feature_templates(asset_dim) {
            if ui.button(label).clicked() {
                let nid = asset.alloc_feature_id();
                let name = format!("{label}{nid}");
                asset.features.push(GeomFeature { id: nid, name, enabled: true, op, region: None, shape });
                st.selected_feature = Some(asset.features.len() - 1);
                discrete = true;
                ui.close();
            }
        }
    });

    if let Some((i, d)) = mv {
        let j = (i as isize + d) as usize;
        asset.features.swap(i, j);
        st.selected_feature = Some(j);
        discrete = true;
    }
    if let Some(i) = dup {
        let mut copy = asset.features[i].clone();
        let nid = asset.alloc_feature_id();
        copy.id = nid;
        copy.name = format!("{} copy", copy.name);
        asset.features.insert(i + 1, copy);
        st.selected_feature = Some(i + 1);
        discrete = true;
    }
    if let Some(i) = del {
        let removed_id = asset.features[i].id;
        asset.features.remove(i);
        if st.pick_mode == GeomPickMode::PickFeatureEdges(removed_id) {
            st.pick_mode = GeomPickMode::None;
        }
        st.selected_feature = (!asset.features.is_empty()).then(|| i.min(asset.features.len() - 1));
        discrete = true;
    }

    (discrete, renames, actions)
}

/// Right-docked Interfaces & Regions Inspector contents (focused on Regions, Interfaces,
/// face/edge/point selection, and unresolved persistent-face repair).
pub(crate) fn interfaces_regions_inspector_contents(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    consumer_names: &[String],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
) -> (bool, Vec<PendingRename>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let dark = ui.visuals().dark_mode;

    // Check for any broken persistent FaceName interfaces and show explicit repair actions (never silent).
    if let Some(prev) = eval_res
        .as_ref()
        .and_then(|r| r.as_ref().ok())
        .or(st.last_good_eval.as_ref())
        .map(|o| &o.preview)
    {
        let unresolved = check_unresolved_interfaces(asset, prev);
        if !unresolved.is_empty() {
            discrete |= show_unresolved_interfaces_banner(ui, asset, st, &unresolved, dark);
            ui.add_space(4.0);
        }
    }

    step1_eval_summary(ui, asset, st, eval_res);
    let (dc_r, rens_r) = step1_regions_section(ui, asset);
    discrete |= dc_r;
    renames.extend(rens_r);
    let (dc_i, rens_i) = step1_interfaces_section(ui, asset, st, consumer_names);
    discrete |= dc_i;
    renames.extend(rens_i);

    (discrete, renames)
}

/// Right-docked Mesh Inspector contents (focused on Meshing, Sizing, Refinement, Quality
/// Diagnostics, and Node Overrides).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mesh_inspector_contents(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    env: &ParamEnv,
    needs_mesh: bool,
    expected_shapes: &[(String, ElemShape)],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;

    // Surface unresolved persistent FaceName interfaces even while in Mesh so broken bindings are never silent.
    if let Some(prev) = eval_res
        .as_ref()
        .and_then(|r| r.as_ref().ok())
        .or(st.last_good_eval.as_ref())
        .map(|o| &o.preview)
    {
        let unresolved = check_unresolved_interfaces(asset, prev);
        if !unresolved.is_empty() {
            discrete |= show_unresolved_interfaces_banner(ui, asset, st, &unresolved, dark);
            ui.add_space(4.0);
        }
    }

    discrete |= step2_meshing(ui, asset, all_assets, st, env, needs_mesh, expected_shapes, eval_res, mesh_res);
    discrete
}

pub(super) fn step1_eval_summary(
    ui: &mut egui::Ui,
    asset: &GeometryAsset,
    st: &GeomEditorState,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
) {
    let dark = ui.visuals().dark_mode;
    if st.eval_job.is_some() || st.eval_want.is_some() {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new("Evaluating…").small().weak());
        });
    }
    match eval_res {
        Some(Ok(out)) => {
            for w in &out.warnings {
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                    ui.label(RichText::new(w).small().color(theme::warn(dark)));
                });
            }
            let p = &out.preview.props;
            if asset.dim == GeomDim::D3 && p.volume > 0.0 {
                ui.label(
                    RichText::new(format!(
                        "V = {} m³ · A = {} m²{}",
                        omp::model::fmt_num(p.volume),
                        omp::model::fmt_num(p.area),
                        if out.used_occt { " · OCCT" } else { "" }
                    ))
                    .small()
                    .weak(),
                );
            } else if asset.dim == GeomDim::D2 && p.area > 0.0 {
                ui.label(RichText::new(format!("Area = {} m²", omp::model::fmt_num(p.area))).small().weak());
            }
        }
        Some(Err(e)) => {
            ui.colored_label(theme::error(dark), format!("Geometry error: {e}"));
        }
        None => {}
    }
}

pub(super) fn step1_regions_section(ui: &mut egui::Ui, asset: &mut GeometryAsset) -> (bool, Vec<PendingRename>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let asset_id = asset.id;

    egui::CollapsingHeader::new(RichText::new(format!("Regions ({})", asset.regions.len())).strong())
        .id_salt(("geom_regs", asset_id))
        .default_open(!asset.regions.is_empty())
        .show(ui, |ui| {
            ui.label(
                RichText::new("Parts of this geometry with a material of their own.").small().weak(),
            );
            let mut rm_reg = None;
            let dark = ui.visuals().dark_mode;
            let existing_reg_names: Vec<String> = asset.regions.iter().map(|r| r.name.clone()).collect();
            let mut seen_names: HashMap<String, usize> = HashMap::new();
            for (ri, reg) in asset.regions.iter_mut().enumerate() {
                let occ = *seen_names.entry(reg.name.clone()).and_modify(|c| *c += 1).or_insert(0);
                let item_id = ui.make_persistent_id(("geom_reg_item", asset_id, reg.name.as_str(), occ));
                let err_id = ui.make_persistent_id(("reg_rename_err", asset_id, ri));
                let cstate = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), item_id, false);
                let display_name = if reg.name.trim().is_empty() { "(unnamed region)" } else { reg.name.as_str() };
                let mut name_clicked = false;
                cstate
                    .show_header(ui, |ui| {
                        if ui.selectable_label(false, display_name).clicked() {
                            name_clicked = true;
                        }
                    })
                    .body(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                let mut col = reg.color.unwrap_or([130, 170, 220]);
                                if ui.color_edit_button_srgb(&mut col).changed() {
                                    reg.color = Some(col);
                                }
                                ui.label("Name");
                                if let Some(new) = buffered_rename_edit(
                                    ui,
                                    ("reg_rename", asset_id, reg.name.as_str(), occ),
                                    &reg.name,
                                    120.0,
                                ) {
                                    let dup = existing_reg_names
                                        .iter()
                                        .enumerate()
                                        .any(|(j, n)| j != ri && n == &new);
                                    if dup {
                                        ui.ctx().data_mut(|d| {
                                            d.insert_temp(err_id, format!("Region '{new}' already exists."));
                                        });
                                    } else {
                                        ui.ctx().data_mut(|d| d.remove::<String>(err_id));
                                        let new_id =
                                            ui.make_persistent_id(("geom_reg_item", asset_id, new.as_str(), 0usize));
                                        migrate_collapse_id(ui.ctx(), item_id, new_id);
                                        renames.push(PendingRename::Region { old: reg.name.clone(), new });
                                        discrete = true;
                                    }
                                }
                                if icons::tool_button(ui, ic::TRASH, 13.0, "Delete region").clicked() {
                                    ui.ctx().data_mut(|d| d.remove::<String>(err_id));
                                    rm_reg = Some(ri);
                                }
                            });
                            if let Some(err) = ui.ctx().data(|d| d.get_temp::<String>(err_id)) {
                                ui.label(RichText::new(err).small().color(theme::warn(dark)));
                            }
                            ui.horizontal(|ui| {
                                ui.label("Note");
                                ui.add(
                                    egui::TextEdit::singleline(&mut reg.note)
                                        .hint_text("optional note")
                                        .desired_width(f32::INFINITY),
                                );
                            });
                        });
                    });
                if name_clicked {
                    let mut cs =
                        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), item_id, false);
                    cs.toggle(ui);
                    cs.store(ui.ctx());
                }
            }
            if let Some(ri) = rm_reg {
                asset.regions.remove(ri);
                discrete = true;
            }
            if ui.add(crate::app::viewkit::mini_button("+ Add region")).clicked() {
                let mut n = asset.regions.len() + 1;
                while asset.regions.iter().any(|r| r.name == format!("region_{n}")) {
                    n += 1;
                }
                let name = format!("region_{n}");
                let palette = [[110, 175, 240], [235, 145, 85], [110, 210, 140], [210, 130, 225]];
                asset.regions.push(RegionTag {
                    name: name.clone(),
                    color: Some(palette[(n - 1) % palette.len()]),
                    note: String::new(),
                });
                let new_id = ui.make_persistent_id(("geom_reg_item", asset_id, name.as_str(), 0usize));
                let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), new_id, true);
                cs.set_open(true);
                cs.store(ui.ctx());
                discrete = true;
            }
        });

    (discrete, renames)
}

pub(super) fn step1_interfaces_section(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    consumer_names: &[String],
) -> (bool, Vec<PendingRename>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let asset_id = asset.id;
    let asset_dim = asset.dim;

    egui::CollapsingHeader::new(RichText::new(format!("Interfaces ({})", asset.interfaces.len())).strong())
        .id_salt(("geom_ifaces", asset_id))
        .default_open(true)
        .show(ui, |ui| {
            let usage_note = if consumer_names.is_empty() {
                if asset.interfaces.is_empty() {
                    format!(
                        "Pick {} in the view and create an interface to attach loads, supports or contacts to it.",
                        match asset.dim {
                            GeomDim::D1 => "a point",
                            GeomDim::D2 => "an edge",
                            GeomDim::D3 => "a face",
                        }
                    )
                } else {
                    "No component uses this geometry yet. Once one does, these interfaces appear on the model map.".to_string()
                }
            } else {
                format!(
                    "Exposed as interfaces on: {}.",
                    consumer_names.join(", ")
                )
            };
            ui.label(RichText::new(usage_note).small().weak());
            let mut rm_iface = None;
            let dark = ui.visuals().dark_mode;
            let regions_snap = asset.regions.clone();
            let existing_iface_names: Vec<String> = asset.interfaces.iter().map(|i| i.name.clone()).collect();
            let mut seen_names: HashMap<String, usize> = HashMap::new();
            for (ii, iface) in asset.interfaces.iter_mut().enumerate() {
                let occ = *seen_names.entry(iface.name.clone()).and_modify(|c| *c += 1).or_insert(0);
                let sel = st.selected_iface.as_deref() == Some(iface.name.as_str());
                let item_id = ui.make_persistent_id(("geom_iface_item", asset_id, iface.name.as_str(), occ));
                let err_id = ui.make_persistent_id(("iface_rename_err", asset_id, ii));
                let cstate = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    item_id,
                    false,
                );
                let was_open = cstate.is_open();
                let display_name = if iface.name.trim().is_empty() {
                    "(unnamed interface)"
                } else {
                    iface.name.as_str()
                };
                let mut name_clicked = false;
                cstate
                    .show_header(ui, |ui| {
                        if ui.selectable_label(sel, display_name).clicked() {
                            if !sel {
                                st.pick_mode = GeomPickMode::None;
                            }
                            st.selected_iface = Some(iface.name.clone());
                            name_clicked = true;
                        }
                    })
                    .body(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Name");
                                if let Some(new) = buffered_rename_edit(
                                    ui,
                                    ("iface_rename", asset_id, iface.name.as_str(), occ),
                                    &iface.name,
                                    110.0,
                                ) {
                                    let dup = existing_iface_names
                                        .iter()
                                        .enumerate()
                                        .any(|(j, n)| j != ii && n == &new);
                                    if dup {
                                        ui.ctx().data_mut(|d| {
                                            d.insert_temp(err_id, format!("Interface '{new}' already exists."));
                                        });
                                    } else {
                                        ui.ctx().data_mut(|d| d.remove::<String>(err_id));
                                        let new_id = ui.make_persistent_id(("geom_iface_item", asset_id, new.as_str(), 0usize));
                                        migrate_collapse_id(ui.ctx(), item_id, new_id);
                                        if st.selected_iface.as_deref() == Some(iface.name.as_str()) {
                                            st.selected_iface = Some(new.clone());
                                        }
                                        renames.push(PendingRename::Interface {
                                            old: iface.name.clone(),
                                            new,
                                        });
                                        discrete = true;
                                    }
                                }
                                egui::ComboBox::from_id_salt(("iface_ekind", asset_id, iface.name.as_str(), occ))
                                    .selected_text(format!("{:?}", iface.entity_kind))
                                    .width(66.0)
                                    .show_ui(ui, |ui| {
                                        for k in [
                                            GeomEntityKind::Face,
                                            GeomEntityKind::Line,
                                            GeomEntityKind::Point,
                                            GeomEntityKind::Volume,
                                        ] {
                                            if ui.selectable_value(&mut iface.entity_kind, k, format!("{k:?}")).changed() {
                                                discrete = true;
                                            }
                                        }
                                    });
                                if icons::tool_button(ui, ic::TRASH, 13.0, "Delete interface").clicked() {
                                    ui.ctx().data_mut(|d| d.remove::<String>(err_id));
                                    rm_iface = Some(ii);
                                }
                            });
                            if let Some(err) = ui.ctx().data(|d| d.get_temp::<String>(err_id)) {
                                ui.label(RichText::new(err).small().color(theme::warn(dark)));
                            }
                            if ui.checkbox(&mut iface.surface_only, "Surface / boundary only").changed() {
                                st.resolved_key = 0;
                                discrete = true;
                            }

                            // Viewport pick buttons
                            ui.label(RichText::new("Viewport pick:").small().strong());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                                let modes: &[(GeomPickMode, &str)] = match asset_dim {
                                    GeomDim::D3 => &[
                                        (GeomPickMode::PickFace, "Pick Face"),
                                        (GeomPickMode::PickEdge, "Pick Edge"),
                                        (GeomPickMode::PickPoint, "Pick Point"),
                                        (GeomPickMode::TangentChain, "Tangent Chain"),
                                        (GeomPickMode::TangentEdge, "Tangent Edge"),
                                    ],
                                    GeomDim::D2 | GeomDim::D1 => &[
                                        (GeomPickMode::PickEdge, "Pick Edge"),
                                        (GeomPickMode::PickPoint, "Pick Point"),
                                    ],
                                };
                                for &(m, lbl) in modes {
                                    let on = st.selected_iface.as_deref() == Some(iface.name.as_str())
                                        && st.pick_mode == m;
                                    if ui.selectable_label(on, lbl).clicked() {
                                        st.selected_iface = Some(iface.name.clone());
                                        st.pick_mode = if on { GeomPickMode::None } else { m };
                                        st.clear_status();
                                    }
                                }
                            });
                            if st.selected_iface.as_deref() == Some(iface.name.as_str())
                                && matches!(st.pick_mode, GeomPickMode::TangentChain | GeomPickMode::TangentEdge)
                            {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("chain angle°").small());
                                    crate::app::numfield::bounded_drag(ui, &mut st.pick_angle, (0.0) as f64, (180.0) as f64, |dv| dv.speed(0.5));
                                });
                            }

                            // Selector list
                            let mut rm_sel = None;
                            for (si, sel) in iface.selectors.iter_mut().enumerate() {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(geom_sel_name(sel)).small().strong());
                                    if icons::tool_button(ui, ic::CLOSE, 11.0, "Remove selector rule").clicked() {
                                        rm_sel = Some(si);
                                    }
                                });
                                geom_sel_editor(ui, sel, &regions_snap);
                            }
                            if let Some(si) = rm_sel {
                                iface.selectors.remove(si);
                                st.resolved_key = 0;
                                discrete = true;
                            }
                            ui.menu_button("+ Add selector rule", |ui| {
                                let presets: Vec<(&str, GeomSelector)> = vec![
                                    ("Face name (persistent)", GeomSelector::FaceName { name: String::new(), body: None, hint_point: None }),
                                    ("Plane", GeomSelector::Plane { point: [0.0; 3], normal: [0.0, 0.0, 1.0], tol: 1e-4 }),
                                    ("Box", GeomSelector::Box { min: [-0.05; 3], max: [0.05; 3] }),
                                    ("Sphere", GeomSelector::Sphere { center: [0.0; 3], radius: 0.05 }),
                                    ("Nearest Point", GeomSelector::Nearest { point: [0.0; 3] }),
                                    ("All", GeomSelector::All),
                                    ("Region", GeomSelector::Region { name: regions_snap.first().map(|r| r.name.clone()).unwrap_or_else(|| "default".into()) }),
                                    ("Tangent Chain", GeomSelector::Tangent { seed: [0.0; 3], angle_deg: DEFAULT_TANGENT_ANGLE }),
                                    ("Tangent Edge", GeomSelector::TangentEdge { seed: [0.0; 3], angle_deg: DEFAULT_TANGENT_ANGLE, crease: DEFAULT_CREASE_ANGLE }),
                                    ("CAD Face", GeomSelector::CadFace { feature: 0, face: 0 }),
                                    ("CAD Edge", GeomSelector::CadEdge { feature: 0, edge: 0 }),
                                    ("CAD Vertex", GeomSelector::CadVertex { feature: 0, vertex: 0 }),
                                ];
                                for (lbl, s) in presets {
                                    if ui.button(lbl).clicked() {
                                        st.selected_iface = Some(iface.name.clone());
                                        iface.selectors.push(s);
                                        st.resolved_key = 0;
                                        discrete = true;
                                        ui.close();
                                    }
                                }
                            });
                        });
                    });
                if name_clicked {
                    let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        item_id,
                        false,
                    );
                    cs.toggle(ui);
                    cs.store(ui.ctx());
                } else {
                    let cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        item_id,
                        false,
                    );
                    if !was_open && cs.is_open() {
                        if !sel {
                            st.pick_mode = GeomPickMode::None;
                        }
                        st.selected_iface = Some(iface.name.clone());
                    }
                }
            }
            if let Some(ii) = rm_iface {
                let removed = asset.interfaces.remove(ii).name;
                st.removed_iface = Some(removed.clone());
                asset.node_overrides.retain(|o| o.interface_name != removed);
                st.resolved_key = 0;
                if st.selected_iface.as_deref() == Some(removed.as_str()) {
                    st.selected_iface = asset.interfaces.first().map(|i| i.name.clone());
                    st.pick_mode = GeomPickMode::None;
                    st.node_edit = false;
                }
                discrete = true;
            }
            if ui.add(crate::app::viewkit::mini_button("+ Add interface")).clicked() {
                let name = super::new_interface_name(asset);
                let entity_kind = match asset_dim {
                    GeomDim::D1 => GeomEntityKind::Point,
                    GeomDim::D2 => GeomEntityKind::Line,
                    GeomDim::D3 => GeomEntityKind::Face,
                };
                asset.interfaces.push(super::new_interface(name.clone(), entity_kind));
                let new_id = ui.make_persistent_id(("geom_iface_item", asset_id, name.as_str(), 0usize));
                let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    new_id,
                    true,
                );
                cs.set_open(true);
                cs.store(ui.ctx());
                st.selected_iface = Some(name);
                st.pick_mode = GeomPickMode::None;
                discrete = true;
            }
        });

    (discrete, renames)
}

// ============================================================================
// Advanced meshing (MeshSpec::ext)
// ============================================================================

pub(super) fn drag_f(ui: &mut egui::Ui, v: &mut f64, lo: f64, hi: f64, speed: f64, tip: &str) -> bool {
    crate::app::numfield::bounded_drag(ui, v, lo, hi, |dv| dv.speed(speed).max_decimals(5)).on_hover_text(tip).changed()
}

pub(super) fn drag_u(ui: &mut egui::Ui, v: &mut u32, lo: u32, hi: u32) -> bool {
    numfield::bounded_drag(ui, v, lo as f64, hi as f64, |dv| dv.speed(0.2)).changed()
}

/// [`v3_row`] of a length, in the Geometry display unit.
pub(super) fn length_v3_row(ui: &mut egui::Ui, label: &str, v: &mut [f64; 3]) -> bool {
    let mut ch = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).small());
        for c in v.iter_mut() {
            ch |= length_drag(ui, c, -1e9, 1e9, 0.01, "").changed();
        }
    });
    ch
}

pub(super) fn v3_row(ui: &mut egui::Ui, label: &str, v: &mut [f64; 3]) -> bool {
    let mut ch = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).small());
        for c in v.iter_mut() {
            ch |= numfield::bounded_drag(ui, c, -1e9, 1e9, |dv| dv.speed(0.01).max_decimals(5)).changed();
        }
    });
    ch
}

/// Plane selector (point + normal + tolerance) of a periodic face; other selector kinds set by MCP stay as they are.
pub(super) fn plane_sel_row(ui: &mut egui::Ui, label: &str, sel: &mut Vec<omp::fe::Selector>) -> bool {
    let mut ch = false;
    if !matches!(sel.as_slice(), [omp::fe::Selector::Plane { .. }]) {
        if sel.is_empty() {
            *sel = vec![omp::fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 }];
            ch = true;
        } else {
            ui.label(RichText::new(format!("{label}: {} (edit through the assistant tools)", viewkit::plural(sel.len(), "selector"))).small().weak());
            if ui.add(crate::app::viewkit::mini_button(format!("Replace {label} by a plane"))).clicked() {
                *sel = vec![omp::fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 }];
                ch = true;
            }
            return ch;
        }
    }
    if let [omp::fe::Selector::Plane { point, normal, tol }] = sel.as_mut_slice() {
        ui.label(RichText::new(format!("{label} plane")).small().strong());
        ch |= length_v3_row(ui, "Point", point);
        ch |= v3_row(ui, "normal", normal);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Tolerance").small());
            ch |= length_drag(ui, tol, 1e-9, 1.0, 1e-5, "Distance of nodes from the plane").changed();
        });
    }
    ch
}

/// "Advanced meshing" section of the mesh settings: curvature / proximity sizing, inflation layers,
/// virtual topology, periodic pairs, swept mesh and the readout of the resulting mesh. Returns true
/// when an option changed (remeshes).
/// Start of the message that says what a size field did: what was asked for, not a problem.
const REFINED_NOTE: &str = "sizing: refined";

pub(super) fn advanced_meshing(
    ui: &mut egui::Ui,
    sp: &mut MeshSpec,
    self_id: u32,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    _dark: bool,
) -> bool {
    use omp::fe::inflation::InflationSpec;
    use omp::fe::periodic::{PeriodicSpec, PeriodicTransform};
    use omp::fe::sizing::SizingSpec;
    use omp::fe::sweep::SweepPath;
    use omp::fe::vtopo::VtopoSpec;
    let mut ch = false;
    let active = !sp.ext.is_default();
    let title = if active { "Advanced meshing (active)" } else { "Advanced meshing" };
    let open = std::mem::take(&mut st.open_advanced).then_some(true);
    egui::CollapsingHeader::new(RichText::new(title).strong()).id_salt("adv_mesh").default_open(active).open(open).show(ui, |ui| {
        ui.label(RichText::new("Applied after the mesher, in the order: virtual topology, size field, inflation, periodic check. Sizing and inflation need triangle / tetrahedron / quad / hex meshes.").small().weak());

        // --- curvature / proximity sizing
        let mut on = sp.ext.sizing.as_ref().is_some_and(SizingSpec::is_field);
        if ui.checkbox(&mut on, "Curvature / proximity sizing").on_hover_text("Smaller elements at curved surfaces and in narrow gaps").changed() {
            let faces = sp.ext.sizing.take().map(|s| s.faces).unwrap_or_default();
            let keep = on || !faces.is_empty();
            let base = if on { SizingSpec::automatic() } else { SizingSpec::default() };
            sp.ext.sizing = keep.then_some(SizingSpec { faces, ..base });
            ch = true;
        }
        if let Some(sz) = sp.ext.sizing.as_mut().filter(|_| on) {
            egui::Grid::new("adv_sizing").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                ui.label("Max size");
                ch |= length_drag(ui, &mut sz.h_max, 0.0, 100.0, 1e-3, "Largest size; 0 takes the element size above").changed();
                ui.end_row();
                ui.label("Min size");
                ch |= length_drag(ui, &mut sz.h_min, 0.0, 100.0, 1e-4, "Smallest size; 0: max size / 64").changed();
                ui.end_row();
                ui.label("Growth rate");
                ch |= drag_f(ui, &mut sz.growth, 1.0, 3.0, 0.02, "Growth rate away from small-size sources");
                ui.end_row();
                ui.label("Curvature [°/elem]");
                ch |= drag_f(ui, &mut sz.curvature_angle_deg, 0.0, 90.0, 0.5, "One element per this normal angle; 0 switches curvature sizing off");
                ui.end_row();
                ui.label("Crease [°]");
                ch |= drag_f(ui, &mut sz.crease_deg, 1.0, 179.0, 0.5, "Turns above this angle are sharp features, not curvature");
                ui.end_row();
                ui.label("Proximity [elems]");
                ch |= drag_f(ui, &mut sz.proximity_cells, 0.0, 20.0, 0.1, "Elements across a gap between opposing faces; 0 switches it off");
                ui.end_row();
                ui.label("Passes");
                ch |= drag_u(ui, &mut sz.max_passes, 1, 20);
                ui.end_row();
            });
            ch |= ui.checkbox(&mut sz.singular_corners, "Grade towards re-entrant corners").changed();
            if sz.singular_corners {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Tip size").small());
                    ch |= length_drag(ui, &mut sz.singular_h_tip, 0.0, 100.0, 1e-4, "Size at the singular corner; 0: max size / 32").changed();
                });
            }
        }

        // --- faces with a size of their own ("Refine mesh here")
        let n_faces = sp.ext.sizing.as_ref().map_or(0, |s| s.faces.len());
        if n_faces > 0 {
            ui.label(RichText::new(format!("Refined faces ({n_faces})")).small().strong());
        }
        let mut remove = None;
        for (i, f) in sp.ext.sizing.iter_mut().flat_map(|s| s.faces.iter_mut()).enumerate() {
            ui.horizontal(|ui| {
                let (label, hint) = match &f.face {
                    GeomSelector::FaceName { name, body, .. } => (
                        body.as_ref().map_or_else(|| format!("Face {}", i + 1), |b| format!("Face {} of {b}", i + 1)),
                        format!("Name in CAD: {name}"),
                    ),
                    other => (format!("Face {}", i + 1), format!("{other:?}")),
                };
                ui.label(label).on_hover_text(hint);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icons::tool_button(ui, ic::CLOSE, 12.0, "Do not refine this face").clicked() {
                        remove = Some(i);
                    }
                    let (unit, k) = length_unit(ui.ctx());
                    let speed = if f.size > 0.0 { 0.02 * f.size } else { 1e-5 };
                    let mut shown = f.size * k;
                    let resp = numfield::bounded_drag(ui, &mut shown, 0.0, 100.0 * k, |dv| {
                        dv.speed(speed * k).custom_formatter(move |v, _| {
                            if v > 0.0 { format!("{v:.5} {unit}") } else { "auto".into() }
                        })
                    })
                    .on_hover_text("Element size at this face; 0 (auto) takes a quarter of the size elsewhere");
                    if resp.changed() {
                        f.size = shown / k;
                        ch = true;
                    }
                });
            });
        }
        if let Some(i) = remove
            && let Some(s) = sp.ext.sizing.as_mut()
        {
            s.faces.remove(i);
            if *s == SizingSpec::default() {
                sp.ext.sizing = None;
            }
            ch = true;
        }

        // --- inflation
        let mut on = sp.ext.inflation.is_some();
        if ui.checkbox(&mut on, "Inflation layers").on_hover_text("Boundary-layer prisms / hexes on the wall facets").changed() {
            sp.ext.inflation = on.then(InflationSpec::default);
            ch = true;
        }
        if let Some(inf) = sp.ext.inflation.as_mut() {
            egui::Grid::new("adv_infl").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                ui.label("First height");
                ch |= length_drag(ui, &mut inf.first_height, 0.0, 10.0, 1e-4, "First layer height; 0: derived from the total thickness").changed();
                ui.end_row();
                ui.label("Total thickness");
                ch |= length_drag(ui, &mut inf.total_thickness, 0.0, 10.0, 1e-3, "Gives the first height when that is 0, otherwise caps the sum").changed();
                ui.end_row();
                ui.label("Growth rate");
                ch |= drag_f(ui, &mut inf.growth, 1.0, 3.0, 0.01, "Height ratio of successive layers (at least 1)");
                ui.end_row();
                ui.label("Layers");
                ch |= drag_u(ui, &mut inf.layers, 1, 50);
                ui.end_row();
                ui.label("Collision share");
                ch |= drag_f(ui, &mut inf.collision_fraction, 0.05, 1.0, 0.01, "Share of the free distance across the domain the layers may use");
                ui.end_row();
            });
            ui.label(RichText::new(if inf.wall.is_empty() { "Wall: the whole boundary" } else { "Wall: selected facets (edit via MCP)" }).small().weak());
        }

        // --- virtual topology
        let mut on = sp.ext.vtopo.is_some();
        if ui.checkbox(&mut on, "Virtual topology").on_hover_text("Merge small surface patches so they do not constrain the mesh").changed() {
            sp.ext.vtopo = on.then(VtopoSpec::default);
            ch = true;
        }
        if let Some(v) = sp.ext.vtopo.as_mut() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("merge below [m² / m]").small());
                ch |= drag_f(ui, &mut v.min_size, 0.0, 100.0, 1e-6, "Merge patches smaller than this (area of solid faces, length of shell outline pieces); 0: off");
            });
            if !v.groups.is_empty() {
                ui.label(RichText::new(format!("{} of selectors (edit through the assistant tools)", viewkit::plural(v.groups.len(), "merge group"))).small().weak());
            }
        }

        // --- periodic pairs
        ui.horizontal(|ui| {
            ui.label(format!("Periodic pairs ({})", sp.ext.periodic.len()));
            if ui.add(crate::app::viewkit::mini_button("+ Add")).on_hover_text("Pair two faces under a translation or rotation and check the match").clicked() {
                let n = sp.ext.periodic.len() + 1;
                sp.ext.periodic.push(PeriodicSpec {
                    name: format!("pair{n}"),
                    src: vec![omp::fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 }],
                    dst: vec![omp::fe::Selector::Plane { point: [1.0, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 }],
                    transform: PeriodicTransform::Translation { d: [1.0, 0.0, 0.0] },
                    tol: 0.0,
                });
                ch = true;
            }
        });
        let mut remove = None;
        for (i, pr) in sp.ext.periodic.iter_mut().enumerate() {
            ui.push_id(("adv_per", i), |ui| {
                egui::CollapsingHeader::new(RichText::new(&pr.name).small()).id_salt("hdr").default_open(false).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("name").small());
                        ch |= ui.add(egui::TextEdit::singleline(&mut pr.name).desired_width(110.0)).changed();
                        if ui.add(crate::app::viewkit::mini_button("Remove")).clicked() {
                            remove = Some(i);
                        }
                    });
                    let is_rot = matches!(pr.transform, PeriodicTransform::Rotation { .. });
                    ui.horizontal(|ui| {
                        if ui.selectable_label(!is_rot, "Translation").clicked() && is_rot {
                            pr.transform = PeriodicTransform::Translation { d: [1.0, 0.0, 0.0] };
                            ch = true;
                        }
                        if ui.selectable_label(is_rot, "Rotation").clicked() && !is_rot {
                            pr.transform = PeriodicTransform::Rotation { point: [0.0; 3], axis: [0.0, 0.0, 1.0], angle_deg: 90.0 };
                            ch = true;
                        }
                    });
                    match &mut pr.transform {
                        PeriodicTransform::Translation { d } => ch |= length_v3_row(ui, "Shift", d),
                        PeriodicTransform::Rotation { point, axis, angle_deg } => {
                            ch |= length_v3_row(ui, "Axis point", point);
                            ch |= v3_row(ui, "axis dir", axis);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("angle [°]").small());
                                ch |= drag_f(ui, angle_deg, -360.0, 360.0, 0.5, "Rotation of the source face onto the target face");
                            });
                        }
                    }
                    ch |= plane_sel_row(ui, "source", &mut pr.src);
                    ch |= plane_sel_row(ui, "target", &mut pr.dst);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Match tolerance").small());
                        ch |= length_drag(ui, &mut pr.tol, 0.0, 1.0, 1e-6, "Matching tolerance; 0: 1e-6 of the mesh diagonal").changed();
                    });
                });
            });
        }
        if let Some(i) = remove {
            sp.ext.periodic.remove(i);
            ch = true;
        }

        // --- swept mesh
        let mut on = sp.ext.sweep.is_some();
        if ui.checkbox(&mut on, "Swept mesh from a 2D profile").on_hover_text("Replaces the volume mesher: the 2D asset's mesh is swept along a path into hexahedra / prisms").changed() {
            sp.ext.sweep = on.then(|| {
                let pa = all_assets.iter().filter(|a| a.dim == GeomDim::D2 && a.id != self_id).map(|a| a.id).min().unwrap_or(0);
                omp::fe::meshops::SweepSpec { profile_asset: pa, path: SweepPath::Line { dir: [0.0, 0.0, 1.0] }, layers: 8, grading: 1.0 }
            });
            ch = true;
        }
        if let Some(sw) = sp.ext.sweep.as_mut() {
            let mut profiles: Vec<(u32, &str)> = all_assets.iter().filter(|a| a.dim == GeomDim::D2 && a.id != self_id).map(|a| (a.id, a.name.as_str())).collect();
            profiles.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then(a.0.cmp(&b.0)));
            if profiles.is_empty() {
                let dark = ui.visuals().dark_mode;
                ui.label(RichText::new("No 2D geometry asset to sweep: create one first.").small().color(theme::warn(dark)));
            }
            let cur = profiles.iter().find(|p| p.0 == sw.profile_asset).map(|p| p.1.to_string()).unwrap_or_else(|| format!("#{}", sw.profile_asset));
            ui.horizontal(|ui| {
                ui.label(RichText::new("profile").small());
                egui::ComboBox::from_id_salt("adv_sweep_profile").selected_text(cur).show_ui(ui, |ui| {
                    for (id, name) in &profiles {
                        ch |= ui.selectable_value(&mut sw.profile_asset, *id, *name).changed();
                    }
                });
            });
            let is_rev = matches!(sw.path, SweepPath::Revolve { .. });
            let is_poly = matches!(sw.path, SweepPath::Polyline { .. });
            ui.horizontal(|ui| {
                if ui.selectable_label(matches!(sw.path, SweepPath::Line { .. }), "Line").clicked() && (is_rev || is_poly) {
                    sw.path = SweepPath::Line { dir: [0.0, 0.0, 1.0] };
                    ch = true;
                }
                if ui.selectable_label(is_rev, "Revolve").clicked() && !is_rev {
                    sw.path = SweepPath::Revolve { point: [0.0; 3], axis: [0.0, 1.0, 0.0], angle_deg: 90.0 };
                    ch = true;
                }
                if is_poly {
                    ui.label(RichText::new("Polyline (edit via MCP)").small().weak());
                }
            });
            match &mut sw.path {
                SweepPath::Line { dir } => ch |= length_v3_row(ui, "Direction", dir),
                SweepPath::Revolve { point, axis, angle_deg } => {
                    ch |= length_v3_row(ui, "Axis point", point);
                    ch |= v3_row(ui, "axis dir", axis);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("angle [°]").small());
                        ch |= drag_f(ui, angle_deg, -360.0, 360.0, 0.5, "Sweep angle");
                    });
                }
                SweepPath::Polyline { .. } => {}
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("layers").small());
                ch |= drag_u(ui, &mut sw.layers, 1, 1000);
                ui.label(RichText::new("grading").small());
                ch |= drag_f(ui, &mut sw.grading, 0.1, 10.0, 0.01, "Height ratio of successive layers (1: uniform)");
            });
        }

        if ui.add_enabled(active, crate::app::viewkit::mini_button("Reset advanced options")).clicked() {
            sp.ext = Default::default();
            ch = true;
        }
    });
    if ch {
        st.last_periodic = None;
    }
    ch
}

/// Progress of the meshing job with its elapsed time and a way to stop it.
fn meshing_row(ui: &mut egui::Ui, st: &mut GeomEditorState) {
    let started = st.mesh_job.as_ref().map(|job| job.1);
    if started.is_none() && st.mesh_want.is_none() {
        return;
    }
    let secs = started.map_or(0, |t| t.elapsed().as_secs());
    let mut cancel = false;
    ui.horizontal(|ui| {
        ui.spinner();
        ui.label(RichText::new(format!("Meshing… {secs} s")).small());
        cancel = ui.button("Cancel").on_hover_text("Stop meshing this geometry").clicked();
    });
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    if cancel {
        st.cancel_mesh_jobs();
        st.mesh_asked = false;
        // remembered like a failure, so that the same settings are not meshed again by themselves
        st.mesh_failed = Some((st.cached_mesh_key.clone(), omp::fe::CANCELLED.to_string()));
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step2_meshing(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    env: &ParamEnv,
    needs_mesh: bool,
    expected_shapes: &[(String, ElemShape)],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;

    let mut enabled = asset.mesh_spec.as_ref().is_some_and(|s| s.enabled);
    if ui.checkbox(&mut enabled, "Mesh this geometry").changed() {
        if enabled {
            let mut sp = asset.mesh_spec.take().unwrap_or_else(|| default_mesh_spec(asset.dim));
            sp.enabled = true;
            asset.mesh_spec = Some(sp);
        } else if let Some(sp) = asset.mesh_spec.as_mut() {
            sp.enabled = false;
        }
        discrete = true;
    }
    if needs_mesh && !enabled {
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, ic::WARNING, 14.0, theme::warn(dark));
            ui.label(
                RichText::new("A finite element part uses this geometry, so it needs a mesh.")
                    .small()
                    .color(theme::warn(dark)),
            );
        });
    } else if !needs_mesh && !enabled {
        ui.label(
            RichText::new(
                "Rigid bodies, CFD and acoustics use the geometry as it is, without a mesh.",
            )
            .small()
            .weak(),
        );
    }

    if enabled {
        let asset_id = asset.id;
        let asset_dim = asset.dim;
        let eval_ok = eval_res.as_ref().and_then(|r| r.as_ref().ok()).or(st.last_good_eval.as_ref());

        // Inspect/mutate mesh_spec without mutating on read-only preset display
        let mut trigger_remesh = false;
        {
            let sp = asset.mesh_spec.get_or_insert_with(|| default_mesh_spec(asset_dim));
            let shapes = allowed_shapes(asset_dim);
            if !shapes.iter().any(|(s, _)| *s == sp.shape) {
                sp.shape = shapes[0].0;
            }
            let (mut disp_size, mut disp_min_size, mut disp_growth) = if let Some(preset) = sp.preset
                && let Some(outcome) = eval_ok
            {
                auto_mesh_params(asset_dim, outcome, sp.shape, preset)
            } else {
                (sp.size, sp.min_size, sp.growth)
            };

            let cur_label = shapes.iter().find(|(s, _)| *s == sp.shape).map(|x| x.1).unwrap_or("Shape");
            let preset_label = match sp.preset {
                Some(p) => p.label(),
                None => "Custom",
            };

            ui.label(RichText::new(format!("Mesh density: {preset_label}")).small().strong());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                for preset in MeshPreset::ALL {
                    let on = sp.preset == Some(preset);
                    if ui.selectable_label(on, preset.label()).clicked() {
                        sp.preset = Some(preset);
                        discrete = true;
                    }
                }
            });
            ui.add_space(4.0);

            let eff_global = omp::fe::external::effective_mesher_settings();
            let can_edit_sizes = !(sp.preset.is_some() && eval_ok.is_none());
            let mut open_ext_cfg = false;
            egui::Grid::new("mesh_spec_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                ui.label("Mesher")
                    .on_hover_text(format!("Global default in Preferences: {}", eff_global.backend.label()));
                egui::ComboBox::from_id_salt(("mesh_backend_override", asset_id))
                    .selected_text(sp.backend.label())
                    .width(180.0)
                    .show_ui(ui, |ui| {
                        for mode in MeshBackendOverride::ALL {
                            if ui.selectable_value(&mut sp.backend, mode, mode.label()).changed() {
                                discrete = true;
                                trigger_remesh = true;
                                if mode == MeshBackendOverride::External {
                                    open_ext_cfg = true;
                                }
                            }
                        }
                    });
                ui.end_row();

                ui.label("Element shape");
                egui::ComboBox::from_id_salt("mesh_elem_shape").selected_text(cur_label).width(180.0).show_ui(
                    ui,
                    |ui| {
                        for &(s, lbl) in shapes {
                            if ui.selectable_value(&mut sp.shape, s, lbl).changed() {
                                discrete = true;
                            }
                        }
                    },
                );
                ui.end_row();

                ui.label("Element size");
                let sz_spd = (disp_size * 0.02).max(1e-5);
                let resp = ui
                    .add_enabled_ui(can_edit_sizes, |ui| {
                        ui.horizontal(|ui| {
                            let resp = length_drag(ui, &mut disp_size, 1e-6, 100.0, sz_spd, "");
                            length_unit_selector(ui, "geom_mesh_unit");
                            resp
                        })
                        .inner
                    })
                    .inner;
                if !can_edit_sizes {
                    resp.on_disabled_hover_text("Waiting for geometry evaluation before adjusting preset sizes");
                } else {
                    if std::mem::take(&mut st.focus_size) {
                        resp.request_focus();
                        resp.scroll_to_me(None);
                    }
                    if resp.changed() {
                        sp.preset = None;
                        sp.size = disp_size;
                        sp.min_size = disp_min_size.min(disp_size);
                        sp.growth = disp_growth;
                    }
                }
                ui.end_row();

                ui.label("Min size");
                let msz_spd = (disp_min_size * 0.02).max(1e-5);
                let mresp = ui
                    .add_enabled_ui(can_edit_sizes, |ui| {
                        length_drag(ui, &mut disp_min_size, 1e-7, 100.0, msz_spd, "")
                    })
                    .inner;
                if !can_edit_sizes {
                    mresp.on_disabled_hover_text("Waiting for geometry evaluation before adjusting preset sizes");
                } else if mresp.changed() {
                    sp.preset = None;
                    sp.size = disp_size;
                    sp.min_size = disp_min_size.min(disp_size);
                    sp.growth = disp_growth;
                }
                ui.end_row();

                ui.label("Growth rate");
                let gresp = ui
                    .add_enabled_ui(can_edit_sizes, |ui| {
                        crate::app::numfield::bounded_drag(ui, &mut disp_growth, (1.0) as f64, (3.0) as f64, |dv| {
                            dv.speed(0.02).max_decimals(3)
                        })
                    })
                    .inner;
                if !can_edit_sizes {
                    gresp.on_disabled_hover_text("Waiting for geometry evaluation before adjusting preset sizes");
                } else if gresp.changed() {
                    sp.preset = None;
                    sp.size = disp_size;
                    sp.min_size = disp_min_size.min(disp_size);
                    sp.growth = disp_growth;
                }
                ui.end_row();

                ui.label("Crease angle [°]");
                crate::app::numfield::bounded_drag(ui, &mut sp.crease_angle, (1.0) as f64, (179.0) as f64, |dv| {
                    dv.speed(0.5).max_decimals(1)
                });
                ui.end_row();
            });

            if !expected_shapes.is_empty() && !expected_shapes.iter().any(|(_, s)| *s == sp.shape) {
                let (comp_name, target_shape) = &expected_shapes[0];
                let warn_col = theme::warn(dark);
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::WARNING, 13.0, warn_col);
                    ui.label(
                        RichText::new(format!(
                            "Mesh shape {:?} does not match '{comp_name}' (expects {:?}).",
                            sp.shape, target_shape
                        ))
                        .small()
                        .color(warn_col),
                    );
                    if shapes.iter().any(|(s, _)| s == target_shape)
                        && ui.add(viewkit::mini_button("Match component")).clicked()
                    {
                        sp.shape = *target_shape;
                        discrete = true;
                        trigger_remesh = true;
                    }
                });
            }

            // Active mesher summary + inline external mesher path/settings editor
            let uses_external = match sp.backend {
                MeshBackendOverride::BuiltIn => false,
                MeshBackendOverride::External => true,
                MeshBackendOverride::Default => eff_global.backend != ExternalMesherKind::BuiltIn,
            };
            let missing_ext_backend =
                sp.backend == MeshBackendOverride::External && eff_global.backend == ExternalMesherKind::BuiltIn;
            let active_note = match sp.backend {
                MeshBackendOverride::BuiltIn => format!("Active: {}", ExternalMesherKind::BuiltIn.label()),
                MeshBackendOverride::Default => format!("Active: {} (Preferences)", eff_global.backend.label()),
                MeshBackendOverride::External => {
                    if missing_ext_backend {
                        "Global mesher is Built-in — pick an external mesher below.".to_string()
                    } else {
                        format!("Active: {}", eff_global.backend.label())
                    }
                }
            };
            ui.label(
                RichText::new(active_note)
                    .small()
                    .color(if missing_ext_backend { theme::warn(dark) } else { theme::ink_muted(dark) }),
            );

            egui::CollapsingHeader::new(RichText::new("External mesher path").small().strong())
                .id_salt(("geom_mesh_ext_cfg", asset_id))
                .default_open(uses_external)
                .open(open_ext_cfg.then_some(true))
                .show(ui, |ui| {
                    let mut mcfg = omp::fe::external::mesher_settings();
                    let mbefore = mcfg.clone();
                    let mut ext_discrete = false;

                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Global backend").small());
                        egui::ComboBox::from_id_salt(("geom_mesh_ext_backend", asset_id))
                            .selected_text(mcfg.backend.label())
                            .width(150.0)
                            .show_ui(ui, |ui| {
                                for kind in ExternalMesherKind::ALL {
                                    let lbl = kind.label();
                                    if ui.selectable_value(&mut mcfg.backend, kind, lbl).changed() {
                                        ext_discrete = true;
                                    }
                                }
                            });
                    });

                    let active_kind = mcfg.backend;
                    if active_kind != ExternalMesherKind::BuiltIn {
                        if let Some(path) = crate::app::hardware_prefs::mesher_path_mut(&mut mcfg, active_kind) {
                            let (_ch, disc) = crate::app::hardware_prefs::show_mesher_exec_controls(
                                ui,
                                "geom_mesh_insp",
                                active_kind,
                                path,
                                true,
                                dark,
                            );
                            ext_discrete |= disc;
                        }
                        match active_kind {
                            ExternalMesherKind::Gmsh | ExternalMesherKind::TetGen => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Extra args").small());
                                    let r = ui.add(
                                        egui::TextEdit::singleline(&mut mcfg.extra_args)
                                            .hint_text(if active_kind == ExternalMesherKind::Gmsh {
                                                "e.g. -algo frontal"
                                            } else {
                                                "e.g. -q1.4"
                                            })
                                            .desired_width(f32::INFINITY),
                                    );
                                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                        ext_discrete = true;
                                    }
                                });
                            }
                            ExternalMesherKind::Custom => {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Args").small())
                                        .on_hover_text(crate::app::hardware_prefs::CUSTOM_ARGS_PLACEHOLDERS_TIP);
                                    let r = ui
                                        .add(
                                            egui::TextEdit::singleline(&mut mcfg.custom_args)
                                                .hint_text("{input} -o {output} -size {size}")
                                                .desired_width(f32::INFINITY),
                                        )
                                        .on_hover_text(crate::app::hardware_prefs::CUSTOM_ARGS_PLACEHOLDERS_TIP);
                                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                        ext_discrete = true;
                                    }
                                });
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Output ext").small())
                                        .on_hover_text(crate::app::hardware_prefs::CUSTOM_EXT_TIP);
                                    let r = ui
                                        .add(
                                            egui::TextEdit::singleline(&mut mcfg.custom_output_ext)
                                                .hint_text(".msh")
                                                .desired_width(90.0),
                                        )
                                        .on_hover_text(crate::app::hardware_prefs::CUSTOM_EXT_TIP);
                                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                        ext_discrete = true;
                                    }
                                });
                            }
                            ExternalMesherKind::BuiltIn => {}
                        }
                    }

                    if ui
                        .checkbox(&mut mcfg.fallback_to_builtin, "Fallback to built-in on failure")
                        .changed()
                    {
                        ext_discrete = true;
                    }

                    if mcfg != mbefore {
                        crate::app::hardware_prefs::save_mesher_settings(mcfg);
                        if ext_discrete {
                            trigger_remesh = true;
                        } else {
                            ui.ctx().request_repaint();
                        }
                    }
                });

            ui.checkbox(&mut sp.auto_refine, "Refine curved and small features");
            let mut on = st.section.on;
            let mut section = st.section;
            viewkit::filter_card(ui, "geom_mesh_section", views::SECTION, "Section cut", &mut on, st.section.on, |ui| {
                crate::app::mag3d::section_plane_ui(ui, &mut section.axis, &mut section.pos);
            });
            st.section = SectionCut { on, ..section };
            if advanced_meshing(ui, sp, asset.id, all_assets, st, dark) {
                discrete = true;
            }

            ui.horizontal(|ui| {
                if ui.button("Mesh again").on_hover_text("Discard this mesh and make a new one").clicked() {
                    trigger_remesh = true;
                }
            });
            meshing_row(ui, st);
        }

        if trigger_remesh {
            if let Some(sp) = asset.mesh_spec.as_ref() {
                invalidate_mesh_cache(asset, sp, env, Some(all_assets));
            }
            st.last_mesh_key.clear();
            st.last_mesh = None;
            st.last_quality = None;
            st.last_report = None;
            st.mesh_failed = None;
            st.resolved_key = 0;
            st.mesh_render_cache = None;
            st.mesh_now = true;
            ui.ctx().request_repaint();
        }

        ui.separator();
        match mesh_res {
            Some(Ok(mesh)) => {
                let q = st.last_quality.get_or_insert_with(|| compute_mesh_quality(mesh));
                ui.label(RichText::new("Mesh quality").strong());
                ui.label(
                    RichText::new(format!("{} nodes · {} elements ({:?})", q.n_nodes, q.n_elems, mesh.shape)).small(),
                );
                ui.label(
                    RichText::new(format!(
                        "Scaled Jacobian: min {:.3} · mean {:.3}{}",
                        q.min_jacobian,
                        q.mean_jacobian,
                        if q.min_dihedral_deg > 0.0 {
                            format!(" · min dihedral {:.1}°", q.min_dihedral_deg)
                        } else {
                            String::new()
                        }
                    ))
                    .small(),
                );
                for note in mesh.warnings.iter().filter(|w| w.starts_with(REFINED_NOTE)) {
                    ui.label(RichText::new(note).small().weak());
                }
                for w in q.warnings.iter().filter(|w| !mesh.warnings.contains(w)).chain(&mesh.warnings).filter(|w| !w.starts_with(REFINED_NOTE)) {
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                        ui.label(RichText::new(w).small().color(theme::warn(dark)));
                    });
                }

                let rep = st.last_report.get_or_insert_with(|| omp::fe::quality::mesh_report(mesh));
                let mut stat_line = String::new();
                for key in ["aspect_ratio", "skew_equiangle", "orthogonal_quality", "scaled_jacobian"] {
                    if let Some(s) = rep.stat(key).filter(|s| s.n > 0) {
                        if !stat_line.is_empty() {
                            stat_line.push_str(" · ");
                        }
                        stat_line.push_str(&format!("{} {:.3} / {:.3}", s.label, s.min, s.max));
                    }
                }
                if !stat_line.is_empty() {
                    ui.label(RichText::new(format!("min / max: {stat_line}")).small());
                }
                if rep.n_inverted > 0 {
                    ui.colored_label(
                        theme::error(dark),
                        viewkit::plural(rep.n_inverted, "inverted or degenerate element"),
                    );
                }
                if rep.n_poor_orthogonal > 0 || rep.n_skewed > 0 {
                    ui.colored_label(
                        theme::warn(dark),
                        RichText::new(format!(
                            "{} skewed (>0.9) · {} poorly orthogonal",
                            rep.n_skewed, rep.n_poor_orthogonal
                        ))
                        .small(),
                    );
                }
                if let Some(sp) = asset.mesh_spec.as_ref()
                    && !sp.ext.periodic.is_empty()
                {
                    let key = (Arc::as_ptr(mesh) as usize, sp.ext.periodic.len());
                    if st.last_periodic.as_ref().is_none_or(|c| (c.0, c.1) != key) {
                        let rows = sp
                            .ext
                            .periodic
                            .iter()
                            .map(|pr| {
                                (
                                    pr.name.clone(),
                                    omp::fe::periodic::match_periodic(mesh, pr)
                                        .map(|p| (p.nodes.len(), p.max_error)),
                                )
                            })
                            .collect();
                        st.last_periodic = Some((key.0, key.1, rows));
                    }
                    if let Some((_, _, rows)) = &st.last_periodic {
                        for (name, r) in rows {
                            match r {
                                Ok((n, e)) => {
                                    ui.label(
                                        RichText::new(format!("periodic '{name}': {n} node pairs, max error {e:.3e} m"))
                                            .small()
                                            .color(theme::success(dark)),
                                    );
                                }
                                Err(e) => {
                                    ui.label(
                                        RichText::new(format!("periodic '{name}': {e}"))
                                            .small()
                                            .color(theme::error(dark)),
                                    );
                                }
                            }
                        }
                    }
                }
                if rep.n_inverted + rep.n_skewed > 0 {
                    ui.checkbox(&mut st.show_bad_elements, "Highlight bad elements in viewport");
                }
                let open = std::mem::take(&mut st.open_quality);
                let histograms = egui::CollapsingHeader::new(RichText::new("Quality histograms").small())
                    .default_open(false)
                    .open(open.then_some(true));
                let histograms = histograms.show(
                    ui,
                    |ui| {
                        for s in rep.stats.iter().filter(|s| s.n > 0) {
                            ui.label(
                                RichText::new(format!(
                                    "{}: min {:.3} · mean {:.3} · max {:.3}",
                                    s.label, s.min, s.mean, s.max
                                ))
                                .small(),
                            );
                            let (rect, resp) = ui.allocate_exact_size(egui::vec2(180.0, 26.0), egui::Sense::hover());
                            let top = s.counts.iter().copied().max().unwrap_or(1).max(1) as f32;
                            let w = rect.width() / s.counts.len() as f32;
                            for (i, c) in s.counts.iter().enumerate() {
                                let h = rect.height() * (*c as f32 / top);
                                let bar = egui::Rect::from_min_max(
                                    egui::pos2(rect.left() + i as f32 * w + 1.0, rect.bottom() - h),
                                    egui::pos2(rect.left() + (i + 1) as f32 * w - 1.0, rect.bottom()),
                                );
                                ui.painter().rect_filled(bar, 0.0, ui.visuals().selection.bg_fill);
                            }
                            resp.on_hover_text(format!(
                                "{}; range {} .. {}; bins {:?}",
                                viewkit::plural(s.n, "element"),
                                s.lo,
                                s.hi,
                                s.counts
                            ));
                        }
                    },
                );
                if open {
                    histograms.header_response.scroll_to_me(Some(egui::Align::TOP));
                }

                ui.separator();
                ui.label(RichText::new("Nodes of an interface").strong());
                if let Some(ref err) = st.resolved_err {
                    ui.colored_label(theme::error(dark), format!("Interface resolution error: {err}"));
                }
                if asset.interfaces.is_empty() {
                    ui.label(RichText::new("Add an interface to choose its mesh nodes by hand.").small().weak());
                } else {
                    let cur_name = st.selected_iface.clone().unwrap_or_else(|| asset.interfaces[0].name.clone());
                    ui.horizontal(|ui| {
                        ui.label("Interface");
                        egui::ComboBox::from_id_salt("node_edit_iface").selected_text(&cur_name).show_ui(ui, |ui| {
                            for iface in &asset.interfaces {
                                if ui
                                    .selectable_value(&mut st.selected_iface, Some(iface.name.clone()), &iface.name)
                                    .changed()
                                {
                                    st.pick_mode = GeomPickMode::None;
                                }
                            }
                        });
                    });
                    ui.checkbox(&mut st.node_edit, (icons::atom(ic::BRUSH), "Edit nodes"));
                    if st.node_edit {
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::Click, "Click");
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::Brush, "Brush");
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::BoxSelect, "Box");
                        });
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut st.node_polarity,
                                true,
                                RichText::new("+ Add").color(theme::success(dark)),
                            );
                            ui.selectable_value(
                                &mut st.node_polarity,
                                false,
                                RichText::new("− Remove").color(theme::error(dark)),
                            );
                            if st.node_edit_mode == NodeEditMode::Brush {
                                ui.label("r");
                                let spd = (st.brush_radius * 0.02).max(1e-5);
                                if crate::app::numfield::bounded_drag(
                                    ui,
                                    &mut st.brush_radius,
                                    (1e-6) as f64,
                                    (1e4) as f64,
                                    |dv| dv.speed(spd).suffix(" m").max_decimals(5),
                                )
                                .changed()
                                {
                                    st.brush_radius_custom = true;
                                }
                            }
                        });
                    }
                    let resolved_sel = st.resolved_ifaces.iter().find(|r| r.name == cur_name);
                    let auto_n = resolved_sel.map(|r| r.auto_nodes.len()).unwrap_or(0);
                    let total_n = resolved_sel.map(|r| r.nodes.len()).unwrap_or(0);
                    let (add_n, rem_n) = asset
                        .node_overrides
                        .iter()
                        .find(|o| o.interface_name == cur_name)
                        .map(|o| (o.add_nodes.len(), o.remove_nodes.len()))
                        .unwrap_or((0, 0));
                    ui.label(
                        RichText::new(format!(
                            "Auto: {auto_n}  ·  + Added: {add_n}  ·  − Removed: {rem_n}  ·  Final: {total_n}"
                        ))
                        .small(),
                    );
                    if let Some(r) = resolved_sel {
                        for um in &r.unmapped_overrides {
                            ui.horizontal_wrapped(|ui| {
                                icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                                ui.label(RichText::new(um).small().color(theme::warn(dark)));
                            });
                        }
                    }
                    if (add_n > 0 || rem_n > 0) && ui.add(crate::app::viewkit::mini_button("Clear overrides")).clicked() {
                        asset.node_overrides.retain(|o| o.interface_name != cur_name);
                        st.resolved_key = 0;
                        discrete = true;
                    }
                }
            }
            Some(Err(e)) => {
                let cancelled = e == omp::fe::CANCELLED;
                if cancelled {
                    ui.label(RichText::new("Meshing was cancelled").weak());
                } else {
                    ui.colored_label(theme::error(dark), format!("Meshing failed: {e}"));
                }
                if ui.button(if cancelled { "Mesh" } else { "Retry" }).clicked() {
                    st.mesh_failed = None;
                    st.mesh_now = true;
                }
            }
            None => {
                ui.label(RichText::new("No mesh yet").small().weak());
            }
        }
    }

    discrete
}

/// Prominent diagnostic warning card for any persistent `GeomSelector::FaceName` interfaces whose
/// face name disappeared after a CAD rebuild. Never auto-repairs silently: offers explicit
/// `Re-pick face` and (when a nearest-face hint is available) `Snap to nearest face` buttons.
fn show_unresolved_interfaces_banner(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    unresolved: &[UnresolvedInterface],
    dark: bool,
) -> bool {
    let mut discrete = false;
    let warn_col = theme::warn(dark);
    let warn_bg = warn_col.gamma_multiply(if dark { 0.14 } else { 0.10 });
    egui::Frame::new()
        .fill(warn_bg)
        .stroke(egui::Stroke::new(1.0, warn_col.gamma_multiply(0.55)))
        .corner_radius(theme::r_sm())
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                icons::show(ui, ic::WARNING, 14.0, warn_col);
                ui.label(
                    RichText::new(format!(
                        "{} unresolved face interface{}",
                        unresolved.len(),
                        if unresolved.len() == 1 { "" } else { "s" }
                    ))
                    .small()
                    .strong()
                    .color(warn_col),
                );
            });
            for item in unresolved {
                ui.add_space(3.0);
                ui.label(
                    RichText::new(format!(
                        "Interface '{}' is missing face '{}'",
                        item.interface_name, item.missing_face_name
                    ))
                    .small(),
                );
                ui.horizontal_wrapped(|ui| {
                    if ui.add(crate::app::viewkit::mini_button("Re-pick face"))
                        .on_hover_text("Select a replacement face directly in the 3D viewport")
                        .clicked()
                    {
                        st.stage = GeomEditorStage::InterfacesRegions;
                        st.step = GeomStep::Setup;
                        st.node_edit = false;
                        st.selected_iface = Some(item.interface_name.clone());
                        st.pick_mode = GeomPickMode::PickFace;
                        st.set_status(format!(
                            "Click a replacement face in the viewport for interface '{}'",
                            item.interface_name
                        ));
                    }
                    if let Some(ref sug_name) = item.suggested_face_name {
                        let tip = match item.suggested_face_id {
                            Some(fid) => format!("Replace missing face with nearest candidate '{sug_name}' (face #{fid})"),
                            None => format!("Replace missing face with nearest candidate '{sug_name}'"),
                        };
                        if ui.add(crate::app::viewkit::mini_button("Snap to nearest face")).on_hover_text(tip).clicked() {
                            if let Some(iface) = asset.interfaces.iter_mut().find(|i| i.name == item.interface_name) {
                                for sel in &mut iface.selectors {
                                    if let GeomSelector::FaceName { name, .. } = sel
                                        && name == &item.missing_face_name
                                    {
                                        *name = sug_name.clone();
                                        st.resolved_key = 0;
                                        discrete = true;
                                    }
                                }
                            }
                            st.set_status(format!(
                                "Snapped interface '{}' to face '{sug_name}'",
                                item.interface_name
                            ));
                        }
                    }
                });
            }
        });
    discrete
}
