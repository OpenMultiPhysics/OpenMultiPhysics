//! Geometry Editor inspector panel: Step 1 (Setup / Feature Tree / Regions / Interfaces) and Step 2 (Meshing & Node Overrides).

use super::op_editors::{geom_op_editor, geom_sel_editor};
use super::state::*;
use crate::app::icons::{self, ui as ic};
use crate::app::numfield;
use crate::app::props::{ExprCtx, num_edit};
use crate::app::theme;
use eframe::egui::{self, RichText, vec2};
use omp::fe::Mesh;
use omp::fe::select::{DEFAULT_CREASE_ANGLE, DEFAULT_TANGENT_ANGLE};
use omp::geom::eval::EvalOutcome;
use omp::geom::mesh::{auto_mesh_params, compute_mesh_quality, invalidate_mesh_cache};
use omp::geom::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomSelector, GeometryAsset, MeshPreset,
    MeshSpec, ParamEnv, RegionTag,
};
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

// ============================================================================
// Inspector panel (Step 1: Setup, Step 2: Meshing & Node Overrides)
// ============================================================================

#[allow(dead_code)]
pub(super) fn inspector_panel(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    env: &ParamEnv,
    needs_mesh: bool,
    consumer_names: &[String],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> (bool, Vec<PendingRename>, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let mut actions = Vec::new();
    let dark = ui.visuals().dark_mode;

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let (tag, col) = theme::dim_badge(asset.dim, dark);
        ui.label(RichText::new(tag).monospace().strong().color(col));
        ui.add(egui::TextEdit::singleline(&mut asset.name).desired_width(f32::INFINITY));
    });
    ui.add_space(4.0);
    // Two-step segmented switcher (wraps cleanly in narrow sidebars)
    ui.horizontal_wrapped(|ui| {
        if ui.selectable_label(st.step == GeomStep::Setup, RichText::new("1. Setup & Interfaces").strong()).clicked() {
            st.step = GeomStep::Setup;
            st.node_edit = false;
            st.last_brush_pt = None;
        }
        let step2_lbl = if needs_mesh { "2. Meshing (required)" } else { "2. Meshing (optional)" };
        if ui.selectable_label(st.step == GeomStep::Meshing, RichText::new(step2_lbl).strong()).clicked() {
            st.step = GeomStep::Meshing;
            st.pick_mode = GeomPickMode::None;
        }
    });
    ui.separator();

    egui::ScrollArea::vertical().id_salt("geom_inspector_scroll").auto_shrink([false, false]).show(ui, |ui| {
        match st.step {
            GeomStep::Setup => {
                let (dc, rens, acts) = step1_setup(ui, asset, all_assets, st, ex, consumer_names, eval_res);
                discrete |= dc;
                renames.extend(rens);
                actions.extend(acts);
            }
            GeomStep::Meshing => {
                discrete |= step2_meshing(ui, asset, all_assets, st, env, needs_mesh, eval_res, mesh_res);
            }
        }
    });

    if !st.status.is_empty() {
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new(&st.status).small().color(theme::info(dark)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icons::tool_button(ui, ic::CLOSE, 11.0, "Dismiss message").clicked() {
                    st.clear_status();
                }
            });
        });
    }

    (discrete, renames, actions)
}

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
    let mut mv: Option<(usize, isize)> = None;
    let mut del: Option<usize> = None;
    let mut dup: Option<usize> = None;

    if let Some(i) = st.selected_feature.filter(|&i| i < n_feats) {
        let feat = &mut asset.features[i];
        ui.horizontal_wrapped(|ui| {
            if ui.checkbox(&mut feat.enabled, "Enabled").changed() {
                discrete = true;
            }
            ui.label(RichText::new(geom_op_name(&feat.shape)).small().weak());
            if i > 0 && icons::tool_button(ui, ic::ARROW_UP, 13.0, "Move feature up").clicked() {
                mv = Some((i, -1));
            }
            if i + 1 < n_feats && icons::tool_button(ui, ic::CHEVRON_DOWN, 13.0, "Move feature down").clicked() {
                mv = Some((i, 1));
            }
            if icons::tool_button(ui, ic::COPY, 13.0, "Duplicate feature").clicked() {
                dup = Some(i);
            }
            if icons::tool_button(ui, ic::TRASH, 13.0, "Delete feature").clicked() {
                del = Some(i);
            }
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

/// Right-docked Mesh & Interfaces Inspector contents (focused strictly on Regions, Interfaces,
/// Meshing, Quality Diagnostics, and Node Overrides — feature editing lives in CAD).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mesh_interfaces_inspector_contents(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    env: &ParamEnv,
    needs_mesh: bool,
    consumer_names: &[String],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> (bool, Vec<PendingRename>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let dark = ui.visuals().dark_mode;

    // Clean segmented switcher: Interfaces & Regions vs Meshing
    ui.horizontal_wrapped(|ui| {
        if ui
            .selectable_label(st.step == GeomStep::Setup, RichText::new("Interfaces & regions").strong())
            .clicked()
        {
            st.step = GeomStep::Setup;
            st.node_edit = false;
            st.last_brush_pt = None;
        }
        let mesh_lbl = if needs_mesh { "Meshing (required)" } else { "Meshing" };
        if ui.selectable_label(st.step == GeomStep::Meshing, RichText::new(mesh_lbl).strong()).clicked() {
            st.step = GeomStep::Meshing;
            st.pick_mode = GeomPickMode::None;
        }
    });
    ui.separator();

    match st.step {
        GeomStep::Setup => {
            step1_eval_summary(ui, asset, st, eval_res);
            let (dc_r, rens_r) = step1_regions_section(ui, asset);
            discrete |= dc_r;
            renames.extend(rens_r);
            let (dc_i, rens_i) = step1_interfaces_section(ui, asset, st, consumer_names);
            discrete |= dc_i;
            renames.extend(rens_i);
        }
        GeomStep::Meshing => {
            discrete |= step2_meshing(ui, asset, all_assets, st, env, needs_mesh, eval_res, mesh_res);
        }
    }

    if !st.status.is_empty() {
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new(&st.status).small().color(theme::info(dark)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icons::tool_button(ui, ic::CLOSE, 11.0, "Dismiss message").clicked() {
                    st.clear_status();
                }
            });
        });
    }

    (discrete, renames)
}

#[allow(dead_code)]
pub(super) fn step1_setup(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    consumer_names: &[String],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
) -> (bool, Vec<PendingRename>, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let mut actions = Vec::new();

    step1_eval_summary(ui, asset, st, eval_res);

    // 2D plane transform
    if asset.dim == GeomDim::D2 {
        egui::CollapsingHeader::new(RichText::new("Sketch Plane (3D placement)").strong())
            .id_salt(("geom_plane", asset.id))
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
    }

    let (dc_f, rens_f, acts_f) = step1_feature_tree(ui, asset, all_assets, st, ex);
    discrete |= dc_f;
    renames.extend(rens_f);
    actions.extend(acts_f);

    let (dc_r, rens_r) = step1_regions_section(ui, asset);
    discrete |= dc_r;
    renames.extend(rens_r);

    let (dc_i, rens_i) = step1_interfaces_section(ui, asset, st, consumer_names);
    discrete |= dc_i;
    renames.extend(rens_i);

    (discrete, renames, actions)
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

pub(super) fn step1_feature_tree(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
) -> (bool, Vec<PendingRename>, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let mut actions = Vec::new();
    let asset_id = asset.id;
    let asset_dim = asset.dim;

    egui::CollapsingHeader::new(RichText::new(format!("Features ({})", asset.features.len())).strong())
        .id_salt(("geom_feats", asset_id))
        .default_open(true)
        .show(ui, |ui| {
            let mut mv: Option<(usize, isize)> = None;
            let mut del: Option<usize> = None;
            let mut dup: Option<usize> = None;
            let reg_names: Vec<String> = asset.regions.iter().map(|r| r.name.clone()).collect();
            let feat_choices: Vec<(u32, String)> = asset
                .features
                .iter()
                .map(|f| {
                    let lbl =
                        if f.name.trim().is_empty() { geom_op_name(&f.shape).to_string() } else { f.name.clone() };
                    (f.id, lbl)
                })
                .collect();
            let n_feats = asset.features.len();

            for (i, feat) in asset.features.iter_mut().enumerate() {
                let sel = st.selected_feature == Some(i);
                let item_id = ui.make_persistent_id(("geom_feat_item", asset_id, feat.id));
                let cstate = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), item_id, false);
                let was_open = cstate.is_open();
                let display_name =
                    if feat.name.trim().is_empty() { geom_op_name(&feat.shape) } else { feat.name.as_str() };
                let mut name_text = RichText::new(display_name);
                if !feat.enabled {
                    name_text = name_text.weak().strikethrough();
                }
                let mut name_clicked = false;
                cstate
                    .show_header(ui, |ui| {
                        ui.label(RichText::new(format!("#{}", feat.id)).monospace().small().weak());
                        if ui.selectable_label(sel, name_text).clicked() {
                            st.selected_feature = Some(i);
                            name_clicked = true;
                        }
                    })
                    .body(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if ui.checkbox(&mut feat.enabled, "Enabled").changed() {
                                    discrete = true;
                                }
                                ui.label(RichText::new(geom_op_name(&feat.shape)).small().weak());
                                if i > 0 && icons::tool_button(ui, ic::ARROW_UP, 13.0, "Move feature up").clicked() {
                                    mv = Some((i, -1));
                                }
                                if i + 1 < n_feats
                                    && icons::tool_button(ui, ic::CHEVRON_DOWN, 13.0, "Move feature down").clicked()
                                {
                                    mv = Some((i, 1));
                                }
                                if icons::tool_button(ui, ic::COPY, 13.0, "Duplicate feature").clicked() {
                                    dup = Some(i);
                                }
                                if icons::tool_button(ui, ic::TRASH, 13.0, "Delete feature").clicked() {
                                    del = Some(i);
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label("Name");
                                if let Some(new) =
                                    buffered_rename_edit(ui, ("feat_rename", asset_id, feat.id), &feat.name, 150.0)
                                {
                                    renames.push(PendingRename::Feature { old: feat.name.clone(), new });
                                    discrete = true;
                                }
                            });
                            if !is_modifier(&feat.shape) && asset_dim != GeomDim::D1 {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Op");
                                    egui::ComboBox::from_id_salt(("feat_op", feat.id))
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
                                        egui::ComboBox::from_id_salt(("feat_reg", feat.id))
                                            .selected_text(cur_r)
                                            .width(95.0)
                                            .show_ui(ui, |ui| {
                                                if ui.selectable_label(feat.region.is_none(), "(default)").clicked() {
                                                    feat.region = None;
                                                    discrete = true;
                                                }
                                                for rn in &reg_names {
                                                    if ui
                                                        .selectable_label(
                                                            feat.region.as_deref() == Some(rn.as_str()),
                                                            rn,
                                                        )
                                                        .clicked()
                                                    {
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
                                    egui::ComboBox::from_id_salt(("feat_reg1", feat.id)).selected_text(cur_r).show_ui(
                                        ui,
                                        |ui| {
                                            if ui.selectable_label(feat.region.is_none(), "(default)").clicked() {
                                                feat.region = None;
                                                discrete = true;
                                            }
                                            for rn in &reg_names {
                                                if ui
                                                    .selectable_label(feat.region.as_deref() == Some(rn.as_str()), rn)
                                                    .clicked()
                                                {
                                                    feat.region = Some(rn.clone());
                                                    discrete = true;
                                                }
                                            }
                                        },
                                    );
                                });
                            }
                            let fid = feat.id;
                            let (dc, acts) =
                                geom_op_editor(ui, &mut feat.shape, fid, all_assets, asset_id, &feat_choices, st, ex);
                            discrete |= dc;
                            actions.extend(acts);
                        });
                    });
                if name_clicked {
                    let mut cs =
                        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), item_id, false);
                    cs.toggle(ui);
                    cs.store(ui.ctx());
                } else {
                    let cs = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), item_id, false);
                    if !was_open && cs.is_open() {
                        st.selected_feature = Some(i);
                    }
                }
            }
            if asset.features.is_empty() {
                ui.label(RichText::new("No features yet. Add a primitive or import below.").weak());
            }

            ui.horizontal_wrapped(|ui| {
                ui.menu_button("+ Add feature", |ui| {
                    for (label, shape, op) in feature_templates(asset_dim) {
                        if ui.button(label).clicked() {
                            let nid = asset.alloc_feature_id();
                            let name = format!("{label}{nid}");
                            asset.features.push(GeomFeature { id: nid, name, enabled: true, op, region: None, shape });
                            let new_id = ui.make_persistent_id(("geom_feat_item", asset_id, nid));
                            let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                new_id,
                                true,
                            );
                            cs.set_open(true);
                            cs.store(ui.ctx());
                            st.selected_feature = Some(asset.features.len() - 1);
                            discrete = true;
                            ui.close();
                        }
                    }
                });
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
                let new_id = ui.make_persistent_id(("geom_feat_item", asset_id, nid));
                let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), new_id, true);
                cs.set_open(true);
                cs.store(ui.ctx());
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
        });

    (discrete, renames, actions)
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
                RichText::new("Named sub-regions for multi-material FEA or fluid/solid partitions.").small().weak(),
            );
            let mut rm_reg = None;
            let mut seen_names: HashMap<String, usize> = HashMap::new();
            for (ri, reg) in asset.regions.iter_mut().enumerate() {
                let occ = *seen_names.entry(reg.name.clone()).and_modify(|c| *c += 1).or_insert(0);
                let item_id = ui.make_persistent_id(("geom_reg_item", asset_id, reg.name.as_str(), occ));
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
                                    let new_id =
                                        ui.make_persistent_id(("geom_reg_item", asset_id, new.as_str(), 0usize));
                                    migrate_collapse_id(ui.ctx(), item_id, new_id);
                                    renames.push(PendingRename::Region { old: reg.name.clone(), new });
                                    discrete = true;
                                }
                                if icons::tool_button(ui, ic::TRASH, 13.0, "Delete region").clicked() {
                                    rm_reg = Some(ri);
                                }
                            });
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
            if ui.small_button("+ Add region").clicked() {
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
                "Not bound to a component yet — bind this geometry to a component to expose these interfaces on the model map.".to_string()
            } else {
                format!(
                    "Exposed as interfaces on: {}.",
                    consumer_names.join(", ")
                )
            };
            ui.label(RichText::new(usage_note).small().weak());
            let mut rm_iface = None;
            let regions_snap = asset.regions.clone();
            let mut seen_names: HashMap<String, usize> = HashMap::new();
            for (ii, iface) in asset.interfaces.iter_mut().enumerate() {
                let occ = *seen_names.entry(iface.name.clone()).and_modify(|c| *c += 1).or_insert(0);
                let sel = st.selected_iface.as_deref() == Some(iface.name.as_str());
                let item_id = ui.make_persistent_id(("geom_iface_item", asset_id, iface.name.as_str(), occ));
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
                                    rm_iface = Some(ii);
                                }
                            });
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
                asset.node_overrides.retain(|o| o.interface_name != removed);
                st.resolved_key = 0;
                if st.selected_iface.as_deref() == Some(removed.as_str()) {
                    st.selected_iface = asset.interfaces.first().map(|i| i.name.clone());
                    st.pick_mode = GeomPickMode::None;
                    st.node_edit = false;
                }
                discrete = true;
            }
            if ui.small_button("+ Add interface").clicked() {
                let mut n = asset.interfaces.len() + 1;
                while asset.interfaces.iter().any(|i| i.name == format!("iface_{n}")) {
                    n += 1;
                }
                let name = format!("iface_{n}");
                let entity_kind = match asset_dim {
                    GeomDim::D1 => GeomEntityKind::Point,
                    GeomDim::D2 => GeomEntityKind::Line,
                    GeomDim::D3 => GeomEntityKind::Face,
                };
                asset.interfaces.push(GeomInterfaceDef {
                    name: name.clone(),
                    entity_kind,
                    selectors: Vec::new(),
                    surface_only: true,
                    frame_axis: None,
                    default_domain: None,
                });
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
            ui.label(RichText::new(format!("{label}: {} selector(s) (edit via MCP)", sel.len())).small().weak());
            if ui.small_button(format!("Replace {label} by a plane")).clicked() {
                *sel = vec![omp::fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 }];
                ch = true;
            }
            return ch;
        }
    }
    if let [omp::fe::Selector::Plane { point, normal, tol }] = sel.as_mut_slice() {
        ui.label(RichText::new(format!("{label} plane")).small().strong());
        ch |= v3_row(ui, "point [m]", point);
        ch |= v3_row(ui, "normal", normal);
        ui.horizontal(|ui| {
            ui.label(RichText::new("tol [m]").small());
            ch |= drag_f(ui, tol, 1e-9, 1.0, 1e-5, "Distance of nodes from the plane");
        });
    }
    ch
}

/// "Advanced meshing" section of the mesh settings: curvature / proximity sizing, inflation layers,
/// virtual topology, periodic pairs, swept mesh and the readout of the resulting mesh. Returns true
/// when an option changed (remeshes).
pub(super) fn advanced_meshing(
    ui: &mut egui::Ui,
    sp: &mut MeshSpec,
    self_id: u32,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
    dark: bool,
) -> bool {
    use omp::fe::inflation::InflationSpec;
    use omp::fe::periodic::{PeriodicSpec, PeriodicTransform};
    use omp::fe::sizing::SizingSpec;
    use omp::fe::sweep::SweepPath;
    use omp::fe::vtopo::VtopoSpec;
    let mut ch = false;
    let active = !sp.ext.is_default();
    let title = if active { "Advanced meshing (active)" } else { "Advanced meshing" };
    egui::CollapsingHeader::new(RichText::new(title).strong()).id_salt("adv_mesh").default_open(active).show(ui, |ui| {
        ui.label(RichText::new("Applied after the mesher, in the order: virtual topology, size field, inflation, periodic check. Sizing and inflation need triangle / tetrahedron / quad / hex meshes.").small().weak());

        // --- curvature / proximity sizing
        let mut on = sp.ext.sizing.is_some();
        if ui.checkbox(&mut on, "Curvature / proximity sizing").on_hover_text("Bisect elements towards a size field built from the boundary").changed() {
            sp.ext.sizing = on.then(SizingSpec::default);
            ch = true;
        }
        if let Some(sz) = sp.ext.sizing.as_mut() {
            egui::Grid::new("adv_sizing").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                ui.label("Max size [m]");
                ch |= drag_f(ui, &mut sz.h_max, 0.0, 100.0, 1e-3, "Largest size; 0 takes the element size above");
                ui.end_row();
                ui.label("Min size [m]");
                ch |= drag_f(ui, &mut sz.h_min, 0.0, 100.0, 1e-4, "Smallest size; 0: max size / 64");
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
                    ui.label(RichText::new("tip size [m]").small());
                    ch |= drag_f(ui, &mut sz.singular_h_tip, 0.0, 100.0, 1e-4, "Size at the singular corner; 0: max size / 32");
                });
            }
        }

        // --- inflation
        let mut on = sp.ext.inflation.is_some();
        if ui.checkbox(&mut on, "Inflation layers").on_hover_text("Boundary-layer prisms / hexes on the wall facets").changed() {
            sp.ext.inflation = on.then(InflationSpec::default);
            ch = true;
        }
        if let Some(inf) = sp.ext.inflation.as_mut() {
            egui::Grid::new("adv_infl").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                ui.label("First height [m]");
                ch |= drag_f(ui, &mut inf.first_height, 0.0, 10.0, 1e-4, "First layer height; 0: derived from the total thickness");
                ui.end_row();
                ui.label("Total thickness [m]");
                ch |= drag_f(ui, &mut inf.total_thickness, 0.0, 10.0, 1e-3, "Gives the first height when that is 0, otherwise caps the sum");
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
                ui.label(RichText::new(format!("{} merge group(s) of selectors (edit via MCP)", v.groups.len())).small().weak());
            }
        }

        // --- periodic pairs
        ui.horizontal(|ui| {
            ui.label(format!("Periodic pairs ({})", sp.ext.periodic.len()));
            if ui.small_button("+ Add").on_hover_text("Pair two faces under a translation or rotation and check the match").clicked() {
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
                        if ui.small_button("Remove").clicked() {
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
                        PeriodicTransform::Translation { d } => ch |= v3_row(ui, "shift [m]", d),
                        PeriodicTransform::Rotation { point, axis, angle_deg } => {
                            ch |= v3_row(ui, "axis point [m]", point);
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
                        ui.label(RichText::new("match tol [m]").small());
                        ch |= drag_f(ui, &mut pr.tol, 0.0, 1.0, 1e-6, "Matching tolerance; 0: 1e-6 of the mesh diagonal");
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
                SweepPath::Line { dir } => ch |= v3_row(ui, "direction [m]", dir),
                SweepPath::Revolve { point, axis, angle_deg } => {
                    ch |= v3_row(ui, "axis point [m]", point);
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

        if ui.add_enabled(active, egui::Button::new("Reset advanced options").small()).clicked() {
            sp.ext = Default::default();
            ch = true;
        }

        // --- readout
        ui.separator();
        match mesh_res {
            Some(Ok(mesh)) => {
                let rep = st.last_report.get_or_insert_with(|| omp::fe::quality::mesh_report(mesh));
                ui.label(RichText::new(format!("{} nodes · {} elements", rep.n_nodes, rep.n_elems)).small());
                let mut line = String::new();
                for key in ["aspect_ratio", "skew_equiangle", "orthogonal_quality", "scaled_jacobian"] {
                    if let Some(s) = rep.stat(key).filter(|s| s.n > 0) {
                        if !line.is_empty() {
                            line.push_str(" · ");
                        }
                        line.push_str(&format!("{} {:.3} / {:.3}", s.label, s.min, s.max));
                    }
                }
                if !line.is_empty() {
                    ui.label(RichText::new(format!("min / max: {line}")).small());
                }
                if rep.n_inverted + rep.n_skewed + rep.n_poor_orthogonal > 0 {
                    ui.colored_label(theme::warn(dark), RichText::new(format!("{} inverted · {} skewed (>0.9) · {} poorly orthogonal", rep.n_inverted, rep.n_skewed, rep.n_poor_orthogonal)).small());
                }
                if !sp.ext.periodic.is_empty() {
                    let key = (Arc::as_ptr(mesh) as usize, sp.ext.periodic.len());
                    if st.last_periodic.as_ref().is_none_or(|c| (c.0, c.1) != key) {
                        let rows = sp.ext.periodic.iter().map(|pr| (pr.name.clone(), omp::fe::periodic::match_periodic(mesh, pr).map(|p| (p.nodes.len(), p.max_error)))).collect();
                        st.last_periodic = Some((key.0, key.1, rows));
                    }
                    if let Some((_, _, rows)) = &st.last_periodic {
                        for (name, r) in rows {
                            match r {
                                Ok((n, e)) => {
                                    ui.label(RichText::new(format!("periodic '{name}': {n} node pairs, max error {e:.3e} m")).small().color(theme::success(dark)));
                                }
                                Err(e) => {
                                    ui.label(RichText::new(format!("periodic '{name}': {e}")).small().color(theme::error(dark)));
                                }
                            }
                        }
                    }
                }
            }
            Some(Err(e)) => {
                ui.label(RichText::new(format!("Mesh failed: {e}")).small().color(theme::error(dark)));
            }
            None => {
                ui.label(RichText::new("No mesh yet").small().weak());
            }
        }
    });
    if ch {
        st.last_periodic = None;
    }
    ch
}

pub(super) fn step2_meshing(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    env: &ParamEnv,
    needs_mesh: bool,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;

    let mut enabled = asset.mesh_spec.as_ref().is_some_and(|s| s.enabled);
    if ui.checkbox(&mut enabled, "Enable Mesh (Step 2)").changed() {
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
                RichText::new("A bound FEA component requires Step 2 meshing to be enabled.")
                    .small()
                    .color(theme::warn(dark)),
            );
        });
    } else if !needs_mesh && !enabled {
        ui.label(
            RichText::new(
                "Rigid bodies, CFD, and acoustic components work directly from Step 1 CAD/surfaces without meshing.",
            )
            .small()
            .weak(),
        );
    }

    if enabled {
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

            egui::Grid::new("mesh_spec_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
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

                ui.label("Element size [m]");
                let sz_spd = (disp_size * 0.02).max(1e-5);
                if crate::app::numfield::bounded_drag(ui, &mut disp_size, (1e-6) as f64, (100.0) as f64, |dv| {
                    dv.speed(sz_spd).max_decimals(5)
                })
                .changed()
                {
                    sp.preset = None;
                    sp.size = disp_size;
                    sp.min_size = disp_min_size.min(disp_size);
                    sp.growth = disp_growth;
                }
                ui.end_row();

                ui.label("Min size [m]");
                let msz_spd = (disp_min_size * 0.02).max(1e-5);
                if crate::app::numfield::bounded_drag(ui, &mut disp_min_size, (1e-7) as f64, (100.0) as f64, |dv| {
                    dv.speed(msz_spd).max_decimals(5)
                })
                .changed()
                {
                    sp.preset = None;
                    sp.size = disp_size;
                    sp.min_size = disp_min_size.min(disp_size);
                    sp.growth = disp_growth;
                }
                ui.end_row();

                ui.label("Growth rate");
                if crate::app::numfield::bounded_drag(ui, &mut disp_growth, (1.0) as f64, (3.0) as f64, |dv| {
                    dv.speed(0.02).max_decimals(3)
                })
                .changed()
                {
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
            ui.checkbox(&mut sp.auto_refine, "Auto-refine curved & small features");
            if advanced_meshing(ui, sp, asset.id, all_assets, st, mesh_res, dark) {
                discrete = true;
            }

            ui.horizontal(|ui| {
                if ui.button("Mesh Now").on_hover_text("Invalidate mesh cache and force a fresh remesh").clicked() {
                    trigger_remesh = true;
                }
                if st.mesh_job.is_some() {
                    ui.spinner();
                    ui.label(RichText::new("Meshing…").small());
                }
            });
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
            st.mesh_2d_cache = None;
            st.mesh_now = true;
            ui.ctx().request_repaint();
        }

        ui.separator();
        match mesh_res {
            Some(Ok(mesh)) => {
                let q = st.last_quality.get_or_insert_with(|| compute_mesh_quality(mesh));
                ui.label(RichText::new("Mesh Diagnostics").strong());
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
                for w in q.warnings.iter().chain(&mesh.warnings) {
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                        ui.label(RichText::new(w).small().color(theme::warn(dark)));
                    });
                }

                let rep = st.last_report.get_or_insert_with(|| omp::fe::quality::mesh_report(mesh));
                if rep.n_inverted > 0 {
                    ui.colored_label(
                        theme::error(dark),
                        format!("{} inverted or degenerate element(s)", rep.n_inverted),
                    );
                }
                if rep.n_inverted + rep.n_skewed > 0 {
                    ui.checkbox(&mut st.show_bad_elements, "Highlight bad elements in viewport");
                }
                egui::CollapsingHeader::new(RichText::new("Quality histograms").small()).default_open(false).show(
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
                                "{} element(s); range {} .. {}; bins {:?}",
                                s.n, s.lo, s.hi, s.counts
                            ));
                        }
                    },
                );

                ui.separator();
                ui.label(RichText::new("Interface Node Overrides").strong());
                if let Some(ref err) = st.resolved_err {
                    ui.colored_label(theme::error(dark), format!("Interface resolution error: {err}"));
                }
                if asset.interfaces.is_empty() {
                    ui.label(RichText::new("Add an interface in Step 1 to edit its mesh nodes.").small().weak());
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
                    ui.checkbox(&mut st.node_edit, (icons::atom(ic::BRUSH), "Node Edit mode"));
                    if st.node_edit {
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::Click, "Click");
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::Brush, "Brush");
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::BoxSelect, "Box Select");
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
                    if (add_n > 0 || rem_n > 0) && ui.small_button("Clear overrides").clicked() {
                        asset.node_overrides.retain(|o| o.interface_name != cur_name);
                        st.resolved_key = 0;
                        discrete = true;
                    }
                }
            }
            Some(Err(e)) => {
                ui.colored_label(theme::error(dark), format!("Meshing failed: {e}"));
                if ui.button("Retry").clicked() {
                    st.mesh_failed = None;
                    st.mesh_now = true;
                }
            }
            None => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Preparing mesh…");
                });
            }
        }
    }

    discrete
}
