//! Parametric `GeomOp`, `ImportSource`, `ExtrudeTarget`, and `GeomSelector` editor widgets.

use super::state::*;
use crate::app::icons::{self, ui as ic};
use crate::app::numfield;
use crate::app::props::{self, ExprCtx, expr_edit, num_edit};
use crate::app::theme;
use eframe::egui::{self, RichText};
use omp::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeomSelector, GeometryAsset, ImportSource, ParamNum,
    ParamV2, ParamV3, RegionTag, v2_num, v3_num,
};
use omp::geom2d::Seg;
use std::hash::Hash;
use std::path::PathBuf;

pub(super) fn param_num_edit(ui: &mut egui::Ui, p: &mut ParamNum, unit: &str, ex: &ExprCtx) -> bool {
    let mut discrete = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        match p {
            ParamNum::Num(v) => {
                if unit.is_empty() {
                    num_edit(ui, v);
                } else {
                    let uid = ui.scope_id().with("pnum_unit");
                    let mut disp = ui.data_mut(|d| d.get_temp::<String>(uid)).unwrap_or_default();
                    let disp_before = disp.clone();
                    props::num_with_unit(ui, uid, v, unit, &mut disp);
                    if disp != disp_before {
                        ui.data_mut(|d| d.insert_temp(uid, disp));
                    }
                }
                if ui.add(egui::Button::selectable(false, "fx"))
                    .on_hover_text("Enter parametric expression using Case Setup parameters or [units]")
                    .clicked()
                {
                    *p = ParamNum::Expr(v.to_string());
                    discrete = true;
                }
            }
            ParamNum::Expr(s) => {
                expr_edit(ui, s, ex, unit, 92.0, "expr");
                let eval_res = ex.cases.eval_attr(s, ex.case, unit);
                let valid = eval_res.as_ref().is_ok_and(|v| v.is_finite());
                let btn = ui
                    .add_enabled(valid, egui::Button::selectable(true, "fx"))
                    .on_hover_text("Switch back to fixed number")
                    .on_disabled_hover_text(match &eval_res {
                        Ok(_) => "Cannot convert: expression evaluates to a non-finite value".to_string(),
                        Err(e) => format!("Cannot convert: {e}"),
                    });
                if btn.clicked()
                    && let Ok(v) = eval_res
                    && v.is_finite()
                {
                    *p = ParamNum::Num(v);
                    discrete = true;
                }
            }
        }
    });
    discrete
}

pub(super) fn param_num_row(
    ui: &mut egui::Ui,
    label: &str,
    p: &mut ParamNum,
    unit: &str,
    ex: &ExprCtx,
) -> bool {
    let mut discrete = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).small());
        discrete |= param_num_edit(ui, p, unit, ex);
    });
    discrete
}

fn param_num_is_nonzero(p: &ParamNum) -> bool {
    match p {
        ParamNum::Num(v) => v.abs() > 0.0,
        ParamNum::Expr(_) => true,
    }
}

/// Renders an opt-in checkbox backed by per-feature temp state that stays checked whenever
/// `has_values` is true (including external edits or undo). Returns `(show, unchecked_now)`.
fn opt_in_section_checkbox(
    ui: &mut egui::Ui,
    id_salt: impl Hash + std::fmt::Debug,
    label: &str,
    hover: &str,
    has_values: bool,
) -> (bool, bool) {
    let id = ui.make_persistent_id(id_salt);
    let stored = ui.data_mut(|d| d.get_temp::<bool>(id));
    let mut show = stored.unwrap_or(false) || has_values;
    let resp = ui.checkbox(&mut show, label).on_hover_text(hover);
    if resp.changed() || (has_values && !stored.unwrap_or(false)) {
        ui.data_mut(|d| d.insert_temp(id, show));
    }
    (show, resp.changed() && !show)
}

pub(super) fn param_v2_edit(ui: &mut egui::Ui, label: &str, v: &mut ParamV2, unit: &str, ex: &ExprCtx) -> bool {
    let mut discrete = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).small());
        discrete |= param_num_edit(ui, &mut v[0], unit, ex);
        discrete |= param_num_edit(ui, &mut v[1], unit, ex);
    });
    discrete
}

pub(super) fn param_v3_edit(ui: &mut egui::Ui, label: &str, v: &mut ParamV3, unit: &str, ex: &ExprCtx) -> bool {
    let mut discrete = false;
    ui.label(RichText::new(label).small());
    ui.horizontal_wrapped(|ui| {
        discrete |= param_num_edit(ui, &mut v[0], unit, ex);
        discrete |= param_num_edit(ui, &mut v[1], unit, ex);
        discrete |= param_num_edit(ui, &mut v[2], unit, ex);
    });
    discrete
}

pub(super) fn import_source_editor(
    ui: &mut egui::Ui,
    src: &mut ImportSource,
    feat_id: u32,
    ext: &[&str],
    embed: bool,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("file").small());
        ui.add(egui::TextEdit::singleline(&mut src.path).desired_width(135.0).hint_text("path"));
        if ui
            .add(egui::Button::new(icons::atom_sized(ic::FOLDER_OPEN, 14.0)).small())
            .on_hover_text("Browse…")
            .clicked()
        {
            let mut d = rfd::FileDialog::new();
            if !ext.is_empty() {
                d = d.add_filter("Geometry", ext);
            }
            if let Some(p) = d.pick_file() {
                src.path = p.display().to_string();
                if embed {
                    actions.push(InspectorAction::ReloadImport { feat_id, path: p, embed: true });
                } else {
                    src.embedded_b64 = None;
                    src.sha256 = None;
                    discrete = true;
                }
            }
        }
        if !src.path.is_empty()
            && ui
                .add(egui::Button::new(icons::atom_sized(ic::RELOAD, 14.0)).small())
                .on_hover_text(if embed {
                    "Reload file from disk and refresh embedded bytes"
                } else {
                    "Refresh path-based import (clear embedded bytes)"
                })
                .clicked()
        {
            if embed {
                actions.push(InspectorAction::ReloadImport { feat_id, path: PathBuf::from(&src.path), embed: true });
            } else {
                src.embedded_b64 = None;
                src.sha256 = None;
                discrete = true;
            }
        }
    });
    if src.embedded_b64.is_some() {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Embedded in model").small().weak());
            if ui.add(crate::app::viewkit::mini_button("Unembed")).clicked() {
                src.embedded_b64 = None;
                src.sha256 = None;
                discrete = true;
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("scale").small());
        let scale_spd = (src.scale.abs() * 0.01).max(1e-4);
        numfield::bounded_sci(ui, &mut src.scale, 1e-9, 1e9, scale_spd);
        ui.label(RichText::new("crease°").small());
        numfield::bounded_drag(ui, &mut src.crease, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("offset").small());
        for val in &mut src.offset {
            num_edit(ui, val);
        }
    });
    discrete
}

pub(super) fn geom_op_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    all_assets: &[GeometryAsset],
    self_id: u32,
    feature_choices: &[(u32, String)],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
) -> (bool, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut actions = Vec::new();
    let embed = st.embed_imports;
    match shape {
        GeomOp::Line { .. }
        | GeomOp::Arc { .. }
        | GeomOp::Polyline { .. }
        | GeomOp::Helix { .. }
        | GeomOp::Spline { .. }
        | GeomOp::PointsCsv { .. } => {
            discrete |= geom_op_1d_editor(ui, shape, feat_id, embed, ex, &mut actions);
        }
        GeomOp::Rect { .. }
        | GeomOp::Circle { .. }
        | GeomOp::Ellipse { .. }
        | GeomOp::Polygon { .. }
        | GeomOp::RegularPolygon { .. }
        | GeomOp::AirfoilNaca { .. }
        | GeomOp::Sketch { .. }
        | GeomOp::ShellMeshImport { .. } => {
            discrete |= geom_op_2d_editor(ui, shape, feat_id, embed, ex, &mut actions);
        }
        GeomOp::Box { .. }
        | GeomOp::Sphere { .. }
        | GeomOp::Cylinder { .. }
        | GeomOp::Cone { .. }
        | GeomOp::Torus { .. }
        | GeomOp::Ellipsoid { .. }
        | GeomOp::Gear { .. }
        | GeomOp::GearRack { .. }
        | GeomOp::Extrude2D { .. }
        | GeomOp::Revolve2D { .. }
        | GeomOp::SurfaceImport { .. }
        | GeomOp::VolumeImport { .. } => {
            discrete |= geom_op_3d_editor(ui, shape, feat_id, all_assets, self_id, st, ex, &mut actions);
        }
        GeomOp::Transform { .. }
        | GeomOp::Fillet { .. }
        | GeomOp::Chamfer { .. }
        | GeomOp::CompoundPartition { .. } => {
            discrete |= geom_op_mod_editor(ui, shape, feat_id, self_id, feature_choices, st, ex);
        }
        GeomOp::Unknown => {
            ui.label(
                RichText::new("Unknown operation from a newer version; left unmodified.")
                    .small()
                    .color(theme::warn(ui.visuals().dark_mode)),
            );
        }
    }
    (discrete, actions)
}

pub(super) fn geom_op_1d_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    embed: bool,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    match shape {
        GeomOp::Line { a, b } => {
            discrete |= param_v3_edit(ui, "A [m]", a, "m", ex);
            discrete |= param_v3_edit(ui, "B [m]", b, "m", ex);
        }
        GeomOp::Arc { center, start, axis, angle_deg } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "start [m]", start, "m", ex);
            discrete |= param_v3_edit(ui, "axis", axis, "", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::Polyline { pts, closed } => {
            if ui.checkbox(closed, "Closed").changed() {
                discrete = true;
            }
            let mut rm = None;
            for (k, p) in pts.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("p{k}")).small());
                    discrete |= param_num_edit(ui, &mut p[0], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[1], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[2], "m", ex);
                    if crate::app::viewkit::row_action(ui, ic::CLOSE, "Remove").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| pts.len() > 2) {
                pts.remove(k);
                discrete = true;
            }
            if ui.add(crate::app::viewkit::mini_button("+ point")).clicked() {
                pts.push(v3_num([0.1, 0.0, 0.0]));
                discrete = true;
            }
        }
        GeomOp::Helix { center, axis, radius, pitch, turns } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "axis", axis, "", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("pitch [m]").small());
                discrete |= param_num_edit(ui, pitch, "m", ex);
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("turns").small());
                discrete |= param_num_edit(ui, turns, "", ex);
            });
        }
        GeomOp::Spline { ctrl, closed, samples } => {
            if ui.checkbox(closed, "Closed").changed() {
                discrete = true;
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("samples").small());
                crate::app::numfield::bounded_drag(ui, samples, (8) as f64, (500) as f64, |dv| dv);
            });
            let mut rm = None;
            for (k, p) in ctrl.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("c{k}")).small());
                    discrete |= param_num_edit(ui, &mut p[0], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[1], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[2], "m", ex);
                    if crate::app::viewkit::row_action(ui, ic::CLOSE, "Remove").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| ctrl.len() > 2) {
                ctrl.remove(k);
                discrete = true;
            }
            if ui.add(crate::app::viewkit::mini_button("+ control pt")).clicked() {
                ctrl.push(v3_num([0.2, 0.0, 0.0]));
                discrete = true;
            }
        }
        GeomOp::PointsCsv { src } => {
            discrete |= import_source_editor(ui, src, feat_id, &["csv", "txt", "dat"], embed, actions);
        }
        _ => {}
    }
    discrete
}

pub(super) fn geom_op_2d_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    embed: bool,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    match shape {
        GeomOp::Rect { center, size, angle_deg } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v2_edit(ui, "size [m]", size, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::Circle { center, radius } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v2_edit(ui, "semi [m]", semi, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::Polygon { pts } => {
            let mut rm = None;
            for (k, p) in pts.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("p{k}")).small());
                    discrete |= param_num_edit(ui, &mut p[0], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[1], "m", ex);
                    if crate::app::viewkit::row_action(ui, ic::CLOSE, "Remove").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| pts.len() > 3) {
                pts.remove(k);
                discrete = true;
            }
            if ui.add(crate::app::viewkit::mini_button("+ vertex")).clicked() {
                pts.push(v2_num([0.1, 0.1]));
                discrete = true;
            }
        }
        GeomOp::RegularPolygon { center, radius, sides, angle_deg } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("sides").small());
                crate::app::numfield::bounded_drag(ui, sides, (3) as f64, (256) as f64, |dv| dv);
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("NACA").small());
                ui.add(egui::TextEdit::singleline(code).desired_width(70.0));
                ui.label(RichText::new("pts").small());
                crate::app::numfield::bounded_drag(ui, n_pts, (16) as f64, (400) as f64, |dv| dv);
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("chord [m]").small());
                discrete |= param_num_edit(ui, chord, "m", ex);
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
            discrete |= param_v2_edit(ui, "origin [m]", origin, "m", ex);
        }
        GeomOp::Sketch { start, segs, closed } => {
            if ui.checkbox(closed, "Closed (region) instead of open profile").changed() {
                discrete = true;
            }
            discrete |= param_v2_edit(ui, "start [m]", start, "m", ex);
            let mut rm = None;
            for (k, s) in segs.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{}. {}", k + 1, s.kind())).small().strong());
                    if crate::app::viewkit::row_action(ui, ic::CLOSE, "Remove").clicked() {
                        rm = Some(k);
                    }
                });
                match s {
                    Seg::Line { to } => {
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Arc { mid, to } => {
                        ui.horizontal(|ui| {
                            ui.label("mid");
                            num_edit(ui, &mut mid[0]);
                            num_edit(ui, &mut mid[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Quad { c, to } => {
                        ui.horizontal(|ui| {
                            ui.label("ctrl");
                            num_edit(ui, &mut c[0]);
                            num_edit(ui, &mut c[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Cubic { c1, c2, to } => {
                        ui.horizontal(|ui| {
                            ui.label("c1");
                            num_edit(ui, &mut c1[0]);
                            num_edit(ui, &mut c1[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("c2");
                            num_edit(ui, &mut c2[0]);
                            num_edit(ui, &mut c2[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Spline { through } => {
                        for p in through.iter_mut() {
                            ui.horizontal(|ui| {
                                num_edit(ui, &mut p[0]);
                                num_edit(ui, &mut p[1]);
                            });
                        }
                        if ui.add(crate::app::viewkit::mini_button("+ spline pt")).clicked() {
                            let l = through.last().copied().unwrap_or([0.0, 0.0]);
                            through.push([l[0] + 0.05, l[1]]);
                            discrete = true;
                        }
                    }
                }
            }
            if let Some(k) = rm {
                segs.remove(k);
                discrete = true;
            }
            let last = segs.last().map(|s| s.end()).unwrap_or([0.0, 0.0]);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Add seg:").small());
                if ui.add(crate::app::viewkit::mini_button("Line")).clicked() {
                    segs.push(Seg::Line { to: [last[0] + 0.1, last[1]] });
                    discrete = true;
                }
                if ui.add(crate::app::viewkit::mini_button("Arc")).clicked() {
                    segs.push(Seg::Arc { mid: [last[0] + 0.05, last[1] + 0.05], to: [last[0] + 0.1, last[1]] });
                    discrete = true;
                }
                if ui.add(crate::app::viewkit::mini_button("Quad")).clicked() {
                    segs.push(Seg::Quad { c: [last[0] + 0.05, last[1] + 0.05], to: [last[0] + 0.1, last[1]] });
                    discrete = true;
                }
                if ui.add(crate::app::viewkit::mini_button("Cubic")).clicked() {
                    segs.push(Seg::Cubic {
                        c1: [last[0] + 0.03, last[1] + 0.05],
                        c2: [last[0] + 0.07, last[1] + 0.05],
                        to: [last[0] + 0.1, last[1]],
                    });
                    discrete = true;
                }
            });
        }
        GeomOp::ShellMeshImport { src } => {
            discrete |= import_source_editor(ui, src, feat_id, &["stl", "obj", "msh", "inp"], embed, actions);
        }
        _ => {}
    }
    discrete
}

pub(super) fn geom_op_3d_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    all_assets: &[GeometryAsset],
    self_id: u32,
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    let embed = st.embed_imports;
    match shape {
        GeomOp::Box { center, size, rot_deg } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "size [m]", size, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
        }
        GeomOp::Sphere { center, radius } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
        }
        GeomOp::Cylinder { a, b, radius } => {
            discrete |= param_v3_edit(ui, "end A [m]", a, "m", ex);
            discrete |= param_v3_edit(ui, "end B [m]", b, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
        }
        GeomOp::Cone { a, b, ra, rb } => {
            discrete |= param_v3_edit(ui, "end A [m]", a, "m", ex);
            discrete |= param_v3_edit(ui, "end B [m]", b, "m", ex);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("rA [m]").small());
                discrete |= param_num_edit(ui, ra, "m", ex);
                ui.label(RichText::new("rB [m]").small());
                discrete |= param_num_edit(ui, rb, "m", ex);
            });
        }
        GeomOp::Torus { center, axis, major, minor } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "axis", axis, "", ex);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("major R").small());
                discrete |= param_num_edit(ui, major, "m", ex);
                ui.label(RichText::new("minor r").small());
                discrete |= param_num_edit(ui, minor, "m", ex);
            });
        }
        GeomOp::Ellipsoid { center, semi } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "semi [m]", semi, "m", ex);
        }
        GeomOp::Gear {
            gear_kind,
            tooth_form,
            teeth,
            mate_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            shaft_angle_deg,
            face_width_m,
            profile_shift,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m,
            tip_relief_m,
            tip_relief_len_frac,
            tip_relief_exp,
            root_relief_m,
            profile_crowning_m,
            lead_crowning_m,
            end_relief_m,
            helix_slope_mod_m,
            tip_chamfer_m,
            edge_chamfer_m,
            bore_radius_m,
            rim_thickness_m,
            hub_radius_m,
            hub_length_m,
            web_thickness_m,
            lightening_holes,
            lightening_hole_radius_m,
            center,
            rot_deg,
            phase_deg,
        } => {
            let is_bevel = gear_kind.eq_ignore_ascii_case("bevel");
            let is_internal = gear_kind.eq_ignore_ascii_case("internal");
            egui::CollapsingHeader::new(RichText::new("Macro-Geometry").small().strong())
                .id_salt(("gear_macro", feat_id))
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("gear type").small());
                        egui::ComboBox::from_id_salt(("gear_kind", feat_id))
                            .selected_text(gear_kind.as_str())
                            .show_ui(ui, |ui| {
                                for opt in ["External", "Internal", "Bevel"] {
                                    if ui
                                        .selectable_label(gear_kind.eq_ignore_ascii_case(opt), opt)
                                        .clicked()
                                        && !gear_kind.eq_ignore_ascii_case(opt)
                                    {
                                        *gear_kind = opt.to_string();
                                        discrete = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("tooth form").small());
                        egui::ComboBox::from_id_salt(("gear_tooth_form", feat_id))
                            .selected_text(tooth_form.as_str())
                            .show_ui(ui, |ui| {
                                for opt in ["Spur", "Helical", "Herringbone"] {
                                    if ui
                                        .selectable_label(tooth_form.eq_ignore_ascii_case(opt), opt)
                                        .clicked()
                                        && !tooth_form.eq_ignore_ascii_case(opt)
                                    {
                                        *tooth_form = opt.to_string();
                                        discrete = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("teeth z").small());
                        numfield::bounded_drag(ui, teeth, 6.0, 400.0, |dv| dv);
                        if is_bevel {
                            ui.label(RichText::new("mate teeth").small());
                            numfield::bounded_drag(ui, mate_teeth, 6.0, 400.0, |dv| dv);
                        }
                    });
                    discrete |= param_num_row(ui, "module m_n [m]", module_m, "m", ex);
                    discrete |= param_num_row(ui, "pressure angle [deg]", pressure_angle_deg, "deg", ex);
                    discrete |= param_num_row(
                        ui,
                        if is_bevel { "spiral angle [deg]" } else { "helix angle [deg]" },
                        helix_angle_deg,
                        "deg",
                        ex,
                    );
                    if is_bevel {
                        discrete |= param_num_row(ui, "shaft angle [deg]", shaft_angle_deg, "deg", ex);
                    }
                    discrete |= param_num_row(ui, "face width [m]", face_width_m, "m", ex);
                    discrete |= param_num_row(ui, "profile shift x", profile_shift, "", ex);
                    discrete |= param_num_row(ui, "addendum h_a*", ha_star, "", ex);
                    discrete |= param_num_row(ui, "dedendum h_f*", hf_star, "", ex);
                    discrete |= param_num_row(ui, "root fillet ρ_fp*", rho_fp_star, "", ex);
                    discrete |= param_num_row(ui, "backlash [m]", backlash_m, "m", ex);
                });
            let has_micro = [
                &*tip_relief_m,
                &*root_relief_m,
                &*profile_crowning_m,
                &*lead_crowning_m,
                &*end_relief_m,
                &*helix_slope_mod_m,
                &*tip_chamfer_m,
                &*edge_chamfer_m,
            ]
            .into_iter()
            .any(param_num_is_nonzero);
            let (show_micro, unchecked_micro) = opt_in_section_checkbox(
                ui,
                ("gear_micro_enabled", self_id, feat_id),
                "Specify flank microgeometry",
                "Optional flank modifications (tip/root relief, crowning, chamfers). Unchecking resets to ideal involute flanks.",
                has_micro,
            );
            if unchecked_micro {
                *tip_relief_m = ParamNum::Num(0.0);
                *tip_relief_len_frac = ParamNum::Num(0.25);
                *tip_relief_exp = ParamNum::Num(1.5);
                *root_relief_m = ParamNum::Num(0.0);
                *profile_crowning_m = ParamNum::Num(0.0);
                *lead_crowning_m = ParamNum::Num(0.0);
                *end_relief_m = ParamNum::Num(0.0);
                *helix_slope_mod_m = ParamNum::Num(0.0);
                *tip_chamfer_m = ParamNum::Num(0.0);
                *edge_chamfer_m = ParamNum::Num(0.0);
                discrete = true;
                st.eval_immediate = true;
                ui.ctx().request_repaint();
            }
            if show_micro {
                ui.indent(("gear_micro_fields", self_id, feat_id), |ui| {
                    discrete |= param_num_row(ui, "tip relief C_a [m]", tip_relief_m, "m", ex);
                    discrete |= param_num_row(ui, "relief len frac", tip_relief_len_frac, "", ex);
                    discrete |= param_num_row(ui, "relief exponent", tip_relief_exp, "", ex);
                    discrete |= param_num_row(ui, "root relief C_f [m]", root_relief_m, "m", ex);
                    discrete |= param_num_row(ui, "profile crowning C_α [m]", profile_crowning_m, "m", ex);
                    discrete |= param_num_row(ui, "lead crowning C_β [m]", lead_crowning_m, "m", ex);
                    discrete |= param_num_row(ui, "end relief C_end [m]", end_relief_m, "m", ex);
                    discrete |= param_num_row(ui, "helix slope mod C_Hβ [m]", helix_slope_mod_m, "m", ex);
                    discrete |= param_num_row(ui, "tip chamfer [m]", tip_chamfer_m, "m", ex);
                    discrete |= param_num_row(ui, "edge chamfer [m]", edge_chamfer_m, "m", ex);
                });
            }
            egui::CollapsingHeader::new(RichText::new("Blank & Placement").small().strong())
                .id_salt(("gear_blank", feat_id))
                .default_open(false)
                .show(ui, |ui| {
                    discrete |= param_num_row(ui, "bore radius [m]", bore_radius_m, "m", ex);
                    if is_internal {
                        discrete |= param_num_row(ui, "rim thickness [m]", rim_thickness_m, "m", ex);
                    }
                    discrete |= param_num_row(ui, "hub radius [m]", hub_radius_m, "m", ex);
                    discrete |= param_num_row(ui, "hub length [m]", hub_length_m, "m", ex);
                    discrete |= param_num_row(ui, "web thickness [m]", web_thickness_m, "m", ex);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("lightening holes").small());
                        numfield::bounded_drag(ui, lightening_holes, 0.0, 24.0, |dv| dv);
                    });
                    if *lightening_holes > 0 {
                        discrete |= param_num_row(ui, "hole radius [m]", lightening_hole_radius_m, "m", ex);
                    }
                    discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
                    discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
                    discrete |= param_num_row(ui, "phase angle [deg]", phase_deg, "deg", ex);
                });
        }
        GeomOp::GearRack {
            n_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            face_width_m,
            backing_height_m,
            ha_star,
            hf_star,
            backlash_m,
            tip_relief_m,
            lead_crowning_m,
            edge_chamfer_m,
            center,
            rot_deg,
        } => {
            egui::CollapsingHeader::new(RichText::new("Macro-Geometry").small().strong())
                .id_salt(("rack_macro", feat_id))
                .default_open(true)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("teeth").small());
                        numfield::bounded_drag(ui, n_teeth, 1.0, 400.0, |dv| dv);
                    });
                    discrete |= param_num_row(ui, "module m_n [m]", module_m, "m", ex);
                    discrete |= param_num_row(ui, "pressure angle [deg]", pressure_angle_deg, "deg", ex);
                    discrete |= param_num_row(ui, "helix angle [deg]", helix_angle_deg, "deg", ex);
                    discrete |= param_num_row(ui, "face width [m]", face_width_m, "m", ex);
                    discrete |= param_num_row(ui, "backing height [m]", backing_height_m, "m", ex);
                    discrete |= param_num_row(ui, "addendum h_a*", ha_star, "", ex);
                    discrete |= param_num_row(ui, "dedendum h_f*", hf_star, "", ex);
                    discrete |= param_num_row(ui, "backlash [m]", backlash_m, "m", ex);
                });
            let has_micro = [&*tip_relief_m, &*lead_crowning_m, &*edge_chamfer_m]
                .into_iter()
                .any(param_num_is_nonzero);
            let (show_micro, unchecked_micro) = opt_in_section_checkbox(
                ui,
                ("rack_micro_enabled", self_id, feat_id),
                "Specify flank microgeometry",
                "Optional flank modifications (tip relief, lead crowning, edge chamfer). Unchecking resets to ideal involute flanks.",
                has_micro,
            );
            if unchecked_micro {
                *tip_relief_m = ParamNum::Num(0.0);
                *lead_crowning_m = ParamNum::Num(0.0);
                *edge_chamfer_m = ParamNum::Num(0.0);
                discrete = true;
                st.eval_immediate = true;
                ui.ctx().request_repaint();
            }
            if show_micro {
                ui.indent(("rack_micro_fields", self_id, feat_id), |ui| {
                    discrete |= param_num_row(ui, "tip relief C_a [m]", tip_relief_m, "m", ex);
                    discrete |= param_num_row(ui, "lead crowning C_β [m]", lead_crowning_m, "m", ex);
                    discrete |= param_num_row(ui, "edge chamfer [m]", edge_chamfer_m, "m", ex);
                });
            }
            egui::CollapsingHeader::new(RichText::new("Placement").small().strong())
                .id_salt(("rack_place", feat_id))
                .default_open(false)
                .show(ui, |ui| {
                    discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
                    discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
                });
        }
        GeomOp::Extrude2D { profile, origin, rot_deg, dir } => {
            discrete |= extrude_target_editor(ui, profile, feat_id, all_assets, self_id, st, ex, actions);
            discrete |= param_v3_edit(ui, "origin [m]", origin, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
            discrete |= param_v3_edit(ui, "dir [m]", dir, "m", ex);
        }
        GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
            discrete |= extrude_target_editor(ui, profile, feat_id, all_assets, self_id, st, ex, actions);
            discrete |= param_v3_edit(ui, "origin [m]", origin, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
            discrete |= param_v3_edit(ui, "axis origin [m]", axis_origin, "m", ex);
            discrete |= param_v3_edit(ui, "axis dir", axis_dir, "", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::SurfaceImport { src } => {
            discrete |= import_source_editor(
                ui,
                src,
                feat_id,
                &["step", "stp", "iges", "igs", "brep", "brp", "stl", "obj"],
                embed,
                actions,
            );
        }
        GeomOp::VolumeImport { src } => {
            discrete |= import_source_editor(
                ui,
                src,
                feat_id,
                &["msh", "inp", "node", "ele", "bdf", "nas", "dat"],
                embed,
                actions,
            );
        }
        _ => {}
    }
    discrete
}

pub(super) fn geom_op_mod_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    self_id: u32,
    feature_choices: &[(u32, String)],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
) -> bool {
    let mut discrete = false;
    match shape {
        GeomOp::Transform { translate, rot_deg, scale } => {
            discrete |= param_v3_edit(ui, "translate [m]", translate, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("scale").small());
                discrete |= param_num_edit(ui, scale, "", ex);
            });
        }
        GeomOp::Fillet { edge_ids, radius } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
            edge_ids_picker_row(ui, self_id, feat_id, edge_ids, st, &mut discrete);
        }
        GeomOp::Chamfer { edge_ids, dist } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("dist [m]").small());
                discrete |= param_num_edit(ui, dist, "m", ex);
            });
            edge_ids_picker_row(ui, self_id, feat_id, edge_ids, st, &mut discrete);
        }
        GeomOp::CompoundPartition { targets } => {
            ui.label(RichText::new("Target features:").small().strong());
            let siblings: Vec<&(u32, String)> = feature_choices.iter().filter(|(id, _)| *id != feat_id).collect();
            if siblings.is_empty() {
                ui.label(RichText::new("Add solid features above to partition.").small().weak());
            } else {
                for (sid, sname) in siblings {
                    let mut checked = targets.contains(sid);
                    if ui.checkbox(&mut checked, format!("#{sid} {sname}")).changed() {
                        if checked {
                            targets.push(*sid);
                            targets.sort_unstable();
                            targets.dedup();
                        } else {
                            targets.retain(|id| id != sid);
                        }
                        discrete = true;
                    }
                }
            }
            discrete |= u32_list_edit(ui, ("cp_targets", self_id, feat_id), "target feature IDs", targets);
        }
        _ => {}
    }
    discrete
}

pub(super) fn edge_ids_picker_row(
    ui: &mut egui::Ui,
    asset_id: u32,
    feat_id: u32,
    edge_ids: &mut Vec<u32>,
    st: &mut GeomEditorState,
    discrete: &mut bool,
) {
    let picking = st.pick_mode == GeomPickMode::PickFeatureEdges(feat_id);
    ui.horizontal(|ui| {
        if ui
            .selectable_label(picking, if picking { "Done picking" } else { "Pick edges" })
            .on_hover_text("Click edges in the 3D viewport to add/remove them")
            .clicked()
        {
            st.pick_mode = if picking {
                GeomPickMode::None
            } else {
                st.set_status("Click edges in the 3D viewport to toggle them");
                GeomPickMode::PickFeatureEdges(feat_id)
            };
        }
        if !edge_ids.is_empty() && ui.add(crate::app::viewkit::mini_button("Clear")).clicked() {
            edge_ids.clear();
            *discrete = true;
        }
    });
    *discrete |= u32_list_edit(ui, ("edge_ids", asset_id, feat_id), "edge IDs (empty = all)", edge_ids);
}

pub(super) fn extrude_target_editor(
    ui: &mut egui::Ui,
    target: &mut ExtrudeTarget,
    feat_id: u32,
    all_assets: &[GeometryAsset],
    self_id: u32,
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    let d2_assets: Vec<&GeometryAsset> =
        all_assets.iter().filter(|a| a.dim == GeomDim::D2 && a.id != self_id).collect();
    ui.horizontal(|ui| {
        ui.label(RichText::new("2D Profile").small());
        let cur = match target {
            ExtrudeTarget::Inline { features } => format!("Inline ({} feat)", features.len()),
            ExtrudeTarget::Profile { asset_id, .. } => d2_assets
                .iter()
                .find(|a| a.id == *asset_id)
                .map(|a| a.name.clone())
                .unwrap_or_else(|| format!("Asset #{asset_id}")),
        };
        egui::ComboBox::from_id_salt(("ext_prof", feat_id)).selected_text(cur).show_ui(ui, |ui| {
            let is_inline = matches!(target, ExtrudeTarget::Inline { .. });
            if ui.selectable_label(is_inline, "Inline 2D sketch").clicked() && !is_inline {
                *target = ExtrudeTarget::Inline {
                    features: vec![GeomFeature {
                        id: 1,
                        name: "rect".into(),
                        enabled: true,
                        op: BoolOpOrMod::Union,
                        region: None,
                        shape: GeomOp::Rect {
                            center: v2_num([0.0, 0.0]),
                            size: v2_num([0.1, 0.1]),
                            angle_deg: ParamNum::Num(0.0),
                        },
                    }],
                };
                discrete = true;
            }
            for a in &d2_assets {
                let sel = matches!(target, ExtrudeTarget::Profile { asset_id, .. } if *asset_id == a.id);
                if ui.selectable_label(sel, &a.name).clicked() && !sel {
                    *target = ExtrudeTarget::Profile { asset_id: a.id, profile: None };
                    discrete = true;
                }
            }
        });
    });

    if let ExtrudeTarget::Inline { features } = target {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Inline 2D Features").small().strong());
                if ui.add(crate::app::viewkit::mini_button("Promote to 2D Asset"))
                    .on_hover_text("Create a standalone reusable 2D Geometry Asset from these inline features")
                    .clicked()
                {
                    actions.push(InspectorAction::PromoteInlineProfile { feat_id, features: features.clone() });
                }
            });
            let mut rm = None;
            let mut mv = None;
            let n = features.len();
            for (k, subf) in features.iter_mut().enumerate() {
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    if ui.checkbox(&mut subf.enabled, "").changed() {
                        discrete = true;
                    }
                    ui.label(RichText::new(format!("#{}", subf.id)).monospace().small().weak());
                    ui.add(egui::TextEdit::singleline(&mut subf.name).desired_width(85.0));
                    egui::ComboBox::from_id_salt(("inl_op", feat_id, subf.id))
                        .selected_text(subf.op.name())
                        .width(80.0)
                        .show_ui(ui, |ui| {
                            for op in [BoolOpOrMod::Union, BoolOpOrMod::Subtract, BoolOpOrMod::Intersect] {
                                if ui.selectable_value(&mut subf.op, op, op.name()).changed() {
                                    discrete = true;
                                }
                            }
                        });
                    if k > 0 && ui.add(crate::app::viewkit::mini_button("↑")).clicked() {
                        mv = Some((k, -1));
                    }
                    if k + 1 < n && ui.add(crate::app::viewkit::mini_button("↓")).clicked() {
                        mv = Some((k, 1));
                    }
                    if crate::app::viewkit::row_action(ui, ic::CLOSE, "Remove").clicked() {
                        rm = Some(k);
                    }
                });
                let sfid = subf.id;
                let (dc, acts) = geom_op_editor(ui, &mut subf.shape, sfid, all_assets, self_id, &[], st, ex);
                discrete |= dc;
                actions.extend(acts);
            }
            if let Some((k, d)) = mv {
                features.swap(k, (k as isize + d) as usize);
                discrete = true;
            }
            if let Some(k) = rm {
                features.remove(k);
                discrete = true;
            }
            ui.menu_button("+ Add inline 2D feature", |ui| {
                for (label, shape, op) in feature_templates(GeomDim::D2) {
                    if ui.button(label).clicked() {
                        let nid = features.iter().map(|f| f.id).max().unwrap_or(0) + 1;
                        features.push(GeomFeature {
                            id: nid,
                            name: format!("{label}{nid}"),
                            enabled: true,
                            op,
                            region: None,
                            shape,
                        });
                        discrete = true;
                        ui.close();
                    }
                }
            });
        });
    }
    discrete
}

pub(super) fn u32_list_edit(
    ui: &mut egui::Ui,
    id_salt: impl Hash + std::fmt::Debug,
    hint: &str,
    ids: &mut Vec<u32>,
) -> bool {
    let state_id = ui.make_persistent_id(id_salt);
    let mut state: (String, Vec<u32>) =
        ui.data_mut(|d| d.get_temp::<(String, Vec<u32>)>(state_id)).unwrap_or_else(|| {
            let txt = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
            (txt, ids.clone())
        });
    if state.1 != *ids {
        state.0 = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
        state.1 = ids.clone();
    }
    let mut changed = false;
    let r = ui.add(egui::TextEdit::singleline(&mut state.0).hint_text(hint).desired_width(190.0));
    if r.changed() {
        let parsed: Vec<u32> = state.0.split([',', ' ', ';']).filter_map(|t| t.trim().parse::<u32>().ok()).collect();
        *ids = parsed.clone();
        state.1 = parsed;
        changed = true;
    }
    ui.data_mut(|d| d.insert_temp(state_id, state));
    changed
}

pub(super) fn f3_edit(ui: &mut egui::Ui, label: &str, v: &mut [f64; 3]) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).small());
        for val in v.iter_mut() {
            num_edit(ui, val);
        }
    });
}

pub(super) fn geom_sel_editor(ui: &mut egui::Ui, sel: &mut GeomSelector, regions: &[RegionTag]) {
    let tip_cad = "feature: 0 refers to the evaluated body; without OCCT, raw indices can shift after edits";
    match sel {
        GeomSelector::CadFace { feature, face } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("feat").small()).on_hover_text(tip_cad);
                numfield::bounded_drag(ui, feature, 0.0, u32::MAX as f64, |dv| dv.speed(0.2)).on_hover_text(tip_cad);
                ui.label(RichText::new("face").small());
                numfield::bounded_drag(ui, face, 0.0, u32::MAX as f64, |dv| dv.speed(0.2));
            });
        }
        GeomSelector::CadEdge { feature, edge } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("feat").small()).on_hover_text(tip_cad);
                numfield::bounded_drag(ui, feature, 0.0, u32::MAX as f64, |dv| dv.speed(0.2)).on_hover_text(tip_cad);
                ui.label(RichText::new("edge").small());
                numfield::bounded_drag(ui, edge, 0.0, u32::MAX as f64, |dv| dv.speed(0.2));
            });
        }
        GeomSelector::CadVertex { feature, vertex } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("feat").small()).on_hover_text(tip_cad);
                numfield::bounded_drag(ui, feature, 0.0, u32::MAX as f64, |dv| dv.speed(0.2)).on_hover_text(tip_cad);
                ui.label(RichText::new("vertex").small());
                numfield::bounded_drag(ui, vertex, 0.0, u32::MAX as f64, |dv| dv.speed(0.2));
            });
        }
        GeomSelector::Tangent { seed, angle_deg } => {
            f3_edit(ui, "seed", seed);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("angle°").small());
                numfield::bounded_drag(ui, angle_deg, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
            });
        }
        GeomSelector::TangentEdge { seed, angle_deg, crease } => {
            f3_edit(ui, "seed", seed);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("angle°").small());
                numfield::bounded_drag(ui, angle_deg, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
                ui.label(RichText::new("crease°").small());
                numfield::bounded_drag(ui, crease, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
            });
        }
        GeomSelector::Plane { point, normal, tol } => {
            f3_edit(ui, "point", point);
            f3_edit(ui, "normal", normal);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("tol").small());
                numfield::bounded_sci(ui, tol, 1e-12, 1e6, (tol.abs() * 0.05).max(1e-6));
            });
        }
        GeomSelector::Box { min, max } => {
            f3_edit(ui, "min", min);
            f3_edit(ui, "max", max);
        }
        GeomSelector::Sphere { center, radius } => {
            f3_edit(ui, "center", center);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("radius").small());
                numfield::bounded_sci(ui, radius, 1e-9, 1e6, (radius.abs() * 0.02).max(1e-4));
            });
        }
        GeomSelector::Paint { pts, radius } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("{} paint pts, radius", pts.len())).small());
                numfield::bounded_sci(ui, radius, 1e-9, 1e6, (radius.abs() * 0.02).max(1e-4));
            });
        }
        GeomSelector::Nearest { point } => f3_edit(ui, "point", point),
        GeomSelector::Region { name } => {
            if regions.is_empty() {
                ui.text_edit_singleline(name);
            } else {
                egui::ComboBox::from_id_salt(("sel_reg", name.as_str())).selected_text(name.as_str()).show_ui(
                    ui,
                    |ui| {
                        for r in regions {
                            ui.selectable_value(name, r.name.clone(), &r.name);
                        }
                    },
                );
            }
        }
        GeomSelector::FaceName { name, body, hint_point } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("face").small());
                ui.add(egui::TextEdit::singleline(name).desired_width(140.0));
                if let Some(b) = body.as_deref() {
                    ui.label(RichText::new(format!("({b})")).small().weak());
                }
            });
            if let Some(pt) = hint_point {
                ui.label(
                    RichText::new(format!("hint [{:.4}, {:.4}, {:.4}] m", pt[0], pt[1], pt[2]))
                        .small()
                        .weak()
                        .monospace(),
                );
            }
        }
        GeomSelector::All => {}
    }
}
