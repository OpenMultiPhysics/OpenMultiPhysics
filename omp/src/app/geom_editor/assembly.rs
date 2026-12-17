//! Stage 2 Physics setup UI inside the Geometry workspace.
//!
//! Operates natively on `Project::cad_documents` (`CadDocument::body_physics`, native
//! `joints_si()`, `convert_cad_document_to_project`, simulation prep, and live auto-linked CAD
//! parameters via `collect_cad_document_params`) while keeping full compatibility for legacy
//! `Project::assemblies` (`URDF`/`3MF`/`STL`/`OBJ`).

use super::resolve_material_tint;
use super::state::*;
use crate::app::cad_workspace::{self, CachedMaterialRow};
use crate::app::doc::Doc;
use crate::app::icons::{self, ui as ic};
use crate::app::numfield;
use crate::app::theme;
use crate::app::viewkit;
use eframe::egui::{self, Align, Color32, Layout, RichText, Sense, Stroke, StrokeKind, vec2};
use omp::geom::solidcraft_bridge::collect_cad_document_params;

/// Asks for a CAD or mesh file to add to the design, as the Import command does.
fn ask_for_import(ctx: &egui::Context) {
    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_cad_cmd"), "asm.insert".to_string()));
}

/// Looks for bodies that overlap, in the active CAD document or the selected imported assembly.
pub(super) fn run_interference_check(d: &mut Doc) {
    if d.geom_editor.view_target != GeomViewTarget::Assembly || d.project.assemblies.is_empty() {
        let Doc { project, geom_editor, .. } = d;
        let (text, bad) = match cad_workspace::interference_summary(geom_editor, project) {
            Ok(text) => (text, false),
            Err(e) => (format!("The overlap check failed: {e}"), true),
        };
        geom_editor.cad_ui.set_status(text, bad);
        return;
    }
    let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
    d.geom_editor.cad.selected_asm = ai;
    let solids = eval_assembly_solids(&d.project.assemblies[ai]);
    let pairs = omp_cad::measure_interference(&d.project.assemblies[ai], &solids);
    let n_hit = pairs.iter().filter(|p| p.intersects).count();
    d.geom_editor.cad.asm_status =
        format!("Interference check: {n_hit} colliding pair(s) / {} checked", pairs.len());
    d.geom_editor.cad.asm_eval_cache = solids;
    d.geom_editor.cad.asm_mesh_cache = None;
    d.geom_editor.cad.interference = pairs;
}

fn role_label(r: omp_cad::PhysicsRole) -> &'static str {
    match r {
        omp_cad::PhysicsRole::RigidBody => "Rigid body",
        omp_cad::PhysicsRole::FeSolid => "FE solid",
        omp_cad::PhysicsRole::FeShell => "FE shell",
        omp_cad::PhysicsRole::ThermalSolid => "Thermal solid",
        omp_cad::PhysicsRole::CfdSolid => "CFD obstacle",
        omp_cad::PhysicsRole::CfdFluid => "CFD fluid",
        omp_cad::PhysicsRole::Ignore => "Ignore",
    }
}

fn next_physics_role(r: omp_cad::PhysicsRole) -> omp_cad::PhysicsRole {
    match r {
        omp_cad::PhysicsRole::RigidBody => omp_cad::PhysicsRole::FeSolid,
        omp_cad::PhysicsRole::FeSolid => omp_cad::PhysicsRole::FeShell,
        omp_cad::PhysicsRole::FeShell => omp_cad::PhysicsRole::ThermalSolid,
        omp_cad::PhysicsRole::ThermalSolid => omp_cad::PhysicsRole::CfdSolid,
        omp_cad::PhysicsRole::CfdSolid => omp_cad::PhysicsRole::CfdFluid,
        omp_cad::PhysicsRole::CfdFluid => omp_cad::PhysicsRole::Ignore,
        omp_cad::PhysicsRole::Ignore => omp_cad::PhysicsRole::RigidBody,
    }
}

/// Dispatches workflow ribbon Physics setup commands (`asm.*`, `prep.*`, `file.import`, `inspect.*`).
pub(super) fn dispatch_asm_cmd(cmd: &str, d: &mut Doc, out: &mut EditorOut) {
    match cmd {
        "asm.standard" => {
            d.geom_editor.stage = GeomEditorStage::SketchCad;
            d.geom_editor.set_status("Use the Design stage toolbar to insert standard CAD parts");
        }
        "asm.joint" => {
            if cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project).is_some()
                && d.geom_editor.view_target != GeomViewTarget::Assembly
            {
                d.geom_editor.stage = GeomEditorStage::SketchCad;
                d.geom_editor.set_status("Add the joint here with the Joint command of the Assemble panel. Physics setup lists it afterwards.");
                return;
            }
            if d.project.assemblies.is_empty() {
                let idx = d.project.assemblies.len() + 1;
                d.project.assemblies.push(omp_cad::AssemblyAsset::new(format!("Assembly {idx}")));
                d.geom_editor.cad.selected_asm = 0;
                d.geom_editor.cad.asm_status = "Created assembly — add parts to define joints".into();
                out.changed = true;
                out.discrete_commit = true;
                return;
            }
            let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
            let asm = &mut d.project.assemblies[ai];
            if asm.instances.is_empty() {
                d.geom_editor.cad.asm_status = "Import or insert at least one part before creating a joint".into();
                return;
            }
            let n_inst = asm.instances.len();
            let ja = d.geom_editor.cad.new_joint_a.min(n_inst);
            let jb = d.geom_editor.cad.new_joint_b.min(n_inst - 1);
            let jn = asm.joints.len() + 1;
            let part_a = if ja == 0 { None } else { Some(asm.instances[ja - 1].id.clone()) };
            let part_b = asm.instances[jb].id.clone();
            let origin = asm.instances[jb].transform.pos;
            asm.joints.push(omp_cad::AssemblyJoint {
                id: format!("joint_{jn}"),
                name: format!("Revolute_{jn}"),
                kind: omp_cad::JointKind::Revolute,
                part_a,
                part_b,
                frame_origin: origin,
                axis: [0.0, 0.0, 1.0],
                axis_b: None,
                shaft_b: None,
                flipped: false,
                limits: None,
                motor: None,
                offset_param: None,
                source_mate: "GUI Revolute".into(),
            });
            d.geom_editor.cad.asm_status = format!("Added joint Revolute_{jn}");
            out.changed = true;
            out.discrete_commit = true;
        }
        "asm.interference" | "inspect.measure" => run_interference_check(d),
        "asm.ground" => {
            if let Some(doc_id) = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project)
                && d.geom_editor.view_target != GeomViewTarget::Assembly
            {
                let Doc { project, geom_editor, .. } = d;
                cad_workspace::refresh_cached_bodies(geom_editor, project, false);
                if let Some(body) = selected_cad_body(geom_editor)
                    && let Some(doc) = project.cad_document_mut(&doc_id)
                {
                    let fixed = !doc.body_fixed(&body.name, body.grounded);
                    doc.edit_body_physics(&body.name, |p| p.fixed = Some(fixed));
                    let state = if fixed { "Grounded" } else { "Ungrounded" };
                    geom_editor.cad_ui.set_status(format!("{state} '{}'", body.name), false);
                    out.changed = true;
                    out.discrete_commit = true;
                    return;
                }
            }
            if d.project.assemblies.is_empty() {
                d.geom_editor.cad.asm_status = "No body or assembly part to ground".into();
                return;
            }
            let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
            let asm = &mut d.project.assemblies[ai];
            if asm.instances.is_empty() {
                d.geom_editor.cad.asm_status = "No part instance to ground".into();
                return;
            }
            let ii = d.geom_editor.cad.selected_inst.unwrap_or(0).min(asm.instances.len() - 1);
            d.geom_editor.cad.selected_inst = Some(ii);
            asm.instances[ii].fixed = !asm.instances[ii].fixed;
            let nm = asm.instances[ii].name.clone();
            let state = if asm.instances[ii].fixed { "Grounded" } else { "Ungrounded" };
            d.geom_editor.cad.asm_status = format!("{state} '{nm}'");
            d.geom_editor.cad.asm_mesh_cache = None;
            out.changed = true;
            out.discrete_commit = true;
        }
        "asm.role" => {
            if let Some(doc_id) = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project)
                && d.geom_editor.view_target != GeomViewTarget::Assembly
            {
                let Doc { project, geom_editor, .. } = d;
                cad_workspace::refresh_cached_bodies(geom_editor, project, false);
                if let Some(body) = selected_cad_body(geom_editor)
                    && let Some(doc) = project.cad_document_mut(&doc_id)
                {
                    let role = next_physics_role(doc.body_role(&body.name, body.is_surface));
                    doc.edit_body_physics(&body.name, |p| p.physics_role = Some(role));
                    geom_editor.cad_ui.set_status(format!("Set '{}' role to {}", body.name, role_label(role)), false);
                    out.changed = true;
                    out.discrete_commit = true;
                    return;
                }
            }
            if d.project.assemblies.is_empty() {
                d.geom_editor.cad.asm_status = "No body or assembly part to assign a physics role".into();
                return;
            }
            let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
            let asm = &mut d.project.assemblies[ai];
            if asm.instances.is_empty() {
                d.geom_editor.cad.asm_status = "No part instance to assign a physics role".into();
                return;
            }
            let ii = d.geom_editor.cad.selected_inst.unwrap_or(0).min(asm.instances.len() - 1);
            d.geom_editor.cad.selected_inst = Some(ii);
            asm.instances[ii].physics_role = next_physics_role(asm.instances[ii].physics_role);
            d.geom_editor.cad.asm_status = format!(
                "Set '{}' role to {}",
                asm.instances[ii].name,
                role_label(asm.instances[ii].physics_role)
            );
            out.changed = true;
            out.discrete_commit = true;
        }
        "prep.defeature" | "prep.midsurface" | "prep.beam" | "prep.enclosure" => {
            let Doc { project, geom_editor, .. } = d;
            cad_workspace::refresh_cached_bodies(geom_editor, project, false);
            if let Some(body) = selected_cad_body(geom_editor) {
                let mat_id = cad_workspace::resolve_active_cad_doc_id(geom_editor, project)
                    .and_then(|id| project.cad_document(&id))
                    .and_then(|doc| doc.body_material(&body.name).map(str::to_string));
                let res = match cmd {
                    "prep.defeature" => cad_workspace::run_prep_defeature(
                        &body,
                        geom_editor.cad_ui.defeature_min_area,
                        geom_editor.cad_ui.defeature_max_fillet_r,
                        mat_id.as_deref(),
                        project,
                    ),
                    "prep.midsurface" => cad_workspace::run_prep_midsurface(
                        &body,
                        geom_editor.cad_ui.midsurface_max_t,
                        mat_id.as_deref(),
                        project,
                    ),
                    "prep.beam" => cad_workspace::run_prep_beam(&body, project),
                    _ => cad_workspace::run_prep_fluid(&body, geom_editor.cad_ui.enclosure_pad, project),
                };
                match res {
                    Ok(msg) => {
                        geom_editor.cad_ui.prep_log = msg.clone();
                        geom_editor.cad_ui.set_status(msg, false);
                        out.changed = true;
                        out.discrete_commit = true;
                    }
                    Err(e) => geom_editor.cad_ui.set_status(format!("Prep failed: {e}"), true),
                }
            } else {
                geom_editor.cad_ui.set_status("Select a CAD body first for simulation prep", true);
            }
        }
        "inspect.section" => {
            d.geom_editor.view3d.ortho = !d.geom_editor.view3d.ortho;
            d.geom_editor.cad.asm_status = if d.geom_editor.view3d.ortho {
                "Orthographic inspection view enabled".into()
            } else {
                "Perspective view restored".into()
            };
        }
        _ => {}
    }
}

fn selected_cad_body(st: &GeomEditorState) -> Option<solidcraft_embed::BodyTessSi> {
    if let Some(ref name) = st.cad_ui.selected_body_name
        && let Some(b) = st.cad_ui.cached_bodies.iter().find(|b| &b.name == name)
    {
        return Some(b.clone());
    }
    st.cad_ui.cached_bodies.first().cloned()
}

/// Renders the Stage 2 Physics setup inspector inside the right-docked inspector panel.
pub(crate) fn assembly_inspector_contents(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut) {
    let dark = ui.visuals().dark_mode;
    let mat_rows: Vec<CachedMaterialRow> = cad_workspace::cached_material_rows(
        &d.project,
        &mut d.geom_editor.cad_ui.mat_cache_key,
        &mut d.geom_editor.cad_ui.mat_cache,
    )
    .to_vec();

    let active_cad_id = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project);
    let show_cad_doc = active_cad_id.is_some() && d.geom_editor.view_target != GeomViewTarget::Assembly;

    if show_cad_doc && let Some(doc_id) = active_cad_id {
        cad_doc_physics_inspector(ui, d, &doc_id, &mat_rows, out);
        return;
    }

    legacy_assembly_inspector(ui, d, &mat_rows, dark, out);
}

/// "Convert to model" and "Import CAD file…", above the scrolled part of the panel.
pub(super) fn cad_doc_actions(ui: &mut egui::Ui, d: &mut Doc, dark: bool) {
    let accent_bg = theme::solid_accent_bg(dark);
    let accent_fg = theme::on_solid(accent_bg);
    ui.horizontal_wrapped(|ui| {
        if ui
            .add(egui::Button::new(RichText::new("Convert to model").color(accent_fg).strong()).fill(accent_bg))
            .on_hover_text("Convert this CAD document into wired bodies, joints, and motors on the model map")
            .clicked()
        {
            d.geom_editor.cad_ui.confirm_convert = true;
        }
        if ui
            .button("Import CAD file…")
            .on_hover_text("Add a STEP, IGES, FreeCAD, Rhino or mesh file to this design")
            .clicked()
        {
            ask_for_import(ui.ctx());
        }
    });
    ui.separator();
}

/// Native `CadDocument` Physics setup inspector:
/// - physics of each body (material, role, fixed)
/// - CAD joints and their motors
/// - Live auto-linked CAD parameters (`collect_cad_document_params`, read-only)
/// - Simulation prep (`defeature`, `midsurface`, `beam`, `fluid`)
fn cad_doc_physics_inspector(
    ui: &mut egui::Ui,
    d: &mut Doc,
    doc_id: &str,
    mat_rows: &[CachedMaterialRow],
    out: &mut EditorOut,
) {
    {
        let Doc { project, geom_editor, .. } = d;
        cad_workspace::refresh_cached_bodies(geom_editor, project, false);
    }

    let bodies = d.geom_editor.cad_ui.cached_bodies.clone();
    // a joint of a sub-assembly that is placed several times is listed once
    let joints: Vec<_> = d.geom_editor.cad_ui.cached_joints.iter().filter(|j| j.copy == 0).cloned().collect();
    let mut adopt_mat_ids: Vec<String> = Vec::new();

    // Default material for bodies without per-occurrence override
    {
        let Doc { project, geom_editor, .. } = d;
        if let Some(doc) = project.cad_document_mut(doc_id) {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Default material").small().strong());
                let cur_lbl = doc
                    .default_material_id
                    .as_deref()
                    .and_then(|id| mat_rows.iter().find(|r| r.id == id).map(|r| r.name.as_str()).or(Some(id)))
                    .unwrap_or("Unassigned (7850 kg/m³)")
                    .to_owned();
                if let Some(p) = material_menu(
                    ui,
                    ("cad_doc_def_mat", doc_id),
                    short_name(&cur_lbl),
                    doc.default_material_id.as_deref(),
                    Some("Unassigned"),
                    &mut geom_editor.cad_ui.material_filter,
                    mat_rows,
                ) {
                    adopt_mat_ids.extend(p.id.clone().filter(|_| p.adopt));
                    doc.default_material_id = p.id;
                    geom_editor.cad_ui.material_changed = true;
                    out.changed = true;
                    out.discrete_commit = true;
                }
            });
        }
    }

    // ---- 1. Bodies ----
    ui.separator();
    egui::CollapsingHeader::new(RichText::new(format!("Bodies and physics ({})", bodies.len())).strong())
        .id_salt(("cad_phys_bodies", doc_id))
        .default_open(true)
        .show(ui, |ui| {
            if bodies.is_empty() {
                ui.label(
                    RichText::new("No solid bodies in this CAD document yet. Create geometry in the Design stage.")
                        .small()
                        .weak(),
                );
                return;
            }
            let Doc { project, geom_editor, .. } = d;
            if let Some(doc) = project.cad_document_mut(doc_id) {
                for (bi, body) in bodies.iter().enumerate() {
                    let is_sel = geom_editor.cad_ui.selected_body_name.as_deref() == Some(body.name.as_str());
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(is_sel, RichText::new(&body.name).strong())
                                .on_hover_text(format!(
                                    "{} m³, {} m², {} faces",
                                    omp::model::fmt_num(body.volume_m3),
                                    omp::model::fmt_num(body.area_m2),
                                    body.faces_count
                                ))
                                .clicked()
                            {
                                geom_editor.cad_ui.selected_body_name = Some(body.name.clone());
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let mut fixed = doc.body_fixed(&body.name, body.grounded);
                                if ui
                                    .checkbox(&mut fixed, "Fixed")
                                    .on_hover_text("Attached to the ground in the model")
                                    .changed()
                                {
                                    doc.edit_body_physics(&body.name, |p| p.fixed = Some(fixed));
                                    out.changed = true;
                                    out.discrete_commit = true;
                                }
                            });
                        });
                        egui::Grid::new(("cad_body_grid", doc_id, bi)).num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                            ui.label(RichText::new("Simulate as").small().weak());
                            let role = doc.body_role(&body.name, body.is_surface);
                            let mut new_role = role;
                            egui::ComboBox::from_id_salt(("cad_body_role", doc_id, bi))
                                .selected_text(role_label(role))
                                .width(150.0)
                                .show_ui(ui, |ui| {
                                    for r in [
                                        omp_cad::PhysicsRole::RigidBody,
                                        omp_cad::PhysicsRole::FeSolid,
                                        omp_cad::PhysicsRole::FeShell,
                                        omp_cad::PhysicsRole::ThermalSolid,
                                        omp_cad::PhysicsRole::CfdSolid,
                                        omp_cad::PhysicsRole::CfdFluid,
                                        omp_cad::PhysicsRole::Ignore,
                                    ] {
                                        ui.selectable_value(&mut new_role, r, role_label(r));
                                    }
                                });
                            if new_role != role {
                                doc.edit_body_physics(&body.name, |p| p.physics_role = Some(new_role));
                                out.changed = true;
                                out.discrete_commit = true;
                            }
                            ui.end_row();

                            ui.label(RichText::new("Material").small().weak());
                            let own = doc.body_physics.get(&body.name).and_then(|p| p.material_id.clone());
                            let name_of = |id: &str| {
                                mat_rows.iter().find(|r| r.id == id).map_or_else(|| id.to_owned(), |r| r.name.clone())
                            };
                            let label = match (&own, doc.default_material_id.as_deref()) {
                                (Some(id), _) => name_of(id),
                                (None, Some(id)) => format!("Default ({})", name_of(id)),
                                (None, None) => "Default".to_owned(),
                            };
                            if let Some(p) = material_menu(
                                ui,
                                ("cad_body_mat", doc_id, bi),
                                short_name(&label),
                                own.as_deref(),
                                Some("Default of the document"),
                                &mut geom_editor.cad_ui.material_filter,
                                mat_rows,
                            ) {
                                adopt_mat_ids.extend(p.id.clone().filter(|_| p.adopt));
                                doc.edit_body_physics(&body.name, |b| b.material_id = p.id);
                                geom_editor.cad_ui.material_changed = true;
                                out.changed = true;
                                out.discrete_commit = true;
                            }
                            ui.end_row();
                        });
                    });
                }
            }
        });

    for mid in adopt_mat_ids {
        omp::materials::adopt_package_material(&mut d.project.materials, &mut d.project.tables, &mid);
    }
    if std::mem::take(&mut d.geom_editor.cad_ui.material_changed) {
        omp::geom::solidcraft_bridge::sync_cad_document_bodies(&mut d.project, doc_id, &bodies);
    }

    // ---- 2. Native CAD Joints (from SolidCraft joints_si()) ----
    ui.separator();
    egui::CollapsingHeader::new(RichText::new(format!("CAD joints ({})", joints.len())).strong())
        .id_salt(("cad_phys_joints", doc_id))
        .default_open(!joints.is_empty())
        .show(ui, |ui| {
            if joints.is_empty() {
                ui.label(
                    RichText::new("No assembly joints defined in this CAD document. Add joints in the Design stage.")
                        .small()
                        .weak(),
                );
            } else {
                let Some(doc) = d.project.cad_document_mut(doc_id) else { return };
                for (ji, j) in joints.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let name = if j.name.is_empty() { format!("Joint {}", ji + 1) } else { j.name.clone() };
                        ui.label(RichText::new(name).strong());
                        ui.label(RichText::new(j.kind.replace('_', " ")).small().weak());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if j.suppressed {
                                ui.label(RichText::new("Suppressed").small().weak());
                                return;
                            }
                            let linear = matches!(j.kind.as_str(), "slider" | "cylindrical");
                            if !linear && j.kind != "revolute" {
                                return; // a motor needs one axis to act about or along
                            }
                            let mut on = doc.joint_motors.contains_key(&j.id);
                            if ui.checkbox(&mut on, "Motor").changed() {
                                if on {
                                    let kind = if linear {
                                        omp_cad::JointMotorKind::Linear
                                    } else {
                                        omp_cad::JointMotorKind::Rotational
                                    };
                                    doc.joint_motors.insert(
                                        j.id,
                                        omp_cad::JointMotorSpec { kind, mode: "Speed".into(), value: 1.0 },
                                    );
                                } else {
                                    doc.joint_motors.remove(&j.id);
                                }
                                out.changed = true;
                                out.discrete_commit = true;
                            }
                        });
                    });
                    if let Some(mot) = doc.joint_motors.get_mut(&j.id).filter(|_| !j.suppressed) {
                        ui.horizontal(|ui| {
                            ui.add_space(12.0);
                            let modes: &[(&str, &str)] = match mot.kind {
                                omp_cad::JointMotorKind::Rotational => {
                                    &[("Angle", "rad"), ("Speed", "rad/s"), ("Torque", "N·m")]
                                }
                                omp_cad::JointMotorKind::Linear => &[("Position", "m"), ("Speed", "m/s"), ("Force", "N")],
                            };
                            let before = mot.mode.clone();
                            egui::ComboBox::from_id_salt(("cad_joint_mmode", doc_id, j.id))
                                .selected_text(&mot.mode)
                                .width(84.0)
                                .show_ui(ui, |ui| {
                                    for (m, _) in modes {
                                        ui.selectable_value(&mut mot.mode, (*m).to_string(), *m);
                                    }
                                });
                            let unit = modes.iter().find(|(m, _)| *m == mot.mode).map_or("", |(_, u)| *u);
                            let r = numfield::bounded_drag(ui, &mut mot.value, -1e9, 1e9, |dv| dv.speed(0.1));
                            ui.label(RichText::new(unit).small().weak());
                            if mot.mode != before || r.changed() {
                                out.changed = true;
                            }
                            if mot.mode != before || r.drag_stopped() || r.lost_focus() {
                                out.discrete_commit = true;
                            }
                        });
                    }
                }
            }
        });

    // ---- 2b. Closed sketches that can be used as 2D geometry ----
    let sketches: Vec<(u64, String)> =
        d.geom_editor.cad_ui.cached_sketches.iter().map(|a| (a.feature_id, a.name.clone())).collect();
    if !sketches.is_empty() {
        ui.separator();
        egui::CollapsingHeader::new(RichText::new(format!("Sketches ({})", sketches.len())).strong())
            .id_salt(("cad_phys_sketches", doc_id))
            .default_open(bodies.is_empty())
            .show(ui, |ui| {
                for (id, name) in &sketches {
                    let used = d.project.geometries.iter().find(|g| {
                        g.cad_source.as_ref().is_some_and(|s| {
                            s.doc_id == doc_id
                                && matches!(&s.target, omp::geom::CadSourceTarget::SketchProfile { sketch_feature_id, .. }
                                    if sketch_feature_id == id)
                        })
                    });
                    let used = used.map(|g| g.id);
                    ui.horizontal(|ui| {
                        ui.label(name);
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| match used {
                            Some(g) => {
                                if ui.link("Show the 2D geometry").clicked() {
                                    d.geom_editor.selected_asset = Some(g);
                                    d.geom_editor.view_target = GeomViewTarget::Asset;
                                    d.geom_editor.stage = GeomEditorStage::MeshingInterfaces;
                                    d.geom_sub = crate::app::ribbon::GeomSubView::Mesh;
                                }
                            }
                            None => {
                                if ui
                                    .button("Use as 2D geometry")
                                    .on_hover_text("For plane, axisymmetric and shell parts. It follows the sketch.")
                                    .clicked()
                                {
                                    let Doc { project, geom_editor, .. } = &mut *d;
                                    if cad_workspace::use_sketch_as_geometry(geom_editor, project, *id).is_some() {
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                }
                            }
                        });
                    });
                }
            });
    }

    // ---- 3. Auto-linked CAD parameters (read-only live list; NO manual Expose/Pull buttons) ----
    ui.separator();
    let linked_params = collect_cad_document_params(&d.project);
    egui::CollapsingHeader::new(RichText::new(format!("Linked parameters ({})", linked_params.len())).strong())
        .id_salt(("cad_phys_params", doc_id))
        .default_open(!linked_params.is_empty())
        .show(ui, |ui| {
            ui.label(
                RichText::new("CAD parameters are linked automatically to Study case parameters.")
                    .small()
                    .weak(),
            );
            if linked_params.is_empty() {
                ui.label(RichText::new("No named parameters in the CAD document yet.").small().weak());
            } else {
                egui::Grid::new(("cad_phys_params_grid", doc_id))
                    .striped(true)
                    .spacing([8.0, 3.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Name").strong().small());
                        ui.label(RichText::new("Value").strong().small());
                        ui.label(RichText::new("Unit").strong().small());
                        ui.label(RichText::new("Source").strong().small());
                        ui.end_row();
                        for (name, val, unit, src_doc_id) in &linked_params {
                            let doc_lbl = d
                                .project
                                .cad_document(src_doc_id)
                                .map(|c| c.name.as_str())
                                .unwrap_or(src_doc_id.as_str());
                            ui.label(RichText::new(name).small().monospace());
                            ui.label(RichText::new(omp::model::fmt_num(*val)).small().monospace());
                            ui.label(RichText::new(unit).small().weak());
                            ui.label(RichText::new(doc_lbl).small().weak());
                            ui.end_row();
                        }
                    });
            }
        });

    // ---- 4. Simulation prep (Defeature, Mid-surface, Beam centerline, Fluid enclosure) ----
    ui.separator();
    egui::CollapsingHeader::new(RichText::new("Simulation prep").strong())
        .id_salt(("cad_phys_prep", doc_id))
        .default_open(false)
        .show(ui, |ui| {
            let target_lbl = d
                .geom_editor
                .cad_ui
                .selected_body_name
                .as_deref()
                .unwrap_or("(no body)");
            ui.label(RichText::new(format!("Target body: {target_lbl}")).small().weak());
            egui::Grid::new(("cad_phys_prep_grid", doc_id))
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Defeature min area [m²]").small());
                    numfield::bounded_sci(ui, &mut d.geom_editor.cad_ui.defeature_min_area, 1e-10, 1.0, 1e-6);
                    ui.end_row();
                    ui.label(RichText::new("Max fillet radius [m]").small());
                    numfield::bounded_drag(ui, &mut d.geom_editor.cad_ui.defeature_max_fillet_r, 1e-5, 1.0, |dv| {
                        dv.speed(0.0005).max_decimals(5)
                    });
                    ui.end_row();
                    ui.label(RichText::new("Mid-surface max t [m]").small());
                    numfield::bounded_drag(ui, &mut d.geom_editor.cad_ui.midsurface_max_t, 1e-4, 1.0, |dv| {
                        dv.speed(0.001).max_decimals(4)
                    });
                    ui.end_row();
                    ui.label(RichText::new("Enclosure pad [m]").small());
                    ui.horizontal(|ui| {
                        for c in &mut d.geom_editor.cad_ui.enclosure_pad {
                            numfield::bounded_drag(ui, c, 0.0, 100.0, |dv| dv.speed(0.01).max_decimals(3));
                        }
                    });
                    ui.end_row();
                });
            let mut prep_cmd: Option<&'static str> = None;
            ui.horizontal_wrapped(|ui| {
                let enabled = !bodies.is_empty();
                if ui.add_enabled(enabled, egui::Button::new("Defeature").small()).clicked() {
                    prep_cmd = Some("prep.defeature");
                }
                if ui.add_enabled(enabled, egui::Button::new("Mid-surface").small()).clicked() {
                    prep_cmd = Some("prep.midsurface");
                }
                if ui.add_enabled(enabled, egui::Button::new("Beam").small()).clicked() {
                    prep_cmd = Some("prep.beam");
                }
                if ui.add_enabled(enabled, egui::Button::new("Fluid enclosure").small()).clicked() {
                    prep_cmd = Some("prep.enclosure");
                }
            });
            if let Some(cmd) = prep_cmd {
                dispatch_asm_cmd(cmd, d, out);
            }
            if !d.geom_editor.cad_ui.prep_log.is_empty() {
                ui.label(RichText::new(&d.geom_editor.cad_ui.prep_log).small().weak());
            }
        });
}

/// What was chosen in [`material_menu`]: a material, or `None` for the default one. `adopt`: the material comes from a
/// library and has to be added to the project.
pub(super) struct PickedMaterial {
    pub id: Option<String>,
    pub adopt: bool,
}

/// `name`, shortened so that its button doesn't widen the panel.
fn short_name(name: &str) -> String {
    const MAX: usize = 28;
    if name.chars().count() <= MAX {
        return name.to_owned();
    }
    let start: String = name.chars().take(MAX - 1).collect();
    format!("{}…", start.trim_end())
}

/// Button `label` with a searchable list of materials. `default_label` adds an entry that clears the choice.
pub(super) fn material_menu(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug + Copy,
    label: impl Into<RichText>,
    current: Option<&str>,
    default_label: Option<&str>,
    filter: &mut String,
    mat_rows: &[CachedMaterialRow],
) -> Option<PickedMaterial> {
    let mut picked = None;
    let border_col = theme::border_default(ui.visuals().dark_mode);
    // the search field is inside the menu: only a choice or a click outside closes it
    let menu = egui::containers::menu::MenuButton::new(label.into()).config(
        egui::containers::menu::MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
    );
    let (button, _) = menu.ui(ui, |ui| {
        ui.set_width(300.0);
        let search = egui::Id::unique(("mat_pick_search", id_salt));
        viewkit::search_box(ui, search, filter, "Search materials…", None);
        ui.separator();
        let q = filter.trim().to_ascii_lowercase();
        let found = |r: &&CachedMaterialRow| {
            q.is_empty() || r.name.to_ascii_lowercase().contains(&q) || r.id.to_ascii_lowercase().contains(&q)
        };
        egui::ScrollArea::vertical()
            .id_salt(("mat_pick_scroll", id_salt))
            .max_height(260.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                if let Some(text) = default_label.filter(|_| q.is_empty())
                    && ui.selectable_label(current.is_none(), text).clicked()
                {
                    picked = Some(PickedMaterial { id: None, adopt: false });
                }
                let mut none = true;
                for row in mat_rows.iter().filter(found) {
                    none = false;
                    ui.horizontal(|ui| {
                        let (sr, _) = ui.allocate_exact_size(vec2(11.0, 11.0), Sense::hover());
                        ui.painter().rect_filled(sr, 2.0, row.swatch);
                        ui.painter().rect_stroke(sr, 2.0, Stroke::new(1.0, border_col), StrokeKind::Inside);
                        let on = current == Some(row.id.as_str());
                        let source = if row.is_project { Some("in this project") } else { row.package.as_deref() };
                        let hint = format!("{:.0} kg/m³{}", row.rho, source.map(|s| format!(", {s}")).unwrap_or_default());
                        if ui.selectable_label(on, &row.name).on_hover_text(hint).clicked() {
                            picked = Some(PickedMaterial { id: Some(row.id.clone()), adopt: !row.is_project });
                        }
                    });
                }
                if none {
                    ui.label(RichText::new("No material matches").small().weak());
                }
            });
        if picked.is_some() {
            filter.clear();
            ui.close();
        }
    });
    if button.clicked() {
        filter.clear();
        ui.memory_mut(|m| m.request_focus(egui::Id::unique(("mat_pick_search", id_salt))));
    }
    picked
}

/// Legacy `AssemblyAsset` Physics setup inspector (for imported URDF / 3MF / STL / OBJ assemblies).
fn legacy_assembly_inspector(
    ui: &mut egui::Ui,
    d: &mut Doc,
    mat_rows: &[CachedMaterialRow],
    dark: bool,
    out: &mut EditorOut,
) {
    if d.project.assemblies.is_empty() {
        let selected = d.geom_editor.selected_asset.and_then(|id| d.project.geometry(id)).map(|g| (g.id, g.name.clone(), g.dim));
        match selected {
            Some((id, name, dim)) if dim != omp::geom::GeomDim::D1 => {
                ui.label(format!(
                    "Materials, roles and joints are set here for the bodies of a CAD design. '{name}' is not one yet."
                ));
                ui.label(RichText::new("Its components keep their own materials on the model map.").small().weak());
                ui.add_space(4.0);
                if ui
                    .button("Edit in CAD")
                    .on_hover_text("Turn the features of this geometry into a CAD design. The model keeps using the same geometry.")
                    .clicked()
                {
                    d.geom_editor.edit_in_cad = Some(id);
                }
            }
            _ => {
                ui.label("Materials, roles and joints are set here for the bodies of a CAD design. Start one in Design.");
            }
        }
        ui.add_space(8.0);
    }
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Import CAD file…")
            .on_hover_text("Add a STEP, IGES, FreeCAD, Rhino or mesh file. Robots (URDF, MJCF) are imported with File > Import Robot.")
            .clicked()
        {
            ask_for_import(ui.ctx());
        }
    });

    if d.project.assemblies.is_empty() {
        return;
    }

    let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
    d.geom_editor.cad.selected_asm = ai;

    ui.horizontal_wrapped(|ui| {
        for (i, a) in d.project.assemblies.iter().enumerate() {
            if ui.selectable_label(ai == i, &a.name).clicked() {
                d.geom_editor.cad.selected_asm = i;
                d.geom_editor.view_target = GeomViewTarget::Assembly;
                d.geom_editor.cad.asm_eval_cache = eval_assembly_solids(a);
                d.geom_editor.cad.asm_mesh_cache = None;
                d.geom_editor.cad.interference.clear();
                d.geom_editor.cad.mate_report = None;
                d.geom_editor.view3d.fitted = false;
            }
        }
    });

    ui.separator();
    let mut run_interference = false;
    let mut run_migrate = false;
    let accent_bg = theme::solid_accent_bg(dark);
    let accent_fg = theme::on_solid(accent_bg);
    ui.horizontal_wrapped(|ui| {
        if ui.button("Interference check").clicked() {
            run_interference = true;
        }
        if ui.button("Mate migration").clicked() {
            run_migrate = true;
        }
        if ui
            .add(egui::Button::new(RichText::new("Convert to model").color(accent_fg).strong()).fill(accent_bg))
            .on_hover_text("Convert assembly into wired rigid body, ground, and joint components on the model map")
            .clicked()
        {
            d.geom_editor.cad.confirm_convert = true;
        }
    });

    if run_interference {
        run_interference_check(d);
    }
    if run_migrate {
        let rep = omp_cad::migrate_joints(&d.project.assemblies[ai]);
        d.geom_editor.cad.asm_status = format!(
            "Mate migration: Grübler DOF M = {} ({} constraints, over-constrained = {})",
            rep.grubler_dof, rep.total_constraints, rep.over_constrained
        );
        d.geom_editor.cad.mate_report = Some(rep);
    }

    ui.separator();
    let mut adopt_mat_ids: Vec<String> = Vec::new();
    let asm = &mut d.project.assemblies[ai];
    egui::CollapsingHeader::new(RichText::new(format!("Part instances ({})", asm.instances.len())).strong())
        .id_salt(("cad_s2_insts", ai))
        .default_open(true)
        .show(ui, |ui| {
            if asm.instances.is_empty() {
                ui.label(RichText::new("No part instances in this assembly yet.").small().weak());
            }
            for (ii, inst) in asm.instances.iter_mut().enumerate() {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let sel = d.geom_editor.cad.selected_inst == Some(ii);
                        if ui.selectable_label(sel, RichText::new(&inst.name).strong()).clicked() {
                            d.geom_editor.cad.selected_inst = Some(ii);
                        }
                        if ui.checkbox(&mut inst.fixed, "Fixed").changed() {
                            d.geom_editor.cad.asm_mesh_cache = None;
                            out.changed = true;
                        }
                        let prev_r = inst.physics_role;
                        egui::ComboBox::from_id_salt(("cad_s2_role", ai, ii))
                            .selected_text(role_label(inst.physics_role))
                            .width(96.0)
                            .show_ui(ui, |ui| {
                                for r in [
                                    omp_cad::PhysicsRole::RigidBody,
                                    omp_cad::PhysicsRole::FeSolid,
                                    omp_cad::PhysicsRole::FeShell,
                                    omp_cad::PhysicsRole::ThermalSolid,
                                    omp_cad::PhysicsRole::CfdSolid,
                                    omp_cad::PhysicsRole::CfdFluid,
                                    omp_cad::PhysicsRole::Ignore,
                                ] {
                                    ui.selectable_value(&mut inst.physics_role, r, role_label(r));
                                }
                            });
                        if inst.physics_role != prev_r {
                            out.changed = true;
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Material").small().weak());
                        let cur_mat_label = inst
                            .material_override
                            .as_deref()
                            .and_then(|id| mat_rows.iter().find(|r| r.id == id).map(|r| r.name.as_str()).or(Some(id)))
                            .unwrap_or("Unassigned (7850 kg/m³)")
                            .to_owned();
                        if let Some(p) = material_menu(
                            ui,
                            ("cad_s2_mat", ai, ii),
                            short_name(&cur_mat_label),
                            inst.material_override.as_deref(),
                            Some("Unassigned"),
                            &mut d.geom_editor.cad.mat_filter,
                            mat_rows,
                        ) {
                            adopt_mat_ids.extend(p.id.clone().filter(|_| p.adopt));
                            inst.material_override = p.id;
                            d.geom_editor.cad.asm_mesh_cache = None;
                            out.changed = true;
                            out.discrete_commit = true;
                        }
                    });
                });
            }
        });
    for mid in adopt_mat_ids {
        omp::materials::adopt_package_material(&mut d.project.materials, &mut d.project.tables, &mid);
    }
    let asm = &mut d.project.assemblies[ai];

    ui.separator();
    egui::CollapsingHeader::new(RichText::new(format!("Joints and mates ({})", asm.joints.len())).strong())
        .id_salt(("cad_s2_joints", ai))
        .default_open(true)
        .show(ui, |ui| {
            if !asm.instances.is_empty() {
                let n_inst = asm.instances.len();
                d.geom_editor.cad.new_joint_a = d.geom_editor.cad.new_joint_a.min(n_inst);
                d.geom_editor.cad.new_joint_b = d.geom_editor.cad.new_joint_b.min(n_inst - 1);
                ui.horizontal_wrapped(|ui| {
                    let a_lbl = if d.geom_editor.cad.new_joint_a == 0 {
                        "Ground"
                    } else {
                        &asm.instances[d.geom_editor.cad.new_joint_a - 1].name
                    };
                    egui::ComboBox::from_id_salt("cad_s2_ja").selected_text(a_lbl).width(85.0).show_ui(ui, |ui| {
                        ui.selectable_value(&mut d.geom_editor.cad.new_joint_a, 0, "Ground");
                        for (i, inst) in asm.instances.iter().enumerate() {
                            ui.selectable_value(&mut d.geom_editor.cad.new_joint_a, i + 1, &inst.name);
                        }
                    });
                    ui.label("→");
                    egui::ComboBox::from_id_salt("cad_s2_jb")
                        .selected_text(&asm.instances[d.geom_editor.cad.new_joint_b].name)
                        .width(85.0)
                        .show_ui(ui, |ui| {
                            for (i, inst) in asm.instances.iter().enumerate() {
                                ui.selectable_value(&mut d.geom_editor.cad.new_joint_b, i, &inst.name);
                            }
                        });
                    let add_joint = |asm: &mut omp_cad::AssemblyAsset,
                                     kind: omp_cad::JointKind,
                                     tag: &str,
                                     ja: usize,
                                     jb: usize| {
                        let jn = asm.joints.len() + 1;
                        let part_a = if ja == 0 { None } else { Some(asm.instances[ja - 1].id.clone()) };
                        let part_b = asm.instances[jb].id.clone();
                        let origin = asm.instances[jb].transform.pos;
                        asm.joints.push(omp_cad::AssemblyJoint {
                            id: format!("joint_{jn}"),
                            name: format!("{tag}_{jn}"),
                            kind,
                            part_a,
                            part_b,
                            frame_origin: origin,
                            axis: [0.0, 0.0, 1.0],
                            axis_b: None,
                            shaft_b: None,
                            flipped: false,
                            limits: None,
                            motor: None,
                            offset_param: None,
                            source_mate: format!("GUI {tag}"),
                        });
                    };
                    if ui.add(crate::app::viewkit::mini_button("+ Revolute")).clicked() {
                        add_joint(
                            asm,
                            omp_cad::JointKind::Revolute,
                            "Revolute",
                            d.geom_editor.cad.new_joint_a,
                            d.geom_editor.cad.new_joint_b,
                        );
                        out.changed = true;
                    }
                    if ui.add(crate::app::viewkit::mini_button("+ Prismatic")).clicked() {
                        add_joint(
                            asm,
                            omp_cad::JointKind::Prismatic,
                            "Prismatic",
                            d.geom_editor.cad.new_joint_a,
                            d.geom_editor.cad.new_joint_b,
                        );
                        out.changed = true;
                    }
                    if ui.add(crate::app::viewkit::mini_button("+ Fixed")).clicked() {
                        add_joint(
                            asm,
                            omp_cad::JointKind::Fixed,
                            "Fixed",
                            d.geom_editor.cad.new_joint_a,
                            d.geom_editor.cad.new_joint_b,
                        );
                        out.changed = true;
                    }
                });
            }
            let mut rm_j: Option<usize> = None;
            for (ji, j) in asm.joints.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} ({}) : {} → {}",
                            j.name,
                            j.kind.omp_kind(),
                            j.part_a.as_deref().unwrap_or("Ground"),
                            j.part_b
                        ))
                        .small(),
                    );
                    if ui.add(crate::app::viewkit::mini_button("×")).clicked() {
                        rm_j = Some(ji);
                    }
                });
            }
            if let Some(rm) = rm_j {
                asm.joints.remove(rm);
                out.changed = true;
            }
        });

    if let Some(rep) = &d.geom_editor.cad.mate_report {
        ui.separator();
        egui::CollapsingHeader::new(RichText::new("Mate migration and mobility").strong())
            .id_salt(("cad_s2_mate_rep", ai))
            .default_open(true)
            .show(ui, |ui| {
                let dof_col = if rep.over_constrained {
                    theme::error(dark)
                } else if rep.grubler_dof == 0 {
                    theme::warn(dark)
                } else {
                    theme::success(dark)
                };
                ui.colored_label(
                    dof_col,
                    format!(
                        "Grübler DOF M = {} · {} moving, {} fixed · {} constraints{}",
                        rep.grubler_dof,
                        rep.moving_bodies,
                        rep.fixed_bodies,
                        rep.total_constraints,
                        if rep.over_constrained { " · over-constrained" } else { "" }
                    ),
                );
                for w in &rep.warnings {
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                        ui.label(RichText::new(w).small().color(theme::warn(dark)));
                    });
                }
                for sug in &rep.suggestions {
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::INFO, 13.0, theme::info(dark));
                        ui.label(RichText::new(format!("{}: {}", sug.issue, sug.suggestion)).small());
                    });
                }
                if !rep.mappings.is_empty() {
                    egui::Grid::new("cad_s2_mate_grid").striped(true).spacing([8.0, 3.0]).show(ui, |ui| {
                        ui.label(RichText::new("Joint").strong().small());
                        ui.label(RichText::new("Kind").strong().small());
                        ui.label(RichText::new("DOF").strong().small());
                        ui.label(RichText::new("Motor").strong().small());
                        ui.end_row();
                        for m in &rep.mappings {
                            ui.label(RichText::new(&m.joint_id).small().monospace());
                            ui.label(RichText::new(m.omp_kind).small().monospace());
                            ui.label(RichText::new(m.dof_removed.to_string()).small());
                            ui.label(RichText::new(m.extra_motor_kind.unwrap_or("—")).small());
                            ui.end_row();
                        }
                    });
                }
            });
    }

    if !d.geom_editor.cad.interference.is_empty() {
        ui.separator();
        egui::CollapsingHeader::new(RichText::new("Interference and clearance").strong())
            .id_salt(("cad_s2_interf_rep", ai))
            .default_open(true)
            .show(ui, |ui| {
                egui::Grid::new("cad_s2_interf_grid").striped(true).spacing([8.0, 3.0]).show(ui, |ui| {
                    ui.label(RichText::new("Pair").strong().small());
                    ui.label(RichText::new("Status").strong().small());
                    ui.label(RichText::new("Gap / depth [m]").strong().small());
                    ui.end_row();
                    for p in &d.geom_editor.cad.interference {
                        ui.label(RichText::new(format!("{} ↔ {}", p.instance_a, p.instance_b)).small());
                        if p.intersects {
                            ui.colored_label(
                                theme::error(dark),
                                RichText::new(format!("Collision ({} tris)", p.intersecting_tri_pairs)).small(),
                            );
                            ui.label(RichText::new(format!("{:.4e}", p.penetration_depth)).small().monospace());
                        } else {
                            ui.colored_label(theme::success(dark), RichText::new("Clear").small());
                            ui.label(RichText::new(format!("{:.4e}", p.min_clearance)).small().monospace());
                        }
                        ui.end_row();
                    }
                });
            });
    }
}

/// Shows the "Convert to model" dialog for the selected legacy assembly.
pub(crate) fn show_assembly_convert_modal(ctx: &egui::Context, d: &mut Doc, out: &mut EditorOut) {
    if !d.geom_editor.cad.confirm_convert || d.project.assemblies.is_empty() {
        return;
    }
    let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
    let asm = &d.project.assemblies[ai];
    let n_bodies = asm.instances.iter().filter(|i| i.physics_role != omp_cad::PhysicsRole::Ignore).count();
    let n_joints = asm.joints.len();
    let n_motors = asm.joints.iter().filter(|j| j.motor.is_some()).count();
    let asm_name = asm.name.clone();
    if let Some(choice) = cad_workspace::show_unified_convert_modal(
        ctx,
        "stage2",
        &asm_name,
        [n_bodies, n_joints, n_motors],
        &d.project,
        &mut d.geom_editor.cad.convert_mode,
    ) {
        d.geom_editor.cad.confirm_convert = false;
        if let Some(mode) = choice {
            let asm_clone = d.project.assemblies[ai].clone();
            match cad_workspace::apply_assembly_conversion(
                &asm_clone,
                &mut d.project,
                mode,
                &mut d.geom_editor.selected_asset,
            ) {
                Ok(msg) => {
                    d.geom_editor.cad.asm_status = msg.clone();
                    d.messages.push((false, msg));
                    out.changed = true;
                    out.discrete_commit = true;
                }
                Err(e) => {
                    let msg = format!("Convert to model failed: {e}");
                    d.geom_editor.cad.asm_status = msg.clone();
                    d.messages.push((true, msg));
                }
            }
        }
    }
}

/// Builds/reuses the cached evaluated legacy assembly surfaces plus joint axis markers for rendering.
#[allow(clippy::type_complexity)]
pub(crate) fn assembly_viewport_overlays(
    d: &mut Doc,
    dark: bool,
) -> (
    Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    Vec<([f64; 3], [f64; 3], Color32)>,
    Vec<([f64; 3], Color32, f32)>,
    Option<([f64; 3], [f64; 3])>,
) {
    if d.project.assemblies.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), None);
    }
    let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
    d.geom_editor.cad.selected_asm = ai;
    if d.geom_editor.cad.asm_eval_cache.is_empty() && !d.project.assemblies[ai].parts.is_empty() {
        d.geom_editor.cad.asm_eval_cache = eval_assembly_solids(&d.project.assemblies[ai]);
        d.geom_editor.cad.asm_mesh_cache = None;
    }
    let asm = &d.project.assemblies[ai];
    let cache_k = asm_mesh_cache_key(ai, asm, &d.geom_editor.cad.asm_eval_cache, &d.project.materials, dark);
    if d.geom_editor.cad.asm_mesh_cache.as_ref().is_none_or(|c| c.key != cache_k) {
        let mut surfaces = Vec::new();
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for inst in &asm.instances {
            let Some(solid) = d.geom_editor.cad.asm_eval_cache.get(&inst.part_id) else { continue };
            if solid.verts.is_empty() || solid.tris.is_empty() {
                continue;
            }
            let mat_key = inst
                .material_override
                .as_deref()
                .or_else(|| asm.part(&inst.part_id).and_then(|p| p.material_id.as_deref()));
            let mat_col = mat_key.map(|k| resolve_material_tint(&d.project.materials, k)).unwrap_or(if inst.fixed {
                theme::geom_solid_preview(dark)
            } else {
                theme::category_color(theme::Category::Body, dark)
            });
            let verts: Vec<[f64; 3]> = solid
                .verts
                .iter()
                .map(|&p| {
                    let q = transform_point(&inst.transform, p);
                    for k in 0..3 {
                        bmin[k] = bmin[k].min(q[k]);
                        bmax[k] = bmax[k].max(q[k]);
                    }
                    q
                })
                .collect();
            let cols = vec![mat_col; verts.len()];
            surfaces.push((verts, solid.tris.clone(), cols, true));
        }
        let bounds = bmin[0].is_finite().then_some((bmin, bmax));
        d.geom_editor.cad.asm_mesh_cache = Some(AsmMeshCache { key: cache_k, surfaces, bounds });
    }
    let (surfaces, bounds) = match d.geom_editor.cad.asm_mesh_cache.as_ref() {
        Some(c) => (c.surfaces.clone(), c.bounds),
        None => (Vec::new(), None),
    };
    let diag = bounds
        .map(|(lo, hi)| omp::fe::geom::dist(lo, hi))
        .filter(|x| x.is_finite() && *x > 1e-6)
        .unwrap_or(0.2);
    let ax_len = (diag * 0.22).clamp(0.015, 0.5);
    let mut lines = Vec::new();
    let mut pts = Vec::new();
    let jcol = theme::accent(dark);
    for j in &asm.joints {
        let o = j.frame_origin;
        let a = omp::fe::geom::unit(j.axis);
        let tip = [o[0] + a[0] * ax_len, o[1] + a[1] * ax_len, o[2] + a[2] * ax_len];
        pts.push((o, jcol, 5.5));
        lines.push((o, tip, jcol));
    }
    (surfaces, lines, pts, bounds)
}
