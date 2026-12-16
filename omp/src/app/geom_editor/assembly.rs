//! Stage 2 Assembly, Joints & Materials UI inside the Geometry Editor.

use super::resolve_material_tint;
use super::state::*;
use super::viewport::{append_model_preview_cfd, union_bounds};
use crate::app::doc::Doc;
use crate::app::solidcraft_ui;
use crate::app::theme;
use crate::app::view3d::DrawOpts;
use crate::app::viewkit;
use eframe::egui::{self, Color32, RichText, Sense, Stroke, StrokeKind, vec2};
use omp::run::Snapshot;

pub(super) fn stage2_assembly_materials_ui(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut) {
    let dark = ui.visuals().dark_mode;
    let mat_rows: Vec<solidcraft_ui::CachedMaterialRow> = solidcraft_ui::cached_material_rows(
        &d.project,
        &mut d.geom_editor.solidcraft.mat_cache_key,
        &mut d.geom_editor.solidcraft.mat_cache,
    )
    .to_vec();

    egui::Panel::left("cad_stage2_panel")
        .default_size(420.0)
        .min_size(320.0)
        .resizable(true)
        .show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("cad_stage2_scroll").show(ui, |ui| {
                ui.label(RichText::new("Stage 2 · Multi-Part Assembly, Joints & Materials").strong());
                ui.horizontal_wrapped(|ui| {
                    if ui.button("+ New Assembly").clicked() {
                        let idx = d.project.assemblies.len() + 1;
                        d.project.assemblies.push(omp_cad::AssemblyAsset::new(format!("Assembly {idx}")));
                        d.geom_editor.cad.selected_asm = d.project.assemblies.len() - 1;
                        d.geom_editor.cad.asm_eval_cache.clear();
                        d.geom_editor.cad.asm_mesh_cache = None;
                        out.changed = true;
                        out.discrete_commit = true;
                    }
                    if ui
                        .button("Import URDF / 3MF / STL / OBJ…")
                        .on_hover_text("Import a robot/mechanism URDF, 3MF assembly, or STL/OBJ mesh into Project::assemblies")
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("CAD / Assembly", &["urdf", "xml", "3mf", "stl", "obj"])
                            .pick_file()
                    {
                        let ext = path
                            .extension()
                            .map(|e| e.to_string_lossy().to_lowercase())
                            .unwrap_or_default();
                        let stem = path
                            .file_stem()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| "imported".into());
                        let res: Result<omp_cad::AssemblyAsset, String> = match ext.as_str() {
                            "urdf" | "xml" => std::fs::read_to_string(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|txt| omp_cad::import_urdf(&txt)),
                            "3mf" => std::fs::read(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|bytes| omp_cad::import_3mf(&bytes)),
                            "stl" => std::fs::read(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|bytes| omp_cad::import_stl(&bytes))
                                .map(|solid| {
                                    let mut asm = omp_cad::AssemblyAsset::new(stem.clone());
                                    let mut part = omp_cad::CadPart::new("stl_1", stem.clone());
                                    part.add_feature(
                                        "Imported STL",
                                        omp_cad::CadFeatureKind::ImportedMesh {
                                            verts: solid.verts,
                                            tris: solid.tris,
                                            tag: stem.clone(),
                                            face_ids: Vec::new(),
                                        },
                                    );
                                    asm.parts.push(part);
                                    asm.instances.push(omp_cad::PartInstance {
                                        id: "inst_1".into(),
                                        name: stem,
                                        part_id: "stl_1".into(),
                                        transform: omp_cad::Transform3D::identity(),
                                        fixed: false,
                                        material_override: None,
                                        physics_role: omp_cad::PhysicsRole::RigidBody,
                                    });
                                    asm
                                }),
                            "obj" => std::fs::read_to_string(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|txt| omp_cad::import_obj(&txt))
                                .map(|solid| {
                                    let mut asm = omp_cad::AssemblyAsset::new(stem.clone());
                                    let mut part = omp_cad::CadPart::new("obj_1", stem.clone());
                                    part.add_feature(
                                        "Imported OBJ",
                                        omp_cad::CadFeatureKind::ImportedMesh {
                                            verts: solid.verts,
                                            tris: solid.tris,
                                            tag: stem.clone(),
                                            face_ids: Vec::new(),
                                        },
                                    );
                                    asm.parts.push(part);
                                    asm.instances.push(omp_cad::PartInstance {
                                        id: "inst_1".into(),
                                        name: stem,
                                        part_id: "obj_1".into(),
                                        transform: omp_cad::Transform3D::identity(),
                                        fixed: false,
                                        material_override: None,
                                        physics_role: omp_cad::PhysicsRole::RigidBody,
                                    });
                                    asm
                                }),
                            _ => Err(format!("unsupported extension '.{ext}'")),
                        };
                        match res {
                            Ok(asm) => {
                                d.geom_editor.cad.asm_status = format!(
                                    "Imported '{}' ({} parts, {} instances, {} joints)",
                                    asm.name,
                                    asm.parts.len(),
                                    asm.instances.len(),
                                    asm.joints.len()
                                );
                                d.geom_editor.cad.asm_eval_cache = eval_assembly_solids(&asm);
                                d.geom_editor.cad.asm_mesh_cache = None;
                                d.project.assemblies.push(asm);
                                d.geom_editor.cad.selected_asm = d.project.assemblies.len() - 1;
                                d.geom_editor.cad.interference.clear();
                                d.geom_editor.cad.mate_report = None;
                                d.geom_editor.view3d.fitted = false;
                                out.changed = true;
                                out.discrete_commit = true;
                            }
                            Err(e) => d.geom_editor.cad.asm_status = format!("Import failed: {e}"),
                        }
                    }
                });

                if !d.geom_editor.cad.asm_status.is_empty() {
                    ui.label(RichText::new(&d.geom_editor.cad.asm_status).small().color(theme::accent(dark)));
                }

                if d.project.assemblies.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("No assemblies yet. Click '+ New Assembly', 'Import URDF / 3MF / STL / OBJ…', or send a part from Stage 1.").small().weak());
                    return;
                }

                let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
                d.geom_editor.cad.selected_asm = ai;

                ui.horizontal_wrapped(|ui| {
                    for (i, a) in d.project.assemblies.iter().enumerate() {
                        if ui.selectable_label(ai == i, &a.name).clicked() {
                            d.geom_editor.cad.selected_asm = i;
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
                    if ui.button("Interference Check").clicked() {
                        run_interference = true;
                    }
                    if ui.button("Mate Migration Wizard").clicked() {
                        run_migrate = true;
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Convert to OMP Model").color(accent_fg).strong())
                                .fill(accent_bg),
                        )
                        .on_hover_text("Convert assembly into wired Rigid Body, Ground, and Joint components on the OMP Model Map")
                        .clicked()
                    {
                        d.geom_editor.cad.confirm_convert = true;
                    }
                });

                if run_interference {
                    let solids = eval_assembly_solids(&d.project.assemblies[ai]);
                    let pairs = omp_cad::measure_interference(&d.project.assemblies[ai], &solids);
                    let n_hit = pairs.iter().filter(|p| p.intersects).count();
                    d.geom_editor.cad.asm_status = format!("Interference check: {n_hit} colliding pair(s) / {} checked", pairs.len());
                    d.geom_editor.cad.asm_eval_cache = solids;
                    d.geom_editor.cad.asm_mesh_cache = None;
                    d.geom_editor.cad.interference = pairs;
                }
                if run_migrate {
                    let rep = omp_cad::migrate_joints(&d.project.assemblies[ai]);
                    d.geom_editor.cad.asm_status = format!(
                        "Mate Migration: Grübler DOF M = {} ({} constraints, over-constrained = {})",
                        rep.grubler_dof, rep.total_constraints, rep.over_constrained
                    );
                    d.geom_editor.cad.mate_report = Some(rep);
                }

                // ---- Assembly Tree: Instances & Searchable Material Assignment ----
                ui.separator();
                let mut adopt_mat_ids: Vec<String> = Vec::new();
                let asm = &mut d.project.assemblies[ai];
                let border_col = theme::border_default(dark);
                egui::CollapsingHeader::new(RichText::new(format!("Part Instances ({})", asm.instances.len())).strong())
                    .id_salt(("cad_s2_insts", ai))
                    .default_open(true)
                    .show(ui, |ui| {
                        for (ii, inst) in asm.instances.iter_mut().enumerate() {
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    let sel = d.geom_editor.cad.selected_inst == Some(ii);
                                    if ui.selectable_label(sel, RichText::new(&inst.name).strong()).clicked() {
                                        d.geom_editor.cad.selected_inst = Some(ii);
                                    }
                                    if ui.checkbox(&mut inst.fixed, "fixed").changed() {
                                        out.changed = true;
                                    }
                                    let role_lbl = |r: omp_cad::PhysicsRole| match r {
                                        omp_cad::PhysicsRole::RigidBody => "RigidBody",
                                        omp_cad::PhysicsRole::FeSolid => "FeSolid",
                                        omp_cad::PhysicsRole::FeShell => "FeShell",
                                        omp_cad::PhysicsRole::ThermalSolid => "ThermalSolid",
                                        omp_cad::PhysicsRole::CfdSolid => "CfdSolid",
                                        omp_cad::PhysicsRole::CfdFluid => "CfdFluid",
                                        omp_cad::PhysicsRole::Ignore => "Ignore",
                                    };
                                    let prev_r = inst.physics_role;
                                    egui::ComboBox::from_id_salt(("cad_s2_role", ai, ii))
                                        .selected_text(role_lbl(inst.physics_role))
                                        .width(92.0)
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
                                                ui.selectable_value(&mut inst.physics_role, r, role_lbl(r));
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
                                    ui.menu_button(cur_mat_label, |ui| {
                                        ui.set_min_width(240.0);
                                        viewkit::search_box(
                                            ui,
                                            egui::Id::unique(("cad_s2_mat_search", ai, ii)),
                                            &mut d.geom_editor.cad.mat_filter,
                                            "Search materials…",
                                            None,
                                        );
                                        let q = d.geom_editor.cad.mat_filter.trim().to_ascii_lowercase();
                                        if ui.selectable_label(inst.material_override.is_none(), "Unassigned (7850 kg/m³)").clicked() {
                                            inst.material_override = None;
                                            out.changed = true;
                                            ui.close();
                                        }
                                        ui.separator();
                                        egui::ScrollArea::vertical()
                                            .id_salt(("cad_s2_mat_scroll", ai, ii))
                                            .max_height(220.0)
                                            .show(ui, |ui| {
                                                for row in &mat_rows {
                                                    if !q.is_empty()
                                                        && !row.name.to_ascii_lowercase().contains(&q)
                                                        && !row.id.to_ascii_lowercase().contains(&q)
                                                    {
                                                        continue;
                                                    }
                                                    let on = inst.material_override.as_deref() == Some(row.id.as_str());
                                                    let mut clicked = false;
                                                    ui.horizontal(|ui| {
                                                        let (sr, _) = ui.allocate_exact_size(vec2(11.0, 11.0), Sense::hover());
                                                        ui.painter().rect_filled(sr, 2.0, row.swatch);
                                                        ui.painter().rect_stroke(sr, 2.0, Stroke::new(1.0, border_col), StrokeKind::Inside);
                                                        let tag = if row.is_project {
                                                            " [Proj]".to_string()
                                                        } else {
                                                            row.package.as_ref().map(|p| format!(" [{p}]")).unwrap_or_default()
                                                        };
                                                        if ui.selectable_label(on, format!("{}{tag} · {:.0} kg/m³", row.name, row.rho)).clicked() {
                                                            clicked = true;
                                                        }
                                                    });
                                                    if clicked {
                                                        inst.material_override = Some(row.id.clone());
                                                        if !row.is_project {
                                                            adopt_mat_ids.push(row.id.clone());
                                                        }
                                                        out.changed = true;
                                                        ui.close();
                                                    }
                                                }
                                            });
                                    });
                                });
                            });
                        }
                    });
                for mid in adopt_mat_ids {
                    omp::materials::adopt_package_material(&mut d.project.materials, &mut d.project.tables, &mid);
                }
                let asm = &mut d.project.assemblies[ai];

                // ---- Assembly Joints / Mates ----
                ui.separator();
                egui::CollapsingHeader::new(RichText::new(format!("Joints / Mates ({})", asm.joints.len())).strong())
                    .id_salt(("cad_s2_joints", ai))
                    .default_open(true)
                    .show(ui, |ui| {
                        if !asm.instances.is_empty() {
                            let n_inst = asm.instances.len();
                            d.geom_editor.cad.new_joint_a = d.geom_editor.cad.new_joint_a.min(n_inst); // 0 = Ground
                            d.geom_editor.cad.new_joint_b = d.geom_editor.cad.new_joint_b.min(n_inst - 1);
                            ui.horizontal_wrapped(|ui| {
                                let a_lbl = if d.geom_editor.cad.new_joint_a == 0 {
                                    "Ground"
                                } else {
                                    &asm.instances[d.geom_editor.cad.new_joint_a - 1].name
                                };
                                egui::ComboBox::from_id_salt("cad_s2_ja")
                                    .selected_text(a_lbl)
                                    .width(85.0)
                                    .show_ui(ui, |ui| {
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
                                let add_joint = |asm: &mut omp_cad::AssemblyAsset, kind: omp_cad::JointKind, tag: &str, ja: usize, jb: usize| {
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
                                        limits: None,
                                        motor: None,
                                        offset_param: None,
                                        source_mate: format!("GUI {tag}"),
                                    });
                                };
                                if ui.small_button("+ Revolute").clicked() {
                                    add_joint(asm, omp_cad::JointKind::Revolute, "Revolute", d.geom_editor.cad.new_joint_a, d.geom_editor.cad.new_joint_b);
                                    out.changed = true;
                                }
                                if ui.small_button("+ Prismatic").clicked() {
                                    add_joint(asm, omp_cad::JointKind::Prismatic, "Prismatic", d.geom_editor.cad.new_joint_a, d.geom_editor.cad.new_joint_b);
                                    out.changed = true;
                                }
                                if ui.small_button("+ Fixed").clicked() {
                                    add_joint(asm, omp_cad::JointKind::Fixed, "Fixed", d.geom_editor.cad.new_joint_a, d.geom_editor.cad.new_joint_b);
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
                                if ui.small_button("×").clicked() {
                                    rm_j = Some(ji);
                                }
                            });
                        }
                        if let Some(rm) = rm_j {
                            asm.joints.remove(rm);
                            out.changed = true;
                        }
                    });
            });
        });

    // Unified "Convert to OMP Model" modal for Stage 2
    if d.geom_editor.cad.confirm_convert && !d.project.assemblies.is_empty() {
        let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
        let asm = &d.project.assemblies[ai];
        let n_bodies = asm.instances.iter().filter(|i| i.physics_role != omp_cad::PhysicsRole::Ignore).count();
        let n_joints = asm.joints.len();
        let n_motors = asm.joints.iter().filter(|j| j.motor.is_some()).count();
        let asm_name = asm.name.clone();
        if let Some(choice) = solidcraft_ui::show_unified_convert_modal(
            ui.ctx(),
            "stage2",
            &asm_name,
            n_bodies,
            n_joints,
            n_motors,
            &d.project,
            &mut d.geom_editor.cad.convert_mode,
        ) {
            d.geom_editor.cad.confirm_convert = false;
            if let Some(mode) = choice {
                let asm_clone = d.project.assemblies[ai].clone();
                match solidcraft_ui::apply_assembly_conversion(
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
                        let msg = format!("Convert to OMP Model failed: {e}");
                        d.geom_editor.cad.asm_status = msg.clone();
                        d.messages.push((true, msg));
                    }
                }
            }
        }
    }

    // Right central panel: 3D assembly preview (cached transformed meshes) + Interference & Mate Migration Wizard diagnostics
    egui::CentralPanel::default().show(ui, |ui| {
        if !d.project.assemblies.is_empty() {
            let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
            if d.geom_editor.cad.asm_eval_cache.is_empty() && !d.project.assemblies[ai].parts.is_empty() {
                d.geom_editor.cad.asm_eval_cache = eval_assembly_solids(&d.project.assemblies[ai]);
                d.geom_editor.cad.asm_mesh_cache = None;
            }
            let asm = &d.project.assemblies[ai];
            let cache_k = asm_mesh_cache_key(ai, asm, &d.geom_editor.cad.asm_eval_cache, &d.project.materials);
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
                    let mat_col = mat_key
                        .map(|k| resolve_material_tint(&d.project.materials, k))
                        .unwrap_or(if inst.fixed {
                            Color32::from_rgb(130, 140, 155)
                        } else {
                            Color32::from_rgb(110, 165, 225)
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
                d.geom_editor.cad.asm_mesh_cache = Some(AsmMeshCache {
                    key: cache_k,
                    surfaces,
                    bounds,
                });
            }
            let (mut surfaces, bounds) = match d.geom_editor.cad.asm_mesh_cache.as_ref() {
                Some(c) => (c.surfaces.clone(), c.bounds),
                None => (Vec::new(), None),
            };
            let active_preview = d.geom_editor.show_model_preview.then_some(d.preview.as_ref()).flatten();
            let mut lines3d = Vec::new();
            if let Some(p) = active_preview {
                append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
            }
            let nav_bounds = if active_preview.is_some() {
                union_bounds(bounds, d.geom_editor.preview_bounds)
            } else {
                bounds
            };
            let has_preview_geom = active_preview.is_some_and(|p| !p.visuals.is_empty() || !p.cfd.edges.is_empty());
            let has_reports = !d.geom_editor.cad.interference.is_empty() || d.geom_editor.cad.mate_report.is_some();
            let vp_h = if has_reports {
                (ui.available_height() * 0.52).max(200.0)
            } else {
                ui.available_height().max(220.0)
            };
            ui.allocate_ui(vec2(ui.available_width(), vp_h), |ui| {
                if !surfaces.is_empty() || has_preview_geom {
                    let empty_snap = Snapshot::default();
                    let (vis_slice, snap_ref) = if let Some(p) = active_preview {
                        (p.visuals.as_slice(), &p.snap)
                    } else {
                        (&[][..], &empty_snap)
                    };
                    let opts = DrawOpts {
                        surfaces,
                        lines3d,
                        bounds: nav_bounds,
                        hint: Some("drag: orbit · scroll: zoom".into()),
                        ..Default::default()
                    };
                    d.geom_editor.view3d.apply_project_materials(&d.project);
                    d.geom_editor.view3d.ext_nav = true;
                    let nav_rect = crate::app::geom_nav::viewport_rect(ui);
                    crate::app::geom_nav::begin(ui, &mut d.geom_editor.view3d, &mut d.geom_editor.solidcraft.nav, nav_rect, nav_bounds, false);
                    d.geom_editor.view3d.show(ui, vis_slice, snap_ref, &opts);
                    crate::app::geom_nav::finish(ui, &mut d.geom_editor.view3d, &mut d.geom_editor.solidcraft.nav, nav_rect, nav_bounds, bounds);
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label(RichText::new("No evaluated assembly geometry to preview yet.").weak());
                    });
                }
            });

            if has_reports {
                ui.separator();
                egui::ScrollArea::vertical().id_salt("cad_s2_reports").show(ui, |ui| {
                    if let Some(rep) = &d.geom_editor.cad.mate_report {
                        ui.label(RichText::new("Mate Migration Wizard & Grübler–Kutzbach Mobility").strong());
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
                                if rep.over_constrained { " · OVER-CONSTRAINED" } else { "" }
                            ),
                        );
                        for w in &rep.warnings {
                            ui.colored_label(theme::warn(dark), RichText::new(format!("⚠ {w}")).small());
                        }
                        for sug in &rep.suggestions {
                            ui.label(RichText::new(format!("💡 {}: {}", sug.issue, sug.suggestion)).small());
                        }
                        if !rep.mappings.is_empty() {
                            egui::Grid::new("cad_s2_mate_grid").striped(true).spacing([10.0, 3.0]).show(ui, |ui| {
                                ui.label(RichText::new("Joint").strong().small());
                                ui.label(RichText::new("OMP Kind").strong().small());
                                ui.label(RichText::new("DOF Removed").strong().small());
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
                        ui.add_space(6.0);
                    }
                    if !d.geom_editor.cad.interference.is_empty() {
                        ui.label(RichText::new("Interference & Clearance Report").strong());
                        egui::Grid::new("cad_s2_interf_grid").striped(true).spacing([10.0, 3.0]).show(ui, |ui| {
                            ui.label(RichText::new("Pair").strong().small());
                            ui.label(RichText::new("Status").strong().small());
                            ui.label(RichText::new("Clearance / Depth [m]").strong().small());
                            ui.end_row();
                            for p in &d.geom_editor.cad.interference {
                                ui.label(RichText::new(format!("{} ↔ {}", p.instance_a, p.instance_b)).small());
                                if p.intersects {
                                    ui.colored_label(
                                        theme::error(dark),
                                        RichText::new(format!("COLLISION ({} tris)", p.intersecting_tri_pairs)).small(),
                                    );
                                    ui.label(RichText::new(format!("depth {:.4e} m", p.penetration_depth)).small().monospace());
                                } else {
                                    ui.colored_label(theme::success(dark), RichText::new("Clear").small());
                                    ui.label(RichText::new(format!("gap {:.4e} m", p.min_clearance)).small().monospace());
                                }
                                ui.end_row();
                            }
                        });
                    }
                });
            }
        } else {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new("Create or import an assembly on the left to inspect parts, assign materials, check interference, and migrate joints.").weak());
            });
        }
    });
}
