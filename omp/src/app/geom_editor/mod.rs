//! Detached Geometry Editor window (`GeomDim::D1` / `D2` / `D3`):
//! - Left rail: project geometry assets, +New 1D/2D/3D, Duplicate, Delete (with confirmation),
//!   async CAD/Mesh import, and Used-by links (including referencing 3D profile assets)
//! - Step 1 (Setup): parametric feature stack (`ParamNum` with `[param]` expressions & units),
//!   multi-region tags, and `GeomInterfaceDef` selector rules with Step 1 gizmos & picking
//! - Step 2 (Meshing & Node Overrides, optional): `ElemShape` / preset & sizing / quality
//!   diagnostics, debounced 300 ms cancellable background mesher, and Click / Brush / Box-Select
//!   interface node overrides
//! - Right viewport: `View3D` (`CadPreview` + `Mesh` + perspective/ortho) for 3D/1D, or embedded 2D
//!   orthographic sketch/mesh canvas reusing `geom2d_editor.rs` helpers for 2D.

mod assembly;
mod inspector;
mod left_rail;
mod op_editors;
mod state;
mod viewport;

pub(crate) use state::EditorOut;
pub use state::{GEOMETRY_IMPORT_EXTS, GeomEditorStage, GeomEditorState, GeomPickMode, GeomStep, import_geometry_file};
pub(crate) use viewport::{append_model_preview_cfd, sync_model_preview_ghost, union_bounds};

use crate::app::canvas::Selection;
use crate::app::doc::Doc;
use crate::app::icons::{self, Icon, ui as ic};
use crate::app::props::ExprCtx;
use crate::app::theme;
use crate::app::{View, detach};
use assembly::stage2_assembly_materials_ui;
use eframe::egui::{
    self, Align, Color32, Layout, Rect, RichText, Sense, Stroke, UiBuilder, Vec2, ViewportCommand, pos2, vec2,
};
use inspector::inspector_panel;
use left_rail::{left_rail, show_delete_modal};
use omp::geom::eval::case_env;
use omp::geom::mesh::resolve_interfaces;
use omp::geom::sync::{
    prune_dangling_geom_connections, rename_feature, rename_interface, rename_region, sync_geometries,
};
use omp::geom::watch::{count_watched_files, poll_watched_geometries, sync_stamps};
use omp::geom::{ExtrudeTarget, GeomDim, GeomOp, GeometryAsset};
use omp::model::Project;
use state::*;
use std::sync::mpsc::channel;
use std::time::Duration;
use viewport::viewport_panel;

/// Polls watched external geometry files on `d` even when the detached Geometry Editor is closed
/// or unfocused. Returns `true` if any geometry asset reloaded from disk.
#[allow(dead_code)]
pub fn poll_background_watch(ctx: &egui::Context, d: &mut Doc) -> bool {
    if !d.geom_editor.watch.enabled {
        return false;
    }
    ctx.request_repaint_after(Duration::from_millis(600));
    let events = poll_watched_geometries(&mut d.project, &mut d.geom_editor.watch);
    if events.is_empty() {
        return false;
    }
    d.geom_editor.apply_watch_events(&events);
    for ev in &events {
        d.messages.push((ev.error.is_some(), ev.summary()));
    }
    sync_geometries(&mut d.project);
    prune_dangling_geom_connections(&mut d.project);
    d.touch();
    true
}

/// Shows the detached Geometry Editor window (respecting `OMP_EMBED_WINDOWS=1`).
pub fn geom_editor_window(ctx: &egui::Context, d: &mut Doc, open: &mut bool) {
    if !*open {
        d.geom_editor.cancel_jobs();
        d.geom_editor.interacting = false;
        // the part being edited goes back to its project asset when the editor closes
        if crate::app::solidcraft_ui::persist_cad_part(d, true) {
            d.touch();
            d.commit();
        }
        return;
    }
    d.geom_editor.reconcile_selection(&d.project);
    let title = format!("Geometry Editor — {}", d.title());
    let mut select_comp_id: Option<u32> = None;
    let mut discrete_commit = false;
    let mut changed = false;

    detach::native_window_custom_titlebar(ctx, "geom_editor", &title, [1240.0, 760.0], open, |ui| {
        // Handle Undo / Redo and Escape inside the detached viewport's own input context
        // (the CAD stage has its own undo history: the CAD editor handles Ctrl+Z / Ctrl+Y itself)
        // ...and the project's own undo / redo take over when the CAD editor has nothing left to undo / redo
        if d.geom_editor.stage == GeomEditorStage::SketchCad && !ui.ctx().egui_wants_keyboard_input() {
            use egui::{Key, KeyboardShortcut as K, Modifiers as M};
            let (can_u, can_r) = (d.geom_editor.solidcraft.host.can_undo(), d.geom_editor.solidcraft.host.can_redo());
            let (redo, undo) = ui.input_mut(|i| {
                let redo = !can_r
                    && (i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::Z))
                        || i.consume_shortcut(&K::new(M::COMMAND, Key::Y)));
                let undo = !can_u && i.consume_shortcut(&K::new(M::COMMAND, Key::Z));
                (redo, undo)
            });
            if redo || undo {
                if crate::app::solidcraft_ui::persist_cad_part(d, true) {
                    d.touch();
                    d.commit();
                }
                if redo {
                    d.redo();
                } else {
                    d.undo();
                }
            }
        }
        if d.geom_editor.stage != GeomEditorStage::SketchCad && !ui.ctx().egui_wants_keyboard_input() {
            use egui::{Key, KeyboardShortcut as K, Modifiers as M};
            let (r1, r2, u, esc) = ui.input_mut(|i| {
                (
                    i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::Z)),
                    i.consume_shortcut(&K::new(M::COMMAND, Key::Y)),
                    i.consume_shortcut(&K::new(M::COMMAND, Key::Z)),
                    i.consume_key(M::NONE, Key::Escape),
                )
            });
            if r1 || r2 {
                d.redo();
            } else if u {
                d.undo();
            }
            if esc {
                if d.geom_editor.pick_mode != GeomPickMode::None {
                    d.geom_editor.pick_mode = GeomPickMode::None;
                }
                if d.geom_editor.node_edit {
                    d.geom_editor.node_edit = false;
                    d.geom_editor.last_brush_pt = None;
                }
            }
        }

        let out = editor_contents(ui, d);
        changed = out.changed;
        discrete_commit = out.discrete_commit;
        select_comp_id = out.select_comp;
        // the CAD part's document follows its project asset (debounced while the pointer is down)
        if crate::app::solidcraft_ui::persist_cad_part(d, false) {
            changed = true;
            discrete_commit = true;
        }
        if d.geom_editor.solidcraft.has_pending_persist() {
            // retry when the pointer is released
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }

        let ptr_down = ui.input(|i| i.pointer.any_down());
        let typing =
            ui.ctx().egui_wants_keyboard_input() && (out.changed || d.edit_at.elapsed() < Duration::from_millis(900));
        d.geom_editor.interacting = ptr_down || typing;
    });

    if !*open {
        d.geom_editor.cancel_jobs();
        d.geom_editor.interacting = false;
    }

    if changed {
        sync_geometries(&mut d.project);
        prune_dangling_geom_connections(&mut d.project);
        d.touch();
        if discrete_commit {
            d.commit();
        }
    }
    if let Some(cid) = select_comp_id {
        d.canvas.selected = Some(Selection::Comp(cid));
        d.view = View::Map;
    }
}

const GEOM_BAR_H: f32 = 38.0;
const MAC: bool = cfg!(target_os = "macos");
const MAC_PAD: f32 = 76.0;

fn titlebar_icon_button(
    ui: &mut egui::Ui,
    size: Vec2,
    enabled: bool,
    selected: bool,
    tip: &str,
    icon: Icon,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let v = ui.visuals();
    let col = if !enabled {
        v.weak_text_color().gamma_multiply(0.6)
    } else if resp.hovered() || selected {
        v.strong_text_color()
    } else {
        v.text_color()
    };
    if enabled && (resp.hovered() || selected) {
        let bg = Rect::from_center_size(rect.center(), vec2(size.x.min(30.0), 26.0));
        let f = if resp.is_pointer_button_down_on() { v.widgets.active.bg_fill } else { v.widgets.hovered.bg_fill };
        ui.painter().rect_filled(bg, 5.0, f.gamma_multiply(if selected && !resp.hovered() { 0.6 } else { 0.9 }));
    }
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(18.0)), icon, col);
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
    } else {
        resp.on_hover_text(tip)
    }
}

fn titlebar_window_button(ui: &mut egui::Ui, danger: bool, tip: &str, icon: Icon) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(46.0, GEOM_BAR_H), Sense::click());
    let hov = resp.hovered();
    if hov {
        let bg = if danger { Color32::from_rgb(200, 50, 50) } else { ui.visuals().widgets.hovered.bg_fill };
        ui.painter().rect_filled(rect, 0.0, bg);
    }
    let col = if hov && danger { Color32::WHITE } else { ui.visuals().text_color() };
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(20.0)), icon, col);
    resp.on_hover_text(tip)
}

fn titlebar_vsep(ui: &mut egui::Ui) {
    ui.add_space(4.0);
    let (r, _) = ui.allocate_exact_size(vec2(1.0, 18.0), Sense::hover());
    ui.painter().rect_filled(r, 0.0, ui.visuals().widgets.noninteractive.bg_stroke.color);
    ui.add_space(4.0);
}

fn resolve_material_tint(materials: &[omp::materials::MaterialDef], mat_id: &str) -> Color32 {
    let app = omp::materials::resolve_appearance(materials, mat_id);
    let alpha = ((app.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(app.color[3].max(13));
    Color32::from_rgba_unmultiplied(app.color[0], app.color[1], app.color[2], alpha)
}

fn asset_material_color(project: &Project, asset: &GeometryAsset) -> Option<Color32> {
    for r in &asset.regions {
        if omp::materials::find_material(&project.materials, &r.name).is_some() {
            return Some(resolve_material_tint(&project.materials, &r.name));
        }
    }
    for asm in &project.assemblies {
        if asm.name == asset.name
            && let Some(mat_id) = asm
                .instances
                .iter()
                .find_map(|i| i.material_override.as_deref())
                .or_else(|| asm.parts.iter().find_map(|p| p.material_id.as_deref()))
        {
            return Some(resolve_material_tint(&project.materials, mat_id));
        }
    }
    None
}

fn draw_geom_editor_titlebar(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut) {
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let fill = theme::bar_fill(dark);
    let native_chrome = detach::is_native_custom_titlebar(&ctx);

    egui::Panel::top("geom_editor_titlebar")
        .exact_size(GEOM_BAR_H)
        .frame(egui::Frame::new().fill(fill))
        .show_separator_line(false)
        .show(ui, |ui| {
            let bar = ui.max_rect();

            // Drag the window by empty bar space; double-click toggles maximize.
            // Registered first so widgets added after take precedence.
            if native_chrome {
                let drag = ui.interact(bar, egui::Id::unique("geom_titlebar_drag"), Sense::click_and_drag());
                if drag.drag_started_by(egui::PointerButton::Primary) {
                    ctx.send_viewport_cmd(ViewportCommand::StartDrag);
                }
                if drag.double_clicked() {
                    let max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(!max));
                }
            }

            // ---- Right side (right-to-left)
            let mut right = ui.new_child(UiBuilder::new().max_rect(bar).layout(Layout::right_to_left(Align::Center)));
            right.spacing_mut().item_spacing.x = 4.0;
            if native_chrome && !MAC {
                let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                if titlebar_window_button(&mut right, true, "Close", ic::CLOSE).clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                if titlebar_window_button(
                    &mut right,
                    false,
                    if maximized { "Restore" } else { "Maximize" },
                    if maximized { ic::WIN_RESTORE } else { ic::WIN_MAX },
                )
                .clicked()
                {
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
                }
                if titlebar_window_button(&mut right, false, "Minimize", ic::WIN_MIN).clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                }
                right.add_space(6.0);
            } else {
                right.add_space(8.0);
            }

            if d.geom_editor.stage == GeomEditorStage::SketchCad {
                let accent_bg = theme::solid_accent_bg(dark);
                let accent_fg = theme::on_solid(accent_bg);
                if right
                    .add(
                        egui::Button::new(
                            RichText::new("Convert to OMP Model").small().strong().color(accent_fg),
                        )
                        .fill(accent_bg),
                    )
                    .on_hover_text("Convert the active CAD part / assembly into OpenMultiPhysics model components")
                    .clicked()
                {
                    crate::app::solidcraft_ui::trigger_convert_to_omp(d);
                }
                if right
                    .add(
                        egui::Button::new((icons::atom_sized(ic::SEARCH, 14.0), RichText::new("Commands").small()))
                            .frame_when_inactive(false),
                    )
                    .on_hover_text("Open the CAD command palette (Shift+K)")
                    .clicked()
                {
                    crate::app::solidcraft_ui::toggle_command_palette(d);
                }
            }
            if right
                .add(
                    egui::Button::new((icons::atom_sized(ic::EXPORT, 14.0), RichText::new("Render").small()))
                        .frame_when_inactive(false),
                )
                .on_hover_text("Export high-resolution still render of the 3D scene")
                .clicked()
            {
                d.geom_editor.render_export.open();
            }

            // ---- Left side (left-to-right, responsive compact labels & overflow menu on narrow windows)
            let rx = right.min_rect().left();
            let lr = Rect::from_min_max(bar.min, pos2((rx - 8.0).max(bar.left() + 240.0), bar.max.y));
            let compact = lr.width() < 780.0;
            let mut left = ui.new_child(UiBuilder::new().max_rect(lr).layout(Layout::left_to_right(Align::Center)));
            left.set_clip_rect(lr);
            left.spacing_mut().item_spacing.x = 3.0;
            left.add_space(if native_chrome && MAC { MAC_PAD } else { 8.0 });

            // 1. Stage switcher pill group
            egui::Frame::new()
                .fill(left.visuals().extreme_bg_color)
                .corner_radius(6)
                .inner_margin(egui::Margin::same(2))
                .show(&mut left, |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (st, lbl_full, lbl_short, tip) in [
                        (
                            GeomEditorStage::SketchCad,
                            "1. CAD",
                            "1. CAD",
                            "1. CAD — Embedded parametric CAD editor: 2D constraint sketcher, B-rep kernel, feature timeline, materials, case parameters and simulation prep. CAD engine based on SolidCraft (MIT OR Apache-2.0)",
                        ),
                        (
                            GeomEditorStage::AssemblyMaterials,
                            "2. Assembly & Materials",
                            "2. Assembly",
                            "2. Assembly, Joints & Materials — Multi-part assemblies, URDF/3MF/STL/OBJ import, material assignment, interference check, Mate Migration Wizard, and one-click Convert to OMP Model",
                        ),
                        (
                            GeomEditorStage::MeshingInterfaces,
                            "3. Meshing & Interfaces",
                            "3. Meshing",
                            "3. Meshing & Interfaces — Shared GeometryAsset setup, FE meshing, quality diagnostics, and persistent GeomSelector interface rules",
                        ),
                    ] {
                        let sel = d.geom_editor.stage == st;
                        let lbl = if compact { lbl_short } else { lbl_full };
                        if ui
                            .add(
                                egui::Button::selectable(sel, RichText::new(lbl).small().strong())
                                    .min_size(vec2(0.0, 22.0))
                                    .frame_when_inactive(false),
                            )
                            .on_hover_text(tip)
                            .clicked()
                        {
                            d.geom_editor.stage = st;
                        }
                    }
                });

            // 2. Stage 1 CAD Part selector (shown only in Stage 1)
            let in_cad = d.geom_editor.stage == GeomEditorStage::SketchCad;
            if in_cad {
                titlebar_vsep(&mut left);
                crate::app::solidcraft_ui::draw_part_selector(&mut left, d, out);
            } else {
                titlebar_vsep(&mut left);
            }

            // 3. Undo / Redo icon buttons (Stage 2–3 check project undo/redo only)
            let can_undo = if in_cad {
                d.can_undo() || crate::app::solidcraft_ui::can_cad_undo(d)
            } else {
                d.can_undo()
            };
            let can_redo = if in_cad {
                !d.redo.is_empty() || crate::app::solidcraft_ui::can_cad_redo(d)
            } else {
                !d.redo.is_empty()
            };
            let m = if MAC { "⌘" } else { "Ctrl+" };
            if titlebar_icon_button(&mut left, vec2(28.0, GEOM_BAR_H), can_undo, false, &format!("Undo ({m}Z)"), ic::UNDO).clicked() {
                if !(in_cad && crate::app::solidcraft_ui::trigger_cad_undo(d)) {
                    d.undo();
                }
            }
            if titlebar_icon_button(&mut left, vec2(28.0, GEOM_BAR_H), can_redo, false, &format!("Redo ({m}Y)"), ic::REDO).clicked() {
                if !(in_cad && crate::app::solidcraft_ui::trigger_cad_redo(d)) {
                    d.redo();
                }
            }

            titlebar_vsep(&mut left);

            // 4. Model preview & Watch toggles (folded into compact menu on narrow windows)
            let count = d.geom_editor.watch.watched_count;
            let preview_on = d.geom_editor.show_model_preview;
            let watch_on = d.geom_editor.watch.enabled;
            if compact {
                left.menu_button(RichText::new("More").small(), |ui| {
                    if ui.checkbox(&mut d.geom_editor.show_model_preview, "Model preview overlay").changed()
                        && d.geom_editor.show_model_preview
                    {
                        d.ensure_preview();
                        ctx.request_repaint_after(Duration::from_millis(120));
                    }
                    let wlbl = if count > 0 { format!("Watch files ({count})") } else { "Watch external files".into() };
                    if ui.checkbox(&mut d.geom_editor.watch.enabled, wlbl).changed() && d.geom_editor.watch.enabled {
                        sync_stamps(&d.project, &mut d.geom_editor.watch);
                        ctx.request_repaint_after(Duration::from_millis(600));
                    }
                });
            } else {
                let preview_icon = if preview_on {
                    icons::atom_colored(ic::CUBE, 14.0, theme::accent(dark))
                } else {
                    icons::atom_sized(ic::CUBE, 14.0)
                };
                let preview_btn = egui::Button::selectable(
                    preview_on,
                    (preview_icon, RichText::new("Model preview").small()),
                )
                .frame_when_inactive(false);
                let preview_tip = if preview_on && d.preview.is_none() {
                    "Building full 3D model preview…"
                } else {
                    "Overlay the full 3D model preview (translucent) alongside the active geometry to inspect spatial placement"
                };
                if left.add(preview_btn).on_hover_text(preview_tip).clicked() {
                    d.geom_editor.show_model_preview = !preview_on;
                    if d.geom_editor.show_model_preview {
                        d.ensure_preview();
                        ctx.request_repaint_after(Duration::from_millis(120));
                    }
                }
                if d.geom_editor.show_model_preview && (d.preview_rx.is_some() || d.preview.is_none()) {
                    left.spinner();
                }

                titlebar_vsep(&mut left);

                let watch_lbl = if count > 0 { format!("Watch ({count})") } else { "Watch".to_string() };
                let icon_atom = if watch_on {
                    icons::atom_colored(ic::RELOAD, 14.0, theme::success(dark))
                } else {
                    icons::atom_sized(ic::RELOAD, 14.0)
                };
                let watch_btn = egui::Button::selectable(watch_on, (icon_atom, RichText::new(watch_lbl).small()))
                    .frame_when_inactive(false);
                let watch_tip = if count > 0 {
                    format!(
                        "Live sync {count} external CAD/mesh/CSV file(s) on disk while preserving persistent GeomSelector interfaces"
                    )
                } else {
                    "Watch external CAD/mesh/CSV files for on-disk edits and automatically reload while preserving persistent GeomSelector interfaces".to_string()
                };
                if left.add(watch_btn).on_hover_text(watch_tip).clicked() {
                    d.geom_editor.watch.enabled = !watch_on;
                    if d.geom_editor.watch.enabled {
                        sync_stamps(&d.project, &mut d.geom_editor.watch);
                        ctx.request_repaint_after(Duration::from_millis(600));
                    }
                }

                if d.geom_editor.watch.enabled {
                    let state_txt = if count > 0 {
                        RichText::new("Live").small().color(theme::success(dark))
                    } else {
                        RichText::new("No files").small().weak()
                    };
                    left.label(state_txt);
                }
            }

            if let Some((msg, is_err, _)) = d.geom_editor.watch_toast.clone() {
                let mut dismiss = false;
                let badge_col = if is_err { theme::error(dark) } else { theme::success(dark) };
                let badge_fill = badge_col.gamma_multiply(if dark { 0.16 } else { 0.12 });
                egui::Frame::new()
                    .fill(badge_fill)
                    .stroke(Stroke::new(1.0, badge_col.gamma_multiply(0.55)))
                    .corner_radius(4)
                    .inner_margin(egui::Margin::symmetric(6, 2))
                    .show(&mut left, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            icons::show(ui, if is_err { ic::ERROR } else { ic::CHECK }, 12.0, badge_col);
                            ui.label(RichText::new(&msg).small().color(badge_col));
                            if icons::tool_button(ui, ic::CLOSE, 10.0, "Dismiss reload notice").clicked() {
                                dismiss = true;
                            }
                        });
                    });
                if dismiss {
                    d.geom_editor.watch_toast = None;
                }
            }

            // Bottom hairline separator
            ui.painter().hline(
                bar.x_range(),
                bar.bottom() - 0.5,
                Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color),
            );
        });
}

fn editor_contents(ui: &mut egui::Ui, d: &mut Doc) -> EditorOut {
    let mut out = EditorOut { changed: false, discrete_commit: false, select_comp: None, renames: Vec::new() };

    // Auto-clear status after ~5 s
    if let Some(t) = d.geom_editor.status_at {
        let elapsed = t.elapsed();
        if elapsed >= Duration::from_secs(5) {
            d.geom_editor.clear_status();
        } else {
            ui.ctx().request_repaint_after(Duration::from_secs(5) - elapsed);
        }
    }

    // Auto-clear watch reload toast badge after ~8 s
    if let Some((_, _, t)) = d.geom_editor.watch_toast {
        let elapsed = t.elapsed();
        if elapsed >= Duration::from_secs(8) {
            d.geom_editor.watch_toast = None;
        } else {
            ui.ctx().request_repaint_after(Duration::from_secs(8) - elapsed);
        }
    }

    // Poll external geometry file watch mode when enabled
    if d.geom_editor.watch.enabled {
        ui.ctx().request_repaint_after(Duration::from_millis(600));
        let events = poll_watched_geometries(&mut d.project, &mut d.geom_editor.watch);
        if !events.is_empty() {
            d.geom_editor.apply_watch_events(&events);
            for ev in &events {
                d.messages.push((ev.error.is_some(), ev.summary()));
            }
            out.changed = true;
            out.discrete_commit = true;
        }
    } else {
        d.geom_editor.watch.watched_count = count_watched_files(&d.project);
    }

    // Poll async file import job (Browse / Reload / Import CAD)
    if poll_import_job(ui.ctx(), d) {
        if d.geom_editor.watch.enabled {
            sync_stamps(&d.project, &mut d.geom_editor.watch);
        }
        out.changed = true;
        out.discrete_commit = true;
    }

    // Confirm delete modal (using Project::geometry_usage + Project::remove_geometry)
    if show_delete_modal(ui.ctx(), &mut d.project, &mut d.geom_editor) {
        out.changed = true;
        out.discrete_commit = true;
    }

    // ---- Unified custom titlebar (always visible across all 3 stages)
    draw_geom_editor_titlebar(ui, d, &mut out);

    // Render Export dialog / background progress badge (accessible from any Geometry Editor 3D stage)
    let preview_vis = d.preview.as_ref().map(|p| p.visuals.as_slice()).unwrap_or(&[]);
    d.geom_editor.render_export.show_project_preview(ui.ctx(), &d.project, preview_vis, &d.geom_editor.view3d);

    // Ensure full 3D model preview is built and ghost appearances are synced across all 3 stages
    if d.geom_editor.show_model_preview {
        d.ensure_preview();
        if d.preview_rx.is_some() || (d.preview.is_none() && d.changed_at.is_some()) {
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }
    }
    sync_model_preview_ghost(&mut d.geom_editor, d.preview.as_ref(), d.preview_rev);

    match d.geom_editor.stage {
        GeomEditorStage::SketchCad => {
            crate::app::solidcraft_ui::show_solidcraft_cad_ui(ui, d, &mut out);
            return out;
        }
        GeomEditorStage::AssemblyMaterials => {
            stage2_assembly_materials_ui(ui, d, &mut out);
            return out;
        }
        GeomEditorStage::MeshingInterfaces => {}
    }

    let active_case = d.project.cases.cases.iter().position(|c| c.active).unwrap_or(0);
    let env = case_env(&d.project.cases, active_case);

    // ---- Left rail: project assets & Used-by pills
    egui::Panel::left("geom_assets_rail").default_size(180.0).min_size(150.0).resizable(true).show(ui, |ui| {
        let (ch, dc, sc) = left_rail(ui, &mut d.project, &mut d.geom_editor);
        out.changed |= ch;
        out.discrete_commit |= dc;
        if sc.is_some() {
            out.select_comp = sc;
        }
    });

    let ex = ExprCtx::new(&d.project.cases);

    let Some(asset_id) = d.geom_editor.selected_asset else {
        d.geom_editor.cancel_jobs();
        egui::CentralPanel::default().show(ui, |ui| {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new(
                        "No Geometry Assets in this model yet.\nUse + New 1D / 2D / 3D or Import CAD/Mesh on the left.",
                    )
                    .weak(),
                );
            });
        });
        return out;
    };

    let Some(mut asset) = d.project.geometry(asset_id).cloned() else {
        d.geom_editor.cancel_jobs();
        egui::CentralPanel::default().show(ui, |_| {});
        return out;
    };
    let asset_before = asset.clone();
    let consumers = asset_consumers(&d.project, asset_id);
    let needs_mesh = consumers.iter().any(|(_, kind, _, _)| omp::library::is_kind_family(kind, "fe"));

    // Sync selected_iface with asset.interfaces (reset pick_mode on interface switch)
    let prev_iface = d.geom_editor.selected_iface.clone();
    if let Some(ref name) = d.geom_editor.selected_iface
        && !asset.interfaces.iter().any(|i| &i.name == name)
    {
        d.geom_editor.selected_iface = None;
    }
    if d.geom_editor.selected_iface.is_none() {
        d.geom_editor.selected_iface = asset.interfaces.first().map(|i| i.name.clone());
    }
    if d.geom_editor.selected_iface != prev_iface
        && !matches!(d.geom_editor.pick_mode, GeomPickMode::PickFeatureEdges(_))
    {
        d.geom_editor.pick_mode = GeomPickMode::None;
    }
    if let Some(si) = d.geom_editor.selected_feature
        && si >= asset.features.len()
    {
        d.geom_editor.selected_feature = (!asset.features.is_empty()).then_some(asset.features.len() - 1);
    }

    // Compute cached keys only when (geom_rev, watch_rev, selected_asset, active_case) changed
    let cur_ctx = (d.geom_rev, d.geom_editor.watch_rev, d.geom_editor.selected_asset, active_case);
    if d.geom_editor.key_ctx != Some(cur_ctx) || d.geom_editor.cached_eval_hash == 0 {
        d.geom_editor.cached_eval_hash = eval_cache_key(&asset, &d.project.geometries, &env, d.geom_editor.watch_rev);
        d.geom_editor.cached_mesh_key = mesh_job_key(&asset, &d.project.geometries, &env, d.geom_editor.watch_rev);
        d.geom_editor.key_ctx = Some(cur_ctx);
    }
    let eval_hash = d.geom_editor.cached_eval_hash;
    let mesh_key = d.geom_editor.cached_mesh_key.clone();

    // ---- Step 1 evaluation (debounced ~100 ms background worker, immediate on switch)
    let eval_res = poll_or_start_eval(ui.ctx(), &mut d.geom_editor, &asset, &d.project.geometries, &env, eval_hash);

    // ---- Step 2 meshing status (cancel when leaving Step 2 without node_edit, or when disabled)
    let mesh_res = if d.geom_editor.step == GeomStep::Meshing || d.geom_editor.node_edit {
        poll_or_start_mesh(ui.ctx(), &mut d.geom_editor, &asset, &d.project.geometries, &env, &mesh_key)
    } else {
        d.geom_editor.cancel_mesh_jobs();
        None
    };

    if let Some(Ok(ref mesh)) = mesh_res {
        if !d.geom_editor.brush_radius_custom {
            d.geom_editor.brush_radius = (mesh.mean_edge() * 2.5).max(1e-5);
        }
        let res_hash = resolved_cache_key(&asset, &d.geom_editor.last_mesh_key);
        if d.geom_editor.resolved_key != res_hash {
            d.geom_editor.resolved_key = res_hash;
            let prev_ref = eval_res
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .or(d.geom_editor.last_good_eval.as_ref())
                .map(|o| &o.preview);
            match resolve_interfaces(mesh, &asset, prev_ref) {
                Ok(v) => {
                    d.geom_editor.resolved_ifaces = v;
                    d.geom_editor.resolved_err = None;
                }
                Err(e) => {
                    d.geom_editor.resolved_ifaces.clear();
                    d.geom_editor.resolved_err = Some(e);
                }
            }
        }
    } else {
        d.geom_editor.resolved_ifaces.clear();
        d.geom_editor.resolved_err = None;
    }

    // ---- Inspector panel (Step 1 / Step 2)
    let consumer_names: Vec<String> = consumers.iter().map(|(_, _, n, _)| n.clone()).collect();
    let mut actions = Vec::new();
    egui::Panel::left("geom_inspector").default_size(300.0).min_size(250.0).resizable(true).show(ui, |ui| {
        let (dc, rens, acts) = inspector_panel(
            ui,
            &mut asset,
            &d.project.geometries,
            &mut d.geom_editor,
            &ex,
            &env,
            needs_mesh,
            &consumer_names,
            &eval_res,
            &mesh_res,
        );
        out.discrete_commit |= dc;
        out.renames.extend(rens);
        actions.extend(acts);
    });

    // ---- Right viewport (3D/1D View3D or 2D orthographic canvas)
    d.geom_editor.view3d.apply_project_materials(&d.project);
    let mat_tint = asset_material_color(&d.project, &asset);
    let model_preview = d.preview.as_ref();
    let preview_rev = d.preview_rev;
    egui::CentralPanel::default().show(ui, |ui| {
        let dc = viewport_panel(
            ui,
            &mut asset,
            &mut d.geom_editor,
            &env,
            &eval_res,
            &mesh_res,
            mat_tint,
            model_preview,
            preview_rev,
        );
        out.discrete_commit |= dc;
    });

    if asset != asset_before {
        if let Some(slot) = d.project.geometry_mut(asset_id) {
            *slot = asset;
        }
        out.changed = true;
    }

    // Apply inspector actions (Promote inline profile to 2D asset, Async reload)
    for act in actions {
        match act {
            InspectorAction::PromoteInlineProfile { feat_id, features } => {
                let name = d.project.unique_geometry_name(&format!(
                    "{} Profile",
                    d.project.geometry(asset_id).map(|a| a.name.as_str()).unwrap_or("2D")
                ));
                let prof_asset = GeometryAsset {
                    name,
                    dim: GeomDim::D2,
                    features,
                    mesh_spec: Some(default_mesh_spec(GeomDim::D2)),
                    ..GeometryAsset::default()
                };
                let new_aid = d.project.add_geometry(prof_asset);
                if let Some(cur) = d.project.geometry_mut(asset_id)
                    && let Some(feat) = cur.features.iter_mut().find(|f| f.id == feat_id)
                {
                    match &mut feat.shape {
                        GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                            **profile = ExtrudeTarget::Profile { asset_id: new_aid, profile: None };
                        }
                        _ => {}
                    }
                }
                d.geom_editor.set_status("Promoted inline profile to a shared 2D asset");
                out.changed = true;
                out.discrete_commit = true;
            }
            InspectorAction::ReloadImport { feat_id, path, embed } => {
                start_import_read(
                    ui.ctx(),
                    &mut d.geom_editor,
                    ImportTarget::ReloadFeature { asset_id, feat_id, path, embed },
                );
            }
        }
    }

    // Apply buffered renames BEFORE geom_editor_window runs sync_geometries + prune_dangling_geom_connections
    for ren in out.renames.drain(..) {
        match ren {
            PendingRename::Interface { old, new } => {
                rename_interface(&mut d.project, asset_id, &old, &new);
                out.changed = true;
                out.discrete_commit = true;
            }
            PendingRename::Region { old, new } => {
                rename_region(&mut d.project, asset_id, &old, &new);
                out.changed = true;
                out.discrete_commit = true;
            }
            PendingRename::Feature { old, new } => {
                rename_feature(&mut d.project, asset_id, &old, &new);
                out.changed = true;
                out.discrete_commit = true;
            }
        }
    }

    out
}

fn start_import_read(ctx: &egui::Context, st: &mut GeomEditorState, target: ImportTarget) {
    let path = match &target {
        ImportTarget::NewAsset { path, .. } | ImportTarget::ReloadFeature { path, .. } => path.clone(),
    };
    let (tx, rx) = channel();
    let ctx_cl = ctx.clone();
    std::thread::spawn(move || {
        let res = std::fs::read(&path).map_err(|e| format!("Cannot read '{}': {e}", path.display()));
        let _ = tx.send(res);
        ctx_cl.request_repaint();
    });
    st.import_job = Some((target, rx));
}

fn poll_import_job(ctx: &egui::Context, d: &mut Doc) -> bool {
    let Some((target, rx)) = d.geom_editor.import_job.take() else {
        return false;
    };
    match rx.try_recv() {
        Ok(Ok(bytes)) => match target {
            ImportTarget::NewAsset { path, embed } => {
                let asset = build_imported_asset(&path, &d.project, embed.then_some(bytes.as_slice()));
                add_and_select_asset(&mut d.project, &mut d.geom_editor, asset);
                d.geom_editor.set_status(format!("Imported '{}'", path.display()));
                note_deck_import(&mut d.project, &mut d.geom_editor, &path);
                true
            }
            ImportTarget::ReloadFeature { asset_id, feat_id, path, embed } => {
                if let Some(asset) = d.project.geometry_mut(asset_id)
                    && let Some(src) = find_import_src_mut(&mut asset.features, feat_id)
                {
                    src.path = path.display().to_string();
                    if embed {
                        src.embed_bytes(&bytes);
                    } else {
                        src.embedded_b64 = None;
                        src.sha256 = None;
                    }
                    d.geom_editor.set_status(format!("Loaded '{}'", path.display()));
                    return true;
                }
                false
            }
        },
        Ok(Err(e)) => {
            d.geom_editor.set_status(e);
            false
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => {
            d.geom_editor.import_job = Some((target, rx));
            ctx.request_repaint_after(Duration::from_millis(50));
            false
        }
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            d.geom_editor.set_status("File import worker stopped unexpectedly");
            false
        }
    }
}
