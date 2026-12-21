//! Subassembly controls around the model map: breadcrumb of the open levels, the group / ungroup / insert buttons and
//! the list of subassemblies in the component library panel. The model operations are in `omp::subassembly`; the
//! canvas (`canvas.rs`) has the block drawing, the multiple selection and the context menu, `props.rs` the panels.

use super::doc::Doc;
use super::icons::{self, ui as ic};
use super::{View, props, theme};
use eframe::egui::{self, RichText};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Breadcrumb of the open levels (the model, then the subassemblies entered): clicking a name goes back to that level.
/// Returns true when the model changed.
pub fn breadcrumb(ui: &mut egui::Ui, d: &mut Doc) -> bool {
    let crumbs = omp::subassembly::breadcrumb(&d.project);
    if crumbs.len() < 2 {
        return false;
    }
    let dark = ui.visuals().dark_mode;
    let sub_col = theme::subassembly(dark);
    let mut goto: Option<usize> = None;
    let resp = egui::Frame::new()
        .fill(theme::panel_alt_fill(dark))
        .inner_margin(egui::Margin::symmetric(12, 5))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                icons::show(ui, ic::FOLDER_OPEN, 14.0, sub_col);
                ui.label(RichText::new("Editing subassembly").small().color(theme::ink_muted(dark)));
                for (i, name) in crumbs.iter().enumerate() {
                    if i > 0 {
                        icons::show(ui, ic::CHEVRON_RIGHT, 11.0, theme::ink_muted(dark));
                    }
                    if i + 1 == crumbs.len() {
                        ui.label(theme::semibold(name).color(sub_col));
                    } else if ui
                        .add(
                            egui::Button::new(RichText::new(name).color(theme::ink_primary(dark)))
                                .frame_when_inactive(false),
                        )
                        .on_hover_text("Go back to this level")
                        .clicked()
                    {
                        goto = Some(i);
                    }
                }
                ui.separator();
                if ui.add(icons::button(ic::CHEVRON_LEFT, "Back to parent")).clicked() {
                    goto = Some(crumbs.len() - 2);
                }
            });
        });
    let br = resp.response.rect;
    ui.painter().hline(br.x_range(), br.bottom() - 0.5, egui::Stroke::new(1.0, theme::border_default(dark)));
    ui.painter().vline(br.left() + 1.5, br.y_range(), egui::Stroke::new(3.0, sub_col));
    match goto {
        Some(depth) => {
            let depth_changed = d.canvas.leave_to(&mut d.project, depth);
            if depth_changed {
                d.level_changed();
            }
            depth_changed
        }
        None => false,
    }
}

/// Adds the subassembly of a file to the model and arms the placing of an instance.
fn insert_file(d: &mut Doc, path: &std::path::Path) -> bool {
    match omp::subassembly::read_file(path).and_then(|f| omp::subassembly::import(&mut d.project, f)) {
        Ok(name) => {
            d.canvas.placing_sub = Some(name.clone());
            d.canvas.placing = None;
            d.canvas.message = None;
            d.canvas.info = Some(format!("'{name}' was added to the model: click on the map to place an instance"));
            d.view = View::Map;
            true
        }
        Err(e) => {
            d.canvas.message = Some(e);
            false
        }
    }
}

/// The user's library, re-read every few seconds while a menu or panel shows it.
fn user_library(ui: &mut egui::Ui) -> Vec<(String, PathBuf)> {
    let id = egui::Id::unique("subassembly_user_library");
    let cached: Option<(Instant, Vec<(String, PathBuf)>)> = ui.data_mut(|m| m.get_temp(id));
    if let Some((t, v)) = cached
        && t.elapsed() < Duration::from_secs(3)
    {
        return v;
    }
    let v = omp::subassembly::user_library();
    ui.data_mut(|m| m.insert_temp(id, (Instant::now(), v.clone())));
    v
}

/// "Subassemblies" group of the component library panel: the definitions of this model, the user
/// library, and file import. Always visible when not filtered out so saved library subassemblies
/// and "Insert from a file…" remain accessible even when the model has 0 local subassemblies.
pub fn library_section(ui: &mut egui::Ui, d: &mut Doc, filter: &str, auto_expand: bool) {
    let dark = ui.visuals().dark_mode;
    let sub_col = theme::subassembly(dark);
    let q = filter.trim().to_lowercase();
    let matches_sub = |name: &str, tip: &str| {
        q.is_empty()
            || name.to_lowercase().contains(&q)
            || tip.to_lowercase().contains(&q)
            || "subassembly subassemblies".contains(&q)
    };
    let defs: Vec<(String, String)> = omp::subassembly::rooted(&d.project)
        .subs
        .iter()
        .map(|s| (s.name.clone(), omp::subassembly::describe(&d.project, s)))
        .filter(|(n, tip)| matches_sub(n, tip))
        .collect();
    let lib: Vec<(String, PathBuf)> = user_library(ui).into_iter().filter(|(n, _)| matches_sub(n, "")).collect();
    if !q.is_empty() && defs.is_empty() && lib.is_empty() && d.canvas.placing_sub.is_none() {
        return;
    }
    let total = defs.len() + lib.len();
    let default_open = !defs.is_empty() || !lib.is_empty() || d.canvas.placing_sub.is_some();
    egui::CollapsingHeader::new(RichText::new(format!("Subassemblies ({total})")).strong().color(sub_col))
        .id_salt("lib_subassemblies")
        .default_open(default_open)
        .open(auto_expand.then_some(true))
        .show(ui, |ui| {
            for (name, tip) in &defs {
                let sel = d.canvas.placing_sub.as_deref() == Some(name.as_str());
                let r = ui
                    .selectable_label(sel, (icons::atom_colored(ic::FOLDER_OPEN, 14.0, sub_col), name.as_str()))
                    .on_hover_text(format!("{tip}\n\nClick, then click on the map to place an instance."));
                if r.clicked() {
                    d.canvas.placing_sub = if sel { None } else { Some(name.clone()) };
                    d.canvas.placing = None;
                    d.view = View::Map;
                }
            }
            if !lib.is_empty() {
                ui.label(RichText::new("Your library").small().weak());
                for (name, path) in &lib {
                    if ui
                        .selectable_label(false, (icons::atom_sized(ic::LIBRARY, 14.0), name.as_str()))
                        .on_hover_text(format!(
                            "{}\n\nClick to add it to this model and place an instance.",
                            path.display()
                        ))
                        .clicked()
                    {
                        insert_file(d, path);
                    }
                }
            }
            if defs.is_empty() && lib.is_empty() {
                ui.label(
                    RichText::new("Group components on the map or insert a saved subassembly file.").small().weak(),
                );
            }
            if ui.add(icons::button(ic::IMPORT, "Insert from a file…")).clicked()
                && let Some(path) = rfd::FileDialog::new().add_filter("Subassembly", &["json"]).pick_file()
            {
                insert_file(d, &path);
            }
        });
}

/// Panel text for a multiple selection (nothing selected): the group button of the model info panel. Returns true when the
/// model changed.
pub fn multi_panel(ui: &mut egui::Ui, d: &mut Doc) -> bool {
    let n = d.canvas.multi.len();
    if n < 2 {
        return false;
    }
    let mut changed = false;
    ui.label(RichText::new(format!("{n} components selected")).strong());
    ui.label(RichText::new("Drag one of them to move them all.").small().weak());
    if ui
        .button("Create subassembly from the selection")
        .on_hover_text("The connections that leave the group become interfaces of the new block")
        .clicked()
    {
        let ids = d.canvas.multi.clone();
        changed |= d.canvas.group(&mut d.project, &ids);
    }
    if ui.button("Delete the selected components").clicked() {
        changed |= d.canvas.delete_selected(&mut d.project);
    }
    ui.separator();
    changed
}

/// Applies what the panel of an instance asked for.
pub fn apply_panel_action(d: &mut Doc, id: u32, act: props::SubAct) -> bool {
    match act {
        props::SubAct::Enter => d.canvas.enter_instance(&mut d.project, id),
        props::SubAct::Explode => match omp::subassembly::explode(&mut d.project, id) {
            Ok(ids) => {
                d.canvas.selected = None;
                d.canvas.multi = if ids.len() >= 2 { ids } else { vec![] };
                true
            }
            Err(e) => {
                d.canvas.message = Some(e);
                false
            }
        },
        props::SubAct::SaveLibrary => {
            let def = d.project.comp(id).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone());
            if let Some(def) = def {
                match omp::subassembly::save_to_user_library(&d.project, &def) {
                    Ok(p) => d.canvas.info = Some(format!("Saved to the subassembly library: {}", p.display())),
                    Err(e) => d.canvas.message = Some(e),
                }
            }
            false
        }
        props::SubAct::SaveFile => {
            let def = d.project.comp(id).and_then(|c| c.sub.as_ref()).map(|s| s.def.clone());
            if let Some(def) = def
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("Subassembly", &["json"])
                    .set_file_name(format!("{}.{}", def.replace(' ', "_"), omp::subassembly::FILE_EXT))
                    .save_file()
            {
                match omp::subassembly::save_def(&d.project, &def, &path) {
                    Ok(()) => d.canvas.info = Some(format!("Saved {}", path.display())),
                    Err(e) => d.canvas.message = Some(e),
                }
            }
            false
        }
    }
}
