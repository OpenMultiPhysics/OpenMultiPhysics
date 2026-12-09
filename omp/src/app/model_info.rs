//! Model info panel parts: the rendered / editable model description, the model's own messages and
//! model check (a section under the model info), and the global messages sidebar that lists the
//! notices of every open model.

use super::doc::Doc;
use super::icons::{self, ui as ic};
use super::{BottomTab, Selection, View};
use eframe::egui::{self, AtomExt as _, RichText};

/// Maximum width (px) of the model name inside a Messages sidebar tab so long names truncate with
/// an ellipsis while keeping the trailing `(N)` count readable (~150 px total max tab width).
const MAX_MSG_TAB_NAME_W: f32 = 115.0;

/// Description of the model: rendered markdown with an Edit button; editing switches to a monospace
/// text box with Done / Cancel. Returns true when the description changed (the caller commits it
/// through the usual dirty / undo path). `doc_kind` receives a component link to open its documentation.
pub(super) fn description(ui: &mut egui::Ui, d: &mut Doc, doc_kind: &mut Option<&'static str>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label("Description");
        if d.desc_edit.is_none() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Edit").on_hover_text("Edit the description in markdown").clicked() {
                    d.desc_edit = Some(d.project.description.clone());
                }
            });
        }
    });
    if let Some(text) = d.desc_edit.as_mut() {
        ui.add(egui::TextEdit::multiline(text).font(egui::TextStyle::Monospace).desired_rows(10).desired_width(f32::INFINITY).hint_text("markdown"));
        let (mut done, mut cancel) = (false, false);
        ui.horizontal(|ui| {
            done = ui.button("Done").clicked();
            cancel = ui.button("Cancel").clicked();
        });
        if done {
            if let Some(t) = d.desc_edit.take()
                && t != d.project.description
            {
                d.project.description = t;
                changed = true;
            }
        } else if cancel {
            d.desc_edit = None;
        }
    } else if d.project.description.trim().is_empty() {
        ui.label(RichText::new("No description. Use Edit to add one (markdown).").weak());
    } else {
        let id = format!("model_desc_{}", d.id);
        match super::markdown::show(ui, &id, &d.project.description) {
            Some(super::markdown::DocLink::Url(u)) => {
                ui.ctx().open_url(egui::OpenUrl::new_tab(u));
            }
            Some(super::markdown::DocLink::Component(k)) => {
                if let Some(def) = omp::library::def(&k) {
                    *doc_kind = Some(def.kind);
                }
            }
            // manual sections and examples are opened by the app (see `follow_doc_link`)
            Some(l) => {
                ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("omp_doc_nav"), l));
            }
            None => {}
        }
    }
    changed
}

/// Messages and model check of one model, as a collapsing section under the model info. `open` is
/// the section state (the title bar's messages button sets it), `tab` the tab shown.
pub(super) fn messages_section(ui: &mut egui::Ui, d: &mut Doc, tab: &mut BottomTab, open: &mut bool) {
    let nerr = d.issues.iter().filter(|i| i.error).count();
    let nwarn = d.issues.len() - nerr;
    let title = format!("Messages and model check ({nerr} errors, {nwarn} warnings)");
    let r = egui::CollapsingHeader::new(RichText::new(title).strong()).id_salt("model_msgs_section").open(Some(*open)).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut *tab, BottomTab::Messages, "Messages");
            ui.selectable_value(&mut *tab, BottomTab::Checks, "Model check");
            if *tab == BottomTab::Messages {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("clear").clicked() {
                        d.messages.clear();
                    }
                });
            }
        });
        messages_body(ui, d, tab, 280.0);
    });
    if r.header_response.clicked() {
        *open = !*open;
    }
}

/// Scrolling list of the messages or of the model check issues, depending on `tab`.
fn messages_body(ui: &mut egui::Ui, d: &mut Doc, tab: &BottomTab, max_height: f32) {
    let stick = *tab == BottomTab::Messages;
    egui::ScrollArea::vertical().id_salt("model_msgs").max_height(max_height).stick_to_bottom(stick).auto_shrink([false, true]).show(ui, |ui| match *tab {
        BottomTab::Messages => {
            if d.messages.is_empty() {
                ui.label(RichText::new("no messages").weak());
            }
            let dark = ui.visuals().dark_mode;
            for (err, m) in &d.messages {
                if *err {
                    ui.colored_label(super::theme::error(dark), m);
                } else {
                    ui.label(RichText::new(m).small());
                }
            }
        }
        BottomTab::Checks => checks_list(ui, d),
    });
}

/// Messages and model check as a side panel of their own (used where there is no model info, i.e.
/// outside the model map). Returns true when it should be closed.
pub(super) fn messages_side_panel(ui: &mut egui::Ui, d: &mut Doc, tab: &mut BottomTab) -> bool {
    let mut close = false;
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            close = ui.add(egui::Button::new(icons::atom(ic::CLOSE)).frame_when_inactive(false)).on_hover_text("Close the panel").clicked();
            if *tab == BottomTab::Messages && ui.small_button("clear").clicked() {
                d.messages.clear();
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.selectable_value(&mut *tab, BottomTab::Messages, RichText::new("Messages").strong());
                let nerr = d.issues.iter().filter(|i| i.error).count();
                ui.selectable_value(&mut *tab, BottomTab::Checks, RichText::new(format!("Model check ({nerr} errors, {} warnings)", d.issues.len() - nerr)).strong());
            });
        });
    });
    ui.separator();
    messages_body(ui, d, tab, f32::INFINITY);
    close
}

fn checks_list(ui: &mut egui::Ui, d: &mut Doc) {
    let dark = ui.visuals().dark_mode;
    if d.issues.is_empty() {
        ui.horizontal(|ui| {
            let ok = super::theme::success(dark);
            icons::show(ui, ic::CHECK, 15.0, ok);
            ui.label(RichText::new("no issues: the model is ready to run").color(ok));
        });
    }
    let mut sel = None;
    for i in &d.issues {
        let col = if i.error { super::theme::error(dark) } else { super::theme::warn(dark) };
        let r = ui.selectable_label(false, (icons::atom_colored(if i.error { ic::ERROR } else { ic::WARNING }, 14.0, col), RichText::new(i.text(&d.project)).color(col)));
        if r.clicked() {
            sel = i.comp.map(Selection::Comp).or(i.conn.map(Selection::Conn));
        }
    }
    if let Some(s) = sel {
        // selecting the culprit shows its properties in the side panel
        d.canvas.selected = Some(s);
        d.canvas.props_open = true;
        d.view = View::Map;
    }
}

/// Global messages sidebar: a tab "All" with the messages and model check summary of every open
/// model, newest last, so notices of models in other tabs are not missed, then one tab per model
/// that has messages or model check issues. Returns the tab index to switch to and whether the
/// sidebar should be closed.
pub(super) fn global_panel(ui: &mut egui::Ui, docs: &mut [Doc], active: usize) -> (Option<usize>, bool) {
    let mut goto = None;
    let mut close = false;
    let dark = ui.visuals().dark_mode;
    // models with something to show, alphabetical by name so the order does not change with the tab order
    let mut order: Vec<usize> = (0..docs.len()).filter(|&i| !docs[i].messages.is_empty() || !docs[i].issues.is_empty()).collect();
    order.sort_by_key(|&i| docs[i].project.name.to_lowercase());
    let name_of = |d: &Doc| if d.project.name.trim().is_empty() { "Untitled".to_string() } else { d.project.name.clone() };
    // selected tab: a model id, or None for "All" (also when that model has nothing to show any more)
    let tab_id = egui::Id::unique("omp_global_msgs_tab");
    let mut sel: Option<u64> = ui.ctx().data(|m| m.get_temp::<Option<u64>>(tab_id)).flatten();
    if sel.is_some_and(|id| !order.iter().any(|&i| docs[i].id == id)) {
        sel = None;
    }
    let sel_idx = sel.and_then(|id| docs.iter().position(|d| d.id == id));
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            close = ui.add(egui::Button::new(icons::atom(ic::CLOSE)).frame_when_inactive(false)).on_hover_text("Close the panel").clicked();
            match sel_idx {
                Some(i) => {
                    if ui.small_button("clear").on_hover_text("Clear the messages of this model").clicked() {
                        docs[i].messages.clear();
                    }
                }
                None => {
                    if ui.small_button("clear all").on_hover_text("Clear the messages of every model").clicked() {
                        for d in docs.iter_mut() {
                            d.messages.clear();
                        }
                    }
                }
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new("Messages").strong()).truncate());
            });
        });
    });
    // one tab per model producing messages
    egui::ScrollArea::horizontal().id_salt("global_msgs_tabs").auto_shrink([false, true]).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            if ui.selectable_label(sel.is_none(), RichText::new("All").strong()).on_hover_text("Messages of every open model").clicked() {
                sel = None;
            }
            for &i in &order {
                let d = &docs[i];
                let name = name_of(d);
                let nerr = d.messages.iter().filter(|m| m.0).count() + d.issues.iter().filter(|x| x.error).count();
                let style = |s: String| {
                    let mut t = RichText::new(s);
                    if nerr > 0 {
                        t = t.color(super::theme::error(dark));
                    }
                    if i == active {
                        t = t.strong();
                    }
                    t
                };
                let tip = format!("Messages and model check of '{name}'{}", if nerr > 0 { format!(": {nerr} error(s)") } else { String::new() });
                let label = (style(name).atom_max_width(MAX_MSG_TAB_NAME_W), style(format!("({})", d.messages.len())));
                if ui.add(egui::Button::selectable(sel == Some(d.id), label).gap(3.0)).on_hover_text(tip).clicked() {
                    sel = Some(d.id);
                }
            }
        });
    });
    ui.ctx().data_mut(|m| m.insert_temp(tab_id, sel));
    ui.separator();
    let sel_idx = sel.and_then(|id| docs.iter().position(|d| d.id == id));
    egui::ScrollArea::vertical().id_salt(("global_msgs", sel)).auto_shrink([false, false]).stick_to_bottom(true).show(ui, |ui| {
        let shown: Vec<usize> = match sel_idx {
            Some(i) => vec![i],
            None => order.clone(),
        };
        for i in shown {
            let d = &docs[i];
            let nerr = d.issues.iter().filter(|x| x.error).count();
            let nwarn = d.issues.len() - nerr;
            ui.horizontal(|ui| {
                if sel_idx.is_some() {
                    if i != active && ui.small_button("Switch to this model").clicked() {
                        goto = Some(i);
                    }
                } else if ui.selectable_label(i == active, RichText::new(name_of(d)).strong()).on_hover_text("Switch to this model").clicked() {
                    goto = Some(i);
                }
                if nerr + nwarn > 0 {
                    let col = if nerr > 0 { super::theme::error(dark) } else { super::theme::warn(dark) };
                    ui.label(RichText::new(format!("{nerr} errors, {nwarn} warnings")).small().color(col));
                }
            });
            // a model's own tab also lists its model check issues
            if sel_idx.is_some() {
                for x in &d.issues {
                    let col = if x.error { super::theme::error(dark) } else { super::theme::warn(dark) };
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, if x.error { ic::ERROR } else { ic::WARNING }, 13.0, col);
                        ui.label(RichText::new(x.text(&d.project)).small().color(col));
                    });
                }
                if !d.issues.is_empty() {
                    ui.separator();
                }
            }
            if d.messages.is_empty() {
                ui.label(RichText::new("no messages").weak());
            }
            for (err, m) in &d.messages {
                if *err {
                    ui.colored_label(super::theme::error(dark), m);
                } else {
                    ui.label(RichText::new(m).small());
                }
            }
            if sel_idx.is_none() {
                ui.add_space(6.0);
                ui.separator();
            }
        }
        if order.is_empty() {
            ui.label(RichText::new("no messages in any open model").weak());
        }
    });
    (goto, close)
}

/// Opening files dropped from the system file manager.
impl super::OmpApp {
    /// Model files (.json, .ompr, .vtkhdf, .h5, .hdf5) open in new tabs like File > Open; geometry files
    /// (STEP, IGES, BREP, STL, OBJ, Gmsh, Abaqus, TetGen) are imported into the open model. Also paints
    /// the overlay shown while files hover over the window.
    pub(super) fn handle_drops(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop_overlay"));
            let p = ctx.layer_painter(layer);
            let r = ctx.content_rect();
            p.rect_filled(r, 0.0, egui::Color32::from_black_alpha(140));
            p.text(r.center(), egui::Align2::CENTER_CENTER, "Drop to open a model or import geometry", egui::FontId::proportional(22.0), egui::Color32::WHITE);
        }
        let dropped: Vec<std::path::PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        for path in dropped {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            match ext.as_str() {
                "json" | "ompr" | "vtkhdf" | "h5" | "hdf5" => {
                    self.home = false;
                    self.open_path(path);
                }
                e if super::geom_editor::GEOMETRY_IMPORT_EXTS.contains(&e) => {
                    let d = &mut self.docs[self.active];
                    if super::geom_editor::import_geometry_file(&mut d.project, &mut d.geom_editor, &path) {
                        d.touch();
                        d.messages.push((false, format!("imported geometry '{}'", path.display())));
                        self.show_geom_editor = true;
                    }
                }
                // images dropped on an open assistant chat are attachments, not files to open
                _ if self.assistant.open => {}
                _ => {
                    let d = &mut self.docs[self.active];
                    d.messages.push((true, format!("cannot open '{}': unsupported file type", path.display())));
                }
            }
        }
    }
}
