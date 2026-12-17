//! Model info panel parts (rendered / editable model description) and the unified persistent
//! bottom Diagnostics & Console drawer (Model Check, Run Log, and All Models messages).

use super::doc::Doc;
use super::icons::{self, ui as ic};
use super::{BottomTab, Selection, View, theme};
use eframe::egui::{self, AtomExt as _, RichText};

/// Maximum width (px) of the model name inside an All-Models tab so long names truncate cleanly
/// while keeping the trailing `(N)` count readable.
const MAX_MSG_TAB_NAME_W: f32 = 120.0;

/// Description of the model: rendered markdown with an Edit button; editing switches to a monospace
/// text box with Done / Cancel. Returns true when the description changed (the caller commits it
/// through the usual dirty / undo path). `doc_kind` receives a component link to open its documentation.
pub(super) fn description(ui: &mut egui::Ui, d: &mut Doc, doc_kind: &mut Option<&'static str>) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Description").strong());
        if d.desc_edit.is_none() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Edit").on_hover_text("Edit the description in Markdown").clicked() {
                    d.desc_edit = Some(d.project.description.clone());
                }
            });
        }
    });
    if let Some(text) = d.desc_edit.as_mut() {
        ui.add(
            egui::TextEdit::multiline(text)
                .font(egui::TextStyle::Monospace)
                .desired_rows(10)
                .desired_width(f32::INFINITY)
                .hint_text("Markdown…"),
        );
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
        ui.label(RichText::new("No description yet. Use Edit to add one (Markdown).").weak());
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

/// Compact summary row shown inside Model Info with quick links to open the bottom Diagnostics & Console drawer.
pub(super) fn diagnostics_summary(ui: &mut egui::Ui, d: &Doc, tab: &mut BottomTab, drawer_open: &mut bool) {
    let dark = ui.visuals().dark_mode;
    let nerr = d.issues.iter().filter(|i| i.error).count();
    let nwarn = d.issues.len() - nerr;
    let col = if nerr > 0 {
        theme::error(dark)
    } else if nwarn > 0 {
        theme::warn(dark)
    } else {
        theme::success(dark)
    };
    let icon = if nerr > 0 {
        ic::ERROR
    } else if nwarn > 0 {
        ic::WARNING
    } else {
        ic::CHECK
    };
    ui.horizontal_wrapped(|ui| {
        icons::show(ui, icon, 14.0, col);
        let status = if nerr == 0 && nwarn == 0 {
            "No issues — ready to run".to_string()
        } else {
            format!("{nerr} error(s), {nwarn} warning(s)")
        };
        ui.label(RichText::new(status).color(col));
    });
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Open Model Check").on_hover_text("Open the Diagnostics drawer on Model Check").clicked() {
            *tab = BottomTab::Checks;
            *drawer_open = true;
        }
        if ui
            .small_button(format!("Open Run Log ({})", d.messages.len()))
            .on_hover_text("Open the Diagnostics drawer on Run Log")
            .clicked()
        {
            *tab = BottomTab::Messages;
            *drawer_open = true;
        }
    });
}

/// Selects and focuses the component or connection of `issue` on `doc`, opening Properties and
/// switching to Model Map while keeping the bottom Diagnostics drawer open.
fn focus_issue(doc: &mut Doc, comp: Option<u32>, conn: Option<usize>) {
    let sel = comp.map(Selection::Comp).or(conn.map(Selection::Conn));
    let focus_id = comp.or_else(|| conn.and_then(|ci| doc.project.connections.get(ci).map(|c| c.a.comp)));
    if let Some(s) = sel {
        doc.canvas.selected = Some(s);
        doc.canvas.multi.clear();
        doc.canvas.props_open = true;
        doc.canvas.props_decided = true;
        doc.view = View::Map;
    }
    if let Some(cid) = focus_id {
        doc.canvas.focus_comp = Some(cid);
        doc.canvas.focus_if_offscreen = false;
    }
}

fn checks_list(ui: &mut egui::Ui, d: &mut Doc) {
    let dark = ui.visuals().dark_mode;
    if d.issues.is_empty() {
        ui.horizontal(|ui| {
            let ok = theme::success(dark);
            icons::show(ui, ic::CHECK, 15.0, ok);
            ui.label(RichText::new("No issues — the model is ready to run.").color(ok));
        });
        return;
    }
    let mut target: Option<(Option<u32>, Option<usize>)> = None;
    for i in &d.issues {
        let col = if i.error { theme::error(dark) } else { theme::warn(dark) };
        let icon = if i.error { ic::ERROR } else { ic::WARNING };
        let r = ui
            .selectable_label(
                false,
                (icons::atom_colored(icon, 14.0, col), RichText::new(i.text(&d.project)).color(col)),
            )
            .on_hover_text("Click to select, inspect in Properties, and center on the Model Map");
        if r.clicked() {
            target = Some((i.comp, i.conn));
        }
    }
    if let Some((comp, conn)) = target {
        focus_issue(d, comp, conn);
    }
}

/// Persistent collapsible bottom Diagnostics & Console drawer consolidating Model Check, Run Log,
/// and All Models messages. Never competes with the right Properties panel and stays open when
/// clicking errors to inspect components.
///
/// Returns `(tab_to_switch_to, should_close)`.
pub(super) fn bottom_drawer(
    ui: &mut egui::Ui,
    docs: &mut [Doc],
    active: usize,
    tab: &mut BottomTab,
) -> (Option<usize>, bool) {
    let dark = ui.visuals().dark_mode;
    let mut goto: Option<usize> = None;
    let mut close = false;

    let (nerr, nwarn, nmsg) = {
        let d = &docs[active];
        let e = d.issues.iter().filter(|i| i.error).count();
        (e, d.issues.len() - e, d.messages.len())
    };
    let total_all_issues: usize = docs.iter().map(|d| d.issues.iter().filter(|i| i.error).count()).sum();
    let total_all_msgs: usize = docs.iter().map(|d| d.messages.len()).sum();

    // Header bar (wraps cleanly on narrow windows)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let chk_col = if nerr > 0 {
            theme::error(dark)
        } else if nwarn > 0 {
            theme::warn(dark)
        } else {
            ui.visuals().text_color()
        };
        let chk_icon = if nerr > 0 {
            ic::ERROR
        } else if nwarn > 0 {
            ic::WARNING
        } else {
            ic::CHECK
        };
        let chk_lbl = format!("Model check ({nerr} errors, {nwarn} warnings)");
        if ui
            .selectable_label(
                *tab == BottomTab::Checks,
                (icons::atom_colored(chk_icon, 14.0, chk_col), theme::medium(chk_lbl).color(chk_col)),
            )
            .clicked()
        {
            *tab = BottomTab::Checks;
        }
        let log_lbl = if nmsg > 0 { format!("Log ({nmsg})") } else { "Log".to_string() };
        if ui
            .selectable_label(
                *tab == BottomTab::Messages,
                (icons::atom_sized(super::icons::views::LOG, 14.0), theme::medium(log_lbl)),
            )
            .clicked()
        {
            *tab = BottomTab::Messages;
        }
        let jobs_active = docs.iter().filter(|d| d.running() || d.rt_running()).count();
        let jobs_lbl = if jobs_active > 0 { format!("Jobs ({jobs_active} active)") } else { "Jobs".to_string() };
        if ui
            .selectable_label(
                *tab == BottomTab::Jobs,
                (icons::atom_sized(super::icons::views::TIMING, 14.0), theme::medium(jobs_lbl)),
            )
            .on_hover_text("Running and recent simulation, optimization, and Monte Carlo jobs")
            .clicked()
        {
            *tab = BottomTab::Jobs;
        }
        let all_lbl = if total_all_issues > 0 {
            format!("Open models ({total_all_issues} err · {total_all_msgs})")
        } else if total_all_msgs > 0 {
            format!("Open models ({total_all_msgs})")
        } else {
            "Open models".to_string()
        };
        let all_col = if total_all_issues > 0 { theme::error(dark) } else { ui.visuals().text_color() };
        if ui
            .selectable_label(
                *tab == BottomTab::AllModels,
                (icons::atom_colored(ic::CUBE, 14.0, all_col), theme::medium(all_lbl).color(all_col)),
            )
            .on_hover_text("Run logs and model checks across every open model tab")
            .clicked()
        {
            *tab = BottomTab::AllModels;
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            close = icons::tool_button(ui, ic::CHEVRON_DOWN, 14.0, "Minimize Diagnostics & Console drawer").clicked();
            match *tab {
                BottomTab::Messages => {
                    if ui.small_button("Clear").on_hover_text("Clear run log of this model").clicked() {
                        docs[active].messages.clear();
                    }
                }
                BottomTab::AllModels => {
                    if ui.small_button("Clear all").on_hover_text("Clear messages of every open model").clicked() {
                        for d in docs.iter_mut() {
                            d.messages.clear();
                        }
                    }
                }
                BottomTab::Checks | BottomTab::Jobs => {}
            }
        });
    });
    ui.separator();

    match *tab {
        BottomTab::Checks => {
            egui::ScrollArea::vertical().id_salt("drawer_checks_scroll").auto_shrink([false, false]).show(ui, |ui| {
                checks_list(ui, &mut docs[active]);
            });
        }
        BottomTab::Messages => {
            let d = &docs[active];
            egui::ScrollArea::vertical()
                .id_salt("drawer_msgs_scroll")
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if d.messages.is_empty() {
                        ui.label(RichText::new("No messages").weak());
                    }
                    for (err, m) in &d.messages {
                        if *err {
                            ui.horizontal_top(|ui| {
                                icons::show(ui, ic::ERROR, 13.0, theme::error(dark));
                                ui.add(egui::Label::new(RichText::new(m).color(theme::error(dark))).wrap());
                            });
                        } else {
                            ui.add(egui::Label::new(RichText::new(m).small()).wrap());
                        }
                    }
                });
        }
        BottomTab::Jobs => {
            egui::ScrollArea::vertical().id_salt("drawer_jobs_scroll").auto_shrink([false, false]).show(ui, |ui| {
                jobs_body(ui, docs, active, &mut goto);
            });
        }
        BottomTab::AllModels => {
            goto = all_models_body(ui, docs, active);
        }
    }

    (goto, close)
}

/// Slim single-row minimized bottom bar for Diagnostics & Console.
/// Shows expand button, unread error / message counts, Model Check status, and latest message snippet.
/// Returns `true` when the user clicks to expand the drawer (and updates `tab` accordingly).
pub(super) fn minimized_bar(
    ui: &mut egui::Ui,
    docs: &[Doc],
    active: usize,
    tab: &mut BottomTab,
    unseen_err: usize,
) -> bool {
    let dark = ui.visuals().dark_mode;
    let d = &docs[active];
    let nerr = d.issues.iter().filter(|i| i.error).count();
    let nwarn = d.issues.len() - nerr;
    let nmsg = d.messages.len();
    let nerr_msgs = d.messages.iter().filter(|m| m.0).count();
    let other_errors: usize = docs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != active)
        .map(|(_, doc)| doc.issues.iter().filter(|x| x.error).count() + doc.messages.iter().filter(|m| m.0).count())
        .sum();
    let mut expand = false;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        let msg_col = if unseen_err > 0 || nerr_msgs > 0 { theme::error(dark) } else { ui.visuals().text_color() };
        let msg_lbl = if unseen_err > 0 {
            format!("Messages ({nmsg} · {unseen_err} new error{})", if unseen_err == 1 { "" } else { "s" })
        } else if nmsg > 0 {
            format!("Messages ({nmsg})")
        } else {
            "Messages".to_string()
        };
        let mut msg_rt = RichText::new(msg_lbl).small().color(msg_col);
        if unseen_err > 0 {
            msg_rt = msg_rt.strong();
        }
        if ui
            .add(
                egui::Button::new((icons::atom_colored(ic::CHEVRON_UP, 11.0, msg_col), msg_rt))
                    .frame_when_inactive(false),
            )
            .on_hover_text("Expand Diagnostics & Console drawer (Run Log)")
            .clicked()
        {
            *tab = BottomTab::Messages;
            expand = true;
        }

        let chk_col = if nerr > 0 {
            theme::error(dark)
        } else if nwarn > 0 {
            theme::warn(dark)
        } else {
            ui.visuals().weak_text_color()
        };
        let chk_icon = if nerr > 0 {
            ic::ERROR
        } else if nwarn > 0 {
            ic::WARNING
        } else {
            ic::CHECK
        };
        let chk_lbl =
            if nerr == 0 && nwarn == 0 { "Model Check".to_string() } else { format!("{nerr} err, {nwarn} warn") };
        if ui
            .add(
                egui::Button::new((
                    icons::atom_colored(chk_icon, 12.0, chk_col),
                    RichText::new(chk_lbl).small().color(chk_col),
                ))
                .frame_when_inactive(false),
            )
            .on_hover_text("Expand Diagnostics & Console drawer (Model Check)")
            .clicked()
        {
            *tab = BottomTab::Checks;
            expand = true;
        }

        if docs.len() > 1 && other_errors > 0 {
            let err_col = theme::error(dark);
            if ui
                .add(
                    egui::Button::new(RichText::new(format!("Other tabs: {other_errors} err")).small().color(err_col))
                        .frame_when_inactive(false),
                )
                .on_hover_text("Expand All Models tab to inspect errors in other open models")
                .clicked()
            {
                *tab = BottomTab::AllModels;
                expand = true;
            }
        }

        if let Some((is_err, latest)) = d.messages.last() {
            ui.separator();
            let line = latest.lines().next().unwrap_or(latest.as_str()).trim();
            let snippet_col = if *is_err { theme::error(dark) } else { ui.visuals().weak_text_color() };
            let avail = (ui.available_width() - 26.0).max(0.0);
            if avail > 40.0 {
                ui.allocate_ui_with_layout(
                    egui::vec2(avail, 18.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        let resp = ui
                            .add(
                                egui::Label::new(RichText::new(line).small().color(snippet_col))
                                    .sense(egui::Sense::click())
                                    .truncate(),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(latest);
                        if resp.clicked() {
                            *tab = BottomTab::Messages;
                            expand = true;
                        }
                    },
                );
            }
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icons::tool_button(ui, ic::CHEVRON_UP, 12.0, "Expand Diagnostics & Console drawer").clicked() {
                expand = true;
            }
        });
    });

    expand
}

/// Renders the Jobs tab inside the bottom drawer (running and completed jobs across open models).
fn jobs_body(ui: &mut egui::Ui, docs: &mut [Doc], active: usize, goto: &mut Option<usize>) {
    let dark = ui.visuals().dark_mode;
    let mut any = false;
    egui::Grid::new("drawer_jobs_grid")
        .num_columns(5)
        .spacing(egui::vec2(14.0, 6.0))
        .min_col_width(80.0)
        .show(ui, |ui| {
            for h in ["Job", "Model", "Status / Progress", "Wall time", "Action"] {
                ui.label(theme::semibold(h).size(11.0).color(theme::ink_muted(dark)));
            }
            ui.end_row();
            for (i, d) in docs.iter_mut().enumerate() {
                let title = d.title();
                if d.running() {
                    any = true;
                    let kind = if d.opt_rx.is_some() {
                        "Optimization"
                    } else if d.mc_rx.is_some() {
                        "Monte Carlo"
                    } else {
                        d.project.study.kind.name()
                    };
                    ui.label(theme::medium(kind));
                    ui.label(&title);
                    if let Some(frac) = d.run_progress_fraction() {
                        ui.add(egui::ProgressBar::new(frac).desired_width(140.0).show_percentage());
                    } else {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("Running…");
                        });
                    }
                    ui.label(RichText::new("In progress").weak());
                    if ui.small_button("Stop").clicked() {
                        d.stop_run();
                    }
                    ui.end_row();
                }
                if d.rt_running() {
                    any = true;
                    ui.label(theme::medium("Live session"));
                    ui.label(&title);
                    ui.label(RichText::new("Active").color(theme::success(dark)));
                    ui.label(RichText::new("Real-time").weak());
                    if ui.small_button("Open").clicked() {
                        *goto = Some(i);
                        d.set_workspace(super::ribbon::Workspace::Live);
                    }
                    ui.end_row();
                }
                if !d.results.is_empty() {
                    any = true;
                    let ncases = d.results.len();
                    let wall: f64 = d.results.iter().map(|r| r.wall_time).sum();
                    let errs = d.results.iter().filter(|r| r.error.is_some()).count();
                    ui.label(theme::medium(format!("{} ({ncases} {})", d.project.study.kind.name(), if ncases == 1 { "case" } else { "cases" })));
                    ui.label(&title);
                    if errs > 0 {
                        ui.label(RichText::new(format!("{errs} failed")).color(theme::error(dark)));
                    } else {
                        ui.label(RichText::new("Finished").color(theme::success(dark)));
                    }
                    ui.label(RichText::new(format!("{wall:.2} s")).monospace().size(11.5));
                    if ui.small_button(if i == active { "Results" } else { "Switch" }).clicked() {
                        *goto = Some(i);
                        d.set_workspace(super::ribbon::Workspace::Results);
                    }
                    ui.end_row();
                }
            }
        });
    if !any {
        ui.add_space(6.0);
        ui.label(RichText::new("No active or completed jobs yet. Click Run (F5) to start.").weak());
    }
}

fn all_models_body(ui: &mut egui::Ui, docs: &mut [Doc], active: usize) -> Option<usize> {
    let dark = ui.visuals().dark_mode;
    let mut goto = None;
    let mut focus_target: Option<(usize, Option<u32>, Option<usize>)> = None;

    let mut order: Vec<usize> =
        (0..docs.len()).filter(|&i| !docs[i].messages.is_empty() || !docs[i].issues.is_empty()).collect();
    order.sort_by_key(|&i| docs[i].project.name.to_lowercase());
    let name_of =
        |d: &Doc| if d.project.name.trim().is_empty() { "Untitled".to_string() } else { d.project.name.clone() };

    let tab_id = egui::Id::unique("omp_global_msgs_tab");
    let mut sel: Option<u64> = ui.ctx().data(|m| m.get_temp::<Option<u64>>(tab_id)).flatten();
    if sel.is_some_and(|id| !order.iter().any(|&i| docs[i].id == id)) {
        sel = None;
    }

    // Per-model filter strip
    egui::ScrollArea::horizontal()
        .id_salt("global_msgs_tabs")
        .auto_shrink([false, true])
        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui
                    .selectable_label(sel.is_none(), RichText::new("All").strong())
                    .on_hover_text("Diagnostics and logs of every open model")
                    .clicked()
                {
                    sel = None;
                }
                for &i in &order {
                    let d = &docs[i];
                    let name = name_of(d);
                    let nerr = d.messages.iter().filter(|m| m.0).count() + d.issues.iter().filter(|x| x.error).count();
                    let style = |s: String| {
                        let mut t = RichText::new(s);
                        if nerr > 0 {
                            t = t.color(theme::error(dark));
                        }
                        if i == active {
                            t = t.strong();
                        }
                        t
                    };
                    let tip = format!(
                        "Messages and model check of '{name}'{}",
                        if nerr > 0 { format!(": {nerr} error(s)") } else { String::new() }
                    );
                    let label = (
                        style(name).atom_max_width(MAX_MSG_TAB_NAME_W),
                        style(format!("({})", d.messages.len() + d.issues.len())),
                    );
                    if ui.add(egui::Button::selectable(sel == Some(d.id), label).gap(3.0)).on_hover_text(tip).clicked()
                    {
                        sel = Some(d.id);
                    }
                }
            });
        });
    ui.ctx().data_mut(|m| m.insert_temp(tab_id, sel));
    ui.add_space(2.0);

    let sel_idx = sel.and_then(|id| docs.iter().position(|d| d.id == id));
    egui::ScrollArea::vertical().id_salt(("global_msgs", sel)).auto_shrink([false, false]).stick_to_bottom(true).show(
        ui,
        |ui| {
            let shown: Vec<usize> = match sel_idx {
                Some(i) => vec![i],
                None => order.clone(),
            };
            for i in shown {
                let d = &docs[i];
                let nerr = d.issues.iter().filter(|x| x.error).count();
                let nwarn = d.issues.len() - nerr;
                ui.horizontal_wrapped(|ui| {
                    if sel_idx.is_some() {
                        if i != active && ui.small_button("Switch to this model").clicked() {
                            goto = Some(i);
                        }
                    } else if ui
                        .selectable_label(i == active, RichText::new(name_of(d)).strong())
                        .on_hover_text("Switch to this model")
                        .clicked()
                    {
                        goto = Some(i);
                    }
                    if nerr + nwarn > 0 {
                        let col = if nerr > 0 { theme::error(dark) } else { theme::warn(dark) };
                        ui.label(RichText::new(format!("{nerr} error(s), {nwarn} warning(s)")).small().color(col));
                    }
                });
                // Clickable model check issues (work in both "All" and single-model tabs!)
                for x in &d.issues {
                    let col = if x.error { theme::error(dark) } else { theme::warn(dark) };
                    let icon = if x.error { ic::ERROR } else { ic::WARNING };
                    let r = ui
                        .selectable_label(
                            false,
                            (
                                icons::atom_colored(icon, 13.0, col),
                                RichText::new(x.text(&d.project)).small().color(col),
                            ),
                        )
                        .on_hover_text(
                            "Click to switch to this model, select component, open Properties, and center on map",
                        );
                    if r.clicked() {
                        focus_target = Some((i, x.comp, x.conn));
                    }
                }
                if !d.issues.is_empty() && !d.messages.is_empty() {
                    ui.add_space(2.0);
                }
                if d.messages.is_empty() && d.issues.is_empty() {
                    ui.label(RichText::new("No messages").weak());
                }
                for (err, m) in &d.messages {
                    if *err {
                        ui.add(egui::Label::new(RichText::new(m).color(theme::error(dark))).wrap());
                    } else {
                        ui.add(egui::Label::new(RichText::new(m).small()).wrap());
                    }
                }
                if sel_idx.is_none() {
                    ui.add_space(6.0);
                    ui.separator();
                }
            }
            if order.is_empty() {
                ui.label(RichText::new("No messages or model check issues in any open model.").weak());
            }
        },
    );

    if let Some((idx, comp, conn)) = focus_target {
        goto = Some(idx);
        focus_issue(&mut docs[idx], comp, conn);
    }
    goto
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
            p.text(
                r.center(),
                egui::Align2::CENTER_CENTER,
                "Drop to open a model or import geometry",
                egui::FontId::proportional(22.0),
                egui::Color32::WHITE,
            );
        }
        let dropped: Vec<std::path::PathBuf> =
            ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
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
                        d.messages.push((false, format!("Imported geometry '{}'", path.display())));
                        self.home = false;
                        d.set_workspace(super::ribbon::Workspace::Geometry);
                        d.geom_sub = super::ribbon::GeomSubView::Cad;
                        self.show_geom_editor = false;
                    }
                }
                // images dropped on an open assistant chat are attachments, not files to open
                _ if self.assistant.open => {}
                _ => {
                    let d = &mut self.docs[self.active];
                    d.messages.push((true, format!("Cannot open '{}': unsupported file type", path.display())));
                }
            }
        }
    }
}
