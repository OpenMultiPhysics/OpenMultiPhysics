//! Case setup view: parametric cases table, resizable table cell helpers, and model map expressions
//! overview. Uses clean bordered cards (`viewkit::card`), `panel_alt_fill` table headers, crisp
//! 1 px row dividers (`border_subtle`), and right-aligned monospace numbers with no zebra stripes.

use super::super::icons::{self, ui as ic};
use super::super::{theme, viewkit};
use super::expr_editor::{
    ExprCtx, expr_edit, num_edit_unit_w, open_expr_modal, show_attr_expr_modal, unit_edit, unit_edit_w, verdict_color,
    worst_verdict,
};
use super::opt_mc_setup::{mc_setup_ui, opt_setup_ui};
use eframe::egui::{self, Color32, CornerRadius, RichText, Stroke};
use omp::expr::{Severity, Verdict};
use omp::library;
use omp::model::{Project, Value};
use std::collections::BTreeMap;

/// Action emitted from the Cases / Optimization / Monte Carlo setup tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaseSetupAction {
    None,
    RunDoe,
    RunOptimization,
    RunMonteCarlo,
    SelectStudy,
    SelectOptimization,
    SelectMonteCarlo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CasesSubTab {
    Cases,
    Optimization,
    MonteCarlo,
}

#[allow(dead_code)]
pub fn case_setup(ui: &mut egui::Ui, project: &mut Project, new_param: &mut String) -> bool {
    case_setup_with_actions(ui, project, new_param, false, false, None, None).0
}

pub fn case_setup_with_actions(
    ui: &mut egui::Ui,
    project: &mut Project,
    new_param: &mut String,
    opt_running: bool,
    mc_running: bool,
    opt_progress: Option<(usize, usize, &str)>,
    mc_progress: Option<(usize, usize, &str)>,
) -> (bool, CaseSetupAction) {
    let dark = ui.visuals().dark_mode;
    let tab_id = egui::Id::unique("cases_subtab");
    let prev_subtab = ui.data(|d| d.get_temp::<CasesSubTab>(tab_id)).unwrap_or(CasesSubTab::Cases);
    let mut subtab = prev_subtab;

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.selectable_value(&mut subtab, CasesSubTab::Cases, "Cases");
        let n_opt = project.opt.as_ref().map(|o| o.vars.len()).unwrap_or(0);
        let opt_lbl = if n_opt > 0 { format!("Optimization ({n_opt})") } else { "Optimization".into() };
        ui.selectable_value(&mut subtab, CasesSubTab::Optimization, opt_lbl);
        let n_mc = project.mc.as_ref().map(|m| m.vars.len()).unwrap_or(0);
        let mc_lbl = if n_mc > 0 { format!("Monte Carlo ({n_mc})") } else { "Monte Carlo".into() };
        ui.selectable_value(&mut subtab, CasesSubTab::MonteCarlo, mc_lbl);
    });
    ui.data_mut(|d| d.insert_temp(tab_id, subtab));
    let r = ui.available_rect_before_wrap();
    ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
    ui.add_space(8.0);

    let (changed, mut action) = match subtab {
        CasesSubTab::Cases => (case_setup_cases_tab(ui, project, new_param), CaseSetupAction::None),
        CasesSubTab::Optimization => opt_setup_ui(ui, project, opt_running, mc_running, opt_progress),
        CasesSubTab::MonteCarlo => mc_setup_ui(ui, project, opt_running, mc_running, mc_progress),
    };
    if action == CaseSetupAction::None && subtab != prev_subtab {
        action = match subtab {
            CasesSubTab::Cases => CaseSetupAction::SelectStudy,
            CasesSubTab::Optimization => CaseSetupAction::SelectOptimization,
            CasesSubTab::MonteCarlo => CaseSetupAction::SelectMonteCarlo,
        };
    }
    (changed, action)
}

/// Loads persistent resizable column widths for a table, matching the current column count.
pub(super) fn load_col_widths(ui: &egui::Ui, id: egui::Id, defaults: &[f32], mins: &[f32]) -> Vec<f32> {
    let mut w = ui.data(|d| d.get_temp::<Vec<f32>>(id)).unwrap_or_default();
    if w.len() < defaults.len() {
        for &d in &defaults[w.len()..] {
            w.push(d);
        }
    } else if w.len() > defaults.len() {
        w.truncate(defaults.len());
    }
    for (wi, &m) in w.iter_mut().zip(mins.iter()) {
        *wi = wi.max(m);
    }
    w
}

/// Standard row height guaranteed tall enough for interactive text/combo/drag controls.
pub(super) fn table_row_h(ui: &egui::Ui, min_h: f32) -> f32 {
    min_h.max(theme::ctl_h() + 4.0).max(ui.spacing().interact_size.y + 4.0)
}

/// Renders one clipped fixed-width cell inside a resizable table row without clipping widgets vertically.
pub(super) fn table_cell(ui: &mut egui::Ui, width: f32, row_h: f32, add: impl FnOnce(&mut egui::Ui)) {
    let eff_h = table_row_h(ui, row_h);
    let (rect, _) = ui.allocate_exact_size(egui::Vec2::new(width, eff_h), egui::Sense::hover());
    let mut child =
        ui.new_child(egui::UiBuilder::new().max_rect(rect).layout(egui::Layout::left_to_right(egui::Align::Center)));
    child.set_clip_rect(rect.expand2(egui::vec2(0.0, 2.0)).intersect(ui.clip_rect()));
    add(&mut child);
}

/// Draggable column divider handle (double-click resets column to default width).
pub(super) fn col_resize_handle(
    ui: &mut egui::Ui,
    width: &mut f32,
    min_w: f32,
    default_w: f32,
    row_h: f32,
    is_header: bool,
) {
    let dark = ui.visuals().dark_mode;
    let eff_h = table_row_h(ui, row_h);
    let (rect, resp) = ui.allocate_exact_size(egui::Vec2::new(8.0, eff_h), egui::Sense::click_and_drag());
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if resp.dragged() {
        *width = (*width + resp.drag_delta().x).max(min_w);
    }
    if resp.double_clicked() {
        *width = default_w;
    }
    let active = resp.hovered() || resp.dragged();
    let col = if active {
        theme::accent(dark)
    } else if is_header {
        theme::border_default(dark)
    } else {
        theme::border_subtle(dark)
    };
    let x = rect.center().x;
    ui.painter().line_segment(
        [egui::Pos2::new(x, rect.top() + 2.0), egui::Pos2::new(x, rect.bottom() - 2.0)],
        Stroke::new(if active { 2.0 } else { 1.0 }, col),
    );
}

fn row_divider(ui: &mut egui::Ui, width: f32, col: Color32) {
    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(width, 1.0), egui::Sense::hover());
    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], Stroke::new(1.0, col));
}

fn case_setup_cases_tab(ui: &mut egui::Ui, project: &mut Project, new_param: &mut String) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let max_w = ui.available_width().min(1080.0);

    egui::ScrollArea::vertical()
        .id_salt("cases_page_vscroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.set_max_width(max_w);

            // Page header
            ui.horizontal_wrapped(|ui| {
                ui.label(theme::semibold("Cases").size(16.0).color(theme::ink_primary(dark)));
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "Each column is a case. Active cases run in parallel and overlay in results.",
                    )
                    .size(12.0)
                    .color(theme::ink_muted(dark)),
                );
            });
            ui.add_space(8.0);

            let ncase = project.cases.cases.len();
            let active_n = project.cases.cases.iter().filter(|c| c.active).count();
            let total_params = project.cases.params.len() + project.cases.choice_params.len();
            let choice_site_opts: BTreeMap<String, Vec<String>> = project
                .choice_param_sites()
                .into_iter()
                .map(|s| (s.param_name, s.options))
                .collect();
            let mut remove_case = None;
            let mut remove_param = None;
            let mut remove_choice_param = None;

            let card_sub = format!("{total_params} parameter(s) · {active_n}/{ncase} active case(s)");
            viewkit::card(ui, "Parametric sweep table", Some(&card_sub), |ui| {
                ui.label(
                    RichText::new(
                        "Reference parameters as [name] or math expressions (2*L + 5[mm], sqrt(k/m), sin(30[deg])) on any component attribute. Drag column borders to resize (double-click to reset).",
                    )
                    .small()
                    .color(theme::ink_muted(dark)),
                );
                ui.add_space(8.0);

                // Clean bordered table container (no zebra stripes, crisp 1 px row dividers)
                {
                    let mut defaults = vec![128.0, 92.0, 168.0];
                    let mut mins = vec![84.0, 64.0, 80.0];
                    for _ in 0..ncase {
                        defaults.push(124.0);
                        mins.push(86.0);
                    }
                    let widths_id = egui::Id::unique("cases_table_col_widths");
                    let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                    let row_h = table_row_h(ui, 26.0);
                    let header_bg = theme::panel_alt_fill(dark);
                    let hdr_border = theme::border_default(dark);
                    let row_rule = theme::border_subtle(dark);
                    let cs = &mut project.cases;

                    egui::Frame::new()
                        .fill(theme::panel_fill(dark))
                        .stroke(Stroke::new(1.0, hdr_border))
                        .corner_radius(theme::r_md())
                        .inner_margin(egui::Margin::same(0))
                        .show(ui, |ui| {
                            egui::ScrollArea::horizontal().id_salt("cases_table_scroll").show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 0.0;
                                let inner_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + 12.0;
                                let total_w = inner_w.max(ui.available_width());

                                // Header row
                                egui::Frame::new()
                                    .fill(header_bg)
                                    .corner_radius(CornerRadius {
                                        nw: theme::r_md(),
                                        ne: theme::r_md(),
                                        sw: 0,
                                        se: 0,
                                    })
                                    .inner_margin(egui::Margin::symmetric(6, 3))
                                    .show(ui, |ui| {
                                        ui.set_min_width(total_w);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 0.0;
                                            table_cell(ui, widths[0], row_h, |ui| {
                                                ui.label(
                                                    theme::medium("Parameter")
                                                        .size(11.5)
                                                        .color(theme::ink_secondary(dark)),
                                                );
                                            });
                                            col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, true);

                                            table_cell(ui, widths[1], row_h, |ui| {
                                                ui.label(
                                                    theme::medium("Unit / type")
                                                        .size(11.5)
                                                        .color(theme::ink_secondary(dark)),
                                                )
                                                .on_hover_text(
                                                    "Unit of a numeric parameter, or Choice for a dropdown parameter",
                                                );
                                            });
                                            col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, true);

                                            table_cell(ui, widths[2], row_h, |ui| {
                                                ui.label(
                                                    theme::medium("Description")
                                                        .size(11.5)
                                                        .color(theme::ink_secondary(dark)),
                                                );
                                            });
                                            col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, true);

                                            for (i, c) in cs.cases.iter_mut().enumerate() {
                                                let ci = 3 + i;
                                                let cw = widths[ci];
                                                table_cell(ui, cw, row_h, |ui| {
                                                    ui.spacing_mut().item_spacing.x = 3.0;
                                                    changed |= ui
                                                        .checkbox(&mut c.active, "")
                                                        .on_hover_text("Enable or disable this case")
                                                        .changed();
                                                    let btn_w = if ncase > 1 { 22.0 } else { 0.0 };
                                                    let te_w = (cw - 26.0 - btn_w).max(36.0);
                                                    changed |= ui
                                                        .add(egui::TextEdit::singleline(&mut c.name).desired_width(te_w))
                                                        .changed();
                                                    if ncase > 1
                                                        && ui.small_button("×").on_hover_text("Remove case").clicked()
                                                    {
                                                        remove_case = Some(i);
                                                    }
                                                });
                                                col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                            }
                                        });
                                    });

                                row_divider(ui, total_w, hdr_border);

                                if cs.params.is_empty() && cs.choice_params.is_empty() {
                                    egui::Frame::new()
                                        .fill(Color32::TRANSPARENT)
                                        .inner_margin(egui::Margin::symmetric(10, 12))
                                        .show(ui, |ui| {
                                            ui.set_min_width(total_w);
                                            ui.label(
                                                RichText::new(
                                                    "No parameters yet. Add a numeric or dropdown parameter below, or parameterize any attribute in the inspector.",
                                                )
                                                .small()
                                                .color(theme::ink_muted(dark)),
                                            );
                                        });
                                }

                                let total_rows = cs.params.len() + cs.choice_params.len();

                                // Numeric parameter rows
                                for (pi, p) in cs.params.iter_mut().enumerate() {
                                    egui::Frame::new()
                                        .fill(Color32::TRANSPARENT)
                                        .inner_margin(egui::Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.set_min_width(total_w);
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 0.0;
                                                let w0 = widths[0];
                                                table_cell(ui, w0, row_h, |ui| {
                                                    ui.spacing_mut().item_spacing.x = 3.0;
                                                    if ui.small_button("×").on_hover_text("Remove parameter").clicked() {
                                                        remove_param = Some(pi);
                                                    }
                                                    changed |= ui
                                                        .add(
                                                            egui::TextEdit::singleline(&mut p.name)
                                                                .desired_width((w0 - 26.0).max(36.0)),
                                                        )
                                                        .changed();
                                                });
                                                col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                                let w1 = widths[1];
                                                table_cell(ui, w1, row_h, |ui| {
                                                    changed |= unit_edit_w(ui, ("case_unit", pi), &mut p.unit, (w1 - 28.0).max(32.0));
                                                });
                                                col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                                let w2 = widths[2];
                                                table_cell(ui, w2, row_h, |ui| {
                                                    changed |= ui
                                                        .add(
                                                            egui::TextEdit::singleline(&mut p.description)
                                                                .desired_width((w2 - 6.0).max(36.0)),
                                                        )
                                                        .changed();
                                                });
                                                col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                                p.values.resize(ncase, p.values.last().copied().unwrap_or(0.0));
                                                for (i, v) in p.values.iter_mut().enumerate() {
                                                    let ci = 3 + i;
                                                    let cw = widths[ci];
                                                    table_cell(ui, cw, row_h, |ui| {
                                                        changed |= num_edit_unit_w(ui, v, &p.unit, cw);
                                                    });
                                                    col_resize_handle(
                                                        ui,
                                                        &mut widths[ci],
                                                        mins[ci],
                                                        defaults[ci],
                                                        row_h,
                                                        false,
                                                    );
                                                }
                                            });
                                        });
                                    if pi + 1 < total_rows {
                                        row_divider(ui, total_w, row_rule);
                                    }
                                }

                                let num_rows = cs.params.len();
                                // Dropdown (choice) parameter rows
                                for (cpi, cp) in cs.choice_params.iter_mut().enumerate() {
                                    let fallback_opts = choice_site_opts.get(&cp.name);
                                    egui::Frame::new()
                                        .fill(Color32::TRANSPARENT)
                                        .inner_margin(egui::Margin::symmetric(6, 2))
                                        .show(ui, |ui| {
                                            ui.set_min_width(total_w);
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 0.0;
                                                let w0 = widths[0];
                                                table_cell(ui, w0, row_h, |ui| {
                                                    ui.spacing_mut().item_spacing.x = 3.0;
                                                    if ui
                                                        .small_button("×")
                                                        .on_hover_text("Remove dropdown parameter")
                                                        .clicked()
                                                    {
                                                        remove_choice_param = Some(cpi);
                                                    }
                                                    changed |= ui
                                                        .add(
                                                            egui::TextEdit::singleline(&mut cp.name)
                                                                .desired_width((w0 - 26.0).max(36.0)),
                                                        )
                                                        .changed();
                                                });
                                                col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                                let w1 = widths[1];
                                                table_cell(ui, w1, row_h, |ui| {
                                                    ui.spacing_mut().item_spacing.x = 4.0;
                                                    ui.label(RichText::new("Choice").small().color(theme::ink_muted(dark)))
                                                        .on_hover_text(if cp.options.is_empty() {
                                                            "Dropdown choice parameter".to_string()
                                                        } else {
                                                            format!("Options: {}", cp.options.join(", "))
                                                        });
                                                    ui.menu_button(icons::atom_sized(ic::EDIT, 12.0), |ui| {
                                                        ui.label(RichText::new("Options (one per line):").small().strong());
                                                        let mut text = cp.options.join("\n");
                                                        if ui
                                                            .add(
                                                                egui::TextEdit::multiline(&mut text)
                                                                    .desired_rows(5)
                                                                    .desired_width(220.0),
                                                            )
                                                            .changed()
                                                        {
                                                            cp.options = text
                                                                .lines()
                                                                .map(|l| l.trim().to_string())
                                                                .filter(|l| !l.is_empty())
                                                                .collect();
                                                            changed = true;
                                                        }
                                                        if let Some(mopts) = fallback_opts
                                                            && ui.button("Sync options from component").clicked()
                                                        {
                                                            cp.options = mopts.clone();
                                                            changed = true;
                                                            ui.close();
                                                        }
                                                    })
                                                    .response
                                                    .on_hover_text("Edit dropdown options");
                                                });
                                                col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                                let w2 = widths[2];
                                                table_cell(ui, w2, row_h, |ui| {
                                                    changed |= ui
                                                        .add(
                                                            egui::TextEdit::singleline(&mut cp.description)
                                                                .desired_width((w2 - 6.0).max(36.0)),
                                                        )
                                                        .changed();
                                                });
                                                col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                                let eff_opts: &[String] = if !cp.options.is_empty() {
                                                    &cp.options
                                                } else if let Some(mopts) = fallback_opts {
                                                    mopts
                                                } else {
                                                    &[]
                                                };
                                                let default_val = cp
                                                    .values
                                                    .last()
                                                    .cloned()
                                                    .or_else(|| eff_opts.first().cloned())
                                                    .unwrap_or_default();
                                                cp.values.resize(ncase, default_val);
                                                for (i, v) in cp.values.iter_mut().enumerate() {
                                                    let ci = 3 + i;
                                                    let cw = widths[ci];
                                                    table_cell(ui, cw, row_h, |ui| {
                                                        if eff_opts.is_empty() {
                                                            changed |= ui
                                                                .add(
                                                                    egui::TextEdit::singleline(v)
                                                                        .desired_width((cw - 6.0).max(48.0)),
                                                                )
                                                                .changed();
                                                        } else {
                                                            egui::ComboBox::from_id_salt(("case_choice_val", cpi, i))
                                                                .selected_text(v.as_str())
                                                                .width((cw - 8.0).max(52.0))
                                                                .show_ui(ui, |ui| {
                                                                    for o in eff_opts {
                                                                        if ui.selectable_label(v == o, o).clicked() {
                                                                            *v = o.clone();
                                                                            changed = true;
                                                                        }
                                                                    }
                                                                });
                                                        }
                                                    });
                                                    col_resize_handle(
                                                        ui,
                                                        &mut widths[ci],
                                                        mins[ci],
                                                        defaults[ci],
                                                        row_h,
                                                        false,
                                                    );
                                                }
                                            });
                                        });
                                    if num_rows + cpi + 1 < total_rows {
                                        row_divider(ui, total_w, row_rule);
                                    }
                                }
                            });
                        });
                    ui.data_mut(|d| d.insert_temp(widths_id, widths));
                }

                if let Some(i) = remove_case {
                    project.cases.remove_case(i);
                    changed = true;
                }
                if let Some(i) = remove_param {
                    project.cases.params.remove(i);
                    changed = true;
                }
                if let Some(i) = remove_choice_param {
                    project.cases.choice_params.remove(i);
                    changed = true;
                }

                // Footer action bars inside card
                ui.add_space(10.0);
                let r = ui.available_rect_before_wrap();
                ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
                ui.add_space(8.0);

                let unit_id = egui::Id::unique("case_new_param_unit");
                let mut new_unit: String = ui.data_mut(|d| d.get_temp::<String>(unit_id)).unwrap_or_default();
                ui.horizontal_wrapped(|ui| {
                    if ui.button("+ Add case").clicked() {
                        project.cases.add_case();
                        changed = true;
                    }
                    ui.separator();
                    ui.add(egui::TextEdit::singleline(new_param).hint_text("parameter name").desired_width(120.0));
                    unit_edit(ui, "case_new_unit", &mut new_unit);
                    if ui.button("+ Add parameter").clicked() && !new_param.trim().is_empty() {
                        project.cases.add_param(new_param.trim(), 0.0);
                        if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == new_param.trim()) {
                            p.unit = new_unit.trim().to_string();
                        }
                        new_param.clear();
                        changed = true;
                    }
                });
                ui.data_mut(|d| d.insert_temp(unit_id, new_unit));

                let choice_name_id = egui::Id::unique("case_new_choice_name");
                let choice_opts_id = egui::Id::unique("case_new_choice_opts");
                let mut new_choice_name: String =
                    ui.data_mut(|d| d.get_temp::<String>(choice_name_id)).unwrap_or_default();
                let mut new_choice_opts: String =
                    ui.data_mut(|d| d.get_temp::<String>(choice_opts_id)).unwrap_or_default();
                let mut bind_comp_choice: Option<(u32, String, String, Vec<String>, String)> = None;
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.menu_button("+ Add dropdown from component", |ui| {
                        let mut any = false;
                        egui::ScrollArea::vertical().max_height(280.0).show(ui, |ui| {
                            for comp in &project.components {
                                let Some(def) = library::def(&comp.kind) else { continue };
                                let dropdowns: Vec<&library::ParamDef> = def
                                    .params
                                    .iter()
                                    .filter(|p| {
                                        p.kind.is_choice()
                                            && p.visible_in_cases(comp, Some(project.study.kind), Some(&project.cases))
                                    })
                                    .collect();
                                if dropdowns.is_empty() {
                                    continue;
                                }
                                any = true;
                                ui.label(RichText::new(&comp.name).small().strong());
                                for pd in dropdowns {
                                    let opts: Vec<String> = pd
                                        .kind
                                        .choice_options()
                                        .unwrap_or_default()
                                        .into_iter()
                                        .map(|s| s.to_string())
                                        .collect();
                                    let cur = match comp.params.get(pd.key) {
                                        Some(Value::Choice(s)) | Some(Value::Text(s)) => s.clone(),
                                        Some(Value::Param(p)) => format!("[{p}]"),
                                        _ => pd.default.display(),
                                    };
                                    let already = matches!(comp.params.get(pd.key), Some(Value::Param(_)));
                                    let lbl = if already {
                                        format!("  {} = {} (parameterized)", pd.label, cur)
                                    } else {
                                        format!("  {} ({})", pd.label, cur)
                                    };
                                    if ui.button(lbl).clicked() {
                                        let base = format!(
                                            "{}_{}",
                                            comp.name.to_lowercase().replace(|c: char| !c.is_alphanumeric(), "_"),
                                            pd.key
                                        );
                                        let mut pname = base.clone();
                                        let mut suffix = 2usize;
                                        while project.cases.has_param(&pname) {
                                            pname = format!("{base}_{suffix}");
                                            suffix += 1;
                                        }
                                        let init = if already {
                                            opts.first().cloned().unwrap_or_default()
                                        } else {
                                            cur.clone()
                                        };
                                        bind_comp_choice = Some((comp.id, pd.key.to_string(), pname, opts, init));
                                        ui.close();
                                    }
                                }
                            }
                            if !any {
                                ui.label(
                                    RichText::new("No components with dropdown options on the map")
                                        .small()
                                        .color(theme::ink_muted(dark)),
                                );
                            }
                        });
                    })
                    .response
                    .on_hover_text(
                        "Create a dropdown parameter from any component's dropdown attribute and bind it",
                    );
                    ui.separator();
                    ui.add(
                        egui::TextEdit::singleline(&mut new_choice_name)
                            .hint_text("dropdown name")
                            .desired_width(110.0),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut new_choice_opts)
                            .hint_text("options: A, B, C")
                            .desired_width(160.0),
                    );
                    if ui.button("+ Add dropdown").clicked() && !new_choice_name.trim().is_empty() {
                        let opts: Vec<String> = new_choice_opts
                            .split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect();
                        let init = opts.first().cloned().unwrap_or_default();
                        project.cases.add_choice_param(new_choice_name.trim(), opts, &init);
                        new_choice_name.clear();
                        new_choice_opts.clear();
                        changed = true;
                    }
                });
                if let Some((cid, key, pname, opts, init)) = bind_comp_choice {
                    project.cases.add_choice_param(&pname, opts, &init);
                    if let Some(c) = project.comp_mut(cid) {
                        c.params.insert(key, Value::Param(pname));
                    }
                    changed = true;
                }
                ui.data_mut(|d| {
                    d.insert_temp(choice_name_id, new_choice_name);
                    d.insert_temp(choice_opts_id, new_choice_opts);
                });
            });

            // Missing referenced parameters callout card
            let refs = project.referenced_params();
            let missing: Vec<String> = refs.iter().filter(|r| !project.cases.has_param(r)).cloned().collect();
            if !missing.is_empty() {
                ui.add_space(10.0);
                egui::Frame::new()
                    .fill(theme::ctx_expr_bg(dark))
                    .stroke(Stroke::new(1.0, theme::ctx_expr(dark).gamma_multiply(0.6)))
                    .corner_radius(theme::r_md())
                    .inner_margin(egui::Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Referenced on the map but not defined: {}",
                                    missing.iter().map(|s| format!("[{s}]")).collect::<Vec<_>>().join(", ")
                                ))
                                .color(theme::ctx_expr(dark)),
                            );
                            if ui.small_button("Define missing").clicked() {
                                let sites = project.expr_sites();
                                let csites = project.choice_param_sites();
                                for m in missing {
                                    if let Some(cs) = csites.iter().find(|s| s.param_name == m) {
                                        project.cases.add_choice_param(&m, cs.options.clone(), &cs.default_val);
                                    } else {
                                        let unit = sites
                                            .iter()
                                            .find(|s| s.text.trim() == m)
                                            .map(|s| s.unit.clone())
                                            .filter(|u| !u.is_empty() && omp::units::parse_unit(u).is_ok())
                                            .unwrap_or_default();
                                        project.cases.add_param(&m, 0.0);
                                        if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == m) {
                                            p.unit = unit;
                                        }
                                    }
                                }
                                changed = true;
                            }
                        });
                    });
            }

            changed |= expression_overview(ui, project, "cases", true);
        });
    changed
}

/// The expressions on the model map with their unit check, for the first active case: where each is
/// used, an inline syntax-highlighted editor, its unit, and what it evaluates to / what is wrong
/// with it. Returns `true` when any expression was modified.
pub(super) fn expression_overview(ui: &mut egui::Ui, project: &mut Project, salt: &str, default_open: bool) -> bool {
    let sites = project.expr_sites();
    if sites.is_empty() {
        return false;
    }
    let cases = project.cases.clone();
    let ex = ExprCtx::new(&cases);
    let dark = ui.visuals().dark_mode;
    let mut changed = false;

    ui.add_space(10.0);
    let sub = format!("{} expression(s) evaluated on active case", sites.len());
    viewkit::card(ui, "Expressions on the model map", Some(&sub), |ui| {
        egui::CollapsingHeader::new(theme::medium("Show expression table").size(12.0))
            .id_salt((salt, "case_expr_overview"))
            .default_open(default_open)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    for v in [Verdict::Ok, Verdict::Unchecked, Verdict::Unknown, Verdict::Mismatch, Verdict::Syntax] {
                        ui.label(
                            RichText::new(match v {
                                Verdict::Ok => "Valid, units consistent",
                                Verdict::Unchecked => "Valid, units not checked",
                                Verdict::Unknown => "Unknown parameter",
                                Verdict::Mismatch => "Unit mismatch",
                                _ => "Syntax error",
                            })
                            .small()
                            .color(verdict_color(dark, v)),
                        );
                    }
                });
                ui.add_space(6.0);

                let defaults = [190.0, 240.0, 72.0, 280.0];
                let mins = [100.0, 120.0, 48.0, 120.0];
                let widths_id = egui::Id::unique((salt, "case_expr_col_widths"));
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = table_row_h(ui, 26.0);
                let header_bg = theme::panel_alt_fill(dark);
                let hdr_border = theme::border_default(dark);
                let row_rule = theme::border_subtle(dark);
                let inner_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + 12.0;

                egui::Frame::new()
                    .fill(theme::panel_fill(dark))
                    .stroke(Stroke::new(1.0, hdr_border))
                    .corner_radius(theme::r_md())
                    .inner_margin(egui::Margin::same(0))
                    .show(ui, |ui| {
                        egui::ScrollArea::horizontal().id_salt((salt, "case_expr_scroll")).show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 0.0;
                            let total_w = inner_w.max(ui.available_width());

                            // Header row
                            egui::Frame::new()
                                .fill(header_bg)
                                .corner_radius(CornerRadius {
                                    nw: theme::r_md(),
                                    ne: theme::r_md(),
                                    sw: 0,
                                    se: 0,
                                })
                                .inner_margin(egui::Margin::symmetric(6, 3))
                                .show(ui, |ui| {
                                    ui.set_min_width(total_w);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 0.0;
                                        for (ci, title) in ["Attribute", "Expression", "Unit", "Evaluation"].iter().enumerate() {
                                            table_cell(ui, widths[ci], row_h, |ui| {
                                                ui.label(
                                                    theme::medium(*title)
                                                        .size(11.5)
                                                        .color(theme::ink_secondary(dark)),
                                                );
                                            });
                                            col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                        }
                                    });
                                });

                            row_divider(ui, total_w, hdr_border);

                            // Expression rows (no zebra stripes, 1 px border_subtle dividers)
                            let n_sites = sites.len();
                            for (row_i, site) in sites.iter().enumerate() {
                                let mut text = site.text.clone();
                                let mut row_edited = false;
                                let what = match &site.field {
                                    Some(f) => format!("{} / {} ({f})", site.comp_name, site.key),
                                    None => format!("{} / {}", site.comp_name, site.key),
                                };
                                let modal_key = format!("overview_{salt}_{}_{}_{:?}", site.comp, site.key, site.field);

                                egui::Frame::new()
                                    .fill(Color32::TRANSPARENT)
                                    .inner_margin(egui::Margin::symmetric(6, 2))
                                    .show(ui, |ui| {
                                        ui.set_min_width(total_w);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 0.0;
                                            let w0 = widths[0];
                                            table_cell(ui, w0, row_h, |ui| {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&what).color(theme::ink_primary(dark)),
                                                    )
                                                    .truncate(),
                                                )
                                                .on_hover_text(&what);
                                            });
                                            col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                            let w1 = widths[1];
                                            table_cell(ui, w1, row_h, |ui| {
                                                ui.push_id(("case_expr_edit", site.comp, &site.key, &site.field), |ui| {
                                                    if expr_edit(
                                                        ui,
                                                        &mut text,
                                                        &ex,
                                                        &site.unit,
                                                        (w1 - 36.0).max(60.0),
                                                        "expression",
                                                    ) {
                                                        row_edited = true;
                                                    }
                                                    if ui.small_button("…").on_hover_text("Open expression editor").clicked()
                                                    {
                                                        open_expr_modal(ui.ctx(), modal_key.clone());
                                                    }
                                                });
                                            });
                                            col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                            let checks = ex.cases.check_attr(&text, ex.case, &site.unit);
                                            let worst = worst_verdict(&checks);

                                            let w2 = widths[2];
                                            table_cell(ui, w2, row_h, |ui| {
                                                ui.label(
                                                    RichText::new(&site.unit).monospace().small().color(theme::ink_muted(dark)),
                                                );
                                            });
                                            col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                            let msg = checks
                                                .iter()
                                                .filter(|c| c.severity() != Severity::None || c.verdict == Verdict::Ok)
                                                .map(|c| c.message.clone())
                                                .collect::<Vec<_>>()
                                                .join("  |  ");
                                            let msg = if msg.is_empty() {
                                                checks
                                                    .iter()
                                                    .map(|c| c.message.clone())
                                                    .collect::<Vec<_>>()
                                                    .join("  |  ")
                                            } else {
                                                msg
                                            };
                                            let w3 = widths[3];
                                            table_cell(ui, w3, row_h, |ui| {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(&msg)
                                                            .monospace()
                                                            .small()
                                                            .color(verdict_color(dark, worst)),
                                                    )
                                                    .truncate(),
                                                )
                                                .on_hover_text(&msg);
                                            });
                                            col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);
                                        });
                                    });

                                if row_i + 1 < n_sites {
                                    row_divider(ui, total_w, row_rule);
                                }

                                let is_vec_expr = text.contains(';');
                                if show_attr_expr_modal(ui.ctx(), &modal_key, &what, &mut text, &ex, &site.unit, is_vec_expr)
                                {
                                    row_edited = true;
                                }

                                if row_edited {
                                    if let Some(comp) = project.components.iter_mut().find(|c| c.id == site.comp) {
                                        match &site.field {
                                            None => {
                                                if let Some(Value::Param(t)) = comp.params.get_mut(&site.key) {
                                                    *t = text;
                                                    changed = true;
                                                }
                                            }
                                            Some(field) => {
                                                let variant = match comp.params.get(&site.key) {
                                                    Some(Value::Func(f)) => Some(f.variant_key()),
                                                    _ => None,
                                                };
                                                if let Some(v) = variant {
                                                    let fn_key = format!("{}.{}.{}", site.key, v, field);
                                                    if let Some(t) = comp.fn_exprs.get_mut(&fn_key) {
                                                        *t = text;
                                                        changed = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    });
                ui.data_mut(|d| d.insert_temp(widths_id, widths));
            });
    });
    changed
}
