//! Curves tab of the results view: x–y curves over an arbitrary axis (property sweeps of the chemistry
//! studies), grouped in one plot per (x quantity, unit), cases overlaid, with logarithmic axes per plot.

use eframe::egui::{self, Color32, RichText};
use super::viewkit::{self, Hover, UnitSel};
use egui_plot::{LineStyle, Points};
use omp::run::{CaseResult, Curve};
use std::collections::{BTreeSet, HashMap};

const PAL: [Color32; 8] = [
    Color32::from_rgb(86, 156, 236),
    Color32::from_rgb(236, 128, 72),
    Color32::from_rgb(110, 200, 110),
    Color32::from_rgb(214, 100, 200),
    Color32::from_rgb(230, 200, 70),
    Color32::from_rgb(80, 200, 200),
    Color32::from_rgb(210, 80, 90),
    Color32::from_rgb(160, 160, 240),
];

#[derive(Default)]
pub struct CurveView {
    /// plotted curves: (component, name)
    pub sel: BTreeSet<(String, String)>,
    pub filter: String,
    /// logarithmic axes per plot "x name|unit": (x, y); initialized from the hints of the curves
    log: HashMap<String, (bool, bool)>,
}

pub fn has_curves(results: &[CaseResult]) -> bool {
    results.iter().any(|r| !r.curves.is_empty())
}

fn key(c: &Curve) -> (String, String) {
    (c.comp.clone(), c.name.clone())
}

fn log_label(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 { format!("1e{}", v.round() as i32) } else { format!("{:.2e}", 10f64.powf(v)) }
}

impl CurveView {
    /// Called when a new set of results arrives: keeps the selection that is still there, otherwise selects the curves.
    pub fn reset(&mut self, results: &[CaseResult]) {
        self.sel.retain(|k| results.iter().any(|r| r.curves.iter().any(|c| &key(c) == k)));
        if self.sel.is_empty() {
            let mut seen = BTreeSet::new();
            for c in results.iter().flat_map(|r| r.curves.iter()) {
                if seen.insert(key(c)) && seen.len() <= 12 {
                    self.sel.insert(key(c));
                }
            }
        }
    }

    /// Curves of all cases grouped by component, with check boxes choosing the plotted ones.
    pub fn tree(&mut self, ui: &mut egui::Ui, results: &[CaseResult]) {
        let mut all: Vec<(&str, &str, &str)> = vec![];
        for c in results.iter().flat_map(|r| r.curves.iter()) {
            if !all.iter().any(|a| a.0 == c.comp && a.1 == c.name) {
                all.push((&c.comp, &c.name, &c.unit));
            }
        }
        let f = self.filter.to_lowercase();
        let hit = |a: &(&str, &str, &str)| f.is_empty() || a.0.to_lowercase().contains(&f) || a.1.to_lowercase().contains(&f);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Curves").strong());
            if ui.small_button("all").on_hover_text("Select every curve matching the filter").clicked() {
                self.sel.extend(all.iter().filter(|a| hit(a)).map(|a| (a.0.to_string(), a.1.to_string())));
            }
            if ui.small_button("clear").clicked() {
                self.sel.clear();
            }
        });
        ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("filter…"));
        let mut comps: Vec<&str> = vec![];
        for a in &all {
            if !comps.contains(&a.0) {
                comps.push(a.0);
            }
        }
        egui::ScrollArea::vertical().id_salt("curve_tree").show(ui, |ui| {
            for c in comps {
                let items: Vec<_> = all.iter().filter(|a| a.0 == c && hit(a)).collect();
                if items.is_empty() {
                    continue;
                }
                let nsel = items.iter().filter(|a| self.sel.contains(&(a.0.to_string(), a.1.to_string()))).count();
                let title = if nsel > 0 { format!("{c}  ({nsel})") } else { c.to_string() };
                egui::CollapsingHeader::new(title).id_salt(format!("curve_{c}")).default_open(true).show(ui, |ui| {
                    for a in items {
                        let k = (a.0.to_string(), a.1.to_string());
                        let mut on = self.sel.contains(&k);
                        if ui.checkbox(&mut on, format!("{} [{}]", a.1, a.2)).changed() {
                            if on {
                                self.sel.insert(k);
                            } else {
                                self.sel.remove(&k);
                            }
                        }
                    }
                });
            }
        });
    }

    pub fn show(&mut self, ui: &mut egui::Ui, results: &[CaseResult], case_on: &[bool]) {
        let on = |c: &Curve| self.sel.contains(&key(c));
        if !results.iter().flat_map(|r| r.curves.iter()).any(on) {
            ui.label(RichText::new("Select curves in the tree on the left.").weak());
            return;
        }
        // plots: (x name, x unit, unit) in order of appearance
        let mut groups: Vec<(String, String, String)> = vec![];
        for c in results.iter().flat_map(|r| r.curves.iter()).filter(|c| on(c)) {
            let g = (c.x_name.clone(), c.x_unit.clone(), c.unit.clone());
            if !groups.contains(&g) {
                groups.push(g);
            }
        }
        // default log axes from the hints of the curves in a plot
        for g in &groups {
            let k = format!("{}|{}", g.0, g.2);
            self.log.entry(k).or_insert_with(|| {
                let cs: Vec<&Curve> = results.iter().flat_map(|r| r.curves.iter()).filter(|c| c.x_name == g.0 && c.unit == g.2 && on(c)).collect();
                (cs.iter().any(|c| c.log_x), cs.iter().any(|c| c.log_y))
            });
        }
        let ncases = case_on.iter().filter(|b| **b).count();
        let ctx = ui.ctx().clone();
        let h = ((ui.available_height() - 40.0 * groups.len() as f32) / groups.len().max(1) as f32).max(170.0);
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (xn, xu, unit) in &groups {
                let gk = format!("{xn}|{unit}");
                // units shown on the axes (click the axis chip to change; "-" = dimensionless)
                let (xnat, ynat) = (if xu == "-" { "" } else { xu.as_str() }, if unit == "-" { "" } else { unit.as_str() });
                let (xs, ys) = (UnitSel::get(&ctx, xnat), UnitSel::get(&ctx, ynat));
                let (mut lx, mut ly) = self.log.get(&gk).copied().unwrap_or((false, false));
                ui.horizontal(|ui| {
                    ui.label(RichText::new(if unit == "-" { "dimensionless".to_string() } else { ys.shown.clone() }).strong());
                    ui.checkbox(&mut lx, "log x");
                    ui.checkbox(&mut ly, "log y");
                });
                self.log.insert(gk.clone(), (lx, ly));
                let mut plot = viewkit::with_legend(ui, viewkit::plot(("curve", &gk, xu, &xs.shown, &ys.shown, lx, ly)).height(h));
                let spacer = |i: egui_plot::GridInput| if i.bounds.1 - i.bounds.0 < 3.0 { [0.1, 0.5, 1.0] } else { [1.0, 2.0, 10.0] };
                if lx {
                    plot = plot.x_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).x_axis_formatter(|m, _| log_label(m.value));
                }
                if ly {
                    plot = plot.y_grid_spacer(egui_plot::uniform_grid_spacer(spacer)).y_axis_formatter(|m, _| log_label(m.value));
                }
                let resp = plot.show(ui, |pu| {
                    let mut hv = Hover::begin_scaled(pu, None, [!lx, !ly]);
                    let mut si = 0;
                    let mut seen: Vec<(String, String)> = vec![];
                    for (ci, r) in results.iter().enumerate() {
                        if !case_on.get(ci).copied().unwrap_or(true) {
                            continue;
                        }
                        for c in r.curves.iter().filter(|c| &c.x_name == xn && &c.unit == unit && on(c)) {
                            let k = key(c);
                            if !seen.contains(&k) {
                                seen.push(k.clone());
                            }
                            let idx = seen.iter().position(|s| *s == k).unwrap_or(0);
                            let tx = |v: f64| if lx { v.log10() } else { v };
                            let ty = |v: f64| if ly { v.log10() } else { v };
                            let pts: Vec<[f64; 2]> = c.x.iter().zip(&c.y).filter(|(x, y)| x.is_finite() && y.is_finite() && (!lx || **x > 0.0) && (!ly || **y > 0.0)).map(|(x, y)| [tx(xs.v(*x)), ty(ys.v(*y))]).collect();
                            let label = if ncases > 1 { format!("{}: {} — {}", c.comp, c.name, r.case_name) } else { format!("{}: {}", c.comp, c.name) };
                            let col = if ncases > 1 { PAL[ci % PAL.len()] } else { PAL[idx % PAL.len()] };
                            if pts.len() == 1 {
                                pu.points(Points::new(label, pts).radius(4.0).color(col));
                            } else {
                                let style = if ncases > 1 {
                                    match idx % 3 {
                                        0 => LineStyle::Solid,
                                        1 => LineStyle::dashed_dense(),
                                        _ => LineStyle::dotted_dense(),
                                    }
                                } else {
                                    LineStyle::Solid
                                };
                                hv.line(pu, label, col, 2.0, style, &ys.shown, pts);
                            }
                            si += 1;
                        }
                    }
                    let _ = si;
                    hv
                });
                let (ux, uy) = (lx, ly);
                resp.inner.paint_with(ui, &resp.transform, xn, &xs.shown, &move |x| if ux { 10f64.powf(x) } else { x }, &move |y| if uy { 10f64.powf(y) } else { y });
                let (xname, yname) = (if lx { format!("{xn} (log scale)") } else { xn.clone() }, if ly { "log scale".to_string() } else { String::new() });
                viewkit::axis_chips(ui, &resp.response, &resp.transform, Some((xname.as_str(), xnat)), Some((yname.as_str(), ynat)));
                ui.add_space(10.0);
            }
        });
    }
}
