//! Home page: start a model, open recent files, jump to an open tab, pick an example.

use super::OmpApp;
use super::icons::{self, Icon, ui as ic};
use super::titlebar::paint_logo;
use eframe::egui::{self, RichText, Sense, vec2};
use std::path::PathBuf;

enum Go {
    New,
    Open,
    Library,
    Path(PathBuf),
    Example(usize),
    Tab(usize),
}

impl OmpApp {
    pub(super) fn home_page(&mut self, ui: &mut egui::Ui) {
        let mut go: Option<Go> = None;
        let demos = omp::demos::demos();
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                let w = ui.available_width().min(980.0);
                ui.horizontal_top(|ui| {
                    ui.add_space(((ui.available_width() - w) * 0.5).max(0.0));
                    ui.vertical(|ui| {
                        ui.set_width(w);
                        ui.add_space(28.0);
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(vec2(46.0, 46.0), Sense::hover());
                            paint_logo(ui.painter(), r);
                            ui.add_space(6.0);
                            ui.vertical(|ui| {
                                ui.label(RichText::new("OpenMultiPhysics").size(26.0).strong());
                                ui.label(RichText::new("Build, wire and simulate multiphysics systems").weak());
                            });
                        });
                        ui.add_space(20.0);
                        ui.horizontal_wrapped(|ui| {
                            let big = |i: Icon, t: &str| egui::Button::new((icons::atom_sized(i, 18.0), RichText::new(t).size(15.0))).min_size(vec2(190.0, 40.0));
                            if ui.add(big(ic::PLUS, "New model")).on_hover_text("An empty model in a new tab").clicked() {
                                go = Some(Go::New);
                            }
                            if ui.add(big(ic::FOLDER_OPEN, "Open model…")).on_hover_text("Open a .json model or an .ompr model with results").clicked() {
                                go = Some(Go::Open);
                            }
                            if ui.add(big(ic::LIBRARY, "Browse all examples")).clicked() {
                                go = Some(Go::Library);
                            }
                        });
                        ui.add_space(22.0);
                        ui.columns(2, |cols| {
                            let ui = &mut cols[0];
                            ui.label(RichText::new("Recent models").strong().size(16.0));
                            ui.add_space(4.0);
                            let recent: Vec<PathBuf> = self.recent.iter().filter(|p| p.exists()).cloned().collect();
                            if recent.is_empty() {
                                ui.label(RichText::new("No recent models yet: models you open or save show up here.").weak());
                            }
                            for p in recent {
                                let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                                let dir = p.parent().map(|d| d.display().to_string()).unwrap_or_default();
                                let r = ui.add(egui::Button::new(RichText::new(name).strong()).right_text(RichText::new(dir).small().weak()).frame_when_inactive(false).min_size(vec2(ui.available_width(), 26.0)));
                                if r.on_hover_text(p.display().to_string()).clicked() {
                                    go = Some(Go::Path(p));
                                }
                            }
                            let ui = &mut cols[1];
                            ui.label(RichText::new("Open tabs").strong().size(16.0));
                            ui.add_space(4.0);
                            for (i, d) in self.docs.iter().enumerate() {
                                let mut atoms = egui::Atoms::new(());
                                if d.running() {
                                    atoms.push_right(icons::atom(ic::BUSY));
                                } else if d.dirty_flag {
                                    atoms.push_right(icons::atom(ic::DOT));
                                }
                                atoms.push_right(d.title());
                                let r = ui.add(egui::Button::new(atoms).frame_when_inactive(false).min_size(vec2(ui.available_width(), 26.0)));
                                if r.clicked() {
                                    go = Some(Go::Tab(i));
                                }
                            }
                        });
                        ui.add_space(22.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Start from an example").strong().size(16.0));
                            if ui.small_button("See all").clicked() {
                                go = Some(Go::Library);
                            }
                        });
                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = vec2(8.0, 8.0);
                            for (i, d) in demos.iter().enumerate().take(18) {
                                let b = egui::Button::new(RichText::new(format!("[{}] {}", d.dim, d.name))).min_size(vec2(220.0, 34.0));
                                if ui.add(b).on_hover_text(d.topic).clicked() {
                                    go = Some(Go::Example(i));
                                }
                            }
                        });
                        ui.add_space(30.0);
                    });
                });
            });
        });
        match go {
            Some(Go::New) => self.new_tab(),
            Some(Go::Open) => self.open_dialog(),
            Some(Go::Library) => self.examples.open = true,
            Some(Go::Path(p)) => self.open_path(p),
            Some(Go::Example(i)) => self.open_example(i),
            Some(Go::Tab(i)) => self.activate(i),
            None => {}
        }
    }
}
