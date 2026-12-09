//! Home page: a sidebar (back to the model, Start / Recent / Examples, file actions) and three
//! pages: Start (new / open, the latest models, featured examples), Recent (every recent model)
//! and Examples (the example library: physics and problem type filters, list and details).

use super::icons::{self, Icon, ui as ic};
use super::titlebar::paint_logo;
use super::{ExampleBrowser, OmpApp, draw_sketch, spawn_thumbs, theme};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Margin, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Page of the home view.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum HomeTab {
    #[default]
    Start,
    Recent,
    Examples,
}

/// Examples shown on the Start page (in this order, those that exist).
pub(super) const FEATURED: &[&str] = &["slider_crank", "cfd_drone", "gas_engine_v8_ecu", "hmmwv", "el_pmsm_servo_arm", "cfd_cylinder_2d", "ref_ecompressor_ac", "nami_scooter", "csg_bracket", "gas_turbojet"];

/// Recent models listed on the Start page.
const START_RECENT: usize = 5;

/// Thumbnail aspect ratio (width / height) of the rendered example previews.
const THUMB_ASPECT: f32 = 1.6;

#[derive(Clone)]
enum Go {
    Back,
    Tab(HomeTab),
    New,
    Open,
    Save,
    SaveAs,
    Manual,
    Assistant,
    Path(PathBuf),
    Forget(PathBuf),
    ForgetMissing,
    Example(usize),
}

impl OmpApp {
    /// Shows the home page on `tab`.
    pub(super) fn show_home(&mut self, tab: HomeTab) {
        self.home = true;
        self.home_tab = tab;
    }

    pub(super) fn home_page(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let mut go: Option<Go> = None;
        let dark = ui.visuals().dark_mode;
        if self.home_tab != HomeTab::Recent {
            self.poll_thumbs(&ctx);
        }
        egui::Panel::left("home_nav")
            .exact_size(236.0)
            .resizable(false)
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(theme::sidebar_fill(dark)).inner_margin(Margin { left: 12, right: 12, top: 14, bottom: 12 }))
            .show(ui, |ui| self.home_sidebar(ui, &mut go));
        egui::CentralPanel::default().frame(egui::Frame::central_panel(ui.style()).inner_margin(Margin { left: 36, right: 28, top: 26, bottom: 0 })).show(ui, |ui| match self.home_tab {
            HomeTab::Start => {
                egui::ScrollArea::vertical().id_salt("home_start").auto_shrink([false, false]).show(ui, |ui| self.start_page(ui, &mut go));
            }
            HomeTab::Recent => {
                egui::ScrollArea::vertical().id_salt("home_recent").auto_shrink([false, false]).show(ui, |ui| self.recent_page(ui, &mut go));
            }
            HomeTab::Examples => {
                if let Some(i) = self.examples_page(ui) {
                    go = Some(Go::Example(i));
                }
            }
        });
        match go {
            Some(Go::Back) => self.home = false,
            Some(Go::Tab(t)) => self.home_tab = t,
            Some(Go::New) => self.new_tab(),
            Some(Go::Open) => self.open_dialog(),
            Some(Go::Save) => self.save_active(false, false),
            Some(Go::SaveAs) => self.save_active(true, false),
            Some(Go::Manual) => self.manual = Some((0, None)),
            Some(Go::Assistant) => self.assistant.open = true,
            Some(Go::Path(p)) => self.open_path(p),
            Some(Go::Forget(p)) => self.remove_recent(&p),
            Some(Go::ForgetMissing) => {
                self.recent.retain(|p| p.exists());
                self.save_recent();
            }
            Some(Go::Example(i)) => self.open_example(i),
            None => {}
        }
    }

    /// Starts the background thumbnail renderer (once) and takes the thumbnails it has finished.
    fn poll_thumbs(&mut self, ctx: &egui::Context) {
        let n = omp::demos::demos().len();
        if self.examples.thumb_rx.is_none() && self.examples.thumbs.len() < n {
            self.examples.thumb_rx = Some(spawn_thumbs(ctx.style_of(ctx.theme()).visuals.dark_mode, ctx.clone()));
        }
        if let Some(rx) = &self.examples.thumb_rx {
            while let Ok((i, img, sk)) = rx.try_recv() {
                let tex = img.map(|im| ctx.load_texture(format!("thumb_{i}"), im, egui::TextureOptions::LINEAR));
                self.examples.thumbs.insert(i, tex);
                self.examples.sketches.insert(i, sk);
            }
        }
        if self.examples.thumbs.len() < n {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
    }

    // ---- sidebar -----------------------------------------------------------------------------

    fn home_sidebar(&mut self, ui: &mut egui::Ui, go: &mut Option<Go>) {
        let m = if super::titlebar::MAC { "⌘" } else { "Ctrl+" };
        // name and versions at the bottom, in a panel of their own: the space is reserved before the nav items
        // are laid out, so a long version list never runs under "Documentation" or "Assistant"
        egui::Panel::bottom("home_versions").resizable(false).show_separator_line(false).frame(egui::Frame::new()).show(ui, |ui| {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
                paint_logo(ui.painter(), r);
                ui.label(RichText::new("OpenMultiPhysics").strong());
            });
            ui.add_space(4.0);
            for l in &self.version_lines {
                ui.label(RichText::new(l).small().weak());
            }
        });
        ui.spacing_mut().item_spacing.y = 2.0;
        // back to the model shown before
        let title = self.docs[self.active].title();
        let r = nav_row(ui, 36.0, false, |ui, rect, col| {
            let p = ui.painter();
            // "<" (back)
            let (cx, cy) = (rect.left() + 18.0, rect.center().y);
            p.line(vec![pos2(cx + 3.0, cy - 6.0), pos2(cx - 3.0, cy), pos2(cx + 3.0, cy + 6.0)], Stroke::new(1.8, col));
            let x0 = rect.left() + 36.0;
            let esc = Rect::from_center_size(pos2(rect.right() - 22.0, rect.center().y), vec2(32.0, 20.0));
            let g = one_line(ui, &format!("Back to {title}"), FontId::proportional(14.0), ui.visuals().strong_text_color(), esc.left() - x0 - 6.0);
            p.galley(pos2(x0, rect.center().y - g.size().y * 0.5), g, Color32::PLACEHOLDER);
            p.rect_stroke(esc, 4.0, Stroke::new(1.0, ui.visuals().weak_text_color()), StrokeKind::Inside);
            p.text(esc.center(), Align2::CENTER_CENTER, "Esc", FontId::proportional(11.5), ui.visuals().weak_text_color());
        });
        if r.on_hover_text("Back to the model (Esc)").clicked() {
            *go = Some(Go::Back);
        }
        ui.add_space(12.0);
        let n_recent = self.recent.iter().filter(|p| p.exists()).count();
        let n_ex = omp::demos::demos().len();
        for (tab, icon, label, count) in [(HomeTab::Start, ic::HOME, "Start", None), (HomeTab::Recent, ic::RELOAD, "Recent", (n_recent > 0).then_some(n_recent)), (HomeTab::Examples, ic::LIBRARY, "Examples", Some(n_ex))] {
            let right = count.map(|c| c.to_string());
            if nav_item(ui, icon, label, right.as_deref(), self.home_tab == tab).clicked() {
                *go = Some(Go::Tab(tab));
            }
        }
        nav_sep(ui);
        if nav_item(ui, ic::PLUS, "New model", Some(&format!("{m}N")), false).on_hover_text("An empty model in a new tab").clicked() {
            *go = Some(Go::New);
        }
        if nav_item(ui, ic::FOLDER_OPEN, "Open…", Some(&format!("{m}O")), false).on_hover_text("Open a .json model or an .ompr model with results").clicked() {
            *go = Some(Go::Open);
        }
        if nav_item(ui, ic::SAVE, "Save", Some(&format!("{m}S")), false).on_hover_text(format!("Save '{title}'")).clicked() {
            *go = Some(Go::Save);
        }
        if nav_item(ui, ic::EXPORT, "Save as…", None, false).on_hover_text(format!("Save '{title}' under a new name")).clicked() {
            *go = Some(Go::SaveAs);
        }
        nav_sep(ui);
        if nav_item(ui, ic::BOOK, "Documentation", None, false).on_hover_text("User manual and component reference").clicked() {
            *go = Some(Go::Manual);
        }
        if nav_item(ui, ic::ASSISTANT, "Assistant", None, false).on_hover_text("Chat with an AI assistant that builds and runs models").clicked() {
            *go = Some(Go::Assistant);
        }
    }

    // ---- Start -------------------------------------------------------------------------------

    fn start_page(&mut self, ui: &mut egui::Ui, go: &mut Option<Go>) {
        let demos = omp::demos::demos();
        let dark = ui.visuals().dark_mode;
        let w = ui.available_width().min(1240.0);
        ui.set_max_width(w);
        page_title(ui, "Start", &format!("Create a model, open a recent one, or start from one of {} examples.", demos.len()));
        // new / open
        section(ui, "New", None);
        let cards: [(Icon, &str, String, Go); 4] = [
            (ic::PLUS, "New model", "Empty model · opens on the model map".into(), Go::New),
            (ic::FOLDER_OPEN, "Open…", ".json model or .ompr with results".into(), Go::Open),
            (ic::LIBRARY, "Example library", format!("{} examples by physics and problem type", demos.len()), Go::Tab(HomeTab::Examples)),
            (ic::ASSISTANT, "Assistant", "Build and run a model by chatting".into(), Go::Assistant),
        ];
        let gap = 14.0;
        let ncol = (((w + gap) / (230.0 + gap)).floor() as usize).clamp(1, 4);
        let cw = (w - gap * (ncol - 1) as f32) / ncol as f32;
        for (r, row) in cards.chunks(ncol).enumerate() {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (k, (icon, t, sub, g)) in row.iter().enumerate() {
                    // the first card (new model) is the primary action
                    if action_card(ui, vec2(cw, 74.0), *icon, t, sub, r == 0 && k == 0).clicked() {
                        *go = Some(g.clone());
                    }
                }
            });
            ui.add_space(gap - ui.spacing().item_spacing.y);
        }
        // latest models
        ui.add_space(14.0);
        let recent: Vec<PathBuf> = self.recent.iter().filter(|p| p.exists()).cloned().collect();
        if section(ui, "Recent", (recent.len() > START_RECENT).then_some("See all")) {
            *go = Some(Go::Tab(HomeTab::Recent));
        }
        if recent.is_empty() {
            table_frame(dark).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add_space(14.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new("No recent models yet").strong());
                    ui.label(RichText::new("Models you open or save show up here.").weak());
                });
                ui.add_space(14.0);
            });
        } else {
            self.recent_table(ui, &recent[..recent.len().min(START_RECENT)], false, go);
        }
        // featured examples
        ui.add_space(22.0);
        if section(ui, "Examples", Some("Browse all")) {
            *go = Some(Go::Tab(HomeTab::Examples));
        }
        let featured: Vec<usize> = FEATURED.iter().filter_map(|id| demos.iter().position(|d| d.id == *id)).collect();
        let ncol = (((w + gap) / (200.0 + gap)).floor() as usize).clamp(2, 5);
        let cw = (w - gap * (ncol - 1) as f32) / ncol as f32;
        let shown = &featured[..featured.len().min(ncol * 2)];
        for row in shown.chunks(ncol) {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for i in row {
                    let d = &demos[*i];
                    if example_card(ui, &self.examples, *i, cw, d.name, &format!("{} · {}", d.dim, d.topic)).clicked() {
                        *go = Some(Go::Example(*i));
                    }
                }
            });
            ui.add_space(gap - ui.spacing().item_spacing.y);
        }
        ui.add_space(28.0);
    }

    // ---- Recent ------------------------------------------------------------------------------

    fn recent_page(&mut self, ui: &mut egui::Ui, go: &mut Option<Go>) {
        let w = ui.available_width().min(1240.0);
        ui.set_max_width(w);
        page_title(ui, "Recent", "Models you opened or saved, newest first. Models open in a tab are marked “Open now”.");
        let missing = self.recent.iter().filter(|p| !p.exists()).count();
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.recent_filter).hint_text("filter by name or folder…").desired_width(280.0));
            if !self.recent_filter.is_empty() && ui.add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).small()).on_hover_text("Clear the filter").clicked() {
                self.recent_filter.clear();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if missing > 0 && ui.button(format!("Forget {missing} missing")).on_hover_text("Remove the models whose files no longer exist from the list").clicked() {
                    *go = Some(Go::ForgetMissing);
                }
            });
        });
        ui.add_space(12.0);
        let f = self.recent_filter.trim().to_lowercase();
        let list: Vec<PathBuf> = self.recent.iter().filter(|p| f.is_empty() || p.display().to_string().to_lowercase().contains(&f)).cloned().collect();
        if list.is_empty() {
            table_frame(ui.visuals().dark_mode).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add_space(14.0);
                ui.vertical_centered(|ui| {
                    if self.recent.is_empty() {
                        ui.label(RichText::new("No recent models yet").strong());
                        ui.label(RichText::new("Models you open or save show up here.").weak());
                    } else {
                        ui.label(RichText::new("No recent model matches the filter").weak());
                    }
                });
                ui.add_space(14.0);
            });
        } else {
            self.recent_table(ui, &list, true, go);
        }
        ui.add_space(28.0);
    }

    /// Table of recent models: icon, name, folder, modified, kind (and "forget" buttons).
    fn recent_table(&self, ui: &mut egui::Ui, list: &[PathBuf], forget: bool, go: &mut Option<Go>) {
        let dark = ui.visuals().dark_mode;
        table_frame(dark).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let w = ui.available_width();
            for (k, p) in list.iter().enumerate() {
                if k > 0 {
                    let y = ui.cursor().top();
                    ui.painter().hline(ui.max_rect().x_range().shrink(10.0), y, Stroke::new(1.0, theme::card_stroke(dark).gamma_multiply(0.6)));
                }
                let open_now = self.docs.iter().any(|d| d.path.as_deref() == Some(p.as_path()));
                let (clicked, forgot) = recent_row(ui, w, p, open_now, forget);
                if forgot {
                    *go = Some(Go::Forget(p.clone()));
                } else if clicked && p.exists() {
                    *go = Some(Go::Path(p.clone()));
                }
            }
        });
    }

    // ---- Examples ----------------------------------------------------------------------------

    /// The example library; returns the example to open.
    fn examples_page(&mut self, ui: &mut egui::Ui) -> Option<usize> {
        let demos = omp::demos::demos();
        // physics groups of the examples are derived from the models (computed in the background)
        omp::demos::demo_physics_prefetch();
        let phys: Option<&'static [Vec<omp::library::Physics>]> = omp::demos::demo_physics_ready();
        if phys.is_none() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
        }
        let mut load = None;
        let accent = theme::accent(ui.visuals().dark_mode);
        // title and search
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new("Examples").size(28.0).strong().color(ui.visuals().strong_text_color()));
                ui.label(RichText::new("Working models to run as they are or adapt: filter by physics, dimension, complexity and problem type.").weak().size(14.0));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !self.examples.filter.is_empty() && ui.add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).small()).on_hover_text("Clear the search").clicked() {
                    self.examples.filter.clear();
                }
                // fixed id: the clear button before it appears once there is text, which would shift an automatic id and drop the focus
                ui.add(egui::TextEdit::singleline(&mut self.examples.filter).id(egui::Id::unique("examples_search")).hint_text("search examples…").desired_width(260.0));
                icons::show(ui, ic::SEARCH, 16.0, ui.visuals().weak_text_color());
            });
        });
        ui.add_space(14.0);
        let searching = !self.examples.filter.trim().is_empty();
        // tier 1: physics groups (an example belongs to every physics it simulates)
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Physics").weak()));
            if chip(ui, self.examples.physics.is_none(), None, &format!("All ({})", demos.len())).clicked() {
                self.examples.physics = None;
                self.examples.topic = None;
            }
            match phys {
                Some(ph) => {
                    for p in omp::library::Physics::ALL {
                        let n = ph.iter().filter(|v| v.contains(&p)).count();
                        if n == 0 {
                            continue;
                        }
                        let r = chip(ui, self.examples.physics == Some(p), Some(icons::physics(p)), &format!("{} ({n})", p.short())).on_hover_text(format!("{n} examples simulate {}; an example can belong to several physics", p.name().to_lowercase()));
                        if r.clicked() {
                            self.examples.physics = Some(p);
                            self.examples.topic = None;
                        }
                    }
                }
                None => {
                    ui.label(RichText::new("sorting examples by physics…").weak());
                }
            }
        });
        ui.add_space(4.0);
        // dimension and complexity filters (kept in the egui memory, not saved)
        let fid = egui::Id::new("examples_filters");
        let mut xf: ExFilters = ui.data(|d| d.get_temp(fid)).unwrap_or_default();
        let sel_phys = if phys.is_some() { self.examples.physics } else { None };
        let phys_ok = |i: usize| sel_phys.is_none_or(|p| phys.is_some_and(|v| v.get(i).is_some_and(|x| x.contains(&p))));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Dimension").weak()));
            if chip(ui, xf.dim.is_none(), None, "All").clicked() {
                xf.dim = None;
            }
            for dim in ["0D", "1D", "2D", "3D"] {
                let n = demos.iter().enumerate().filter(|(i, d)| phys_ok(*i) && d.has_dim(dim) && xf.cx.is_none_or(|c| c == d.complexity)).count();
                if n == 0 && xf.dim != Some(dim) {
                    continue;
                }
                if chip(ui, xf.dim == Some(dim), None, &format!("{dim} ({n})")).on_hover_text(format!("Examples with a {dim} part (a model can combine several dimensions, e.g. 0D+3D)")).clicked() {
                    xf.dim = if xf.dim == Some(dim) { None } else { Some(dim) };
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Complexity").weak()));
            if chip(ui, xf.cx.is_none(), None, "All").clicked() {
                xf.cx = None;
            }
            for cx in omp::demos::Complexity::ALL {
                let n = demos.iter().enumerate().filter(|(i, d)| phys_ok(*i) && d.complexity == cx && xf.dim.is_none_or(|x| d.has_dim(x))).count();
                if n == 0 && xf.cx != Some(cx) {
                    continue;
                }
                let tip = match cx {
                    omp::demos::Complexity::Simple => "One concept, few components, usually an analytic check",
                    omp::demos::Complexity::Intermediate => "A realistic single-domain model or a small coupling",
                    omp::demos::Complexity::Advanced => "Coupled multiphysics, control, uncertainty or optimization studies, large models",
                };
                if chip(ui, xf.cx == Some(cx), None, &format!("{} ({n})", cx.name())).on_hover_text(tip).clicked() {
                    xf.cx = if xf.cx == Some(cx) { None } else { Some(cx) };
                }
            }
        });
        ui.data_mut(|d| d.insert_temp(fid, xf));
        ui.add_space(4.0);
        // tier 2: categories (problem types) of the examples that pass the other filters, alphabetically in a menu
        // ("Applications", the real-world systems, first)
        let pass_other = |i: usize, d: &omp::demos::Demo| phys_ok(i) && passes_chips(d, &xf);
        let mut topics: Vec<(&'static str, usize)> = vec![];
        for (i, d) in demos.iter().enumerate() {
            if !pass_other(i, d) {
                continue;
            }
            match topics.iter_mut().find(|t| t.0 == d.topic) {
                Some(t) => t.1 += 1,
                None => topics.push((d.topic, 1)),
            }
        }
        topics.sort_by_key(|t| (t.0 != "Applications", t.0.to_lowercase()));
        if self.examples.topic.is_some_and(|t| !topics.iter().any(|x| x.0 == t)) {
            self.examples.topic = None;
        }
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Category").weak()));
            let total: usize = topics.iter().map(|t| t.1).sum();
            let current = match self.examples.topic {
                Some(t) => format!("{t} ({})", topics.iter().find(|x| x.0 == t).map_or(0, |x| x.1)),
                None => format!("All categories ({total})"),
            };
            let mut atoms = egui::Atoms::new(icons::atom_sized(ic::MENU, 15.0));
            atoms.push_right(RichText::new(current));
            atoms.push_right(icons::atom_sized(ic::CHEVRON_DOWN, 12.0));
            let r = ui.menu_button(atoms, |ui| {
                ui.set_min_width(240.0);
                egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                    if ui.selectable_label(self.examples.topic.is_none(), format!("All ({total})")).clicked() {
                        self.examples.topic = None;
                        ui.close();
                    }
                    ui.separator();
                    for (t, n) in &topics {
                        if ui.selectable_label(self.examples.topic == Some(*t), format!("{t} ({n})")).clicked() {
                            self.examples.topic = Some(t);
                            ui.close();
                        }
                    }
                });
            });
            r.response.on_hover_text("Filter the examples by category (problem type or application)");
            if self.examples.topic.is_some() && ui.add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).small()).on_hover_text("Show all categories").clicked() {
                self.examples.topic = None;
            }
        });
        if searching {
            ui.label(RichText::new("The search narrows the selected filters; it looks into name, category, id, description and physics.").small().weak());
        }
        ui.add_space(10.0);
        // the examples that pass the filters, grouped by topic in alphabetical order (as in the menu)
        let f = self.examples.filter.trim().to_lowercase();
        // model descriptions are read in the background together with the physics groups
        let descs = omp::demos::demo_descriptions_ready();
        let phys_names = |i: usize| -> String { phys.and_then(|v| v.get(i)).map(|v| v.iter().map(|p| p.name().to_lowercase()).collect::<Vec<_>>().join(" ")).unwrap_or_default() };
        let mut order: Vec<&'static str> = vec![];
        for d in &demos {
            if !order.contains(&d.topic) {
                order.push(d.topic);
            }
        }
        order.sort_by_key(|t| (*t != "Applications", t.to_lowercase()));
        let mut list: Vec<usize> = (0..demos.len())
            .filter(|i| {
                let d = &demos[*i];
                example_matches(d, &xf, phys_ok(*i), self.examples.topic, &f, || phys_names(*i), descs.and_then(|v| v.get(*i)).map(|t| t.as_str()))
            })
            .collect();
        // by category, then from simple to advanced, then by name
        list.sort_by_key(|i| (order.iter().position(|t| *t == demos[*i].topic).unwrap_or(0), demos[*i].complexity, demos[*i].name.to_lowercase()));
        // details of the selected example on the right, the list on the left
        let full = ui.available_width();
        egui::Panel::right("ex_detail")
            .default_size((full * 0.42).clamp(320.0, 560.0))
            .size_range(280.0..=(full * 0.6).max(300.0))
            .resizable(true)
            .frame(egui::Frame::new().inner_margin(Margin { left: 18, right: 0, top: 0, bottom: 0 }))
            .show(ui, |ui| {
                let Some(d) = demos.get(self.examples.selected) else { return };
                let sel = self.examples.selected;
                let (desc, nc, ncon) = self
                    .examples
                    .descriptions
                    .entry(sel)
                    .or_insert_with(|| {
                        let p = (d.build)();
                        (p.description.clone(), p.components.len(), p.connections.len())
                    })
                    .clone();
                egui::ScrollArea::vertical().id_salt("ex_detail").auto_shrink([false, false]).show(ui, |ui| {
                    let wpx = ui.available_width();
                    let (r, resp) = ui.allocate_exact_size(vec2(wpx, wpx / THUMB_ASPECT), Sense::click());
                    paint_thumb(ui, &self.examples, sel, r, 8);
                    if resp.on_hover_text("Double-click to open").double_clicked() {
                        load = Some(sel);
                    }
                    ui.add_space(10.0);
                    ui.label(RichText::new(d.name).size(20.0).strong().color(ui.visuals().strong_text_color()));
                    ui.label(RichText::new(format!("{} · {} · {}", d.dim, d.topic, d.complexity.name())).weak());
                    if let Some(v) = phys.and_then(|v| v.get(sel)) {
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            for p in v {
                                icons::show(ui, icons::physics(*p), 14.0, accent);
                                ui.label(RichText::new(p.name()).color(accent));
                                ui.add_space(8.0);
                            }
                        });
                    }
                    ui.add_space(10.0);
                    let b = egui::Button::new((icons::atom_colored(ic::FOLDER_OPEN, 16.0, Color32::WHITE), RichText::new("Open example").strong().color(Color32::WHITE))).fill(accent).min_size(vec2(160.0, 34.0)).corner_radius(6);
                    if ui.add(b).on_hover_text("Open the example in a new tab").clicked() {
                        load = Some(sel);
                    }
                    ui.add_space(10.0);
                    if !d.chrono.is_empty() {
                        ui.label(RichText::new(format!("Based on Project Chrono's {}", d.chrono)).small().color(Color32::from_rgb(120, 200, 255)));
                        ui.add_space(4.0);
                    }
                    // description: markdown, links go to the documentation (picked up by the app each frame)
                    if let Some(link) = super::markdown::show(ui, ("ex_desc", sel), &desc) {
                        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new("omp_doc_nav"), link));
                    }
                    ui.add_space(8.0);
                    ui.label(RichText::new(format!("{nc} components · {ncon} connections")).small().weak());
                    ui.add_space(16.0);
                });
            });
        egui::ScrollArea::vertical().id_salt("ex_list").auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let w = ui.available_width() - 6.0;
            let mut last = "";
            for i in &list {
                let d = &demos[*i];
                if d.topic != last {
                    ui.add_space(if last.is_empty() { 0.0 } else { 10.0 });
                    ui.label(RichText::new(d.topic).strong().color(accent));
                    ui.add_space(2.0);
                    last = d.topic;
                }
                let r = example_row(ui, &self.examples, *i, w, d.name, &format!("{} · {} · {}", d.dim, d.topic, d.complexity.name()), self.examples.selected == *i);
                if r.clicked() {
                    self.examples.selected = *i;
                }
                if r.double_clicked() {
                    load = Some(*i);
                }
            }
            if list.is_empty() {
                ui.add_space(20.0);
                ui.label(RichText::new("No example matches").weak());
            }
            ui.add_space(16.0);
        });
        load
    }
}

// ---- building blocks -----------------------------------------------------------------------

/// Text on one line, cut with "…" to `width`.
fn one_line(ui: &egui::Ui, text: &str, font: FontId, color: Color32, width: f32) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(10.0));
    ui.painter().layout_job(job)
}

/// Big page title with a one-line subtitle.
fn page_title(ui: &mut egui::Ui, title: &str, sub: &str) {
    ui.label(RichText::new(title).size(28.0).strong().color(ui.visuals().strong_text_color()));
    ui.label(RichText::new(sub).weak().size(14.0));
    ui.add_space(20.0);
}

/// Section heading with an optional link on the right; true when the link is clicked.
fn section(ui: &mut egui::Ui, title: &str, link: Option<&str>) -> bool {
    let mut clicked = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).size(17.0).strong().color(ui.visuals().strong_text_color()));
        if let Some(l) = link {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let col = theme::accent(ui.visuals().dark_mode);
                clicked = ui.add(egui::Button::new((RichText::new(l).color(col), icons::atom_colored(ic::CHEVRON_RIGHT, 13.0, col))).frame_when_inactive(false)).clicked();
            });
        }
    });
    ui.add_space(8.0);
    clicked
}

/// Frame of the recent-model tables.
fn table_frame(dark: bool) -> egui::Frame {
    egui::Frame::new().fill(theme::card_fill(dark, false)).stroke(Stroke::new(1.0, theme::card_stroke(dark))).corner_radius(10).inner_margin(Margin::symmetric(6, 4))
}

/// Full-width clickable row of the sidebar; `paint` draws its contents (with the text color).
fn nav_row(ui: &mut egui::Ui, h: f32, selected: bool, paint: impl FnOnce(&egui::Ui, Rect, Color32)) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click());
    let v = ui.visuals();
    let dark = v.dark_mode;
    let col = if selected {
        if dark { Color32::WHITE } else { Color32::from_gray(15) }
    } else {
        v.text_color()
    };
    if selected {
        ui.painter().rect_filled(rect, 7.0, theme::accent(dark).gamma_multiply(if dark { 0.55 } else { 0.28 }));
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, 7.0, v.widgets.hovered.weak_bg_fill);
    }
    paint(ui, rect, col);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Sidebar item: icon, label and a right-aligned note (shortcut or count).
fn nav_item(ui: &mut egui::Ui, icon: Icon, label: &str, right: Option<&str>, selected: bool) -> egui::Response {
    nav_row(ui, 34.0, selected, |ui, rect, col| {
        let p = ui.painter();
        icons::paint(p, Rect::from_center_size(pos2(rect.left() + 18.0, rect.center().y), vec2(16.0, 16.0)), icon, col);
        p.text(pos2(rect.left() + 36.0, rect.center().y), Align2::LEFT_CENTER, label, FontId::proportional(14.5), col);
        if let Some(r) = right {
            p.text(pos2(rect.right() - 10.0, rect.center().y), Align2::RIGHT_CENTER, r, FontId::proportional(12.5), if selected { col } else { ui.visuals().weak_text_color() });
        }
    })
}

/// Divider between sidebar groups.
fn nav_sep(ui: &mut egui::Ui) {
    ui.add_space(8.0);
    let y = ui.cursor().top();
    let x = ui.max_rect().x_range().shrink(8.0);
    ui.painter().hline(x, y, Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color));
    ui.add_space(9.0);
}

/// Card with an icon tile, a title and a subtitle (Start page actions).
fn action_card(ui: &mut egui::Ui, size: egui::Vec2, icon: Icon, title: &str, sub: &str, primary: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let dark = ui.visuals().dark_mode;
    let accent = theme::accent(dark);
    let hov = resp.hovered();
    let p = ui.painter();
    let fill = if primary { accent.gamma_multiply(if dark { 0.16 } else { 0.08 }) } else { theme::card_fill(dark, hov) };
    let stroke = if primary || hov { Stroke::new(if primary { 1.5 } else { 1.0 }, accent) } else { Stroke::new(1.0, theme::card_stroke(dark)) };
    p.rect(rect, 10.0, fill, stroke, StrokeKind::Inside);
    let tile = Rect::from_min_size(pos2(rect.left() + 16.0, rect.center().y - 20.0), vec2(40.0, 40.0));
    p.rect_filled(tile, 8.0, accent.gamma_multiply(if dark { 0.22 } else { 0.12 }));
    icons::paint(p, tile.shrink(10.0), icon, if primary || dark { accent.gamma_multiply(1.2) } else { accent });
    let x0 = tile.right() + 14.0;
    let tw = rect.right() - x0 - 12.0;
    let tcol = if primary { accent } else { ui.visuals().strong_text_color() };
    let g1 = one_line(ui, title, FontId::proportional(15.5), tcol, tw);
    let g2 = one_line(ui, sub, FontId::proportional(12.5), ui.visuals().weak_text_color(), tw);
    let h = g1.size().y + 4.0 + g2.size().y;
    let y0 = rect.center().y - h * 0.5;
    let h1 = g1.size().y;
    p.galley(pos2(x0, y0), g1, Color32::PLACEHOLDER);
    p.galley(pos2(x0, y0 + h1 + 4.0), g2, Color32::PLACEHOLDER);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(sub)
}

/// Dimension and complexity filters of the example library (kept in the egui memory).
#[derive(Clone, Copy, Default)]
struct ExFilters {
    /// "0D" .. "3D" (None: all)
    dim: Option<&'static str>,
    cx: Option<omp::demos::Complexity>,
}

/// Whether a model passes the dimension and complexity chips (`None`: no restriction).
fn passes_chips(d: &omp::demos::Demo, xf: &ExFilters) -> bool {
    xf.dim.is_none_or(|x| d.has_dim(x)) && xf.cx.is_none_or(|c| c == d.complexity)
}

/// Whether example `d` is listed: it passes the physics chip (`phys_ok`), the dimension and complexity chips, the
/// category `topic` (None: all), and the text search `query`, which is trimmed and lower case (empty: no search) and
/// is looked for in name, id, Chrono demo, category, dimensions, complexity, physics (`phys_names`, lower case, computed
/// only when needed) and the lower-case model description `desc`.
fn example_matches(d: &omp::demos::Demo, xf: &ExFilters, phys_ok: bool, topic: Option<&str>, query: &str, phys_names: impl Fn() -> String, desc: Option<&str>) -> bool {
    let text_ok = query.is_empty()
        || d.name.to_lowercase().contains(query)
        || d.id.to_lowercase().contains(query)
        || d.chrono.to_lowercase().contains(query)
        || d.topic.to_lowercase().contains(query)
        || d.dim.to_lowercase().contains(query)
        || d.complexity.name().to_lowercase().contains(query)
        || phys_names().contains(query)
        || desc.is_some_and(|t| t.contains(query));
    text_ok && phys_ok && passes_chips(d, xf) && topic.is_none_or(|t| t == d.topic)
}

/// Pill-shaped filter toggle of the example library.
fn chip(ui: &mut egui::Ui, selected: bool, icon: Option<Icon>, text: &str) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    let accent = theme::accent(dark);
    let font = FontId::proportional(13.0);
    let col = if selected { if dark { Color32::WHITE } else { Color32::from_gray(10) } } else { ui.visuals().text_color() };
    let g = ui.painter().layout_no_wrap(text.to_owned(), font, col);
    let iw = if icon.is_some() { 18.0 } else { 0.0 };
    let size = vec2(g.size().x + iw + 20.0, 26.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter();
    let (fill, stroke) = if selected {
        (accent.gamma_multiply(if dark { 0.5 } else { 0.25 }), Stroke::new(1.0, accent))
    } else if resp.hovered() {
        (theme::card_fill(dark, true), Stroke::new(1.0, accent.gamma_multiply(0.7)))
    } else {
        (theme::card_fill(dark, false), Stroke::new(1.0, theme::card_stroke(dark)))
    };
    p.rect(rect, CornerRadius::same(13), fill, stroke, StrokeKind::Inside);
    let mut x = rect.left() + 10.0;
    if let Some(i) = icon {
        icons::paint(p, Rect::from_center_size(pos2(x + 7.0, rect.center().y), vec2(14.0, 14.0)), i, col);
        x += iw;
    }
    p.galley(pos2(x, rect.center().y - g.size().y * 0.5), g, col);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Paints the thumbnail of example `i` into `rect`: the 3D rendering, the model-map sketch of a
/// model without 3D geometry, or a placeholder while it is rendered.
fn paint_thumb(ui: &egui::Ui, ex: &ExampleBrowser, i: usize, rect: Rect, radius: u8) {
    match (ex.thumbs.get(&i), ex.sketches.get(&i)) {
        (Some(Some(t)), _) => egui::Image::new(t).corner_radius(radius).paint_at(ui, rect),
        (Some(None), Some(sk)) => draw_sketch(ui, sk, rect),
        _ => {
            ui.painter().rect_filled(rect, radius as f32, ui.visuals().extreme_bg_color);
            ui.painter().text(rect.center(), Align2::CENTER_CENTER, "…", FontId::proportional((rect.height() * 0.3).min(28.0)), ui.visuals().weak_text_color());
        }
    }
}

/// Start page example card: thumbnail, name and kind.
fn example_card(ui: &mut egui::Ui, ex: &ExampleBrowser, i: usize, w: f32, name: &str, sub: &str) -> egui::Response {
    let pad = 8.0;
    let th = (w - 2.0 * pad) / THUMB_ASPECT;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, pad + th + 56.0), Sense::click());
    let dark = ui.visuals().dark_mode;
    let hov = resp.hovered();
    ui.painter().rect(rect, 10.0, theme::card_fill(dark, hov), Stroke::new(1.0, if hov { theme::accent(dark) } else { theme::card_stroke(dark) }), StrokeKind::Inside);
    let tr = Rect::from_min_size(rect.min + vec2(pad, pad), vec2(w - 2.0 * pad, th));
    paint_thumb(ui, ex, i, tr, 6);
    let tw = w - 2.0 * pad - 4.0;
    let g1 = one_line(ui, name, FontId::proportional(14.0), ui.visuals().strong_text_color(), tw);
    let g2 = one_line(ui, sub, FontId::proportional(12.5), ui.visuals().weak_text_color(), tw);
    let y = tr.bottom() + 10.0;
    let h1 = g1.size().y;
    ui.painter().galley(pos2(rect.left() + pad + 2.0, y), g1, Color32::PLACEHOLDER);
    ui.painter().galley(pos2(rect.left() + pad + 2.0, y + h1 + 3.0), g2, Color32::PLACEHOLDER);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(name)
}

/// Example library list row: thumbnail, name and kind.
fn example_row(ui: &mut egui::Ui, ex: &ExampleBrowser, i: usize, w: f32, name: &str, sub: &str, selected: bool) -> egui::Response {
    let h = 62.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
    let dark = ui.visuals().dark_mode;
    let accent = theme::accent(dark);
    if selected {
        ui.painter().rect(rect, 8.0, accent.gamma_multiply(if dark { 0.28 } else { 0.14 }), Stroke::new(1.0, accent), StrokeKind::Inside);
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, 8.0, ui.visuals().widgets.hovered.weak_bg_fill);
    }
    let th = h - 12.0;
    let tr = Rect::from_min_size(pos2(rect.left() + 6.0, rect.top() + 6.0), vec2(th * THUMB_ASPECT, th));
    paint_thumb(ui, ex, i, tr, 4);
    let x0 = tr.right() + 12.0;
    let tw = rect.right() - x0 - 8.0;
    let g1 = one_line(ui, name, FontId::proportional(14.0), ui.visuals().strong_text_color(), tw);
    let g2 = one_line(ui, sub, FontId::proportional(12.5), ui.visuals().weak_text_color(), tw);
    let h1 = g1.size().y;
    let y0 = rect.center().y - (h1 + 3.0 + g2.size().y) * 0.5;
    ui.painter().galley(pos2(x0, y0), g1, Color32::PLACEHOLDER);
    ui.painter().galley(pos2(x0, y0 + h1 + 3.0), g2, Color32::PLACEHOLDER);
    resp
}

/// One recent-model row; returns (row clicked, "forget" clicked).
fn recent_row(ui: &mut egui::Ui, w: f32, p: &Path, open_now: bool, forget: bool) -> (bool, bool) {
    let h = 52.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
    let exists = p.exists();
    let dark = ui.visuals().dark_mode;
    let accent = theme::accent(dark);
    let v = ui.visuals();
    let (strong, weak) = (v.strong_text_color(), v.weak_text_color());
    let hov = resp.hovered() && exists;
    if hov {
        ui.painter().rect_filled(rect.shrink2(vec2(0.0, 2.0)), 7.0, v.widgets.hovered.weak_bg_fill);
    }
    // "forget" button (always for missing files, else when hovered)
    let xr = Rect::from_center_size(pos2(rect.right() - 20.0, rect.center().y), vec2(26.0, 26.0));
    let mut forgot = false;
    if forget {
        let xresp = ui.interact(xr, ui.scope_id().with(("forget", p)), Sense::click());
        if resp.hovered() || xresp.hovered() || !exists {
            if xresp.hovered() {
                ui.painter().rect_filled(xr, 5.0, v.widgets.active.weak_bg_fill);
            }
            icons::paint(ui.painter(), xr.shrink(6.0), ic::CLOSE, if xresp.hovered() { strong } else { weak });
        }
        forgot = xresp.on_hover_text("Remove from the recent list (the file is kept)").clicked();
    }
    let ompr = p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ompr"));
    // icon tile
    let tile = Rect::from_min_size(pos2(rect.left() + 10.0, rect.center().y - 18.0), vec2(36.0, 36.0));
    let pnt = ui.painter();
    pnt.rect(tile, 7.0, theme::card_fill(dark, true), Stroke::new(1.0, theme::card_stroke(dark)), StrokeKind::Inside);
    icons::paint(pnt, tile.shrink(9.0), if ompr { ic::CHART } else { ic::MAP }, if exists { accent } else { weak });
    // columns: name | folder | modified | kind
    let right = rect.right() - if forget { 40.0 } else { 12.0 };
    let kind_w = 150.0;
    let date_w = 120.0;
    let x_name = tile.right() + 14.0;
    let avail = (right - x_name - kind_w - date_w).max(120.0);
    let name_w = (avail * 0.36).clamp(120.0, 300.0);
    let x_dir = x_name + name_w + 12.0;
    let dir_w = (right - kind_w - date_w - x_dir - 12.0).max(0.0);
    let x_date = right - kind_w - date_w;
    let x_kind = right - kind_w;
    let cy = rect.center().y;
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string());
    let g = one_line(ui, &name, FontId::proportional(14.5), if exists { strong } else { weak }, name_w);
    pnt.galley(pos2(x_name, cy - g.size().y * 0.5), g, Color32::PLACEHOLDER);
    if dir_w > 40.0 {
        let dir = p.parent().map(tilde).unwrap_or_default();
        let g = one_line(ui, &dir, FontId::monospace(12.5), weak, dir_w);
        pnt.galley(pos2(x_dir, cy - g.size().y * 0.5), g, Color32::PLACEHOLDER);
    }
    let (date, dcol) = if !exists {
        ("file not found".to_string(), theme::warn(dark))
    } else if open_now {
        ("Open now".to_string(), accent)
    } else {
        (std::fs::metadata(p).and_then(|m| m.modified()).map(when).unwrap_or_default(), v.text_color())
    };
    pnt.text(pos2(x_date, cy), Align2::LEFT_CENTER, date, FontId::proportional(13.0), dcol);
    let (kind, kcol) = if ompr { ("Model + results", Color32::from_rgb(110, 190, 130)) } else { ("Model", accent) };
    pnt.circle_filled(pos2(x_kind + 4.0, cy), 3.5, kcol);
    pnt.text(pos2(x_kind + 14.0, cy), Align2::LEFT_CENTER, kind, FontId::proportional(13.0), v.text_color());
    let clicked = resp.clicked() && !forgot;
    if exists {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(p.display().to_string());
    } else {
        resp.on_hover_text(format!("{} no longer exists", p.display()));
    }
    (clicked, forgot)
}

/// Folder with the home directory shown as "~".
fn tilde(p: &Path) -> String {
    let s = p.display().to_string();
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).unwrap_or_default();
    match s.strip_prefix(&home) {
        Some(rest) if !home.is_empty() => format!("~{rest}"),
        _ => s,
    }
}

/// When a file was modified: "just now", "5 min ago", "3 h ago", "yesterday", "4 days ago", else the date.
fn when(t: SystemTime) -> String {
    let secs = SystemTime::now().duration_since(t).map(|d| d.as_secs()).unwrap_or(0);
    match secs {
        0..60 => "just now".into(),
        60..3600 => format!("{} min ago", secs / 60),
        3600..86400 => format!("{} h ago", secs / 3600),
        86400..172800 => "yesterday".into(),
        172800..604800 => format!("{} days ago", secs / 86400),
        _ => {
            let days = t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs() / 86400).unwrap_or(0) as i64;
            let (y, m, d) = civil_from_days(days);
            const MON: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
            let this_year = civil_from_days(SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs() / 86400).unwrap_or(0) as i64).0;
            if y == this_year { format!("{d} {}", MON[(m - 1) as usize]) } else { format!("{d} {} {y}", MON[(m - 1) as usize]) }
        }
    }
}

/// (year, month, day) of a day count since 1970-01-01 (proleptic Gregorian, UTC).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[cfg(test)]
mod tests {
    #[test]
    fn civil_dates() {
        assert_eq!(super::civil_from_days(0), (1970, 1, 1));
        assert_eq!(super::civil_from_days(20_819), (2027, 1, 1));
        assert_eq!(super::civil_from_days(19_782), (2024, 2, 29));
    }

    fn demo(dim: &'static str, complexity: omp::demos::Complexity) -> omp::demos::Demo {
        omp::demos::Demo { id: "t", dim, topic: "T", name: "Test", chrono: "", complexity, build: || omp::model::Project::default() }
    }

    fn entry(id: &'static str, dim: &'static str, topic: &'static str, name: &'static str, chrono: &'static str, cx: omp::demos::Complexity) -> omp::demos::Demo {
        omp::demos::Demo { id, dim, topic, name, chrono, complexity: cx, build: || omp::model::Project::default() }
    }

    fn pass(d: &omp::demos::Demo, xf: &super::ExFilters, phys_ok: bool, topic: Option<&str>, query: &str, phys: &str, desc: Option<&str>) -> bool {
        super::example_matches(d, xf, phys_ok, topic, query, || phys.to_string(), desc)
    }

    const NONE: super::ExFilters = super::ExFilters { dim: None, cx: None };

    #[test]
    fn no_query_and_no_chip_lists_everything() {
        use omp::demos::Complexity::*;
        for cx in [Simple, Intermediate, Advanced] {
            assert!(pass(&entry("a", "3D", "Topic", "Name", "", cx), &NONE, true, None, "", "", None));
        }
    }

    #[test]
    fn search_looks_into_every_text_field() {
        use omp::demos::Complexity::Advanced;
        let d = entry("el_buck_conv", "0D+3D", "Power Electronics", "Buck Converter", "ChDemoBuck", Advanced);
        // name, id, Chrono demo, category, dimensions and complexity, the query being lower case
        for q in ["buck conv", "el_buck", "chdemobuck", "power elec", "0d+3d", "adv"] {
            assert!(pass(&d, &NONE, true, None, q, "", None), "`{q}` should match");
        }
        // physics and description come from the models
        assert!(pass(&d, &NONE, true, None, "electrical", "mechanics electrical", None));
        assert!(pass(&d, &NONE, true, None, "ripple", "", Some("output ripple of the converter")));
        assert!(!pass(&d, &NONE, true, None, "ripple", "mechanics", None), "no description yet: nothing to find");
        assert!(!pass(&d, &NONE, true, None, "gearbox", "mechanics", Some("output ripple")));
    }

    #[test]
    fn physics_text_is_only_computed_when_the_other_fields_do_not_match() {
        use omp::demos::Complexity::Simple;
        let d = entry("id", "1D", "Topic", "Pendulum", "", Simple);
        let calls = std::cell::Cell::new(0);
        let m = super::example_matches(&d, &NONE, true, None, "pend", || { calls.set(calls.get() + 1); String::new() }, None);
        assert!(m);
        assert_eq!(calls.get(), 0);
        let m = super::example_matches(&d, &NONE, true, None, "zzz", || { calls.set(calls.get() + 1); String::new() }, None);
        assert!(!m);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn dimension_and_complexity_chips_narrow_the_list() {
        use omp::demos::Complexity::{Advanced, Simple};
        let mixed = entry("m", "0D+3D", "T", "Mixed", "", Simple);
        let flat = entry("f", "2D", "T", "Flat", "", Advanced);
        let dim3 = super::ExFilters { dim: Some("3D"), cx: None };
        assert!(pass(&mixed, &dim3, true, None, "", "", None) && !pass(&flat, &dim3, true, None, "", "", None));
        let adv = super::ExFilters { dim: None, cx: Some(Advanced) };
        assert!(!pass(&mixed, &adv, true, None, "", "", None) && pass(&flat, &adv, true, None, "", "", None));
        // both chips must hold
        let both = super::ExFilters { dim: Some("0D"), cx: Some(Advanced) };
        assert!(!pass(&mixed, &both, true, None, "", "", None) && !pass(&flat, &both, true, None, "", "", None));
        let both = super::ExFilters { dim: Some("0D"), cx: Some(Simple) };
        assert!(pass(&mixed, &both, true, None, "", "", None));
    }

    #[test]
    fn physics_chip_and_category_narrow_the_list() {
        use omp::demos::Complexity::Simple;
        let d = entry("id", "3D", "Contact", "Box", "", Simple);
        assert!(!pass(&d, &NONE, false, None, "", "", None), "outside the selected physics");
        assert!(pass(&d, &NONE, true, Some("Contact"), "", "", None));
        assert!(!pass(&d, &NONE, true, Some("Gears"), "", "", None));
    }

    /// The text search is one more filter on top of the chips and the category, not a replacement.
    #[test]
    fn search_narrows_the_selected_filters() {
        use omp::demos::Complexity::Simple;
        let d = entry("id", "3D", "Contact", "Box", "", Simple);
        let dim2 = super::ExFilters { dim: Some("2D"), cx: None };
        assert!(!pass(&d, &dim2, true, None, "box", "", None), "the name matches but the dimension chip does not");
        assert!(!pass(&d, &NONE, true, Some("Gears"), "box", "", None));
        assert!(!pass(&d, &NONE, false, None, "box", "", None));
        assert!(pass(&d, &NONE, true, Some("Contact"), "box", "", None));
    }

    #[test]
    fn chip_predicate_alone() {
        use omp::demos::Complexity::Intermediate;
        let d = entry("id", "1D+2D", "T", "N", "", Intermediate);
        assert!(super::passes_chips(&d, &NONE));
        assert!(super::passes_chips(&d, &super::ExFilters { dim: Some("2D"), cx: Some(Intermediate) }));
        assert!(!super::passes_chips(&d, &super::ExFilters { dim: Some("3D"), cx: None }));
    }

    #[test]
    fn filters_start_unrestricted() {
        let f = super::ExFilters::default();
        assert!(f.dim.is_none() && f.cx.is_none());
    }

    /// The dimension chip of the example library tests `has_dim` against each of "0D" .. "3D": a
    /// model of mixed dimensions (`0D+3D`) belongs to each of its parts and to no other.
    #[test]
    fn dimension_filter_matches_each_part_of_a_mixed_model() {
        let d = demo("0D+3D", omp::demos::Complexity::Simple);
        assert!(d.has_dim("0D") && d.has_dim("3D"));
        assert!(!d.has_dim("1D") && !d.has_dim("2D"));
        let d = demo("2D", omp::demos::Complexity::Simple);
        assert!(d.has_dim("2D") && !d.has_dim("3D") && !d.has_dim("0D"));
        // a prefix or a padded entry is not a different dimension
        let d = demo("1D + 2D", omp::demos::Complexity::Simple);
        assert!(d.has_dim("1D") && d.has_dim("2D"));
        assert!(!d.has_dim("D") && !d.has_dim("1") && !d.has_dim(""));
    }

    #[test]
    fn complexity_levels_are_ordered_and_named() {
        use omp::demos::Complexity::{Advanced, Intermediate, Simple};
        assert!(Simple < Intermediate && Intermediate < Advanced);
        assert_eq!(omp::demos::Complexity::ALL, [Simple, Intermediate, Advanced]);
        let names: Vec<&str> = omp::demos::Complexity::ALL.iter().map(|c| c.name()).collect();
        assert_eq!(names, ["Simple", "Intermediate", "Advanced"]);
    }

    /// What the filters and the text search read from the registry: every example is reachable
    /// through the dimension chips and the complexity chips (the counts of the chips add up),
    /// has a category, a name and a unique id.
    #[test]
    fn registry_entries_are_reachable_by_every_filter() {
        let demos = omp::demos::demos();
        assert!(!demos.is_empty());
        let mut ids = std::collections::BTreeSet::new();
        for d in &demos {
            assert!(ids.insert(d.id), "duplicate example id {}", d.id);
            assert!(!d.name.trim().is_empty() && !d.topic.trim().is_empty(), "{}: empty name or category", d.id);
            let dims: Vec<&str> = d.dim.split('+').map(str::trim).collect();
            assert!(!dims.is_empty() && dims.iter().all(|x| ["0D", "1D", "2D", "3D"].contains(x)), "{}: dim `{}` is not a join of 0D..3D", d.id, d.dim);
            assert!(["0D", "1D", "2D", "3D"].iter().any(|x| d.has_dim(x)), "{}: no dimension chip shows it", d.id);
            assert!(omp::demos::Complexity::ALL.contains(&d.complexity));
        }
        let by_cx: usize = omp::demos::Complexity::ALL.iter().map(|c| demos.iter().filter(|d| d.complexity == *c).count()).sum();
        assert_eq!(by_cx, demos.len(), "the complexity chips partition the examples");
    }
}
