//! Home page: a sidebar (back to the model, Start / Recent / Examples / Tests, file actions) and four
//! pages: Start (new / open, the latest models, featured examples), Recent (every recent model),
//! Examples (the example library: physics and problem type filters, list and details) and Tests (the
//! models of the integration tests, see `test_library`).

use super::comp_library::{CompType, Entry as CompEntry, index as comp_index};
use super::icons::{self, Icon, ui as ic};
use super::titlebar::paint_logo;
use super::{ExampleBrowser, OmpApp, ThumbWorker, draw_sketch, test_library, theme, viewkit};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Margin, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2,
};
use omp::library::{self, Cat, Dim, Domain, Physics};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

/// Page of the home view.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum HomeTab {
    #[default]
    Start,
    Recent,
    Examples,
    Tests,
}

/// Examples shown on the Start page (in this order, those that exist).
pub(super) const FEATURED: &[&str] = &[
    "slider_crank",
    "cfd_drone",
    "gas_engine_v8_ecu",
    "hmmwv",
    "el_pmsm_servo_arm",
    "cfd_cylinder_2d",
    "ref_ecompressor_ac",
    "nami_scooter",
    "csg_bracket",
    "gas_turbojet",
];

/// Recent models listed on the Start page.
const START_RECENT: usize = 5;

/// Thumbnail aspect ratio (width / height) of the rendered example previews.
pub(super) const THUMB_ASPECT: f32 = 1.6;

#[derive(Clone)]
enum Go {
    Back,
    Tab(HomeTab),
    New,
    NewCad,
    PcbReview,
    Open,
    Save,
    SaveAs,
    Manual,
    Assistant,
    Path(PathBuf),
    Forget(PathBuf),
    ForgetMissing,
    Example(usize),
    Test(usize),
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
            omp::demos::demo_physics_prefetch();
            demo_component_index_prefetch();
            test_library::prefetch();
            if test_library::count().is_none() {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            self.drain_thumbs(&ctx, dark);
        }
        self.examples.thumb_wanted.clear();
        egui::Panel::left("home_nav")
            .exact_size(236.0)
            .resizable(false)
            .show_separator_line(true)
            .frame(egui::Frame::new().fill(theme::panel_fill(dark)).inner_margin(Margin {
                left: 12,
                right: 12,
                top: 14,
                bottom: 12,
            }))
            .show(ui, |ui| self.home_sidebar(ui, &mut go));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(Margin {
                left: 36,
                right: 28,
                top: 26,
                bottom: 0,
            }))
            .show(ui, |ui| match self.home_tab {
                HomeTab::Start => {
                    egui::ScrollArea::vertical()
                        .id_salt("home_start")
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.start_page(ui, &mut go));
                }
                HomeTab::Recent => {
                    egui::ScrollArea::vertical()
                        .id_salt("home_recent")
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.recent_page(ui, &mut go));
                }
                HomeTab::Examples => {
                    if let Some(i) = self.examples_page(ui) {
                        go = Some(Go::Example(i));
                    }
                }
                HomeTab::Tests => {
                    if let Some(i) = self.tests_page(ui) {
                        go = Some(Go::Test(i));
                    }
                }
            });
        self.sync_thumbs(&ctx, dark);
        match go {
            Some(Go::Back) => {
                self.home = false;
                let d = &self.docs[self.active];
                if d.project.components.is_empty() && !d.has_geometry() {
                    self.inspector = super::ribbon::InspectorPage::Library;
                    self.lib_open = true;
                }
            }
            Some(Go::Tab(t)) => self.home_tab = t,
            Some(Go::New) => self.new_tab(),
            Some(Go::NewCad) => {
                self.new_tab();
                self.home = false;
                let d = &mut self.docs[self.active];
                d.set_workspace(super::ribbon::Workspace::Geometry);
                d.geom_sub = super::ribbon::GeomSubView::Cad;
                d.geom_editor.stage = super::geom_editor::GeomEditorStage::SketchCad;
            }
            Some(Go::PcbReview) => {
                self.home = false;
                self.sheet = super::ribbon::ActiveSheet::PcbReview;
            }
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
            Some(Go::Test(i)) => self.open_test(i),
            None => {}
        }
    }

    /// Receives finished thumbnails from the on-demand worker and clears cached textures when
    /// the UI theme changes.
    fn drain_thumbs(&mut self, ctx: &egui::Context, dark: bool) {
        if self.examples.thumbs_dark != Some(dark) {
            self.examples.thumbs.clear();
            self.examples.thumbs_dark = Some(dark);
        }
        if let Some(w) = &self.examples.thumb_worker {
            while let Ok((i, msg_dark, img, sk)) = w.try_recv() {
                if let Some(sk) = sk {
                    self.examples.sketches.insert(i, sk);
                }
                if msg_dark == dark {
                    let tex = img.map(|im| ctx.load_texture(format!("thumb_{i}"), im, egui::TextureOptions::LINEAR));
                    self.examples.thumbs.insert(i, tex);
                }
            }
        }
    }

    /// Sends only the currently visible missing thumbnails to the low-priority worker (or clears
    /// its queue so it sleeps at 0% CPU when nothing visible is waiting).
    fn sync_thumbs(&mut self, ctx: &egui::Context, dark: bool) {
        if self.home_tab == HomeTab::Recent || self.examples.thumb_wanted.is_empty() {
            if let Some(w) = &self.examples.thumb_worker {
                w.clear_wanted();
            }
            return;
        }
        let w = self.examples.thumb_worker.get_or_insert_with(|| ThumbWorker::spawn(ctx.clone()));
        w.set_wanted(dark, &self.examples.thumb_wanted);
    }

    // ---- sidebar -----------------------------------------------------------------------------

    fn home_sidebar(&mut self, ui: &mut egui::Ui, go: &mut Option<Go>) {
        let m = viewkit::cmd_key();
        // name and versions at the bottom, in a panel of their own: the space is reserved before the nav items
        // are laid out, so a long version list never runs under "Documentation" or "Assistant"
        egui::Panel::bottom("home_versions")
            .resizable(false)
            .show_separator_line(false)
            .frame(egui::Frame::new())
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
                    paint_logo(ui.painter(), r);
                    ui.label(RichText::new("OpenMultiPhysics").strong());
                });
                ui.add_space(4.0);
                egui::CollapsingHeader::new(RichText::new("About").small().weak())
                    .id_salt("home_about")
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                            for l in &self.version_lines {
                                ui.label(RichText::new(l).small().weak());
                            }
                        });
                    });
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
            let g = one_line(
                ui,
                &format!("Back to {title}"),
                FontId::proportional(14.0),
                ui.visuals().strong_text_color(),
                esc.left() - x0 - 6.0,
            );
            p.galley(pos2(x0, rect.center().y - g.size().y * 0.5), g, Color32::PLACEHOLDER);
            p.rect_stroke(esc, 4.0, Stroke::new(1.0, ui.visuals().weak_text_color()), StrokeKind::Inside);
            p.text(
                esc.center(),
                Align2::CENTER_CENTER,
                "Esc",
                FontId::proportional(11.5),
                ui.visuals().weak_text_color(),
            );
        });
        if r.on_hover_text("Back to the model (Esc)").clicked() {
            *go = Some(Go::Back);
        }
        ui.add_space(12.0);
        let n_recent = self.recent.iter().filter(|p| p.exists()).count();
        let n_ex = omp::demos::demo_count();
        for (tab, icon, label, count) in [
            (HomeTab::Start, ic::HOME, "Start", None),
            (HomeTab::Recent, ic::RELOAD, "Recent", (n_recent > 0).then_some(n_recent)),
            (HomeTab::Examples, ic::LIBRARY, "Examples", Some(n_ex)),
            (HomeTab::Tests, ic::CHECK, "Tests", test_library::count().filter(|n| *n > 0)),
        ] {
            let right = count.map(|c| c.to_string());
            if nav_item(ui, icon, label, right.as_deref(), self.home_tab == tab).clicked() {
                *go = Some(Go::Tab(tab));
            }
        }
        nav_sep(ui);
        if nav_item(ui, ic::PLUS, "New model", Some(&format!("{m}N")), false)
            .on_hover_text("An empty model in a new tab")
            .clicked()
        {
            *go = Some(Go::New);
        }
        if nav_item(ui, ic::FOLDER_OPEN, "Open…", Some(&format!("{m}O")), false)
            .on_hover_text("Open a .json model or an .ompr model with results")
            .clicked()
        {
            *go = Some(Go::Open);
        }
        if nav_item(ui, ic::SAVE, "Save", Some(&format!("{m}S")), false)
            .on_hover_text(format!("Save '{title}'"))
            .clicked()
        {
            *go = Some(Go::Save);
        }
        if nav_item(ui, ic::EXPORT, "Save as…", None, false)
            .on_hover_text(format!("Save '{title}' under a new name"))
            .clicked()
        {
            *go = Some(Go::SaveAs);
        }
        nav_sep(ui);
        if nav_item(ui, ic::BOOK, "Documentation", None, false)
            .on_hover_text("User manual and component reference")
            .clicked()
        {
            *go = Some(Go::Manual);
        }
        if nav_item(ui, ic::ASSISTANT, "Assistant", None, false)
            .on_hover_text("Chat with an AI assistant that builds and runs models")
            .clicked()
        {
            *go = Some(Go::Assistant);
        }
    }

    // ---- Start -------------------------------------------------------------------------------

    fn start_page(&mut self, ui: &mut egui::Ui, go: &mut Option<Go>) {
        let demos = omp::demos::demos();
        let w = ui.available_width().min(1240.0);
        ui.set_max_width(w);
        page_title(
            ui,
            "Start",
            &format!("Create a model, open a recent one, or start from one of {} examples.", demos.len()),
        );
        // new / open
        section(ui, "New", None);
        let cards: [(Icon, &str, String, Go); 5] = [
            (ic::PLUS, "New model", "Empty model on the model map".into(), Go::New),
            (ic::CUBE, "New 3D CAD / FEA", "Start in the Geometry workspace".into(), Go::NewCad),
            (ic::PHYS_ELECTRIC, "PCB Review", "Inspect KiCad / IPC-2581 layout".into(), Go::PcbReview),
            (ic::FOLDER_OPEN, "Open…", ".json model or .ompr with results".into(), Go::Open),
            (
                ic::LIBRARY,
                "Example library",
                format!("{} examples by physics & domain", demos.len()),
                Go::Tab(HomeTab::Examples),
            ),
        ];
        let gap = 14.0;
        let ncol = (((w + gap) / (200.0 + gap)).floor() as usize).clamp(1, 5);
        let cw = (w - gap * (ncol - 1) as f32) / ncol as f32;
        for (r, row) in cards.chunks(ncol).enumerate() {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (k, (icon, t, sub, g)) in row.iter().enumerate() {
                    // the first card (new model) is the primary action
                    if action_card(ui, vec2(cw, 86.0), *icon, t, sub, r == 0 && k == 0).clicked() {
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
            viewkit::empty_state(ui, ic::CUBE, "No recent models yet", "Models you open or save show up here.");
        } else {
            self.recent_table(ui, &recent[..recent.len().min(START_RECENT)], false, go);
        }
        // featured examples
        ui.add_space(22.0);
        if section(ui, "Examples", Some("Browse all")) {
            *go = Some(Go::Tab(HomeTab::Examples));
        }
        let featured: Vec<usize> = FEATURED.iter().filter_map(|id| demos.iter().position(|d| d.id == *id)).collect();
        let ncol = (((w + gap) / (224.0 + gap)).floor() as usize).clamp(2, 5);
        let cw = (w - gap * (ncol - 1) as f32) / ncol as f32;
        let shown = &featured[..featured.len().min(ncol * 2)];
        for row in shown.chunks(ncol) {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for i in row {
                    let d = &demos[*i];
                    if example_card(ui, &mut self.examples, *i, cw, d.name, &format!("{} · {}", d.dim, d.topic))
                        .clicked()
                    {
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
        page_title(
            ui,
            "Recent",
            "Models you opened or saved, newest first. Models open in a tab are marked “Open now”.",
        );
        let missing = self.recent.iter().filter(|p| !p.exists()).count();
        ui.horizontal_wrapped(|ui| {
            ui.allocate_ui(vec2(300.0_f32.min(ui.available_width()), 24.0), |ui| {
                viewkit::search_box(
                    ui,
                    egui::Id::unique("recent_search"),
                    &mut self.recent_filter,
                    "Filter by name or folder…",
                    None,
                );
            });
            if missing > 0
                && ui
                    .button(format!("Forget {missing} missing"))
                    .on_hover_text("Remove the models whose files no longer exist from the list")
                    .clicked()
            {
                *go = Some(Go::ForgetMissing);
            }
        });
        ui.add_space(12.0);
        let f = self.recent_filter.trim().to_lowercase();
        let list: Vec<PathBuf> = self
            .recent
            .iter()
            .filter(|p| f.is_empty() || p.display().to_string().to_lowercase().contains(&f))
            .cloned()
            .collect();
        if list.is_empty() {
            if self.recent.is_empty() {
                if viewkit::empty_state_cta(
                    ui,
                    ic::CUBE,
                    "No recent models yet",
                    "Models you open or save show up here.",
                    Some("Open a model…"),
                ) {
                    *go = Some(Go::Open);
                }
            } else {
                viewkit::empty_state(
                    ui,
                    ic::CUBE,
                    "No recent model matches the filter",
                    "Change or clear the filter above.",
                );
            }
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
                    ui.painter().hline(
                        ui.max_rect().x_range().shrink(10.0),
                        y,
                        Stroke::new(1.0, theme::card_stroke(dark).gamma_multiply(0.6)),
                    );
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
        // physics groups and component indices of the examples are derived from the models in the background
        omp::demos::demo_physics_prefetch();
        demo_component_index_prefetch();
        let phys: Option<&'static [Vec<Physics>]> = omp::demos::demo_physics_ready();
        let workflows = omp::demos::demo_workflows_ready();
        let comp_idx = demo_component_index_ready();
        if phys.is_none() || workflows.is_none() || (comp_idx.is_none() && !self.examples.components.is_empty()) {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
        }
        let mut load = None;
        let dark = ui.visuals().dark_mode;
        let accent = theme::accent(dark);
        let total_badge = format!("(total {})", demos.len());
        library_header_with_badge(
            ui,
            "Examples",
            Some(&total_badge),
            "Working models to run as they are or adapt: filter by workflow, dimension, complexity, physics, category and components.",
            egui::Id::unique("examples_search"),
            "Search examples…",
            &mut self.examples.filter,
        );
        ui.add_space(14.0);
        let f = self.examples.filter.trim().to_lowercase();
        let searching = !f.is_empty();
        // model descriptions are read in the background together with the physics groups and workflows
        let descs = omp::demos::demo_descriptions_ready();
        let phys_names = |i: usize| -> String {
            phys.and_then(|v| v.get(i))
                .map(|v| v.iter().map(|p| p.name().to_lowercase()).collect::<Vec<_>>().join(" "))
                .unwrap_or_default()
        };
        let text_ok: Vec<bool> = (0..demos.len())
            .map(|i| {
                if f.is_empty() {
                    return true;
                }
                let d = &demos[i];
                d.name.to_lowercase().contains(&f)
                    || d.id.to_lowercase().contains(&f)
                    || d.chrono.to_lowercase().contains(&f)
                    || d.topic.to_lowercase().contains(&f)
                    || d.dim.to_lowercase().contains(&f)
                    || d.complexity.name().to_lowercase().contains(&f)
                    || phys_names(i).contains(&f)
                    || workflows.and_then(|w| w.get(i)).is_some_and(|wk| {
                        super::ribbon::Workflow::from_model(*wk).title().to_lowercase().contains(&f)
                    })
                    || descs.and_then(|v| v.get(i)).is_some_and(|t| t.contains(&f))
            })
            .collect();

        // dimension and complexity filters (kept in the egui memory, not saved)
        let fid = egui::Id::unique("examples_filters");
        let mut xf: ExFilters = ui.data(|d| d.get_temp(fid)).unwrap_or_default();
        let sel_phys = if phys.is_some() { self.examples.physics } else { None };
        let phys_ok =
            |i: usize| sel_phys.is_none_or(|p| phys.is_some_and(|v| v.get(i).is_some_and(|x| x.contains(&p))));
        let comp_active = comp_idx.is_some() && !self.examples.components.is_empty();
        let comp_ok = |i: usize| {
            !comp_active
                || components_match(
                    comp_idx.and_then(|idx| idx.demo_kinds(i)),
                    &self.examples.components,
                    self.examples.comp_match_all,
                )
        };

        // tier 1: analysis workflow (default workflow each example opens in)
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Workflow").weak()));
            let wf_all_n = (0..demos.len())
                .filter(|&i| text_ok[i] && phys_ok(i) && comp_ok(i) && passes_chips(&demos[i], &xf))
                .count();
            if chip(ui, self.examples.workflow.is_none(), None, &format!("All ({wf_all_n})")).clicked() {
                self.examples.workflow = None;
                self.examples.topic = None;
            }
            match workflows {
                Some(wfs) => {
                    for wf in super::ribbon::Workflow::ALL {
                        let n = (0..demos.len())
                            .filter(|&i| {
                                text_ok[i]
                                    && phys_ok(i)
                                    && comp_ok(i)
                                    && passes_chips(&demos[i], &xf)
                                    && wfs.get(i).is_some_and(|w| super::ribbon::Workflow::from_model(*w) == wf)
                            })
                            .count();
                        if n == 0 && self.examples.workflow != Some(wf) {
                            continue;
                        }
                        let r = chip(
                            ui,
                            self.examples.workflow == Some(wf),
                            Some(wf.icon()),
                            &format!("{} ({n})", wf.title()),
                        )
                        .on_hover_text(format!("{n} examples open in {} — {}", wf.title(), wf.description()));
                        if r.clicked() {
                            self.examples.workflow = Some(wf);
                            self.examples.topic = None;
                        }
                    }
                }
                None => {
                    let (done, total) = omp::demos::demo_physics_progress();
                    ui.spinner();
                    let msg = if done > 0 && total > 0 {
                        format!("Sorting examples by workflow… ({done}/{total})")
                    } else {
                        "Sorting examples by workflow…".to_string()
                    };
                    ui.label(RichText::new(msg).weak());
                }
            }
        });
        ui.add_space(4.0);
        let sel_wf = if workflows.is_some() { self.examples.workflow } else { None };
        let wf_ok = |i: usize| {
            sel_wf.is_none_or(|wf| {
                workflows.is_some_and(|w| w.get(i).is_some_and(|wk| super::ribbon::Workflow::from_model(*wk) == wf))
            })
        };
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Dimension").weak()));
            let dim_all_n = demos
                .iter()
                .enumerate()
                .filter(|(i, d)| {
                    text_ok[*i] && wf_ok(*i) && phys_ok(*i) && comp_ok(*i) && xf.cx.is_none_or(|c| c == d.complexity)
                })
                .count();
            if chip(ui, xf.dim.is_none(), None, &format!("All ({dim_all_n})")).clicked() {
                xf.dim = None;
            }
            for dim in ["0D", "1D", "2D", "3D"] {
                let n = demos
                    .iter()
                    .enumerate()
                    .filter(|(i, d)| {
                        text_ok[*i]
                            && wf_ok(*i)
                            && phys_ok(*i)
                            && comp_ok(*i)
                            && d.has_dim(dim)
                            && xf.cx.is_none_or(|c| c == d.complexity)
                    })
                    .count();
                if n == 0 && xf.dim != Some(dim) {
                    continue;
                }
                if chip(ui, xf.dim == Some(dim), None, &format!("{dim} ({n})"))
                    .on_hover_text(format!(
                        "Examples with a {dim} part (a model can combine several dimensions, e.g. 0D+3D)"
                    ))
                    .clicked()
                {
                    xf.dim = if xf.dim == Some(dim) { None } else { Some(dim) };
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Complexity").weak()));
            let cx_all_n = demos
                .iter()
                .enumerate()
                .filter(|(i, d)| {
                    text_ok[*i] && wf_ok(*i) && phys_ok(*i) && comp_ok(*i) && xf.dim.is_none_or(|x| d.has_dim(x))
                })
                .count();
            if chip(ui, xf.cx.is_none(), None, &format!("All ({cx_all_n})")).clicked() {
                xf.cx = None;
            }
            for cx in omp::demos::Complexity::ALL {
                let n = demos
                    .iter()
                    .enumerate()
                    .filter(|(i, d)| {
                        text_ok[*i]
                            && wf_ok(*i)
                            && phys_ok(*i)
                            && comp_ok(*i)
                            && d.complexity == cx
                            && xf.dim.is_none_or(|x| d.has_dim(x))
                    })
                    .count();
                if n == 0 && xf.cx != Some(cx) {
                    continue;
                }
                let tip = match cx {
                    omp::demos::Complexity::Simple => "One concept, few components, usually an analytic check",
                    omp::demos::Complexity::Intermediate => "A realistic single-domain model or a small coupling",
                    omp::demos::Complexity::Advanced => {
                        "Coupled multiphysics, control, uncertainty or optimization studies, large models"
                    }
                    omp::demos::Complexity::Flagship => {
                        "Flagship-level multiphysics showcases for demonstrations and presentations"
                    }
                };
                if chip(ui, xf.cx == Some(cx), None, &format!("{} ({n})", cx.name())).on_hover_text(tip).clicked() {
                    xf.cx = if xf.cx == Some(cx) { None } else { Some(cx) };
                }
            }
        });
        ui.data_mut(|d| d.insert_temp(fid, xf));
        ui.add_space(4.0);
        // tier 2: Physics dropdown (left of Category), Category dropdown, and nested Components dropdown
        let phys_base_ok = |i: usize, d: &omp::demos::Demo| text_ok[i] && wf_ok(i) && comp_ok(i) && passes_chips(d, &xf);
        let phys_total = demos.iter().enumerate().filter(|(i, d)| phys_base_ok(*i, d)).count();
        let phys_counts: Vec<(Physics, usize)> = match phys {
            Some(ph) => Physics::ALL
                .into_iter()
                .filter_map(|p| {
                    let n = demos
                        .iter()
                        .enumerate()
                        .filter(|(i, d)| phys_base_ok(*i, d) && ph.get(*i).is_some_and(|v| v.contains(&p)))
                        .count();
                    (n > 0 || self.examples.physics == Some(p)).then_some((p, n))
                })
                .collect(),
            None => Vec::new(),
        };
        let mut phys_changed = false;
        let sel_phys_now = if phys.is_some() { self.examples.physics } else { None };
        let phys_ok_now =
            |i: usize| sel_phys_now.is_none_or(|p| phys.is_some_and(|v| v.get(i).is_some_and(|x| x.contains(&p))));
        let pass_other = |i: usize, d: &omp::demos::Demo| {
            text_ok[i] && wf_ok(i) && phys_ok_now(i) && comp_ok(i) && passes_chips(d, &xf)
        };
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
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Filters").weak()));
            // Physics dropdown (to the left of Category)
            let cur_phys = match self.examples.physics {
                Some(p) => {
                    let n = phys_counts.iter().find(|x| x.0 == p).map_or(0, |x| x.1);
                    format!("{} ({n})", p.short())
                }
                None => format!("All physics ({phys_total})"),
            };
            let phys_ic = self.examples.physics.map(icons::physics).unwrap_or(ic::FILTER);
            let mut patoms = egui::Atoms::new(icons::atom_sized(phys_ic, 15.0));
            patoms.push_right(RichText::new(cur_phys));
            patoms.push_right(icons::atom_sized(ic::CHEVRON_DOWN, 12.0));
            let pr = ui.menu_button(patoms, |ui| {
                ui.set_min_width(220.0);
                egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                    if ui.selectable_label(self.examples.physics.is_none(), format!("All ({phys_total})")).clicked() {
                        self.examples.physics = None;
                        self.examples.topic = None;
                        phys_changed = true;
                        ui.close();
                    }
                    ui.separator();
                    if phys.is_some() {
                        for &(p, n) in &phys_counts {
                            let label = (icons::atom_sized(icons::physics(p), 14.0), format!("{} ({n})", p.short()));
                            if ui
                                .selectable_label(self.examples.physics == Some(p), label)
                                .on_hover_text(format!(
                                    "{n} examples simulate {}; an example can belong to several physics",
                                    p.name().to_lowercase()
                                ))
                                .clicked()
                            {
                                self.examples.physics = Some(p);
                                self.examples.topic = None;
                                phys_changed = true;
                                ui.close();
                            }
                        }
                    } else {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(RichText::new("Sorting examples by physics…").small().weak());
                        });
                    }
                });
            });
            pr.response.on_hover_text("Filter the examples by simulated physics domain");
            if self.examples.physics.is_some()
                && ui
                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).small())
                    .on_hover_text("Show all physics")
                    .clicked()
            {
                self.examples.physics = None;
                self.examples.topic = None;
                phys_changed = true;
            }
            ui.add_space(6.0);
            // Category dropdown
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
            if self.examples.topic.is_some()
                && ui
                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).small())
                    .on_hover_text("Show all categories")
                    .clicked()
            {
                self.examples.topic = None;
            }
            ui.add_space(6.0);
            let comp_scope: Vec<bool> = (0..demos.len())
                .map(|i| {
                    let d = &demos[i];
                    text_ok[i]
                        && wf_ok(i)
                        && phys_ok_now(i)
                        && passes_chips(d, &xf)
                        && self.examples.topic.is_none_or(|t| t == d.topic)
                })
                .collect();
            self.components_filter_menu(ui, comp_idx, &comp_scope);
        });
        if phys_changed {
            ui.ctx().request_repaint();
        }
        if comp_idx.is_none() && !self.examples.components.is_empty() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new("Indexing examples by component…").small().weak());
            });
        }
        if searching {
            ui.label(RichText::new("The search narrows the selected filters; it looks into name, category, id, description, workflow and physics.").small().weak());
        }
        ui.add_space(10.0);
        // the examples that pass the filters, grouped by topic in alphabetical order (as in the menu)
        let mut order: Vec<&'static str> = vec![];
        for d in &demos {
            if !order.contains(&d.topic) {
                order.push(d.topic);
            }
        }
        order.sort_by_key(|t| (*t != "Applications", t.to_lowercase()));
        // recompute component & physics match predicates in case a dropdown changed selection this frame
        let sel_phys_final = if phys.is_some() { self.examples.physics } else { None };
        let phys_ok_final =
            |i: usize| sel_phys_final.is_none_or(|p| phys.is_some_and(|v| v.get(i).is_some_and(|x| x.contains(&p))));
        let comp_active = comp_idx.is_some() && !self.examples.components.is_empty();
        let mut list: Vec<usize> = (0..demos.len())
            .filter(|i| {
                let d = &demos[*i];
                let c_ok = !comp_active
                    || components_match(
                        comp_idx.and_then(|idx| idx.demo_kinds(*i)),
                        &self.examples.components,
                        self.examples.comp_match_all,
                    );
                text_ok[*i]
                    && wf_ok(*i)
                    && phys_ok_final(*i)
                    && c_ok
                    && passes_chips(d, &xf)
                    && self.examples.topic.is_none_or(|t| t == d.topic)
            })
            .collect();
        // by category, then from simple to advanced, then by name
        list.sort_by_key(|i| {
            (
                order.iter().position(|t| *t == demos[*i].topic).unwrap_or(0),
                demos[*i].complexity,
                demos[*i].name.to_lowercase(),
            )
        });
        // details of the selected example on the right, the list on the left
        detail_panel("ex_detail", ui.available_width()).show(ui, |ui| {
            let Some(d) = demos.get(self.examples.selected) else { return };
            let sel = self.examples.selected;
            let summary: Option<(std::borrow::Cow<'_, str>, usize, usize)> =
                if let Some((raw_desc, nc, ncon)) = omp::demos::demo_summary_ready(sel) {
                    Some((std::borrow::Cow::Borrowed(raw_desc), nc, ncon))
                } else if let Some((desc, nc, ncon)) = self.examples.descriptions.get(&sel) {
                    Some((std::borrow::Cow::Owned(desc.clone()), *nc, *ncon))
                } else {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
                    None
                };
            egui::ScrollArea::vertical().id_salt("ex_detail").auto_shrink([false, false]).show(ui, |ui| {
                let wpx = ui.available_width();
                let (r, resp) = ui.allocate_exact_size(vec2(wpx, wpx / THUMB_ASPECT), Sense::click());
                paint_thumb(ui, &mut self.examples, sel, r, theme::r_md());
                if resp.on_hover_text("Double-click to open").double_clicked() {
                    load = Some(sel);
                }
                ui.add_space(10.0);
                ui.label(theme::semibold(d.name).size(19.0).color(theme::ink_primary(dark)));
                ui.label(
                    RichText::new(format!("{} · {} · {}", d.dim, d.topic, d.complexity.name()))
                        .color(theme::ink_muted(dark)),
                );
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
                if open_button(ui, "Open example", "Open the example in a new tab") {
                    load = Some(sel);
                }
                ui.add_space(10.0);
                if !d.chrono.is_empty() {
                    ui.label(
                        RichText::new(format!("Based on Project Chrono's {}", d.chrono))
                            .small()
                            .color(theme::info(dark)),
                    );
                    ui.add_space(4.0);
                }
                if let Some((desc, nc, ncon)) = &summary {
                    // description: markdown, links go to the documentation (picked up by the app each frame)
                    if let Some(link) = super::markdown::show(ui, ("ex_desc", sel), desc) {
                        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("omp_doc_nav"), link));
                    }
                    ui.add_space(8.0);
                    ui.label(RichText::new(format!("{nc} components · {ncon} connections")).small().weak());
                } else {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new("Loading example details…").small().weak());
                    });
                }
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
                let is_sel = self.examples.selected == *i;
                let r = example_row(
                    ui,
                    &mut self.examples,
                    *i,
                    w,
                    d.name,
                    &format!("{} · {} · {}", d.dim, d.topic, d.complexity.name()),
                    is_sel,
                );
                if r.clicked() {
                    self.examples.selected = *i;
                }
                if r.double_clicked() {
                    load = Some(*i);
                }
            }
            if list.is_empty() {
                viewkit::empty_state(
                    ui,
                    ic::CUBE,
                    "No example matches",
                    "Change the search text or remove a filter.",
                );
            }
            ui.add_space(16.0);
        });
        load
    }

    /// "Components" dropdown menu button in the Example Library filter bar, exposing the exact
    /// togglable hierarchy of the model builder's component library with tri-state checkboxes.
    fn components_filter_menu(
        &mut self,
        ui: &mut egui::Ui,
        comp_idx: Option<&DemoComponentIndex>,
        demo_mask: &[bool],
    ) {
        let dark = ui.visuals().dark_mode;
        let accent = theme::accent(dark);
        let nsel = self.examples.components.len();
        let btn_text = if nsel > 0 { format!("Components ({nsel})") } else { "Components".to_string() };
        let mut atoms = if nsel > 0 {
            egui::Atoms::new(icons::atom_colored(ic::LIBRARY, 15.0, accent))
        } else {
            egui::Atoms::new(icons::atom_sized(ic::LIBRARY, 15.0))
        };
        atoms.push_right(if nsel > 0 {
            RichText::new(btn_text).color(accent).strong()
        } else {
            RichText::new(btn_text)
        });
        atoms.push_right(icons::atom_sized(ic::CHEVRON_DOWN, 12.0));

        let selected = &mut self.examples.components;
        let match_all = &mut self.examples.comp_match_all;
        let comp_search = &mut self.examples.comp_search;
        let by_dim_tree = &mut self.examples.comp_by_dim_tree;
        let comp_dims = &mut self.examples.comp_dims;
        let comp_phys = &mut self.examples.comp_phys;

        let menu = egui::containers::menu::MenuButton::new(atoms).config(
            egui::containers::menu::MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside),
        );
        let (btn, _) = menu.ui(ui, |ui| {
            ui.set_min_width(370.0);
            ui.set_max_width(440.0);
            // row 1: standardized search input + clear selection
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let sw = (ui.available_width() - 56.0).max(160.0);
                ui.allocate_ui(vec2(sw, 24.0), |ui| {
                    viewkit::search_box(ui, egui::Id::unique("ex_comp_search"), comp_search, "Search components…", None);
                });
                if ui
                    .add_enabled(!selected.is_empty(), egui::Button::new("Clear").small())
                    .on_hover_text("Clear all selected components")
                    .on_disabled_hover_text("No component is selected")
                    .clicked()
                {
                    selected.clear();
                }
            });
            // row 2: tree arrangement toggle (exact mirror of model builder) + Match: Any | All
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let (tree_lbl, tree_tip) = if *by_dim_tree {
                    ("Tree: Dimension", "The tree is organized by dimension, then component type; the filter buttons select physics.\nClick to switch to dimension filters and a physics tree.")
                } else {
                    ("Tree: Physics", "The tree is organized by physics, then component type; the filter buttons select dimension.\nClick to switch to physics filters and a dimension tree.")
                };
                if ui.add(icons::button(ic::FILTER, tree_lbl)).on_hover_text(tree_tip).clicked() {
                    *by_dim_tree = !*by_dim_tree;
                }
                ui.separator();
                ui.label(RichText::new("Match:").small().weak());
                ui.scope(|ui| viewkit::segmented(ui, match_all, &[(false, "Any"), (true, "All")]))
                    .response
                    .on_hover_text("Any: at least one selected component. All: every selected component");
            });
            // row 3: dimension / physics sub-filter chips matching the model builder sidebar
            let idx = comp_index();
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                if *by_dim_tree {
                    if ui.selectable_label(comp_phys.is_empty(), "All").on_hover_text("Show components of every physics type").clicked() {
                        comp_phys.clear();
                    }
                    for ph in Physics::ALL {
                        let on = comp_phys.contains(&ph);
                        let n = idx.iter().filter(|e| e.phys.contains(&ph)).count();
                        if ui
                            .selectable_label(on, (icons::atom(icons::physics(ph)), ph.short()))
                            .on_hover_text(format!("{}: {n} components; click to toggle", ph.name()))
                            .clicked()
                        {
                            if on {
                                comp_phys.remove(&ph);
                            } else {
                                comp_phys.insert(ph);
                            }
                        }
                    }
                } else {
                    if ui.selectable_label(*comp_dims == 0, "All").on_hover_text("Show components of every dimension").clicked() {
                        *comp_dims = 0;
                    }
                    for (i, dim) in Dim::ALL.into_iter().enumerate() {
                        let bit = 1u8 << i;
                        let on = *comp_dims & bit != 0;
                        let n = idx.iter().filter(|e| e.def.in_dim(dim)).count();
                        let col = theme::dim_color(dim, dark);
                        if ui
                            .selectable_label(on, RichText::new(dim.short()).color(col).strong())
                            .on_hover_text(format!("{}: {n} components; click to toggle", dim.name()))
                            .clicked()
                        {
                            *comp_dims ^= bit;
                        }
                    }
                }
            });
            ui.separator();
            if comp_idx.is_none() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new("Indexing examples for component counts…").small().weak());
                });
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            }

            let q = comp_search.trim().to_lowercase();
            let phys_sub: BTreeSet<Physics> = if *by_dim_tree { comp_phys.clone() } else { BTreeSet::new() };
            let dims_sub = if *by_dim_tree { 0 } else { *comp_dims };
            let matches_entry = |e: &CompEntry| {
                (dims_sub == 0 || Dim::ALL.iter().enumerate().any(|(i, d)| dims_sub & (1u8 << i) != 0 && e.def.in_dim(*d)))
                    && (phys_sub.is_empty() || e.phys.iter().any(|p| phys_sub.contains(p)))
                    && (q.is_empty() || e.hay.contains(&q))
            };
            let filtering = !q.is_empty() || dims_sub != 0 || !phys_sub.is_empty();
            // Auto-expand matching branches once when search/filters change, then allow manual collapsing.
            let last_filter_id = egui::Id::unique("ex_comp_tree_last_filter");
            let filter_key = (*by_dim_tree, q.clone(), dims_sub, phys_sub.clone());
            let prev_key: Option<(bool, String, u8, BTreeSet<Physics>)> = ui.data(|d| d.get_temp(last_filter_id));
            let filter_changed = prev_key.as_ref() != Some(&filter_key);
            if filter_changed {
                ui.data_mut(|d| d.insert_temp(last_filter_id, filter_key));
            }
            let force_open = filtering && filter_changed;

            egui::ScrollArea::vertical().id_salt("ex_comp_tree").max_height(420.0).show(ui, |ui| {
                let mut any_shown = false;

                // 1. CMOS standard cells (shown when Electrical or All physics, and 0D or All dims)
                let stdcells_allowed = (phys_sub.is_empty() || phys_sub.contains(&Physics::Electric)) && (dims_sub == 0 || dims_sub & 1 != 0);
                if stdcells_allowed {
                    let std_entries: Vec<(&'static str, &'static str, &'static str)> = omp::circuit::stdcells::STDCELL_NAMES
                        .iter()
                        .copied()
                        .map(|name| {
                            let (label, summary) = Self::stdcell_meta(name);
                            (name, label, summary)
                        })
                        .filter(|(name, label, summary)| {
                            q.is_empty()
                                || name.contains(&q)
                                || label.to_lowercase().contains(&q)
                                || summary.to_lowercase().contains(&q)
                                || "cmos standard cells stdcell".contains(&q)
                        })
                        .collect();
                    if !std_entries.is_empty() {
                        any_shown = true;
                        let desc_keys: Vec<String> = std_entries.iter().map(|(n, _, _)| stdcell_filter_key(n)).collect();
                        let sub_col = theme::subassembly(dark);
                        comp_tree_branch(
                            ui,
                            egui::Id::unique("ex_comp_branch_stdcells"),
                            false,
                            force_open,
                            selected,
                            &desc_keys,
                            None,
                            RichText::new("CMOS standard cells").strong().color(sub_col),
                            |ui, selected| {
                                for (name, label, summary) in &std_entries {
                                    let key = stdcell_filter_key(name);
                                    let count = comp_idx.map(|ci| ci.count_using_in(&key, demo_mask));
                                    let tip = format!("{label} ({name})\n{summary}");
                                    comp_tree_leaf(ui, selected, &key, icons::physics(Physics::Electric), label, count, &tip);
                                }
                            },
                        );
                    }
                }

                // 2. Main tree: Physics -> CompType -> Leaves OR Dimension -> CompType -> Leaves
                let items: Vec<&CompEntry> = idx.iter().filter(|e| e.def.cat != Cat::Vehicle && matches_entry(e)).collect();
                if *by_dim_tree {
                    for dim in Dim::ALL {
                        let of_dim: Vec<&CompEntry> = items.iter().filter(|e| e.def.in_dim(dim)).copied().collect();
                        if of_dim.is_empty() {
                            continue;
                        }
                        any_shown = true;
                        let desc_keys: Vec<String> = of_dim.iter().map(|e| e.def.kind.to_string()).collect();
                        let col = theme::dim_color(dim, dark);
                        comp_tree_branch(
                            ui,
                            egui::Id::unique(("ex_comp_branch_dim", dim)),
                            dim == Dim::D3,
                            force_open,
                            selected,
                            &desc_keys,
                            None,
                            RichText::new(dim.name()).color(col).strong(),
                            |ui, selected| {
                                comp_tree_types(ui, dim.short(), &of_dim, force_open, selected, comp_idx, demo_mask);
                            },
                        );
                    }
                } else {
                    for ph in Physics::ALL {
                        let of_ph: Vec<&CompEntry> = items.iter().filter(|e| e.phys.contains(&ph)).copied().collect();
                        if of_ph.is_empty() {
                            continue;
                        }
                        any_shown = true;
                        let desc_keys: Vec<String> = of_ph.iter().map(|e| e.def.kind.to_string()).collect();
                        let ph_name = format!("{ph:?}");
                        let ic_col = ui.visuals().text_color();
                        comp_tree_branch(
                            ui,
                            egui::Id::unique(("ex_comp_branch_phys", ph)),
                            ph == Physics::Mechanics,
                            force_open,
                            selected,
                            &desc_keys,
                            Some((icons::physics(ph), ic_col)),
                            RichText::new(ph.name()).strong(),
                            |ui, selected| {
                                comp_tree_types(ui, &ph_name, &of_ph, force_open, selected, comp_idx, demo_mask);
                            },
                        );
                    }
                }

                // 3. Vehicle · Chrono::Vehicle (own group with 4 sub-groups, exact match to model builder)
                let veh: Vec<&CompEntry> = idx.iter().filter(|e| e.def.cat == Cat::Vehicle && matches_entry(e)).collect();
                if !veh.is_empty() {
                    any_shown = true;
                    let vcol = theme::domain_color(Domain::Vehicle, dark);
                    let desc_keys: Vec<String> = veh.iter().map(|e| e.def.kind.to_string()).collect();
                    comp_tree_branch(
                        ui,
                        egui::Id::unique("ex_comp_branch_veh"),
                        false,
                        force_open,
                        selected,
                        &desc_keys,
                        Some((ic::VEHICLE, vcol)),
                        RichText::new("Vehicle · Chrono::Vehicle").color(vcol).strong(),
                        |ui, selected| {
                            for g in ["Vehicles", "Subsystems (templates)", "Terrain & drivers", "Vehicle analyses"] {
                                let sub: Vec<&CompEntry> = veh.iter().filter(|e| omp::vehicle::group(e.def.kind) == g).copied().collect();
                                if sub.is_empty() {
                                    continue;
                                }
                                let sub_keys: Vec<String> = sub.iter().map(|e| e.def.kind.to_string()).collect();
                                comp_tree_branch(
                                    ui,
                                    egui::Id::unique(("ex_comp_branch_vehg", g)),
                                    g == "Vehicles",
                                    force_open,
                                    selected,
                                    &sub_keys,
                                    None,
                                    RichText::new(g).strong(),
                                    |ui, selected| {
                                        for e in &sub {
                                            let count = comp_idx.map(|ci| ci.count_using_in(e.def.kind, demo_mask));
                                            let tip = format!("{}\n{}", e.def.description, e.def.physics_ref());
                                            comp_tree_leaf(ui, selected, e.def.kind, icons::kind(e.def.kind), e.def.name, count, &tip);
                                        }
                                    },
                                );
                            }
                        },
                    );
                }

                if !any_shown {
                    ui.label(RichText::new("No components match the search.").weak());
                }
            });
        });
        btn.on_hover_text(
            "Filter examples by specific components (same hierarchy as the model builder's component library)",
        );

        if !self.examples.components.is_empty() {
            if ui
                .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).small())
                .on_hover_text("Clear component filter")
                .clicked()
            {
                self.examples.components.clear();
            }
            let summary = if self.examples.components.len() == 1 {
                let only =
                    self.examples.components.iter().next().map(|s| filter_key_display_name(s)).unwrap_or_default();
                only
            } else if self.examples.comp_match_all {
                format!("all {} selected", self.examples.components.len())
            } else {
                format!("any of {}", self.examples.components.len())
            };
            if !summary.is_empty() {
                ui.label(RichText::new(summary).small().weak());
            }
        }
    }
}

// ---- building blocks -----------------------------------------------------------------------

/// Title, one-line explanation and search box of a model library page; the search box moves below
/// the text on narrow windows, so that the two never collide.
pub(super) fn library_header(
    ui: &mut egui::Ui,
    title: &str,
    sub: &str,
    search_id: egui::Id,
    hint: &str,
    filter: &mut String,
) {
    library_header_with_badge(ui, title, None, sub, search_id, hint, filter);
}

/// Like [`library_header`], with an optional muted suffix displayed immediately to the right of
/// the header title (e.g. `"(total 312)"`).
pub(super) fn library_header_with_badge(
    ui: &mut egui::Ui,
    title: &str,
    badge: Option<&str>,
    sub: &str,
    search_id: egui::Id,
    hint: &str,
    filter: &mut String,
) {
    let dark = ui.visuals().dark_mode;
    let text = |ui: &mut egui::Ui| {
        if let Some(b) = badge {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.label(theme::semibold(title).size(26.0).color(theme::ink_primary(dark)));
                ui.label(RichText::new(b).size(15.0).color(theme::ink_muted(dark)));
            });
        } else {
            ui.label(theme::semibold(title).size(26.0).color(theme::ink_primary(dark)));
        }
        ui.add(egui::Label::new(RichText::new(sub).color(theme::ink_muted(dark)).size(13.5)).wrap());
    };
    if ui.available_width() < 780.0 {
        text(ui);
        ui.add_space(theme::SP_SM);
        ui.allocate_ui(vec2(300.0_f32.min(ui.available_width()), theme::ctl_h()), |ui| {
            viewkit::search_box(ui, search_id, filter, hint, None);
        });
    } else {
        ui.horizontal(|ui| {
            let search_w = 280.0;
            let title_w = (ui.available_width() - search_w - 16.0).max(200.0);
            ui.allocate_ui(vec2(title_w, 56.0), |ui| {
                ui.vertical(text);
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.allocate_ui(vec2(search_w, theme::ctl_h()), |ui| {
                    viewkit::search_box(ui, search_id, filter, hint, None);
                });
            });
        });
    }
}

/// Resizable details panel on the right of a model library of width `full`.
pub(super) fn detail_panel(id: &'static str, full: f32) -> egui::Panel {
    egui::Panel::right(id)
        .default_size((full * 0.42).clamp(320.0, 560.0))
        .size_range(280.0..=(full * 0.6).max(300.0))
        .resizable(true)
        .frame(egui::Frame::new().inner_margin(Margin { left: 18, right: 0, top: 0, bottom: 0 }))
}

/// Primary "open" button of a details panel; true when clicked.
pub(super) fn open_button(ui: &mut egui::Ui, label: &str, tip: &str) -> bool {
    let dark = ui.visuals().dark_mode;
    let open_bg = theme::solid_accent_bg(dark);
    let open_ink = theme::on_solid(open_bg);
    ui.scope(|ui| {
        ui.spacing_mut().button_padding = vec2(16.0, 8.0);
        let b = egui::Button::new((
            icons::atom_colored(ic::FOLDER_OPEN, 16.0, open_ink),
            theme::semibold(label).color(open_ink),
        ))
        .fill(open_bg)
        .corner_radius(theme::r_sm());
        ui.add(b).on_hover_text(tip).clicked()
    })
    .inner
}

/// Background of a selected or hovered row of a model library list.
pub(super) fn row_background(ui: &egui::Ui, rect: Rect, selected: bool, hovered: bool) {
    let dark = ui.visuals().dark_mode;
    let r = theme::r_md() as f32;
    if selected {
        ui.painter().rect(rect, r, theme::sel_bg(dark), Stroke::new(1.0, theme::sel_line(dark)), StrokeKind::Inside);
    } else if hovered {
        ui.painter().rect_filled(rect, r, theme::hover_fill(dark));
    }
}

/// Text on one line, cut with "…" to `width`.
pub(super) fn one_line(
    ui: &egui::Ui,
    text: &str,
    font: FontId,
    color: Color32,
    width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(10.0));
    ui.painter().layout_job(job)
}

/// Text wrapped cleanly up to two lines on word boundaries (ellipsized only if longer than 2 lines).
fn two_lines(ui: &egui::Ui, text: &str, font: FontId, color: Color32, width: f32) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple(text.to_owned(), font, color, width.max(10.0));
    job.wrap = egui::text::TextWrapping {
        max_width: width.max(10.0),
        max_rows: 2,
        break_anywhere: false,
        overflow_character: Some('…'),
    };
    ui.painter().layout_job(job)
}

/// Big page title with a one-line subtitle.
fn page_title(ui: &mut egui::Ui, title: &str, sub: &str) {
    let dark = ui.visuals().dark_mode;
    ui.label(theme::semibold(title).size(26.0).color(theme::ink_primary(dark)));
    ui.label(RichText::new(sub).color(theme::ink_muted(dark)).size(13.5));
    ui.add_space(18.0);
}

/// Section heading with an optional link on the right; true when the link is clicked.
fn section(ui: &mut egui::Ui, title: &str, link: Option<&str>) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut clicked = false;
    ui.horizontal(|ui| {
        ui.label(theme::semibold(title).size(16.0).color(theme::ink_primary(dark)));
        if let Some(l) = link {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let col = theme::accent(dark);
                clicked = ui
                    .add(
                        egui::Button::new((
                            RichText::new(l).color(col),
                            icons::atom_colored(ic::CHEVRON_RIGHT, 13.0, col),
                        ))
                        .frame_when_inactive(false),
                    )
                    .clicked();
            });
        }
    });
    ui.add_space(8.0);
    clicked
}

/// Frame of the recent-model tables.
fn table_frame(dark: bool) -> egui::Frame {
    egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_lg())
        .inner_margin(Margin::symmetric(6, 4))
}

/// Full-width clickable row of the sidebar; `paint` draws its contents (with the text color).
fn nav_row(ui: &mut egui::Ui, h: f32, selected: bool, paint: impl FnOnce(&egui::Ui, Rect, Color32)) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click());
    let dark = ui.visuals().dark_mode;
    let col = if selected { theme::tree_sel_fg(dark) } else { theme::ink_primary(dark) };
    let r = theme::r_md() as f32;
    if selected {
        ui.painter().rect(rect, r, theme::sel_bg(dark), Stroke::new(1.0, theme::sel_line(dark)), StrokeKind::Inside);
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, r, theme::hover_fill(dark));
    }
    paint(ui, rect, col);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Sidebar item: icon, label and a right-aligned note (shortcut or count).
fn nav_item(ui: &mut egui::Ui, icon: Icon, label: &str, right: Option<&str>, selected: bool) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    nav_row(ui, 32.0, selected, |ui, rect, col| {
        let p = ui.painter();
        icons::paint(p, Rect::from_center_size(pos2(rect.left() + 18.0, rect.center().y), vec2(15.0, 15.0)), icon, col);
        let font = if selected { theme::font_medium(13.5) } else { FontId::proportional(13.5) };
        p.text(pos2(rect.left() + 36.0, rect.center().y), Align2::LEFT_CENTER, label, font, col);
        if let Some(r) = right {
            p.text(
                pos2(rect.right() - 10.0, rect.center().y),
                Align2::RIGHT_CENTER,
                r,
                FontId::proportional(12.0),
                if selected { col } else { theme::ink_muted(dark) },
            );
        }
    })
}

/// Divider between sidebar groups.
fn nav_sep(ui: &mut egui::Ui) {
    let dark = ui.visuals().dark_mode;
    ui.add_space(8.0);
    let y = ui.cursor().top();
    let x = ui.max_rect().x_range().shrink(8.0);
    ui.painter().hline(x, y, Stroke::new(1.0, theme::border_subtle(dark)));
    ui.add_space(9.0);
}

/// Card with an icon tile, a title and a subtitle (Start page actions).
fn action_card(
    ui: &mut egui::Ui,
    size: egui::Vec2,
    icon: Icon,
    title: &str,
    sub: &str,
    primary: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let dark = ui.visuals().dark_mode;
    let accent = theme::accent(dark);
    let hov = resp.hovered();
    let p = ui.painter();
    let fill = if primary {
        theme::sel_bg(dark)
    } else if hov {
        theme::hover_fill(dark)
    } else {
        theme::panel_fill(dark)
    };
    let stroke = if primary {
        Stroke::new(1.5, theme::sel_line(dark))
    } else if hov {
        Stroke::new(1.0, accent)
    } else {
        Stroke::new(1.0, theme::border_default(dark))
    };
    p.rect(rect, theme::r_lg() as f32, fill, stroke, StrokeKind::Inside);
    let tile = Rect::from_min_size(pos2(rect.left() + 14.0, rect.center().y - 19.0), vec2(38.0, 38.0));
    let tile_bg = if primary { theme::solid_accent_bg(dark) } else { theme::sel_bg(dark) };
    let icon_col = if primary { theme::on_solid(tile_bg) } else { accent };
    p.rect_filled(tile, theme::r_md() as f32, tile_bg);
    icons::paint(p, tile.shrink(9.0), icon, icon_col);
    let x0 = tile.right() + 12.0;
    let tw = rect.right() - x0 - 12.0;
    let tcol = if primary { theme::tree_sel_fg(dark) } else { theme::ink_primary(dark) };
    let g1 = one_line(ui, title, theme::font_semibold(14.5), tcol, tw);
    let g2 = two_lines(ui, sub, FontId::proportional(12.0), theme::ink_muted(dark), tw);
    let h = g1.size().y + 3.0 + g2.size().y;
    let y0 = rect.center().y - h * 0.5;
    let h1 = g1.size().y;
    p.galley(pos2(x0, y0), g1, Color32::PLACEHOLDER);
    p.galley(pos2(x0, y0 + h1 + 3.0), g2, Color32::PLACEHOLDER);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(sub)
}

/// Dimension and complexity filters of the example library (kept in the egui memory).
#[derive(Clone, Copy, Default)]
struct ExFilters {
    /// "0D" .. "3D" (None: all)
    dim: Option<&'static str>,
    cx: Option<omp::demos::Complexity>,
}

/// Resets the temporary dimension/complexity filters of the example library (used when jumping
/// from component documentation to the filtered Example Library).
pub(super) fn clear_ex_filters(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique("examples_filters"), ExFilters::default()));
}

/// Whether a model passes the dimension and complexity chips (`None`: no restriction).
fn passes_chips(d: &omp::demos::Demo, xf: &ExFilters) -> bool {
    xf.dim.is_none_or(|x| d.has_dim(x)) && xf.cx.is_none_or(|c| c == d.complexity)
}

/// Whether example `d` is listed: it passes the physics chip (`phys_ok`), the dimension and complexity chips, the
/// category `topic` (None: all), and the text search `query`, which is trimmed and lower case (empty: no search) and
/// is looked for in name, id, Chrono demo, category, dimensions, complexity, physics (`phys_names`, lower case, computed
/// only when needed) and the lower-case model description `desc`.
#[cfg(test)]
fn example_matches(
    d: &omp::demos::Demo,
    xf: &ExFilters,
    phys_ok: bool,
    topic: Option<&str>,
    query: &str,
    phys_names: impl Fn() -> String,
    desc: Option<&str>,
) -> bool {
    example_matches_with_components(d, xf, phys_ok, topic, true, query, phys_names, desc)
}

/// Full example filter predicate combining physics, dimension, complexity, category, component
/// filter (`comp_ok`) and text search.
#[cfg(test)]
fn example_matches_with_components(
    d: &omp::demos::Demo,
    xf: &ExFilters,
    phys_ok: bool,
    topic: Option<&str>,
    comp_ok: bool,
    query: &str,
    phys_names: impl Fn() -> String,
    desc: Option<&str>,
) -> bool {
    let text_ok = query.is_empty()
        || d.name.to_lowercase().contains(query)
        || d.id.to_lowercase().contains(query)
        || d.chrono.to_lowercase().contains(query)
        || d.topic.to_lowercase().contains(query)
        || d.dim.to_lowercase().contains(query)
        || d.complexity.name().to_lowercase().contains(query)
        || phys_names().contains(query)
        || desc.is_some_and(|t| t.contains(query));
    text_ok && phys_ok && comp_ok && passes_chips(d, xf) && topic.is_none_or(|t| t == d.topic)
}

// ---- Demo-component index & component filter tree ------------------------------------------

/// Synthetic filter key for a built-in CMOS standard-cell subassembly (e.g. `"stdcell:cmos_inv"`).
pub(super) fn stdcell_filter_key(name: &str) -> String {
    format!("stdcell:{name}")
}

/// Collects all component `kind` strings used anywhere in `project`: top-level `project.components`,
/// any open `project.nav` frames, and recursively all nested `project.subs` definitions (including
/// swappable-fidelity `variants`), guarding against reference cycles. Built-in CMOS standard-cell
/// subassemblies are also recorded under `"stdcell:<name>"`.
#[cfg(test)]
pub(super) fn collect_project_component_kinds(project: &omp::model::Project) -> HashSet<String> {
    omp::demos::collect_component_kinds(project)
}

/// Cached index mapping each demo index to all component kinds it uses, plus the reverse index
/// from component kind (or `"stdcell:<name>"`) to matching demo indices sorted by demo name.
pub(super) struct DemoComponentIndex {
    by_demo: Vec<HashSet<String>>,
    by_kind: HashMap<String, Vec<usize>>,
}

impl DemoComponentIndex {
    fn from_demo_kinds(demos: &[omp::demos::Demo], by_demo: Vec<HashSet<String>>) -> Self {
        let mut by_kind: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, kinds) in by_demo.iter().enumerate() {
            for k in kinds {
                by_kind.entry(k.clone()).or_default().push(i);
            }
        }
        for list in by_kind.values_mut() {
            list.sort_by_key(|&i| (demos.get(i).map(|d| d.name.to_lowercase()).unwrap_or_default(), i));
        }
        Self { by_demo, by_kind }
    }

    /// Demo indices using `kind` (sorted alphabetically by demo name).
    pub(super) fn demos_using(&self, kind: &str) -> &[usize] {
        self.by_kind.get(kind).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Number of demos using `kind`.
    #[cfg(test)]
    pub(super) fn count_using(&self, kind: &str) -> usize {
        self.demos_using(kind).len()
    }

    /// Number of demos matching `mask` that use `kind`.
    pub(super) fn count_using_in(&self, kind: &str, mask: &[bool]) -> usize {
        self.demos_using(kind).iter().filter(|&&i| mask.get(i).copied().unwrap_or(false)).count()
    }

    /// Component kinds used by demo `demo_idx`.
    pub(super) fn demo_kinds(&self, demo_idx: usize) -> Option<&HashSet<String>> {
        self.by_demo.get(demo_idx)
    }
}

static DEMO_COMP_INDEX: OnceLock<DemoComponentIndex> = OnceLock::new();

/// Builds (once) and returns the cached demo-component index, reusing the layout-free metadata
/// pass shared with `omp::demos::demo_physics`.
fn demo_component_index() -> &'static DemoComponentIndex {
    DEMO_COMP_INDEX.get_or_init(|| {
        let demos = omp::demos::demos();
        let by_demo = omp::demos::demo_component_kinds().to_vec();
        DemoComponentIndex::from_demo_kinds(&demos, by_demo)
    })
}

/// Returns the cached demo-component index if it has finished building.
pub(super) fn demo_component_index_ready() -> Option<&'static DemoComponentIndex> {
    DEMO_COMP_INDEX.get()
}

/// Starts building the demo-component index on a background thread (once).
pub(super) fn demo_component_index_prefetch() {
    if DEMO_COMP_INDEX.get().is_some() {
        return;
    }
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("omp-demo-comp-idx".into()).stack_size(64 << 20).spawn(|| {
            let _ = demo_component_index();
        });
    });
}

/// Tri-state checkbox status of a parent node in the component filter tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckState {
    Unchecked,
    Indeterminate,
    Checked,
}

fn check_state(selected: &BTreeSet<String>, descendants: &[String]) -> CheckState {
    if descendants.is_empty() {
        return CheckState::Unchecked;
    }
    let n = descendants.iter().filter(|k| selected.contains(k.as_str())).count();
    if n == 0 {
        CheckState::Unchecked
    } else if n == descendants.len() {
        CheckState::Checked
    } else {
        CheckState::Indeterminate
    }
}

/// Toggles all `descendants` of a parent node: if all are currently selected, unselects all of
/// them; otherwise selects every descendant.
fn toggle_descendants(selected: &mut BTreeSet<String>, descendants: &[String]) {
    if check_state(selected, descendants) == CheckState::Checked {
        for k in descendants {
            selected.remove(k);
        }
    } else {
        for k in descendants {
            selected.insert(k.clone());
        }
    }
}

/// Whether an example with component kinds `demo_kinds` matches the selected component filter.
fn components_match(demo_kinds: Option<&HashSet<String>>, selected: &BTreeSet<String>, match_all: bool) -> bool {
    if selected.is_empty() {
        return true;
    }
    let Some(kinds) = demo_kinds else {
        return false;
    };
    if match_all { selected.iter().all(|k| kinds.contains(k)) } else { selected.iter().any(|k| kinds.contains(k)) }
}

fn filter_key_display_name(key: &str) -> String {
    if let Some(std_name) = key.strip_prefix("stdcell:") {
        for &n in omp::circuit::stdcells::STDCELL_NAMES {
            if n == std_name {
                return OmpApp::stdcell_meta(n).0.to_string();
            }
        }
        return std_name.to_string();
    }
    library::def(key).map(|d| d.name.to_string()).unwrap_or_else(|| key.to_string())
}

/// Renders one collapsible parent node with an expand/collapse arrow and a tri-state checkbox.
fn comp_tree_branch(
    ui: &mut egui::Ui,
    node_id: egui::Id,
    default_open: bool,
    auto_expand: bool,
    selected: &mut BTreeSet<String>,
    descendants: &[String],
    icon: Option<(Icon, Color32)>,
    label: RichText,
    add_body: impl FnOnce(&mut egui::Ui, &mut BTreeSet<String>),
) {
    let mut open = if auto_expand {
        ui.data_mut(|d| d.insert_temp(node_id, true));
        true
    } else {
        ui.data(|d| d.get_temp::<bool>(node_id)).unwrap_or(default_open)
    };
    let st = check_state(selected, descendants);
    let nsel = descendants.iter().filter(|k| selected.contains(k.as_str())).count();
    let count_text =
        if nsel > 0 { format!("({nsel}/{})", descendants.len()) } else { format!("({})", descendants.len()) };

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let arrow = icons::atom_sized(if open { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT }, 11.0);
        if ui
            .add(egui::Button::new(arrow).frame_when_inactive(false).min_size(vec2(18.0, 18.0)))
            .on_hover_text(if open { "Collapse" } else { "Expand" })
            .clicked()
        {
            open = !open;
            ui.data_mut(|d| d.insert_temp(node_id, open));
        }
        let mut on = st == CheckState::Checked;
        let cb = ui.add(egui::Checkbox::new(&mut on, "").indeterminate(st == CheckState::Indeterminate));
        if let Some((ic_icon, ic_col)) = icon {
            icons::show(ui, ic_icon, 14.0, ic_col);
        }
        let lbl = ui.add(egui::Label::new(label).sense(Sense::click()));
        ui.label(RichText::new(count_text).small().weak());
        if cb.changed() || lbl.clicked() {
            toggle_descendants(selected, descendants);
        }
    });
    if open {
        ui.indent((node_id, "body"), |ui| {
            add_body(ui, selected);
        });
    }
}

/// Renders the `CompType` sub-groups inside a Physics or Dimension node.
fn comp_tree_types(
    ui: &mut egui::Ui,
    scope: &str,
    items: &[&CompEntry],
    force_open: bool,
    selected: &mut BTreeSet<String>,
    comp_idx: Option<&DemoComponentIndex>,
    demo_mask: &[bool],
) {
    for ty in CompType::ALL {
        let sub: Vec<&CompEntry> = items.iter().filter(|e| e.ty == ty).copied().collect();
        if sub.is_empty() {
            continue;
        }
        let sub_keys: Vec<String> = sub.iter().map(|e| e.def.kind.to_string()).collect();
        comp_tree_branch(
            ui,
            egui::Id::unique(("ex_comp_branch_ty", scope, ty)),
            false,
            force_open,
            selected,
            &sub_keys,
            None,
            RichText::new(ty.name()).strong(),
            |ui, selected| {
                for e in &sub {
                    let count = comp_idx.map(|ci| ci.count_using_in(e.def.kind, demo_mask));
                    let tip = format!("{}\n{}", e.def.description, e.def.physics_ref());
                    comp_tree_leaf(ui, selected, e.def.kind, icons::kind(e.def.kind), e.def.name, count, &tip);
                }
            },
        );
    }
}

/// Renders a leaf component row inside the component filter tree: checkbox, icon, display name,
/// and count of matching demos (greyed out when zero and unchecked).
fn comp_tree_leaf(
    ui: &mut egui::Ui,
    selected: &mut BTreeSet<String>,
    key: &str,
    icon: Icon,
    label: &str,
    count: Option<usize>,
    tip: &str,
) {
    let mut on = selected.contains(key);
    let zero = count == Some(0);
    let muted = zero && !on;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add_space(18.0);
        let cb = ui.add(egui::Checkbox::new(&mut on, ""));
        let col = if muted { ui.visuals().weak_text_color() } else { ui.visuals().text_color() };
        icons::show(ui, icon, 14.0, col);
        let name_rt =
            if muted { RichText::new(label).color(ui.visuals().weak_text_color()) } else { RichText::new(label) };
        let lbl = ui.add(egui::Label::new(name_rt).sense(Sense::click()));
        let cnt_str = match count {
            Some(n) => format!("({n})"),
            None => "(…)".to_string(),
        };
        ui.label(RichText::new(cnt_str).small().weak());
        if cb.changed() || lbl.clicked() {
            if selected.contains(key) {
                selected.remove(key);
            } else {
                selected.insert(key.to_string());
            }
        }
        if !tip.is_empty() {
            cb.on_hover_text(tip);
            lbl.on_hover_text(tip);
        }
    });
}

/// Filter toggle chip of the example library.
fn chip(ui: &mut egui::Ui, selected: bool, icon: Option<Icon>, text: &str) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    let font = if selected { theme::font_medium(12.5) } else { FontId::proportional(12.5) };
    let col = if selected { theme::tree_sel_fg(dark) } else { theme::ink_primary(dark) };
    let g = ui.painter().layout_no_wrap(text.to_owned(), font, col);
    let iw = if icon.is_some() { 18.0 } else { 0.0 };
    let size = vec2(g.size().x + iw + 18.0, theme::ctl_h());
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter();
    let (fill, stroke) = if selected {
        (theme::sel_bg(dark), Stroke::new(1.0, theme::sel_line(dark)))
    } else if resp.hovered() {
        (theme::hover_fill(dark), Stroke::new(1.0, theme::border_strong(dark)))
    } else {
        (theme::panel_fill(dark), Stroke::new(1.0, theme::border_default(dark)))
    };
    p.rect(rect, CornerRadius::same(theme::r_md()), fill, stroke, StrokeKind::Inside);
    let mut x = rect.left() + 9.0;
    if let Some(i) = icon {
        icons::paint(p, Rect::from_center_size(pos2(x + 7.0, rect.center().y), vec2(14.0, 14.0)), i, col);
        x += iw;
    }
    p.galley(pos2(x, rect.center().y - g.size().y * 0.5), g, col);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Paints the thumbnail of example `i` into `rect`: the 3D rendering, the model-map sketch of a
/// model without 3D geometry, or a spinner while it is rendered on demand.
pub(super) fn paint_thumb(ui: &mut egui::Ui, ex: &mut ExampleBrowser, i: usize, rect: Rect, radius: u8) {
    let dark = ui.visuals().dark_mode;
    match (ex.thumbs.get(&i), ex.sketches.get(&i)) {
        (Some(Some(t)), _) => egui::Image::new(t).corner_radius(radius).paint_at(ui, rect),
        (Some(None), Some(sk)) => draw_sketch(ui, sk, rect),
        (state, _) => {
            if ui.is_rect_visible(rect) && !ex.thumb_wanted.contains(&i) {
                ex.thumb_wanted.push(i);
            }
            ui.painter().rect_filled(rect, radius as f32, theme::well_fill(dark));
            if state.is_some() {
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "No preview",
                    FontId::proportional(theme::FONT_MIN),
                    theme::ink_muted(dark),
                );
            } else {
                let side = (rect.height() * 0.3).min(24.0);
                egui::Spinner::new().paint_at(ui, Rect::from_center_size(rect.center(), vec2(side, side)));
            }
        }
    }
}

/// Start page example card: thumbnail, full readable title (up to 2 lines), and kind.
fn example_card(ui: &mut egui::Ui, ex: &mut ExampleBrowser, i: usize, w: f32, name: &str, sub: &str) -> egui::Response {
    let pad = 8.0;
    let th = (w - 2.0 * pad) / THUMB_ASPECT;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, pad + th + 68.0), Sense::click());
    if !ui.is_rect_visible(rect) {
        return resp;
    }
    let dark = ui.visuals().dark_mode;
    let hov = resp.hovered();
    ui.painter().rect(
        rect,
        theme::r_lg() as f32,
        if hov { theme::hover_fill(dark) } else { theme::panel_fill(dark) },
        Stroke::new(1.0, if hov { theme::accent(dark) } else { theme::border_default(dark) }),
        StrokeKind::Inside,
    );
    let tr = Rect::from_min_size(rect.min + vec2(pad, pad), vec2(w - 2.0 * pad, th));
    paint_thumb(ui, ex, i, tr, theme::r_sm());
    let tw = w - 2.0 * pad - 4.0;
    let g1 = two_lines(ui, name, theme::font_semibold(13.5), theme::ink_primary(dark), tw);
    let g2 = one_line(ui, sub, FontId::proportional(11.5), theme::ink_muted(dark), tw);
    let y = tr.bottom() + 8.0;
    ui.painter().galley(pos2(rect.left() + pad + 2.0, y), g1, Color32::PLACEHOLDER);
    ui.painter().galley(
        pos2(rect.left() + pad + 2.0, (rect.bottom() - pad - g2.size().y).max(y + 34.0)),
        g2,
        Color32::PLACEHOLDER,
    );
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(name)
}

/// Example library list row: thumbnail, full readable title (up to 2 lines), and kind.
fn example_row(
    ui: &mut egui::Ui,
    ex: &mut ExampleBrowser,
    i: usize,
    w: f32,
    name: &str,
    sub: &str,
    selected: bool,
) -> egui::Response {
    let h = 66.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
    if !ui.is_rect_visible(rect) {
        return resp;
    }
    let dark = ui.visuals().dark_mode;
    row_background(ui, rect, selected, resp.hovered());
    let th = h - 12.0;
    let tr = Rect::from_min_size(pos2(rect.left() + 6.0, rect.top() + 6.0), vec2(th * THUMB_ASPECT, th));
    paint_thumb(ui, ex, i, tr, theme::r_sm());
    let x0 = tr.right() + 12.0;
    let tw = rect.right() - x0 - 8.0;
    let title_col = if selected { theme::tree_sel_fg(dark) } else { theme::ink_primary(dark) };
    let g1 = two_lines(ui, name, theme::font_semibold(13.5), title_col, tw);
    let g2 = one_line(ui, sub, FontId::proportional(11.5), theme::ink_muted(dark), tw);
    let h1 = g1.size().y;
    let y0 = rect.center().y - (h1 + 3.0 + g2.size().y) * 0.5;
    ui.painter().galley(pos2(x0, y0), g1, Color32::PLACEHOLDER);
    ui.painter().galley(pos2(x0, y0 + h1 + 3.0), g2, Color32::PLACEHOLDER);
    resp
}

/// One recent-model row; returns (row clicked, "forget" clicked).
fn recent_row(ui: &mut egui::Ui, w: f32, p: &Path, open_now: bool, forget: bool) -> (bool, bool) {
    let h = 50.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
    let exists = p.exists();
    let dark = ui.visuals().dark_mode;
    let accent = theme::accent(dark);
    let (strong, weak) = (theme::ink_primary(dark), theme::ink_muted(dark));
    let hov = resp.hovered() && exists;
    if hov {
        ui.painter().rect_filled(rect.shrink2(vec2(0.0, 2.0)), theme::r_md() as f32, theme::hover_fill(dark));
    }
    // "forget" button (always for missing files, else when hovered)
    let xr = Rect::from_center_size(pos2(rect.right() - 20.0, rect.center().y), vec2(26.0, 26.0));
    let mut forgot = false;
    if forget {
        let xresp = ui.interact(xr, ui.scope_id().with(("forget", p)), Sense::click());
        if resp.hovered() || xresp.hovered() || !exists {
            if xresp.hovered() {
                ui.painter().rect_filled(xr, theme::r_sm() as f32, theme::press_fill(dark));
            }
            icons::paint(ui.painter(), xr.shrink(6.0), ic::CLOSE, if xresp.hovered() { strong } else { weak });
        }
        forgot = xresp.on_hover_text("Remove from the recent list (the file is kept)").clicked();
    }
    let ompr = p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ompr"));
    // icon tile
    let tile = Rect::from_min_size(pos2(rect.left() + 10.0, rect.center().y - 17.0), vec2(34.0, 34.0));
    let pnt = ui.painter();
    pnt.rect(tile, theme::r_md() as f32, theme::well_fill(dark), Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Inside);
    icons::paint(pnt, tile.shrink(8.0), if ompr { ic::CHART } else { ic::MAP }, if exists { accent } else { weak });
    // columns: name | folder (when wide enough) | modified | kind (truncated cleanly so columns never overlap)
    let right = rect.right() - if forget { 40.0 } else { 12.0 };
    let x_name = tile.right() + 14.0;
    let total_avail = (right - x_name).max(120.0);
    let show_kind = total_avail >= 360.0;
    let show_date = total_avail >= 250.0;
    let kind_w = if show_kind { 132.0 } else { 0.0 };
    let date_w = if show_date { 104.0 } else { 0.0 };
    let left_avail = (total_avail - kind_w - date_w).max(90.0);
    let show_dir = left_avail >= 240.0;
    let name_w = if show_dir { (left_avail * 0.42).clamp(110.0, 280.0) } else { (left_avail - 8.0).max(80.0) };
    let x_dir = x_name + name_w + 12.0;
    let dir_w = if show_dir { (right - kind_w - date_w - x_dir - 12.0).max(0.0) } else { 0.0 };
    let x_date = right - kind_w - date_w;
    let x_kind = right - kind_w;
    let cy = rect.center().y;
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string());
    let g = one_line(ui, &name, theme::font_medium(14.0), if exists { strong } else { weak }, name_w);
    pnt.galley(pos2(x_name, cy - g.size().y * 0.5), g, Color32::PLACEHOLDER);
    if dir_w > 40.0 {
        let dir = p.parent().map(tilde).unwrap_or_default();
        let g = one_line(ui, &dir, FontId::monospace(12.0), weak, dir_w);
        pnt.galley(pos2(x_dir, cy - g.size().y * 0.5), g, Color32::PLACEHOLDER);
    }
    if show_date {
        let (date, dcol) = if !exists {
            ("File not found".to_string(), theme::warn(dark))
        } else if open_now {
            ("Open now".to_string(), accent)
        } else {
            (std::fs::metadata(p).and_then(|m| m.modified()).map(when).unwrap_or_default(), theme::ink_secondary(dark))
        };
        let dg = one_line(ui, &date, FontId::proportional(12.5), dcol, (date_w - 8.0).max(40.0));
        pnt.galley(pos2(x_date, cy - dg.size().y * 0.5), dg, Color32::PLACEHOLDER);
    }
    if show_kind {
        let (kind, kcol) = if ompr { ("Model + results", theme::success(dark)) } else { ("Model", accent) };
        pnt.circle_filled(pos2(x_kind + 4.0, cy), 3.5, kcol);
        let kg = one_line(ui, kind, FontId::proportional(12.5), theme::ink_secondary(dark), (kind_w - 18.0).max(40.0));
        pnt.galley(pos2(x_kind + 14.0, cy - kg.size().y * 0.5), kg, Color32::PLACEHOLDER);
    }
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
            const MON: [&str; 12] =
                ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
            let this_year = civil_from_days(
                SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs() / 86400).unwrap_or(0)
                    as i64,
            )
            .0;
            if y == this_year {
                format!("{d} {}", MON[(m - 1) as usize])
            } else {
                format!("{d} {} {y}", MON[(m - 1) as usize])
            }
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
        omp::demos::Demo {
            id: "t",
            dim,
            topic: "T",
            name: "Test",
            chrono: "",
            complexity,
            build: || omp::model::Project::default(),
        }
    }

    fn entry(
        id: &'static str,
        dim: &'static str,
        topic: &'static str,
        name: &'static str,
        chrono: &'static str,
        cx: omp::demos::Complexity,
    ) -> omp::demos::Demo {
        omp::demos::Demo { id, dim, topic, name, chrono, complexity: cx, build: || omp::model::Project::default() }
    }

    fn pass(
        d: &omp::demos::Demo,
        xf: &super::ExFilters,
        phys_ok: bool,
        topic: Option<&str>,
        query: &str,
        phys: &str,
        desc: Option<&str>,
    ) -> bool {
        super::example_matches(d, xf, phys_ok, topic, query, || phys.to_string(), desc)
    }

    const NONE: super::ExFilters = super::ExFilters { dim: None, cx: None };

    #[test]
    fn no_query_and_no_chip_lists_everything() {
        use omp::demos::Complexity::*;
        for cx in [Simple, Intermediate, Advanced, Flagship] {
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
        let m = super::example_matches(
            &d,
            &NONE,
            true,
            None,
            "pend",
            || {
                calls.set(calls.get() + 1);
                String::new()
            },
            None,
        );
        assert!(m);
        assert_eq!(calls.get(), 0);
        let m = super::example_matches(
            &d,
            &NONE,
            true,
            None,
            "zzz",
            || {
                calls.set(calls.get() + 1);
                String::new()
            },
            None,
        );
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
        use omp::demos::Complexity::{Advanced, Flagship, Intermediate, Simple};
        assert!(Simple < Intermediate && Intermediate < Advanced && Advanced < Flagship);
        assert_eq!(omp::demos::Complexity::ALL, [Simple, Intermediate, Advanced, Flagship]);
        let names: Vec<&str> = omp::demos::Complexity::ALL.iter().map(|c| c.name()).collect();
        assert_eq!(names, ["Simple", "Intermediate", "Advanced", "Flagship"]);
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
            assert!(
                !dims.is_empty() && dims.iter().all(|x| ["0D", "1D", "2D", "3D"].contains(x)),
                "{}: dim `{}` is not a join of 0D..3D",
                d.id,
                d.dim
            );
            assert!(["0D", "1D", "2D", "3D"].iter().any(|x| d.has_dim(x)), "{}: no dimension chip shows it", d.id);
            assert!(omp::demos::Complexity::ALL.contains(&d.complexity));
        }
        let by_cx: usize =
            omp::demos::Complexity::ALL.iter().map(|c| demos.iter().filter(|d| d.complexity == *c).count()).sum();
        assert_eq!(by_cx, demos.len(), "the complexity chips partition the examples");
    }

    fn make_comp(id: u32, kind: &str, sub: Option<&str>) -> omp::model::Component {
        omp::model::Component {
            id,
            kind: kind.to_string(),
            name: format!("C{id}"),
            pos: [0.0, 0.0],
            params: Default::default(),
            note: String::new(),
            legacy_fe: None,
            interface_places: Default::default(),
            size: None,
            image: None,
            units: Default::default(),
            fn_exprs: Default::default(),
            sub: sub.map(|def| omp::subassembly::SubRef { def: def.to_string(), ports: Vec::new() }),
            geom: None,
            mag_regions: None,
            material: None,
            table_links: Default::default(),
            cad_link: None,
        }
    }

    #[test]
    fn project_component_kinds_collects_top_level_and_nested_subassemblies() {
        let mut p = omp::model::Project::default();
        p.components.push(make_comp(1, "el_vsource", None));
        p.components.push(make_comp(2, "el_ground", None));
        p.components.push(make_comp(3, omp::subassembly::KIND, Some("outer")));
        p.components.push(make_comp(4, omp::subassembly::KIND, Some("cmos_inv")));

        let mut variants = std::collections::BTreeMap::new();
        variants.insert(
            "detailed".to_string(),
            omp::subassembly::SubVariant {
                description: String::new(),
                components: vec![make_comp(1, "el_inductor", None)],
                connections: Vec::new(),
                notes: Vec::new(),
                next_id: 2,
                ports: Vec::new(),
                params: Vec::new(),
            },
        );
        p.subs.push(omp::subassembly::SubDef {
            name: "outer".to_string(),
            description: String::new(),
            components: vec![make_comp(1, "el_resistor", None), make_comp(2, omp::subassembly::KIND, Some("inner"))],
            connections: Vec::new(),
            notes: Vec::new(),
            next_id: 3,
            ports: Vec::new(),
            params: Vec::new(),
            default_fidelity: String::new(),
            variants,
        });
        // Include a cyclic back-reference from inner -> outer to verify termination.
        p.subs.push(omp::subassembly::SubDef {
            name: "inner".to_string(),
            description: String::new(),
            components: vec![make_comp(1, "el_capacitor", None), make_comp(2, omp::subassembly::KIND, Some("outer"))],
            connections: Vec::new(),
            notes: Vec::new(),
            next_id: 3,
            ports: Vec::new(),
            params: Vec::new(),
            default_fidelity: String::new(),
            variants: Default::default(),
        });

        let kinds = super::collect_project_component_kinds(&p);
        for expected in ["el_vsource", "el_ground", "el_resistor", "el_capacitor", "el_inductor"] {
            assert!(kinds.contains(expected), "expected `{expected}` in collected kinds: {kinds:?}");
        }
        assert!(kinds.contains(&super::stdcell_filter_key("cmos_inv")));
        assert!(!kinds.contains(omp::subassembly::KIND), "raw subassembly wrapper kind should not be indexed");
    }

    #[test]
    fn demo_component_index_indexes_subassembly_demos_and_sorts_by_name() {
        let all = omp::demos::demos();
        let rc = all.iter().find(|d| d.id == "subassembly_rc_bank").expect("subassembly_rc_bank demo");
        let crank = all.iter().find(|d| d.id == "slider_crank").expect("slider_crank demo");
        let adder = all.iter().find(|d| d.id == "el_cmos_adder_4bit").expect("el_cmos_adder_4bit demo");

        let sample = [
            entry(rc.id, rc.dim, rc.topic, "Zeta RC Bank", rc.chrono, rc.complexity),
            entry(crank.id, crank.dim, crank.topic, "Alpha Crank", crank.chrono, crank.complexity),
            entry(adder.id, adder.dim, adder.topic, "Beta CMOS Adder", adder.chrono, adder.complexity),
        ];
        let by_demo = vec![
            super::collect_project_component_kinds(&(rc.build)()),
            super::collect_project_component_kinds(&(crank.build)()),
            super::collect_project_component_kinds(&(adder.build)()),
        ];
        let idx = super::DemoComponentIndex::from_demo_kinds(&sample, by_demo);

        // RC bank uses resistor & capacitor only inside its "RC branch" subassembly.
        let rc_kinds = idx.demo_kinds(0).unwrap();
        assert!(rc_kinds.contains("el_vsource"));
        assert!(rc_kinds.contains("el_resistor"));
        assert!(rc_kinds.contains("el_capacitor"));
        assert_eq!(idx.demos_using("el_resistor"), &[0]);
        assert_eq!(idx.count_using("el_resistor"), 1);

        // CMOS 4-bit adder uses the built-in cmos_fa standard cell subassembly.
        let adder_kinds = idx.demo_kinds(2).unwrap();
        assert!(adder_kinds.contains(&super::stdcell_filter_key("cmos_fa")));
        assert_eq!(idx.demos_using(&super::stdcell_filter_key("cmos_fa")), &[2]);

        // Both RC bank (name "Zeta...") and CMOS adder (name "Beta...") use el_ground; reverse list is sorted by name.
        assert_eq!(idx.demos_using("el_ground"), &[2, 0]);
        assert!(idx.demos_using("nonexistent_kind").is_empty());
    }

    #[test]
    fn parent_node_tri_state_and_toggle_selection() {
        use super::{CheckState, check_state, toggle_descendants};
        let mut selected = std::collections::BTreeSet::new();
        let group: Vec<String> = vec!["el_resistor".into(), "el_capacitor".into(), "el_inductor".into()];

        assert_eq!(check_state(&selected, &[]), CheckState::Unchecked);
        assert_eq!(check_state(&selected, &group), CheckState::Unchecked);

        // Unchecked -> toggling selects all descendants.
        toggle_descendants(&mut selected, &group);
        assert_eq!(check_state(&selected, &group), CheckState::Checked);
        assert_eq!(selected.len(), 3);

        // Checked -> toggling clears only this group, preserving unrelated selections.
        selected.insert("body".into());
        toggle_descendants(&mut selected, &group);
        assert_eq!(check_state(&selected, &group), CheckState::Unchecked);
        assert!(selected.contains("body") && selected.len() == 1);

        // Partial (Indeterminate) -> toggling selects all remaining descendants.
        selected.insert("el_resistor".into());
        assert_eq!(check_state(&selected, &group), CheckState::Indeterminate);
        toggle_descendants(&mut selected, &group);
        assert_eq!(check_state(&selected, &group), CheckState::Checked);
        assert!(selected.contains("body") && selected.contains("el_capacitor") && selected.contains("el_inductor"));
    }

    #[test]
    fn component_filter_any_vs_all_and_combined_filters() {
        let mut selected = std::collections::BTreeSet::new();
        let demo_rc: std::collections::HashSet<String> =
            ["el_vsource", "el_resistor", "el_capacitor"].into_iter().map(String::from).collect();
        let demo_r: std::collections::HashSet<String> =
            ["el_vsource", "el_resistor"].into_iter().map(String::from).collect();

        // Empty selection matches everything.
        assert!(super::components_match(Some(&demo_rc), &selected, false));
        assert!(super::components_match(None, &selected, true));

        selected.insert("el_resistor".into());
        selected.insert("el_capacitor".into());

        // Match Any: both RC and R-only demos pass.
        assert!(super::components_match(Some(&demo_rc), &selected, false));
        assert!(super::components_match(Some(&demo_r), &selected, false));
        assert!(!super::components_match(None, &selected, false));

        // Match All: only RC passes; R-only fails because el_capacitor is missing.
        assert!(super::components_match(Some(&demo_rc), &selected, true));
        assert!(!super::components_match(Some(&demo_r), &selected, true));

        // Combined with existing example filters.
        let d = entry("rc_demo", "0D", "Electrical circuits", "RC Step", "", omp::demos::Complexity::Simple);
        let xf = super::ExFilters { dim: Some("0D"), cx: Some(omp::demos::Complexity::Simple) };
        let ok_rc = super::components_match(Some(&demo_rc), &selected, true);
        let ok_r = super::components_match(Some(&demo_r), &selected, true);
        assert!(super::example_matches_with_components(
            &d,
            &xf,
            true,
            Some("Electrical circuits"),
            ok_rc,
            "rc",
            String::new,
            None
        ));
        assert!(!super::example_matches_with_components(
            &d,
            &xf,
            true,
            Some("Electrical circuits"),
            ok_r,
            "rc",
            String::new,
            None
        ));
    }
}
