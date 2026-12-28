//! "Tests" page of the home view: the models of the integration tests (`omp::demos::test_models`),
//! grouped by physics module, with a module filter, a text search and the details of the selected one.

use super::home::{THUMB_ASPECT, detail_panel, library_header, one_line, open_button, paint_thumb, row_background};
use super::icons::{self, ui as ic};
use super::{BottomTab, OmpApp, theme, viewkit};
use eframe::egui::{self, Color32, FontId, Rect, RichText, Sense, pos2, vec2};
use omp::demos::test_models::{TestModel, test_models};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::{Once, OnceLock};

/// Height of every list row (module headings and models), so that only the visible rows are laid out.
const ROW_H: f32 = 44.0;

/// State of the Tests page.
#[derive(Default)]
pub(super) struct TestBrowser {
    filter: String,
    /// module folder to show (None: all)
    module: Option<&'static str>,
    /// module folders whose group is closed
    collapsed: BTreeSet<&'static str>,
    /// index into the test models (None: the first one listed)
    selected: Option<usize>,
    /// list of the current filters, rebuilt only when they change
    view: Option<View>,
}

/// The list for one set of filters.
struct View {
    query: String,
    module: Option<&'static str>,
    collapsed: BTreeSet<&'static str>,
    groups: Vec<Group<'static>>,
    rows: Vec<Row<'static>>,
}

/// The models of one module that match the search, as indices into the model list.
#[derive(Debug, PartialEq)]
struct Group<'a> {
    module: &'a str,
    items: Vec<usize>,
}

#[derive(Debug, PartialEq)]
enum Row<'a> {
    /// heading of a module with its number of matching models and whether its models are listed
    Module(&'a str, usize, bool),
    Model(usize),
}

/// The test models and their lower-case search text.
struct Index {
    models: &'static [TestModel],
    hay: Vec<String>,
}

static INDEX: OnceLock<Index> = OnceLock::new();

/// Starts unpacking the test models on a background thread (once).
pub(super) fn prefetch() {
    static START: Once = Once::new();
    START.call_once(|| {
        let _ = std::thread::Builder::new().name("omp-test-models".into()).spawn(|| {
            let models = test_models();
            INDEX.get_or_init(|| Index { models, hay: models.iter().map(search_text).collect() });
        });
    });
}

/// Number of test models, once they are unpacked.
pub(super) fn count() -> Option<usize> {
    INDEX.get().map(|x| x.models.len())
}

/// Readable name of a module folder of `omp/tests`.
fn module_label(folder: &str) -> Cow<'_, str> {
    Cow::Borrowed(match folder {
        "apps" => "Applications",
        "cfd" => "CFD",
        "cross_solver" => "Cross solver",
        "daq" => "DAQ",
        "demos" => "Example models",
        "fea" => "FEA",
        "fmi" => "FMI",
        "opt" => "Optimization",
        "pcb" => "PCB",
        "pde" => "PDE",
        "post3d" => "3D post-processing",
        "refrig" => "Refrigeration",
        "render" => "Rendering",
        "rom" => "ROM",
        "stream" => "Streaming",
        "topopt" => "Topology optimization",
        _ => {
            let words = folder.replace('_', " ");
            let mut c = words.chars();
            return Cow::Owned(c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default());
        }
    })
}

/// Lower-case text that the search looks into: name, module, file, test function and description.
fn search_text(m: &TestModel) -> String {
    let label = module_label(&m.module);
    let file = format!("{}.rs", m.file);
    let parts: [&str; 6] = [&m.name, &m.module, &label, &file, &m.test, &m.about];
    parts.map(str::to_lowercase).join("\n")
}

/// The models whose search text contains `query` (trimmed, lower case), grouped by module; the groups are in the
/// alphabetical order of their readable names and keep the order of the models.
fn group<'a>(models: &'a [TestModel], hay: &[String], query: &str) -> Vec<Group<'a>> {
    let mut groups: Vec<Group<'a>> = Vec::new();
    for (i, (m, text)) in models.iter().zip(hay).enumerate() {
        if !query.is_empty() && !text.contains(query) {
            continue;
        }
        match groups.iter_mut().find(|g| g.module == m.module) {
            Some(g) => g.items.push(i),
            None => groups.push(Group { module: &m.module, items: vec![i] }),
        }
    }
    groups.sort_by_cached_key(|g| module_label(g.module).to_lowercase());
    groups
}

/// List rows of `groups`: the chosen `module` (None: all), each heading followed by its models unless it is closed.
/// With `keep_open` (a search or a single module) every group is open.
fn list_rows<'a>(
    groups: &[Group<'a>],
    module: Option<&str>,
    collapsed: &BTreeSet<&str>,
    keep_open: bool,
) -> Vec<Row<'a>> {
    let mut rows = Vec::new();
    for g in groups.iter().filter(|g| module.is_none_or(|m| m == g.module)) {
        let open = keep_open || !collapsed.contains(g.module);
        rows.push(Row::Module(g.module, g.items.len(), open));
        if open {
            rows.extend(g.items.iter().map(|i| Row::Model(*i)));
        }
    }
    rows
}

/// Makes `case` the only active case of `p` (nothing changes if there is no such case).
fn activate_case(p: &mut omp::model::Project, case: usize) {
    if case < p.cases.cases.len() {
        for (i, c) in p.cases.cases.iter_mut().enumerate() {
            c.active = i == case;
        }
    }
}

impl OmpApp {
    /// Opens test model `i` in a new tab, on the case that its test runs.
    pub(super) fn open_test(&mut self, i: usize) {
        let Some(m) = INDEX.get().and_then(|x| x.models.get(i)) else { return };
        match m.build() {
            Ok(mut p) => {
                activate_case(&mut p, m.case);
                self.open_library_model(p);
            }
            Err(e) => {
                self.docs[self.active].messages.push((true, format!("could not open: {e}")));
                self.open_msgs(BottomTab::Messages);
            }
        }
    }

    /// The library of test models; returns the model to open.
    pub(super) fn tests_page(&mut self, ui: &mut egui::Ui) -> Option<usize> {
        let dark = ui.visuals().dark_mode;
        library_header(
            ui,
            "Tests",
            "Models that the automatic tests run, each checked against theory, a conservation law or published data: \
             to look at, run or adapt.",
            egui::Id::unique("tests_search"),
            "Search tests…",
            &mut self.tests.filter,
        );
        ui.add_space(14.0);
        prefetch();
        let Some(index) = INDEX.get() else {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(50));
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(RichText::new("Unpacking the test models…").weak());
            });
            return None;
        };
        let models = index.models;
        if models.is_empty() {
            viewkit::empty_state(ui, ic::CUBE, "No test models", "No test models are included in this build.");
            return None;
        }
        self.tests_toolbar(ui, index);
        ui.add_space(10.0);
        let mut load = None;
        self.test_details(ui, models, &mut load);
        let t = &mut self.tests;
        let Some(view) = &t.view else { return load };
        let accent = theme::accent(dark);
        ui.spacing_mut().item_spacing.y = 2.0;
        if view.rows.is_empty() {
            viewkit::empty_state(ui, ic::CUBE, "No test model matches", "Change the search text or the module filter.");
            return load;
        }
        // a search or a single module keeps every group open
        let fixed = !view.query.is_empty() || view.module.is_some();
        let selected = &mut t.selected;
        let collapsed = &mut t.collapsed;
        egui::ScrollArea::vertical().id_salt("test_list").auto_shrink([false, false]).show_rows(
            ui,
            ROW_H,
            view.rows.len(),
            |ui, range| {
                let w = ui.available_width() - 6.0;
                for row in &view.rows[range] {
                    let (rect, resp) = ui.allocate_exact_size(vec2(w, ROW_H), Sense::click());
                    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                    match *row {
                        Row::Module(module, n, open) => {
                            row_background(ui, rect, false, !fixed && resp.hovered());
                            let icon = if open { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT };
                            let at =
                                Rect::from_center_size(pos2(rect.left() + 12.0, rect.center().y), vec2(12.0, 12.0));
                            icons::paint(ui.painter(), at, icon, accent);
                            let text = format!("{} ({n})", module_label(module));
                            let g = one_line(ui, &text, theme::font_semibold(14.0), accent, w - 32.0);
                            let at = pos2(rect.left() + 26.0, rect.center().y - g.size().y * 0.5);
                            ui.painter().galley(at, g, Color32::PLACEHOLDER);
                            if resp.clicked() && !fixed && !collapsed.remove(module) {
                                collapsed.insert(module);
                            }
                        }
                        Row::Model(i) => {
                            let m = &models[i];
                            let is_sel = *selected == Some(i);
                            row_background(ui, rect, is_sel, resp.hovered());
                            if ui.is_rect_visible(rect) {
                                let tw = w - 34.0;
                                let col = if is_sel { theme::tree_sel_fg(dark) } else { theme::ink_primary(dark) };
                                let g1 = one_line(ui, &m.name, theme::font_medium(13.5), col, tw);
                                let sub = format!("{}.rs · {}", m.file, m.test);
                                let g2 = one_line(ui, &sub, FontId::proportional(11.5), theme::ink_muted(dark), tw);
                                let h1 = g1.size().y;
                                let y0 = rect.center().y - (h1 + 2.0 + g2.size().y) * 0.5;
                                ui.painter().galley(pos2(rect.left() + 26.0, y0), g1, Color32::PLACEHOLDER);
                                ui.painter().galley(pos2(rect.left() + 26.0, y0 + h1 + 2.0), g2, Color32::PLACEHOLDER);
                            }
                            if resp.clicked() {
                                *selected = Some(i);
                            }
                            if resp.double_clicked() {
                                load = Some(i);
                            }
                            resp.on_hover_text(&m.name);
                        }
                    }
                }
            },
        );
        load
    }

    /// Module filter with counts and the buttons that open or close all groups; brings the list up to date.
    fn tests_toolbar(&mut self, ui: &mut egui::Ui, index: &'static Index) {
        let t = &mut self.tests;
        let query = t.filter.trim().to_lowercase();
        let mut view = match t.view.take() {
            Some(v) if v.query == query => v,
            _ => View {
                groups: group(index.models, &index.hay, &query),
                query,
                module: None,
                collapsed: BTreeSet::new(),
                rows: Vec::new(),
            },
        };
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            ui.add_sized([96.0, 22.0], egui::Label::new(RichText::new("Module").weak()));
            let total: usize = view.groups.iter().map(|g| g.items.len()).sum();
            let count_of = |m: &str| view.groups.iter().find(|g| g.module == m).map_or(0, |g| g.items.len());
            let current = match t.module {
                Some(m) => format!("{} ({})", module_label(m), count_of(m)),
                None => format!("All modules ({total})"),
            };
            let mut atoms = egui::Atoms::new(icons::atom_sized(ic::MENU, 15.0));
            atoms.push_right(RichText::new(current));
            atoms.push_right(icons::atom_sized(ic::CHEVRON_DOWN, 12.0));
            let r = ui.menu_button(atoms, |ui| {
                ui.set_min_width(240.0);
                egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
                    if ui.selectable_label(t.module.is_none(), format!("All ({total})")).clicked() {
                        t.module = None;
                        ui.close();
                    }
                    ui.separator();
                    for g in &view.groups {
                        let label = format!("{} ({})", module_label(g.module), g.items.len());
                        if ui.selectable_label(t.module == Some(g.module), label).clicked() {
                            t.module = Some(g.module);
                            ui.close();
                        }
                    }
                });
            });
            r.response.on_hover_text("Filter the test models by physics module");
            if t.module.is_some() {
                if ui
                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).small())
                    .on_hover_text("Show all modules")
                    .clicked()
                {
                    t.module = None;
                }
            } else if view.query.is_empty() {
                ui.add_space(10.0);
                if ui.button("Collapse all").clicked() {
                    t.collapsed = view.groups.iter().map(|g| g.module).collect();
                }
                if ui.button("Expand all").clicked() {
                    t.collapsed.clear();
                }
            }
        });
        if view.rows.is_empty() || view.module != t.module || view.collapsed != t.collapsed {
            view.module = t.module;
            view.collapsed.clone_from(&t.collapsed);
            let keep_open = !view.query.is_empty() || t.module.is_some();
            view.rows = list_rows(&view.groups, t.module, &t.collapsed, keep_open);
        }
        t.view = Some(view);
    }

    /// Details of the selected test model, in a panel on the right.
    fn test_details(&mut self, ui: &mut egui::Ui, models: &'static [TestModel], load: &mut Option<usize>) {
        let dark = ui.visuals().dark_mode;
        let first = self.tests.view.as_ref().and_then(|v| v.groups.first()).and_then(|g| g.items.first());
        let sel = self.tests.selected.or(first.copied());
        self.tests.selected = sel;
        detail_panel("test_detail", ui.available_width()).show(ui, |ui| {
            let Some((sel, m)) = sel.and_then(|i| models.get(i).map(|m| (i, m))) else { return };
            egui::ScrollArea::vertical().id_salt("test_detail").auto_shrink([false, false]).show(ui, |ui| {
                // a test that runs a library example unchanged has that example's preview
                let example = m.example().and_then(|id| {
                    let demos = omp::demos::demos();
                    demos.iter().position(|d| d.id == id).map(|i| (i, demos[i].name))
                });
                if let Some((i, _)) = example {
                    let wpx = ui.available_width();
                    let (r, resp) = ui.allocate_exact_size(vec2(wpx, wpx / THUMB_ASPECT), Sense::click());
                    paint_thumb(ui, &mut self.examples, i, r, theme::r_md());
                    if resp.on_hover_text("Double-click to open").double_clicked() {
                        *load = Some(sel);
                    }
                    ui.add_space(10.0);
                }
                ui.label(theme::semibold(&m.name).size(19.0).color(theme::ink_primary(dark)));
                ui.label(RichText::new(module_label(&m.module)).color(theme::ink_muted(dark)));
                ui.add_space(6.0);
                ui.label(RichText::new(format!("omp/tests/{}/{}.rs", m.module, m.file)).monospace().small());
                ui.label(RichText::new(format!("fn {}", m.test)).monospace().small());
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!(
                        "{} components · {} connections · the test runs case {}",
                        m.components,
                        m.connections,
                        m.case + 1
                    ))
                    .small()
                    .weak(),
                );
                if let Some(id) = m.example() {
                    let name = example.map_or(id, |e| e.1);
                    ui.label(
                        RichText::new(format!("The test uses the library example “{name}” as it is."))
                            .small()
                            .color(theme::info(dark)),
                    );
                }
                ui.add_space(10.0);
                if open_button(ui, "Open model", "Open the model in a new tab") {
                    *load = Some(sel);
                }
                ui.add_space(10.0);
                if !m.about.is_empty()
                    && let Some(link) = super::markdown::show(ui, ("test_about", sel), &m.about)
                {
                    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("omp_doc_nav"), link));
                }
                ui.add_space(16.0);
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(module: &str, file: &str, name: &str, about: &str) -> TestModel {
        serde_json::from_value(serde_json::json!({
            "module": module,
            "file": file,
            "test": file,
            "name": name,
            "about": about,
            "case": 0,
            "components": 1,
            "connections": 0,
            "model": {"Json": "{}"},
        }))
        .expect("test model")
    }

    fn sample() -> (Vec<TestModel>, Vec<String>) {
        let models = vec![
            entry("cfd", "cavity", "Cavity", "Lid-driven flow"),
            entry("mechanics", "pendulum", "Pendulum", "Small-swing period"),
            entry("mechanics", "spring", "Spring", ""),
            entry("post3d", "slice", "Slice", ""),
        ];
        let hay = models.iter().map(search_text).collect();
        (models, hay)
    }

    #[test]
    fn module_names_are_readable() {
        for (folder, label) in [
            ("cross_solver", "Cross solver"),
            ("post3d", "3D post-processing"),
            ("fea", "FEA"),
            ("rom", "ROM"),
            ("mechanics", "Mechanics"),
            ("new_module", "New module"),
            ("", ""),
        ] {
            assert_eq!(module_label(folder), label);
        }
    }

    #[test]
    fn search_looks_into_name_module_file_and_about() {
        let (models, hay) = sample();
        let found = |q: &str| group(&models, &hay, q).iter().flat_map(|g| g.items.clone()).collect::<Vec<_>>();
        assert_eq!(found("pendulum"), [1]);
        assert_eq!(found("cavity.rs"), [0]);
        assert_eq!(found("lid-driven"), [0]);
        assert_eq!(found("post-processing"), [3]);
        assert_eq!(found("mechanics"), [1, 2]);
        assert!(found("gearbox").is_empty());
    }

    #[test]
    fn groups_follow_the_readable_names() {
        let (models, hay) = sample();
        let groups = group(&models, &hay, "");
        assert_eq!(groups.iter().map(|g| g.module).collect::<Vec<_>>(), ["post3d", "cfd", "mechanics"]);
        assert_eq!(groups[2].items, [1, 2]);
    }

    #[test]
    fn closed_groups_and_the_module_filter() {
        let (models, hay) = sample();
        let groups = group(&models, &hay, "");
        let closed = BTreeSet::from(["mechanics"]);
        let rows = list_rows(&groups, None, &closed, false);
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[4], Row::Module("mechanics", 2, false));
        // a search or a single module shows the models of closed groups
        let rows = list_rows(&groups, Some("mechanics"), &closed, true);
        assert_eq!(rows, [Row::Module("mechanics", 2, true), Row::Model(1), Row::Model(2)]);
        assert!(list_rows(&[], None, &closed, false).is_empty());
    }

    #[test]
    fn only_the_case_of_the_test_is_active() {
        let mut p = omp::model::Project::default();
        p.cases.cases = vec![omp::model::Case::new("a"), omp::model::Case::new("b")];
        activate_case(&mut p, 1);
        assert_eq!(p.cases.cases.iter().map(|c| c.active).collect::<Vec<_>>(), [false, true]);
        activate_case(&mut p, 5);
        assert!(p.cases.cases[1].active);
    }
}
