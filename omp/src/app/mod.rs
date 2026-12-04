//! OpenMultiPhysics GUI: model map builder (pre-processing) with a live 3D preview and
//! model checks, example library, FE part editor, and results (post-processing).
//! Several models can be open at once (one tab each); see `doc.rs` for the per-model state,
//! `titlebar.rs` for the custom title bar and `detach.rs` for windows that leave the main window.

mod assistant;
mod audio;
mod canvas;
mod chem_view;
mod geom2d_editor;
mod circuit_view;
mod curves;
mod detach;
mod doc;
mod engine_view;
mod fields;
mod cfd_view;
mod nozzle_view;
mod cfd3d;
mod flow;
mod harmonic;
mod icons;
mod home;
mod mech_view;
mod motor_view;
mod thermal_view;
mod vehicle_view;
mod props;
mod subasm;
mod results;
mod theme;
mod titlebar;
mod view3d;
mod view3d_gpu;
mod viewkit;

use canvas::Selection;
use doc::Doc;
use eframe::egui::{self, Color32, RichText};
use icons::ui as ic;
use omp::library::{self, Cat, Dim, Side};
use omp::model::Project;
use omp::run;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};
use view3d::{DrawOpts, View3D};
use canvas::Canvas;

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Map,
    Cases,
    RunSetup,
    Results,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BottomTab {
    Messages,
    Checks,
}

/// Example library state (shown in the Examples tab of the home page).
struct ExampleBrowser {
    filter: String,
    /// first tier: physics group (None: all)
    physics: Option<omp::library::Physics>,
    /// second tier: problem type within the physics group (None: all)
    topic: Option<&'static str>,
    selected: usize,
    descriptions: std::collections::HashMap<usize, (String, usize, usize)>,
    /// 3D thumbnails (None: the example has no 3D geometry)
    thumbs: std::collections::HashMap<usize, Option<egui::TextureHandle>>,
    sketches: std::collections::HashMap<usize, Sketch>,
    thumb_rx: Option<Receiver<(usize, Option<egui::ColorImage>, Sketch)>>,
}

/// Model-map sketch of an example (thumbnail of models without 3D geometry).
#[derive(Default, Clone)]
struct Sketch {
    boxes: Vec<([f32; 2], [u8; 3])>,
    lines: Vec<([f32; 2], [f32; 2], [u8; 3])>,
}

fn sketch_of(p: &Project) -> Sketch {
    let mut sk = Sketch::default();
    for c in &p.components {
        let col = library::def(&c.kind).map(|d| d.dim.color()).unwrap_or([150, 150, 150]);
        sk.boxes.push((c.pos, col));
    }
    for c in &p.connections {
        if let (Some(a), Some(b)) = (p.comp(c.a.comp), p.comp(c.b.comp)) {
            let dom = library::interfaces_of(a).iter().find(|x| x.name == c.a.interface).map(|x| x.domain.color()).unwrap_or([120, 160, 230]);
            sk.lines.push((a.pos, b.pos, dom));
        }
    }
    sk
}

fn draw_sketch(ui: &egui::Ui, sk: &Sketch, rect: egui::Rect) {
    let pnt = ui.painter().with_clip_rect(rect);
    pnt.rect_filled(rect, 4.0, ui.visuals().extreme_bg_color);
    if sk.boxes.is_empty() {
        return;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for (p, _) in &sk.boxes {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k] - 40.0);
            hi[k] = hi[k].max(p[k] + 40.0);
        }
    }
    let s = ((rect.width() - 8.0) / (hi[0] - lo[0])).min((rect.height() - 8.0) / (hi[1] - lo[1]));
    let off = rect.center() - egui::vec2((lo[0] + hi[0]) * 0.5 * s, (lo[1] + hi[1]) * 0.5 * s);
    let m = |p: [f32; 2]| off + egui::vec2(p[0] * s, p[1] * s);
    for (a, b, c) in &sk.lines {
        pnt.line_segment([m(*a), m(*b)], egui::Stroke::new((s * 2.5).clamp(0.6, 2.0), Color32::from_rgb(c[0], c[1], c[2])));
    }
    for (p, c) in &sk.boxes {
        let r = egui::Rect::from_center_size(m(*p), egui::vec2(76.0, 60.0) * s);
        pnt.rect_filled(r, 2.0, ui.visuals().widgets.inactive.bg_fill);
        pnt.rect_stroke(r, 2.0, egui::Stroke::new(1.0, Color32::from_rgb(c[0], c[1], c[2])), egui::StrokeKind::Inside);
    }
}

/// Directory for cached example thumbnails.
fn thumb_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let base = if cfg!(target_os = "macos") { PathBuf::from(&home).join("Library/Caches/omp") } else { std::env::var("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(&home).join(".cache")).join("omp") };
    base.join("thumbs")
}

/// Renders (or loads from the cache) the 3D thumbnail of every example, in the background.
fn spawn_thumbs(dark: bool, ctx: egui::Context) -> Receiver<(usize, Option<egui::ColorImage>, Sketch)> {
    let (tx, rx) = channel();
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let dir = thumb_dir();
            let _ = std::fs::create_dir_all(&dir);
            let demos = omp::demos::demos();
            // the examples featured on the home page's Start page first, then library order
            let mut order: Vec<usize> = home::FEATURED.iter().filter_map(|id| demos.iter().position(|d| d.id == *id)).collect();
            let rest: Vec<usize> = (0..demos.len()).filter(|i| !order.contains(i)).collect();
            order.extend(rest);
            for i in order {
                let d = &demos[i];
                let p = (d.build)();
                // the cache key changes when the example changes
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                serde_json::to_string(&p).unwrap_or_default().hash(&mut h);
                dark.hash(&mut h);
                // bump when the renderer or the visuals change
                "thumbs-v4".hash(&mut h);
                let file = dir.join(format!("{}-{:016x}.png", d.id, h.finish()));
                let none = dir.join(format!("{}-{:016x}.none", d.id, h.finish()));
                let img = if none.exists() {
                    None
                } else if let Ok(im) = image::open(&file) {
                    let im = im.to_rgba8();
                    Some(egui::ColorImage::from_rgba_unmultiplied([im.width() as usize, im.height() as usize], im.as_raw()))
                } else {
                    let pv = run::preview(&p);
                    if pv.visuals.is_empty() {
                        let _ = std::fs::write(&none, "");
                        None
                    } else {
                        let img = view3d::render_image(&pv.visuals, &pv.snap, 320, 200, dark);
                        let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                        if let Some(buf) = image::RgbaImage::from_raw(320, 200, bytes) {
                            let _ = buf.save(&file);
                        }
                        Some(img)
                    }
                };
                if tx.send((i, img, sketch_of(&p))).is_err() {
                    return;
                }
                ctx.request_repaint();
            }
        })
        .ok();
    rx
}

/// Action waiting for the user's answer in a dialog.
#[derive(Clone)]
enum Pending {
    /// close the tab of this document (it has unsaved changes)
    CloseTab(u64),
    /// quit the application (some tabs have unsaved changes)
    Quit,
    /// run the study of this document although its results are already calculated
    Rerun(u64),
    /// first save of this document: with or without results?
    SaveChoice(u64, AfterSave),
}

/// What follows a successful first save.
#[derive(Clone, Copy)]
enum AfterSave {
    Nothing,
    CloseTab,
    /// go on saving the other changed models, then quit
    Quit,
}

/// FE part editor window state (one per open model).
struct FeEditor {
    comp: Option<u32>,
    view: View3D,
    area: usize,
    paint: bool,
    radius: f64,
    last: Option<[f64; 3]>,
    /// meshing on a worker thread: the cache key of the geometry and settings it works on, when it
    /// started, the receiver of its result and its cancel flag
    job: Option<(String, Instant, Receiver<Result<Arc<omp::fe::Mesh>, String>>, Arc<std::sync::atomic::AtomicBool>)>,
    /// the settings the window waits to settle before meshing them, and since when
    want: Option<(String, Instant)>,
    /// the error of the last meshing, with its cache key (a failure is not kept by the cache)
    failed: Option<(String, String)>,
}

/// Where the list of recently used model files is kept.
fn recent_file() -> PathBuf {
    omp::mcp::config::config_dir().join("recent.txt")
}

/// Length of the recent-models list.
const MAX_RECENT: usize = 30;

fn load_recent() -> Vec<PathBuf> {
    std::fs::read_to_string(recent_file()).map(|s| s.lines().filter(|l| !l.trim().is_empty()).map(PathBuf::from).take(MAX_RECENT).collect()).unwrap_or_default()
}

pub struct OmpApp {
    /// open models (one tab each); never empty
    docs: Vec<Doc>,
    active: usize,
    /// the home page is shown instead of the active model
    home: bool,
    /// page shown on the home page (start, recent models, example library)
    home_tab: home::HomeTab,
    /// filter of the Recent page of the home view
    recent_filter: String,
    /// bring the active tab into view on the next frame
    scroll_tab: bool,
    recent: Vec<PathBuf>,
    pending: Option<Pending>,
    allow_close: bool,
    /// window title last sent to the OS
    window_title: String,
    lib_filter: String,
    /// physics types shown in the component library (empty: all)
    lib_physics: std::collections::BTreeSet<omp::library::Physics>,
    new_param: String,
    /// version lines of the application and the bundled libraries (`omp::versions::lines`), shown stacked
    version_lines: Vec<String>,
    autorun: bool,
    /// OMP_SCREENSHOT=<file.png>: save a screenshot once idle, then quit (scripted checks)
    shot: Option<(String, u32)>,
    show_preview: bool,
    /// side panel with messages and model check: shown (instead of the properties) when open
    msgs_open: bool,
    bottom: BottomTab,
    /// tab and selection seen last frame (a new selection closes the messages), and the
    /// number of error messages already announced
    msgs_seen: (u64, usize, Option<Selection>),
    examples: ExampleBrowser,
    /// component documentation dialog
    doc_kind: Option<&'static str>,
    /// user manual window: open, selected section (or component reference)
    manual: Option<(usize, Option<&'static str>)>,
    manual_filter: String,
    /// AI assistant window, MCP endpoint and tool-edit queue
    assistant: assistant::Assistant,
}

impl OmpApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install(&cc.egui_ctx);
        // the 3D views render on the GPU through wgpu (software rasterizer otherwise)
        view3d_gpu::init(cc.wgpu_render_state.as_ref());
        let demos = omp::demos::demos();
        // OMP_DEMO=<n|id> opens a demo at start-up; OMP_AUTORUN=1 runs it (scripted checks)
        let demo_env = std::env::var("OMP_DEMO").ok();
        let di = demo_env
            .clone()
            .and_then(|s| s.parse::<usize>().ok().or_else(|| demos.iter().position(|d| d.id == s)))
            .filter(|i| *i < demos.len())
            .unwrap_or_else(|| demos.iter().position(|d| d.id == "slider_crank").unwrap_or(0));
        let project = (demos[di].build)();
        let mut doc = Doc::new(project, None);
        // the default model is replaced when the user opens something else
        doc.fresh = demo_env.is_none() && std::env::var("OMP_OPEN").is_err();
        if let Ok(n) = std::env::var("OMP_SELECT") {
            doc.canvas.selected = doc.project.components.iter().find(|c| c.name == n).map(|c| Selection::Comp(c.id));
        }
        // OMP_VIEW=run|cases|results: start in that view (scripted checks)
        doc.view = match std::env::var("OMP_VIEW").as_deref() {
            Ok("run") => View::RunSetup,
            Ok("cases") => View::Cases,
            Ok("results") => View::Results,
            _ => View::Map,
        };
        let mut app = OmpApp {
            docs: vec![doc],
            active: 0,
            // OMP_HOME=start|recent|examples (or OMP_EXAMPLES): start on that home page (scripted checks)
            home: std::env::var("OMP_HOME").is_ok() || std::env::var("OMP_EXAMPLES").is_ok(),
            home_tab: match std::env::var("OMP_HOME").as_deref() {
                Ok("recent") => home::HomeTab::Recent,
                Ok("examples") => home::HomeTab::Examples,
                _ if std::env::var("OMP_EXAMPLES").is_ok() => home::HomeTab::Examples,
                _ => home::HomeTab::Start,
            },
            recent_filter: String::new(),
            scroll_tab: true,
            recent: load_recent(),
            pending: None,
            allow_close: false,
            window_title: String::new(),
            lib_filter: String::new(),
            lib_physics: Default::default(),
            new_param: String::new(),
            version_lines: omp::versions::lines(),
            autorun: std::env::var("OMP_AUTORUN").is_ok(),
            shot: std::env::var("OMP_SCREENSHOT").ok().map(|p| (p, 0)),
            show_preview: std::env::var("OMP_PREVIEW").is_ok(),
            msgs_open: false,
            bottom: BottomTab::Messages,
            msgs_seen: (0, 0, None),
            examples: ExampleBrowser { filter: String::new(), physics: None, topic: None, selected: di, descriptions: Default::default(), thumbs: Default::default(), sketches: Default::default(), thumb_rx: None },
            doc_kind: None,
            manual: None,
            manual_filter: String::new(),
            assistant: assistant::Assistant::new(&cc.egui_ctx),
        };
        // OMP_OPEN=<model file>: open a model (with results) at start-up (scripted checks)
        if let Ok(path) = std::env::var("OMP_OPEN")
            && let Ok((p, results)) = run::load_file(Path::new(&path)) {
                let mut d = Doc::loaded(p, Some(PathBuf::from(&path)));
                if !results.is_empty() {
                    d.set_loaded_results(results);
                    // OMP_FRAME=<n>: result frame shown at start-up (scripted checks)
                    if let Some(f) = std::env::var("OMP_FRAME").ok().and_then(|v| v.parse::<usize>().ok()) {
                        d.rview.frame = f;
                    }
                    // OMP_RESULTS_TAB=<plots|animation|flow|circuit|motor|mechanics|thermal|spectra|…>: tab shown at start-up
                    if let Ok(t) = std::env::var("OMP_RESULTS_TAB") {
                        d.rview.set_tab_named(&t);
                    }
                    if std::env::var("OMP_VIEW").as_deref() == Ok("results") {
                        d.view = View::Results;
                    }
                }
                app.docs[0] = d;
            }
        if let Ok(id) = std::env::var("OMP_FE_EDITOR") {
            let d = &mut app.docs[0];
            d.fe_editor.comp = d.project.components.iter().find(|c| c.name == id).map(|c| c.id);
        }
        app
    }

    // ---- tabs --------------------------------------------------------------------------------

    /// Makes tab `i` the shown model.
    fn activate(&mut self, i: usize) {
        if i < self.docs.len() {
            self.active = i;
            self.home = false;
            self.scroll_tab = true;
        }
    }

    /// Adds a model as a new tab and shows it. With `replace_pristine`, an untouched start-up /
    /// new model in the active tab is replaced instead.
    fn add_doc(&mut self, doc: Doc, replace_pristine: bool) {
        self.home = false;
        self.scroll_tab = true;
        if replace_pristine && self.docs[self.active].pristine() {
            self.docs[self.active].dispose();
            self.docs[self.active] = doc;
        } else {
            self.docs.push(doc);
            self.active = self.docs.len() - 1;
        }
    }

    /// An empty model in a new tab.
    fn new_tab(&mut self) {
        let cur = &self.docs[self.active];
        if cur.pristine() && cur.project == Project::default() {
            self.home = false;
            return;
        }
        let mut d = Doc::new(Project::default(), None);
        d.fresh = true;
        d.messages.push((false, "new model".into()));
        self.add_doc(d, false);
    }

    fn open_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new().add_filter("OpenMultiPhysics model", &["json", "ompr"]).add_filter("Model with results", &["ompr"]).pick_file() {
            self.open_path(path);
        }
    }

    /// Opens a model file in a new tab (or shows the tab it is already open in).
    fn open_path(&mut self, path: PathBuf) {
        if let Some(i) = self.docs.iter().position(|d| d.path.as_ref() == Some(&path)) {
            self.activate(i);
            return;
        }
        match run::load_file(&path) {
            Ok((p, results)) => {
                let mut d = Doc::loaded(p, Some(path.clone()));
                if !results.is_empty() {
                    d.set_loaded_results(results);
                    d.view = View::Results;
                }
                self.add_doc(d, true);
                self.add_recent(&path);
            }
            Err(e) => self.docs[self.active].messages.push((true, format!("could not open: {e}"))),
        }
    }

    fn open_example(&mut self, i: usize) {
        let demos = omp::demos::demos();
        if let Some(d) = demos.get(i) {
            let mut doc = Doc::loaded((d.build)(), None);
            doc.fresh = false;
            self.add_doc(doc, true);
        }
    }

    fn add_recent(&mut self, p: &Path) {
        self.recent.retain(|q| q != p);
        self.recent.insert(0, p.to_path_buf());
        self.recent.truncate(MAX_RECENT);
        self.save_recent();
    }

    fn remove_recent(&mut self, p: &Path) {
        self.recent.retain(|q| q != p);
        self.save_recent();
    }

    fn save_recent(&self) {
        let f = recent_file();
        if let Some(dir) = f.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(f, self.recent.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n"));
    }

    /// Asks first when the tab has unsaved changes.
    fn request_close_tab(&mut self, i: usize) {
        if i >= self.docs.len() {
            return;
        }
        if self.docs[i].dirty() {
            self.pending = Some(Pending::CloseTab(self.docs[i].id));
        } else {
            self.close_doc(i);
        }
    }

    /// Closes tab `i` (stopping its run); the last tab is replaced by an empty model and the home page.
    fn close_doc(&mut self, i: usize) {
        self.docs[i].dispose();
        if self.docs.len() == 1 {
            let mut d = Doc::new(Project::default(), None);
            d.fresh = true;
            self.docs[0] = d;
            self.active = 0;
            self.home = true;
        } else {
            self.docs.remove(i);
            if i < self.active {
                self.active -= 1;
            } else if self.active >= self.docs.len() {
                self.active = self.docs.len() - 1;
            }
            self.scroll_tab = true;
        }
    }

    /// Saves tab `i`; false when it was cancelled or failed.
    fn save_doc(&mut self, i: usize, as_new: bool, with_results: bool) -> bool {
        let Some(p) = self.docs[i].save(as_new, with_results) else { return false };
        self.add_recent(&p);
        true
    }

    /// Save / Save as / Save with results. A model without a file asks first whether to store
    /// the results, unless "with results" was already chosen.
    fn save_active(&mut self, as_new: bool, with_results: bool) {
        let d = &self.docs[self.active];
        if d.path.is_none() && !with_results {
            self.pending = Some(Pending::SaveChoice(d.id, AfterSave::Nothing));
        } else {
            self.save_doc(self.active, as_new, with_results);
        }
    }

    /// "Save all" on quit: saves the changed models one by one, then quits. Pauses at a model
    /// without a file (the first-save dialog resumes here); stops when a save does not succeed.
    fn save_all_and_quit(&mut self, ctx: &egui::Context) {
        self.pending = None;
        while let Some(i) = self.docs.iter().position(|d| d.dirty()) {
            if self.docs[i].path.is_none() {
                self.activate(i);
                self.pending = Some(Pending::SaveChoice(self.docs[i].id, AfterSave::Quit));
                return;
            }
            if !self.save_doc(i, false, false) {
                return;
            }
        }
        self.allow_close = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    /// The first-save dialog. Neither choice is a default: the user has to click one.
    fn save_choice_dialog(ctx: &egui::Context, d: &Doc) -> Option<Option<bool>> {
        let mut choice = None;
        egui::Modal::new(egui::Id::unique("save_choice")).show(ctx, |ui| {
            ui.set_width(400.0);
            ui.heading("Save model");
            ui.label(format!("Choose what to store in the file of '{}'.", d.title()));
            ui.add_space(10.0);
            let has_res = d.has_saveable_results();
            let why = if d.running() {
                "Not available while the run is in progress."
            } else if d.results.is_empty() {
                "Not available: run the model first."
            } else {
                "Not available: the results belong to another model."
            };
            let size = egui::vec2(ui.available_width(), 28.0);
            if ui.add_enabled(has_res, egui::Button::new("Save with results (.ompr)").min_size(size)).clicked() {
                choice = Some(Some(true));
            }
            ui.label(RichText::new(if has_res { "The model and its simulation results in one compressed file." } else { why }).small().weak());
            ui.add_space(6.0);
            if ui.add(egui::Button::new("Save without results (.omp.json)").min_size(size)).clicked() {
                choice = Some(Some(false));
            }
            ui.label(RichText::new("The model only, as JSON.").small().weak());
            ui.add_space(10.0);
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                choice = Some(None);
            }
        });
        choice
    }

    /// The Run button / F5: asks first when results of this very model already exist.
    fn run_clicked(&mut self) {
        let d = &mut self.docs[self.active];
        if d.running() {
            return;
        }
        if d.results_current() {
            self.pending = Some(Pending::Rerun(d.id));
            return;
        }
        if let Some(b) = d.start_run() {
            self.open_msgs(b);
        }
    }

    /// Shows the messages / model check tab in the side panel.
    pub(super) fn open_msgs(&mut self, tab: BottomTab) {
        self.bottom = tab;
        self.msgs_open = true;
    }

    /// Shortcuts: new / close / open tab, next / previous tab, run, save, undo / redo.
    fn handle_keys(&mut self, ctx: &egui::Context) {
        use egui::{Key, KeyboardShortcut as K, Modifiers as M};
        if self.pending.is_some() {
            return;
        }
        let (new, close, open, next, prev, run, save) = ctx.input_mut(|i| {
            (
                i.consume_shortcut(&K::new(M::COMMAND, Key::N)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::W)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::O)),
                i.consume_key(M::CTRL, Key::Tab),
                i.consume_key(M::CTRL | M::SHIFT, Key::Tab),
                i.key_pressed(Key::F5),
                i.modifiers.command && i.key_pressed(Key::S),
            )
        });
        if self.home && self.doc_kind.is_none() && !ctx.egui_wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(M::NONE, Key::Escape)) {
            self.home = false;
        }
        if new {
            self.new_tab();
        }
        if close {
            self.request_close_tab(self.active);
        }
        if open {
            self.open_dialog();
        }
        let n = self.docs.len();
        if next && n > 1 {
            self.activate((self.active + 1) % n);
        }
        if prev && n > 1 {
            self.activate((self.active + n - 1) % n);
        }
        if run {
            self.run_clicked();
        }
        if save {
            self.save_active(false, false);
        }
        // undo / redo (text fields keep their own undo while they have focus)
        if !ctx.egui_wants_keyboard_input() {
            let (r1, r2, u) = ctx.input_mut(|i| {
                (i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::Z)), i.consume_shortcut(&K::new(M::COMMAND, Key::Y)), i.consume_shortcut(&K::new(M::COMMAND, Key::Z)))
            });
            let d = &mut self.docs[self.active];
            if r1 || r2 {
                d.redo();
            } else if u {
                d.undo();
            }
        }
    }

    /// Answer to one dialog; the last button is "Cancel" (also Escape).
    fn modal_choice(ctx: &egui::Context, title: &str, text: &str, buttons: &[&str]) -> Option<usize> {
        let mut choice = None;
        egui::Modal::new(egui::Id::unique(("confirm", title))).show(ctx, |ui| {
            ui.set_width(400.0);
            ui.heading(title);
            ui.label(text);
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                for (k, b) in buttons.iter().enumerate() {
                    let t = if k == 0 { RichText::new(*b).strong() } else { RichText::new(*b) };
                    if ui.button(t).clicked() {
                        choice = Some(k);
                    }
                }
            });
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                choice = Some(buttons.len() - 1);
            }
        });
        choice
    }

    /// Dialogs for a pending action: unsaved changes on closing a tab / quitting, the first
    /// save of a model, and the re-run of an already calculated model.
    fn confirm_dialog(&mut self, ctx: &egui::Context) {
        let Some(a) = self.pending.clone() else { return };
        match a {
            Pending::CloseTab(id) => {
                let Some(i) = self.docs.iter().position(|d| d.id == id) else {
                    self.pending = None;
                    return;
                };
                let text = format!("'{}' has unsaved changes. Save them before closing the tab?", self.docs[i].title());
                match Self::modal_choice(ctx, "Unsaved changes", &text, &["Save", "Don't save", "Cancel"]) {
                    Some(0) => {
                        self.pending = None;
                        if self.docs[i].path.is_none() {
                            self.pending = Some(Pending::SaveChoice(id, AfterSave::CloseTab));
                        } else if self.save_doc(i, false, false) {
                            self.close_doc(i);
                        }
                    }
                    Some(1) => {
                        self.pending = None;
                        self.close_doc(i);
                    }
                    Some(_) => self.pending = None,
                    None => {}
                }
            }
            Pending::Quit => {
                let names: Vec<String> = self.docs.iter().filter(|d| d.dirty()).map(|d| format!("'{}'", d.title())).collect();
                let text = format!("{} {} unsaved changes. Save before quitting?", names.join(", "), if names.len() == 1 { "has" } else { "have" });
                match Self::modal_choice(ctx, "Unsaved changes", &text, &["Save all", "Don't save", "Cancel"]) {
                    Some(0) => self.save_all_and_quit(ctx),
                    Some(1) => {
                        self.pending = None;
                        self.allow_close = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    Some(_) => self.pending = None,
                    None => {}
                }
            }
            Pending::SaveChoice(id, then) => {
                let Some(i) = self.docs.iter().position(|d| d.id == id) else {
                    self.pending = None;
                    return;
                };
                let Some(choice) = Self::save_choice_dialog(ctx, &self.docs[i]) else { return };
                self.pending = None;
                let Some(with_results) = choice else { return };
                if self.save_doc(i, true, with_results) {
                    match then {
                        AfterSave::Nothing => {}
                        AfterSave::CloseTab => self.close_doc(i),
                        AfterSave::Quit => self.save_all_and_quit(ctx),
                    }
                }
            }
            Pending::Rerun(id) => {
                let Some(i) = self.docs.iter().position(|d| d.id == id) else {
                    self.pending = None;
                    return;
                };
                match Self::modal_choice(ctx, "Run again?", "Results for this model are already calculated. Run again and replace them?", &["Run again", "Cancel"]) {
                    Some(0) => {
                        self.pending = None;
                        self.activate(i);
                        if let Some(b) = self.docs[i].start_run() {
                            self.open_msgs(b);
                        }
                    }
                    Some(_) => self.pending = None,
                    None => {}
                }
            }
        }
    }

    /// One draggable / clickable library entry.
    fn library_item(ui: &mut egui::Ui, doc: &mut Doc, d: &'static omp::library::CompDef) {
        let sel = doc.canvas.placing == Some(d.kind);
        let r = ui
            .dnd_drag_source(egui::Id::unique(("lib_dnd", d.kind)), d.kind, |ui| ui.selectable_label(sel, (icons::atom(icons::kind(d.kind)), d.name)))
            .inner
            .on_hover_text(format!("{}\n\n{}\n\nDrag onto the map, or click and then click on the map to place.", d.description, d.physics_ref()));
        if r.clicked() {
            doc.canvas.placing = if sel { None } else { Some(d.kind) };
            doc.view = View::Map;
        }
    }

    fn library_panel(ui: &mut egui::Ui, doc: &mut Doc, lib_filter: &mut String, lib_physics: &mut std::collections::BTreeSet<omp::library::Physics>) {
        ui.add_space(4.0);
        ui.label(RichText::new("Component Library").strong());
        ui.add(egui::TextEdit::singleline(&mut *lib_filter).hint_text("search…"));
        // physics-type filter (alphabetical; several can be on, none = all)
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if ui.selectable_label(lib_physics.is_empty(), "All").on_hover_text("Show components of every physics type").clicked() {
                lib_physics.clear();
            }
            for ph in omp::library::Physics::ALL {
                let on = lib_physics.contains(&ph);
                let n = library::library().iter().filter(|d| d.physics().contains(&ph)).count();
                if ui.selectable_label(on, (icons::atom(icons::physics(ph)), ph.name())).on_hover_text(format!("{} components; click to toggle (several types can be combined)", n)).clicked() {
                    if on {
                        lib_physics.remove(&ph);
                    } else {
                        lib_physics.insert(ph);
                    }
                }
            }
        });
        ui.add_space(4.0);
        let f = lib_filter.to_lowercase();
        let phys = lib_physics.clone();
        let matches = |d: &omp::library::CompDef| {
            (phys.is_empty() || d.physics().iter().any(|p| phys.contains(p))) && (f.is_empty() || d.name.to_lowercase().contains(&f) || d.physics_ref().to_lowercase().contains(&f) || d.description.to_lowercase().contains(&f))
        };
        let filtering = !f.is_empty() || !phys.is_empty();
        egui::ScrollArea::vertical().id_salt("lib").show(ui, |ui| {
            subasm::library_section(ui, doc);
            for dim in Dim::ALL {
                let items: Vec<&'static omp::library::CompDef> = library::library().iter().filter(|d| d.in_dim(dim) && d.cat != Cat::Vehicle && matches(d)).collect();
                if items.is_empty() {
                    continue;
                }
                let c = dim.color();
                egui::CollapsingHeader::new(RichText::new(dim.name()).color(Color32::from_rgb(c[0], c[1], c[2])).strong()).id_salt(format!("dim_{}", dim.short())).default_open(dim == Dim::D3 || filtering).open(filtering.then_some(true)).show(ui, |ui| {
                    for cat in Cat::ALL {
                        let sub: Vec<_> = items.iter().filter(|d| d.cat == cat).copied().collect();
                        if sub.is_empty() {
                            continue;
                        }
                        egui::CollapsingHeader::new(RichText::new(format!("{} ({})", cat.name(), sub.len())).strong()).id_salt(format!("cat_{}_{:?}", dim.short(), cat)).default_open(filtering).open(filtering.then_some(true)).show(ui, |ui| {
                            for d in sub {
                                Self::library_item(ui, doc, d);
                            }
                        });
                    }
                });
            }
            // vehicle analysis: its own group (vehicles, subsystem templates, terrain / drivers, analyses)
            let veh: Vec<&'static omp::library::CompDef> = library::library().iter().filter(|d| d.cat == Cat::Vehicle && matches(d)).collect();
            if !veh.is_empty() {
                let vcol = Color32::from_rgb(110, 200, 140);
                let vid = ui.make_persistent_id("veh_group_open");
                let vopen = filtering || ui.data(|d| d.get_temp::<bool>(vid)).unwrap_or(false);
                let head = (icons::atom_colored(if vopen { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT }, 12.0, vcol), icons::atom_colored(ic::VEHICLE, 16.0, vcol), RichText::new("Vehicle · Chrono::Vehicle").color(vcol).strong());
                if ui.add(egui::Button::new(head).frame_when_inactive(false)).clicked() && !filtering {
                    ui.data_mut(|d| d.insert_temp(vid, !vopen));
                }
                if vopen {
                    ui.indent("veh_group_body", |ui| {
                        for g in ["Vehicles", "Subsystems (templates)", "Terrain & drivers", "Vehicle analyses"] {
                            let sub: Vec<_> = veh.iter().filter(|d| omp::vehicle::group(d.kind) == g).copied().collect();
                            if sub.is_empty() {
                                continue;
                            }
                            egui::CollapsingHeader::new(RichText::new(format!("{g} ({})", sub.len())).strong()).id_salt(format!("vehg_{g}")).default_open(filtering || g == "Vehicles").open(filtering.then_some(true)).show(ui, |ui| {
                                for d in sub {
                                    Self::library_item(ui, doc, d);
                                }
                            });
                        }
                    });
                }
            }
        });
    }

    fn props_panel(ui: &mut egui::Ui, d: &mut Doc, doc_kind: &mut Option<&'static str>) {
        let resolved = d.preview.as_ref().map(|p| p.resolved.clone()).unwrap_or_default();
        let issues = d.issues.clone();
        let mut open_fe = None;
        let mut sub_action: Option<(u32, props::SubAct)> = None;
        let mut changed = false;
        // a component's panel is titled with its name; its documentation button sits left of the close button
        let (title, doc_of) = match d.canvas.selected {
            Some(Selection::Comp(id)) => match d.project.comp(id) {
                Some(c) => (if c.name.trim().is_empty() { "Component".to_string() } else { c.name.clone() }, library::def(&c.kind).map(|def| def.kind)),
                None => ("Component".to_string(), None),
            },
            Some(Selection::Conn(_)) => ("Connection".to_string(), None),
            Some(Selection::Note(_)) => ("Note".to_string(), None),
            None => ("Model info".to_string(), None),
        };
        let mut close = false;
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = ui.add(egui::Button::new(icons::atom(ic::CLOSE)).frame_when_inactive(false)).on_hover_text("Close the panel").clicked();
                if let Some(kind) = doc_of
                    && ui.add(egui::Button::new(icons::atom(ic::BOOK)).frame_when_inactive(false)).on_hover_text("Component documentation: interfaces, attributes and modelling notes").clicked()
                {
                    *doc_kind = Some(kind);
                }
                // the title takes the space left of the buttons
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(RichText::new(title).strong()).truncate());
                });
            });
        });
        ui.separator();
        if close {
            d.canvas.selected = None;
            d.canvas.show_info = false;
            // the panel was laid out for this frame: draw it away on the next one
            ui.ctx().request_repaint();
            return;
        }
        egui::ScrollArea::vertical().id_salt("props").show(ui, |ui| match d.canvas.selected.clone() {
            Some(Selection::Comp(id)) => {
                let mut ctx = props::EditorCtx { resolved: &resolved, issues: &issues, open_fe_editor: &mut open_fe, sub_action: &mut sub_action };
                changed |= props::component_editor(ui, &mut d.project, id, &mut ctx);
                ui.add_space(8.0);
                if ui.add(icons::button(ic::TRASH, "Delete component")).clicked() {
                    d.canvas.delete_selected(&mut d.project);
                    changed = true;
                }
            }
            Some(Selection::Conn(i)) => {
                changed |= connection_editor(ui, &mut d.project, i, &mut d.canvas);
            }
            Some(Selection::Note(i)) => {
                if let Some(nt) = d.project.notes.get_mut(i) {
                    changed |= ui.add(egui::TextEdit::multiline(&mut nt.text).desired_width(f32::INFINITY)).changed();
                }
            }
            None => {
                // several components selected: group them; inside a subassembly: its description, ports and parameters
                changed |= subasm::multi_panel(ui, d);
                if !d.project.nav.is_empty() {
                    changed |= props::definition_editor(ui, &mut d.project);
                    ui.separator();
                }
                ui.horizontal(|ui| {
                    ui.label("Name");
                    changed |= ui.text_edit_singleline(&mut d.project.name).changed();
                });
                ui.label("Description");
                changed |= ui.add(egui::TextEdit::multiline(&mut d.project.description).desired_rows(5).desired_width(f32::INFINITY)).changed();
                ui.add_space(8.0);
                let mut counts = [0usize; 4];
                for c in &d.project.components {
                    if let Some(d) = library::def(&c.kind) {
                        counts[Dim::ALL.iter().position(|x| *x == d.dim).unwrap()] += 1;
                    }
                }
                ui.label(format!("{} components ({} 0D, {} 1D, {} 2D, {} 3D)", d.project.components.len(), counts[0], counts[1], counts[2], counts[3]));
                ui.label(format!("{} connections · {} case(s)", d.project.connections.len(), d.project.cases.cases.len()));
                ui.add_space(8.0);
                ui.label(RichText::new("Select a component to edit its attributes.").weak());
                ui.label(RichText::new("Supports, imposed motions, loads, temperatures and heat loads are boundary-condition components wired to the parts they act on. Wiring several owners (bodies, beam ends, faces, connection areas) to one node welds them together.").small().weak());
            }
        });
        if let Some((id, act)) = sub_action {
            changed |= subasm::apply_panel_action(d, id, act);
        }
        if changed {
            d.touch();
        }
        if let Some(id) = open_fe {
            d.fe_editor.comp = Some(id);
            d.fe_editor.view.fitted = false;
        }
    }

    fn preview_window(ctx: &egui::Context, d: &mut Doc, open: &mut bool) {
        if !*open || d.view != View::Map {
            return;
        }
        detach::native_window(ctx, "model_preview", "3D model preview", [640.0, 520.0], open, |ui| {
            if d.preview_rx.is_some() {
                ui.ctx().request_repaint_after(Duration::from_millis(100));
            }
            Self::preview_panel(ui, d);
        });
    }

    fn preview_panel(ui: &mut egui::Ui, d: &mut Doc) {
        ui.horizontal(|ui| {
            if d.preview_rx.is_some() {
                ui.spinner();
            }
            ui.checkbox(&mut d.preview_view.show_names, "labels");
            ui.checkbox(&mut d.preview_view.show_ground, "ground");
            ui.checkbox(&mut d.preview_view.show_axes, "joint axes").on_hover_text("Show each joint's axis direction");
            ui.checkbox(&mut d.preview_view.show_glyphs, "joint / drive glyphs").on_hover_text("Revolute, prismatic and spherical joints, motors, gears and belts drawn as parts");
            if let Some(p) = &d.preview {
                d.preview_view.follow_menu(ui, "preview_follow", &p.visuals);
            }
            if ui.small_button("Fit").clicked() {
                d.preview_view.fitted = false;
            }
        });
        let Some(p) = &d.preview else {
            ui.label(RichText::new("building…").weak());
            return;
        };
        if let Some(e) = &p.error {
            ui.colored_label(Color32::from_rgb(235, 110, 90), format!("cannot assemble the model: {e}"));
        }
        // highlight the selected component and the parts it connects
        let mut hl = vec![];
        if let Some(Selection::Comp(id)) = &d.canvas.selected {
            hl.push(*id);
            for c in &d.project.connections {
                if c.a.comp == *id {
                    hl.push(c.b.comp);
                }
                if c.b.comp == *id {
                    hl.push(c.a.comp);
                }
            }
        }
        // CFD domains: box outlines and flow arrows, inlet openings and actuator disks, shaded wall faces
        let c4 = |c: [u8; 4]| Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]);
        let box_c = c4(omp::cfd::scene::box_rgba(ui.visuals().dark_mode));
        let mut lines3d: Vec<([f64; 3], [f64; 3], Color32)> = p.cfd.edges.iter().map(|(a, b)| (*a, *b, box_c)).collect();
        lines3d.extend(p.cfd.lines.iter().map(|(a, b, c)| (*a, *b, c4(*c))));
        let surfaces = p.cfd.faces.iter().map(|(v, t, c)| (v.clone(), t.clone(), c.iter().map(|x| c4(*x)).collect())).map(|(v, t, c): (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>)| (v, t, c, false)).collect();
        let o = DrawOpts { highlight: hl, overlay: String::new(), hint: Some("click a part to select it · drag: orbit · scroll: zoom".into()), lines3d, surfaces, bounds: p.cfd.bounds, ..Default::default() };
        let ev = d.preview_view.show(ui, &p.visuals, &p.snap, &o);
        if let Some(c) = ev.clicked {
            d.canvas.selected = Some(Selection::Comp(c));
        }
    }

    /// Messages and model check in the side panel (opened from the title bar's check badge and
    /// messages button). Returns true when it should be closed.
    fn messages_panel(ui: &mut egui::Ui, d: &mut Doc, bottom: &mut BottomTab) -> bool {
        let mut close = false;
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = ui.add(egui::Button::new(icons::atom(ic::CLOSE)).frame_when_inactive(false)).on_hover_text("Close the panel").clicked();
                if *bottom == BottomTab::Messages && ui.small_button("clear").clicked() {
                    d.messages.clear();
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.selectable_value(&mut *bottom, BottomTab::Messages, RichText::new("Messages").strong());
                    let nerr = d.issues.iter().filter(|i| i.error).count();
                    ui.selectable_value(&mut *bottom, BottomTab::Checks, RichText::new(format!("Model check ({nerr} errors, {} warnings)", d.issues.len() - nerr)).strong());
                });
            });
        });
        ui.separator();
        egui::ScrollArea::vertical().stick_to_bottom(*bottom == BottomTab::Messages).auto_shrink([false, false]).id_salt("msgs").show(ui, |ui| match *bottom {
            BottomTab::Messages => {
                if d.messages.is_empty() {
                    ui.label(RichText::new("no messages").weak());
                }
                for (err, m) in &d.messages {
                    if *err {
                        ui.colored_label(Color32::from_rgb(235, 100, 80), m);
                    } else {
                        ui.label(RichText::new(m).small());
                    }
                }
            }
            BottomTab::Checks => {
                if d.issues.is_empty() {
                    ui.horizontal(|ui| {
                        let ok = Color32::from_rgb(120, 200, 120);
                        icons::show(ui, ic::CHECK, 15.0, ok);
                        ui.label(RichText::new("no issues: the model is ready to run").color(ok));
                    });
                }
                let mut sel = None;
                for i in &d.issues {
                    let col = if i.error { Color32::from_rgb(235, 100, 80) } else { Color32::from_rgb(230, 170, 70) };
                    let r = ui.selectable_label(false, (icons::atom_colored(if i.error { ic::ERROR } else { ic::WARNING }, 14.0, col), RichText::new(i.text(&d.project)).color(col)));
                    if r.clicked() {
                        sel = i.comp.map(Selection::Comp).or(i.conn.map(Selection::Conn));
                    }
                }
                if let Some(s) = sel {
                    // selecting the culprit shows its properties in the side panel
                    d.canvas.selected = Some(s);
                    d.view = View::Map;
                }
            }
        });
        close
    }

    fn fe_editor_window(ctx: &egui::Context, d: &mut Doc) {
        let Some(id) = d.fe_editor.comp else { return };
        let Some(comp) = d.project.comp(id).cloned() else {
            d.fe_editor.comp = None;
            return;
        };
        let Some(part) = comp.fe.clone() else {
            d.fe_editor.comp = None;
            return;
        };
        let p = omp::assemble::P { comp: &comp, project: &d.project, case: 0 };
        let label = p.choice("element");
        let shape = omp::fe::elem_info(&label).map(|e| e.shape).unwrap_or(omp::fe::ElemShape::Tet4);
        let shape = if p.choice("physics").contains("multiphysics") || p.choice("physics").starts_with("Scalar") { shape.linear() } else { shape };
        let params = omp::fe::MeshParams { shape, size: p.num("size").unwrap_or(0.05), min_size: p.num("min_size").unwrap_or(0.05), growth: p.num("growth").unwrap_or(1.3) };
        // Meshing of a large or intricate part can take minutes: it runs on a worker thread (the
        // result lands in the mesh cache) and the window shows its progress meanwhile
        let key = omp::fe::mesh_key(&part, &params);
        // One job at a time: a change of the geometry or settings cancels the running job (the
        // mesher stops at its next pass) and the next one starts when the edits have settled for
        // 300 ms and the old thread is gone
        let mesh: Option<Result<Arc<omp::fe::Mesh>, String>> = if let Some(m) = omp::fe::mesh_ready(&part, &params) {
            d.fe_editor.want = None;
            if let Some(j) = &d.fe_editor.job {
                j.3.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Some(Ok(m))
        } else if let Some((_, e)) = d.fe_editor.failed.as_ref().filter(|(k, _)| *k == key) {
            Some(Err(e.clone()))
        } else {
            let mut done = None;
            // the running job: its result, or its cancellation when it works on something else
            let mut finished = false;
            if let Some((k, _, rx, cancel)) = &d.fe_editor.job {
                if *k != key {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                match rx.try_recv() {
                    Ok(r) => {
                        finished = true;
                        // (a job cancelled by an edit that was undone meshes again)
                        if *k == key && r.as_ref().err().is_none_or(|e| e != omp::fe::CANCELLED) {
                            done = Some(r);
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        finished = true;
                        if *k == key {
                            done = Some(Err("the meshing stopped unexpectedly".into()));
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
            }
            if finished {
                d.fe_editor.job = None;
            }
            if done.is_none() && d.fe_editor.job.is_none() {
                if d.fe_editor.want.as_ref().is_none_or(|(k, _)| *k != key) {
                    d.fe_editor.want = Some((key.clone(), Instant::now()));
                }
                let waited = d.fe_editor.want.as_ref().map_or(0.0, |w| w.1.elapsed().as_secs_f64());
                if waited >= 0.3 {
                    d.fe_editor.want = None;
                    let (tx, rx) = std::sync::mpsc::channel();
                    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let (part, ctx, label, flag) = (part.clone(), ctx.clone(), key.clone(), cancel.clone());
                    d.fe_editor.job = std::thread::Builder::new()
                        .stack_size(64 << 20)
                        .spawn(move || {
                            let _ = tx.send(omp::fe::mesh_cancellable(&part, &params, &flag));
                            ctx.request_repaint();
                        })
                        .ok()
                        .map(|_| (label, Instant::now(), rx, cancel));
                    if d.fe_editor.job.is_none() {
                        done = Some(Err("cannot start the meshing thread".into()));
                    }
                } else {
                    ctx.request_repaint_after(Duration::from_millis(100));
                }
            }
            match done {
                Some(Ok(m)) => Some(Ok(m)),
                Some(Err(e)) => {
                    d.fe_editor.failed = Some((key.clone(), e.clone()));
                    Some(Err(e))
                }
                None => None,
            }
        };
        let mut open = true;
        let mut new_part: Option<omp::fe::FePart> = None;
        let started = d.fe_editor.job.as_ref().map(|j| j.1);
        detach::native_window(ctx, "fe_editor", &format!("FE part: {}", comp.name), [820.0, 640.0], &mut open, |ui| {
            let mesh = match &mesh {
                Some(Ok(m)) => m.clone(),
                Some(Err(e)) => {
                    ui.colored_label(Color32::from_rgb(235, 100, 80), format!("meshing failed: {e}"));
                    if ui.button("Retry").on_hover_text("mesh again (e.g. after the geometry file was fixed)").clicked() {
                        d.fe_editor.failed = None;
                    }
                    return;
                }
                None => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!("meshing … {:.0} s (the window stays usable; large or intricate parts take a while)", started.map_or(0.0, |t| t.elapsed().as_secs_f64())));
                    });
                    ui.ctx().request_repaint_after(Duration::from_millis(200));
                    return;
                }
            };
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{label} · {}", mesh.stats())).small());
            });
            for w in &mesh.warnings {
                let col = if w.starts_with("jagged") { Color32::from_rgb(240, 170, 50) } else { Color32::GRAY };
                ui.horizontal(|ui| {
                    icons::show(ui, ic::WARNING, 13.0, col);
                    ui.label(RichText::new(w).small().color(col));
                });
            }
            // selection by surface topology (tangent chain, edge chain, CAD face): picked by a click
            let pick_id = egui::Id::unique("fe_pick_mode");
            let (mut mode, mut angle, mut status) = ui.data(|dd| dd.get_temp::<(u8, f64, String)>(pick_id)).unwrap_or((0, omp::fe::DEFAULT_TANGENT_ANGLE, String::new()));
            ui.horizontal(|ui| {
                if ui.checkbox(&mut d.fe_editor.paint, (icons::atom(ic::BRUSH), "Paint")).changed() && d.fe_editor.paint {
                    mode = 0;
                }
                if part.areas.is_empty() {
                    ui.label(RichText::new("add a connection area to paint").weak());
                } else {
                    d.fe_editor.area = d.fe_editor.area.min(part.areas.len() - 1);
                    egui::ComboBox::from_id_salt("paint_area").selected_text(&part.areas[d.fe_editor.area].name).show_ui(ui, |ui| {
                        for (k, a) in part.areas.iter().enumerate() {
                            ui.selectable_value(&mut d.fe_editor.area, k, &a.name);
                        }
                    });
                }
                ui.label("brush");
                ui.add(egui::DragValue::new(&mut d.fe_editor.radius).speed(0.001).range(1e-5..=10.0));
                if ui.small_button("Fit").clicked() {
                    d.fe_editor.view.fitted = false;
                }
            });
            ui.horizontal(|ui| {
                ui.label("Pick by click");
                let modes = [
                    (1u8, "Tangent chain", "all connected surface facets whose normals change by less than the angle across each shared edge (lines: the chain of elements)"),
                    (2, "Edge chain", "the sharp edge or outline under the cursor, followed while it turns by less than the angle"),
                    (3, "Surface patch", "the whole surface patch under the cursor of an imported part: a B-rep face (STEP / IGES / BREP), a group, or a smooth region (STL / OBJ, bounded by edges sharper than the patch crease angle of the shape)"),
                ];
                for (k, name, tip) in modes {
                    if ui.selectable_label(mode == k, name).on_hover_text(tip).clicked() {
                        mode = if mode == k { 0 } else { k };
                        status.clear();
                        if mode != 0 {
                            d.fe_editor.paint = false;
                        }
                    }
                }
                if mode == 1 || mode == 2 {
                    ui.label("angle");
                    ui.add(egui::DragValue::new(&mut angle).speed(0.5).range(0.0..=180.0).suffix("°")).on_hover_text("largest change of direction between neighbouring facets / edges that still belongs to the chain");
                }
                if !status.is_empty() {
                    ui.label(RichText::new(&status).small().weak());
                }
            });
            // surface patches of imported parts (B-rep faces, groups, smooth regions of STL / OBJ)
            let patches = omp::fe::select::import_patches(&part);
            if !patches.is_empty() && !part.areas.is_empty() {
                let ai = d.fe_editor.area.min(part.areas.len() - 1);
                if ui.small_button("Paint → patches").on_hover_text("replace the painted strokes of the selected area that cover whole patches by those patches").clicked() {
                    let mut np = part.clone();
                    let mut out = vec![];
                    let mut changed = false;
                    for s in std::mem::take(&mut np.areas[ai].sel) {
                        match mesh.paint_to_patches(&s, part.dim) {
                            Some(v) => {
                                changed = true;
                                for p in v {
                                    if !out.contains(&p) {
                                        out.push(p);
                                    }
                                }
                            }
                            None => out.push(s),
                        }
                    }
                    np.areas[ai].sel = out;
                    if changed {
                        new_part = Some(np);
                        status = "painted strokes replaced by patches".into();
                    } else {
                        status = "no painted stroke covers whole patches".into();
                    }
                }
                egui::CollapsingHeader::new(format!("Surface patches ({})", patches.len())).id_salt("fe_patches").show(ui, |ui| {
                    egui::ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                        for (pid, p) in patches.iter().take(400) {
                            let sel = omp::fe::Selector::CadFace { feature: pid.feature, face: pid.face };
                            let have = part.areas[ai].sel.contains(&sel);
                            ui.horizontal(|ui| {
                                if ui.small_button(if have { "remove" } else { "add" }).on_hover_text(format!("{} the patch to the area '{}'", if have { "remove" } else { "add" }, part.areas[ai].name)).clicked() {
                                    let mut np = part.clone();
                                    if have {
                                        np.areas[ai].sel.retain(|x| *x != sel);
                                    } else {
                                        np.areas[ai].sel.push(sel.clone());
                                    }
                                    new_part = Some(np);
                                }
                                ui.label(RichText::new(format!("{} · {} m² · {} triangles", p.name, omp::model::fmt_num(p.area), p.tris)).small());
                            });
                        }
                        if patches.len() > 400 {
                            ui.label(RichText::new(format!("… {} more", patches.len() - 400)).weak());
                        }
                    });
                });
            }
            // area membership colors
            let palette = [Color32::from_rgb(255, 120, 80), Color32::from_rgb(90, 220, 120), Color32::from_rgb(110, 160, 255), Color32::from_rgb(240, 210, 70), Color32::from_rgb(220, 110, 220), Color32::from_rgb(80, 220, 220)];
            let mut points = vec![];
            for (k, a) in part.areas.iter().enumerate() {
                let n = mesh.select(a, part.dim);
                for i in n {
                    points.push((mesh.nodes[i as usize], palette[k % palette.len()], if k == d.fe_editor.area { 3.5 } else { 2.5 }));
                }
            }
            let snap = omp::run::Snapshot { nodes: mesh.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(), ..Default::default() };
            let vis = vec![omp::assemble::Visual::Mesh {
                comp: id,
                src: omp::assemble::NodeSrc::Global,
                nodes: Arc::new((0..mesh.nodes.len() as i32).collect()),
                tris: Arc::new(mesh.tris.clone()),
                tri_elem: Arc::new(vec![]),
                lines: Arc::new(mesh.lines.clone()),
                color: [170, 175, 200],
                name: comp.name.clone(),
                stress: None,
                scalar: false,
                efield: None,
            }];
            let legend = part.areas.iter().map(|a| format!("• {}", a.name)).collect::<Vec<_>>().join("   ");
            let o = DrawOpts {
                points,
                overlay: legend,
                paint_mode: d.fe_editor.paint,
                hint: Some(if d.fe_editor.paint {
                    "left-drag: paint the selected area · right-drag: orbit · scroll: zoom".into()
                } else if mode != 0 {
                    "click: add the chain / face under the cursor to the selected area · drag: orbit · scroll: zoom".into()
                } else {
                    "drag: orbit · scroll: zoom · tick Paint or pick by click to select connection areas".into()
                }),
                ..Default::default()
            };
            let ev = d.fe_editor.view.show(ui, &vis, &snap, &o);
            if d.fe_editor.paint && ev.dragging_primary && !part.areas.is_empty() {
                if let Some(w) = ev.hover_point {
                    let r = d.fe_editor.radius;
                    let far = d.fe_editor.last.map(|l| ((l[0] - w[0]).powi(2) + (l[1] - w[1]).powi(2) + (l[2] - w[2]).powi(2)).sqrt() > r * 0.4).unwrap_or(true);
                    if far {
                        let mut np = part.clone();
                        let a = &mut np.areas[d.fe_editor.area];
                        match a.sel.iter_mut().find_map(|s| if let omp::fe::Selector::Paint { pts, radius } = s { Some((pts, radius)) } else { None }) {
                            Some((pts, radius)) => {
                                *radius = r;
                                pts.push(w);
                            }
                            None => a.sel.push(omp::fe::Selector::Paint { pts: vec![w], radius: r }),
                        }
                        d.fe_editor.last = Some(w);
                        new_part = Some(np);
                    }
                }
            } else {
                d.fe_editor.last = None;
            }
            if mode != 0 && !part.areas.is_empty() && ev.clicked.is_some() {
                if let Some(w) = ev.hover_point {
                    use omp::fe::Selector as Sel;
                    status.clear();
                    let tangent = if part.dim == omp::fe::PartDim::Line { Sel::TangentEdge { seed: w, angle, crease: omp::fe::DEFAULT_CREASE_ANGLE } } else { Sel::Tangent { seed: w, angle } };
                    let picked = match mode {
                        1 => Some(tangent),
                        2 if mesh.edge_distance(w, omp::fe::DEFAULT_CREASE_ANGLE) <= 2.0 * mesh.mean_edge() => Some(Sel::TangentEdge { seed: w, angle, crease: omp::fe::DEFAULT_CREASE_ANGLE }),
                        2 => {
                            status = "no sharp edge or outline near the click".into();
                            None
                        }
                        _ => match mesh.cad_face_at(w) {
                            Some(f) => Some(Sel::CadFace { feature: f.feature, face: f.face }),
                            None => {
                                status = "no surface patch here (the part has no imported surface): tangent chain used".into();
                                Some(tangent)
                            }
                        },
                    };
                    if let Some(sel) = picked {
                        let n = mesh.topology_select(&sel).map(|p| p.nodes.len()).unwrap_or(0);
                        let note = if status.is_empty() { String::new() } else { format!(" ({status})") };
                        status = format!("added {}: {n} nodes{note}", sel.name().to_lowercase());
                        let mut np = part.clone();
                        let ai = d.fe_editor.area.min(np.areas.len() - 1);
                        if !np.areas[ai].sel.contains(&sel) {
                            np.areas[ai].sel.push(sel);
                            new_part = Some(np);
                        }
                    }
                }
            }
            ui.data_mut(|dd| dd.insert_temp(pick_id, (mode, angle, status.clone())));
        });
        if let Some(np) = new_part {
            if let Some(c) = d.project.comp_mut(id) {
                c.fe = Some(np);
            }
            d.touch();
        }
        if !open {
            d.fe_editor.comp = None;
            d.fe_editor.failed = None;
        }
    }

    /// Reference page of one component.
    fn doc_page(ui: &mut egui::Ui, d: &omp::library::CompDef) {
        let doc = omp::docs::component_doc(d);
        ui.horizontal(|ui| {
            let col = ui.visuals().strong_text_color();
            icons::show(ui, icons::kind(d.kind), 24.0, col);
            ui.heading(&doc.title);
        });
        ui.label(RichText::new(format!("{} · {}", d.dim.name(), d.cat.name())).weak());
        ui.label(RichText::new(doc.physics.clone()).color(Color32::from_rgb(120, 200, 255)));
        ui.add_space(6.0);
        ui.label(&doc.summary);
        if !doc.notes.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new(&doc.notes).italics());
        }
        ui.add_space(8.0);
        if !doc.interfaces.is_empty() {
            ui.label(RichText::new("Interfaces").strong());
            egui::Grid::new(("doc_interfaces", d.kind)).striped(true).spacing([12.0, 4.0]).show(ui, |ui| {
                for (n, t) in &doc.interfaces {
                    ui.label(RichText::new(n).monospace());
                    ui.label(t);
                    ui.end_row();
                }
            });
            ui.add_space(8.0);
        }
        if !doc.params.is_empty() {
            ui.label(RichText::new("Attributes").strong());
            let mut last = String::new();
            for (g, l, t, def, h) in &doc.params {
                if *g != last {
                    ui.add_space(4.0);
                    ui.label(RichText::new(g).underline());
                    last = g.clone();
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(l).strong());
                    ui.label(RichText::new(format!("— {t}, default {def}")).small().weak());
                });
                if !h.is_empty() {
                    ui.label(RichText::new(h).small());
                }
            }
        }
    }

    fn doc_dialog(&mut self, ctx: &egui::Context) {
        let Some(kind) = self.doc_kind else { return };
        let Some(d) = omp::library::def(kind) else {
            self.doc_kind = None;
            return;
        };
        let mut close = false;
        egui::Modal::new(egui::Id::unique("comp_doc")).show(ctx, |ui| {
            ui.set_width(620.0);
            egui::ScrollArea::vertical().max_height(ctx.content_rect().height() * 0.75).show(ui, |ui| Self::doc_page(ui, d));
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Close").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    close = true;
                }
                if ui.button("Open the manual").clicked() {
                    self.manual = Some((0, Some(kind)));
                    close = true;
                }
            });
        });
        if close {
            self.doc_kind = None;
        }
    }

    fn manual_window(&mut self, ctx: &egui::Context) {
        let Some((mut sec, mut comp)) = self.manual else { return };
        let mut open = true;
        let sections = omp::docs::manual();
        detach::native_window(ctx, "manual", "OpenMultiPhysics documentation", [980.0, 680.0], &mut open, |ui| {
            egui::Panel::left("man_toc").default_size(240.0).resizable(true).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(RichText::new("Manual").strong());
                    for (i, (t, _)) in sections.iter().enumerate() {
                        if ui.selectable_label(comp.is_none() && sec == i, *t).clicked() {
                            sec = i;
                            comp = None;
                        }
                    }
                    ui.add_space(8.0);
                    ui.label(RichText::new("Component reference").strong());
                    ui.add(egui::TextEdit::singleline(&mut self.manual_filter).hint_text("search components…"));
                    let f = self.manual_filter.to_lowercase();
                    for dim in Dim::ALL {
                        for d in library::library().iter().filter(|d| d.dim == dim) {
                            if !f.is_empty() && !d.name.to_lowercase().contains(&f) && !d.physics_ref().to_lowercase().contains(&f) {
                                continue;
                            }
                            if ui.selectable_label(comp == Some(d.kind), (icons::atom(icons::kind(d.kind)), d.name)).clicked() {
                                comp = Some(d.kind);
                            }
                        }
                    }
                });
            });
            egui::ScrollArea::vertical().id_salt("man_body").show(ui, |ui| match comp.and_then(omp::library::def) {
                Some(d) => Self::doc_page(ui, d),
                None => {
                    if let Some((t, body)) = sections.get(sec) {
                        ui.heading(*t);
                        ui.add_space(6.0);
                        ui.label(*body);
                        if sec == 4 {
                            ui.add_space(8.0);
                            ui.label(RichText::new("Element types").strong());
                            egui::Grid::new("elem_table").striped(true).show(ui, |ui| {
                                for e in omp::fe::ELEMENTS {
                                    ui.label(e.label);
                                    ui.label(RichText::new(e.chrono).monospace());
                                    ui.end_row();
                                }
                            });
                        }
                    }
                }
            });
        });
        self.manual = if open { Some((sec, comp)) } else { None };
    }

    fn screenshot_step(&mut self, ctx: &egui::Context) {
        let running = self.docs.iter().any(|d| d.running() || d.preview_rx.is_some()) || self.autorun;
        let Some((path, frames)) = &mut self.shot else { return };
        if *frames == u32::MAX {
            if !std::path::Path::new(path.as_str()).exists() {
                ctx.request_repaint();
                return;
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if running {
            *frames = 0;
        } else {
            *frames += 1;
        }
        let wait: u32 = std::env::var("OMP_SHOT_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
        if *frames >= wait {
            *frames = u32::MAX;
            let p = path.clone();
            ctx.request_screenshot(move |img| {
                let [w, h] = img.size;
                let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                if let Some(buf) = image::RgbaImage::from_raw(w as u32, h as u32, bytes) {
                    let _ = buf.save(&p);
                }
            });
        }
        ctx.request_repaint();
    }
}

/// Waits up to `timeout` for a background worker to finish; false when it is still running.
fn wait_worker<T>(rx: &Receiver<T>, done: impl Fn(&T) -> bool, timeout: Duration) -> bool {
    use std::sync::mpsc::RecvTimeoutError;
    let deadline = Instant::now() + timeout;
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(m) if done(&m) => return true,
            Ok(_) => {}
            Err(RecvTimeoutError::Disconnected) => return true,
            Err(RecvTimeoutError::Timeout) => return false,
        }
    }
}

impl OmpApp {
    /// Quitting while a run, preview or thumbnail build is still on a worker thread: those
    /// threads run Chrono / OpenMP code, and the process' static teardown (`exit` →
    /// libomp shutdown, C++ destructors) under them crashes. Stop the runs and give the workers
    /// a moment; if one is still busy, leave without the teardown. (Called from `on_exit`: on
    /// macOS, ⌘Q ends in AppKit's `exit()` without the app ever being dropped.)
    fn shutdown_workers(&mut self) {
        let mut idle = true;
        for d in &mut self.docs {
            idle &= d.shutdown_workers();
        }
        if let Some(rx) = self.examples.thumb_rx.take() {
            // the thumbnail thread walks every example; only ask whether it has finished
            idle &= loop {
                match rx.try_recv() {
                    Ok(_) => {}
                    Err(std::sync::mpsc::TryRecvError::Empty) => break false,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break true,
                }
            };
        }
        if !idle {
            unsafe extern "C" {
                fn _exit(code: i32) -> !;
            }
            unsafe { _exit(0) }
        }
    }
}

impl eframe::App for OmpApp {
    // (the signature carries the GL context because eframe's "glow" feature is on: OMP_RENDERER=glow)
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.assistant.shutdown();
        self.shutdown_workers();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if self.autorun {
            self.autorun = false;
            if let Some(b) = self.docs[self.active].start_run() {
                self.open_msgs(b);
            }
        }
        // every tab polls its own run; only the shown one rebuilds its preview
        let active = self.active;
        for (i, d) in self.docs.iter_mut().enumerate() {
            d.poll(i == active);
            // pause animations, frame export and audio of models not shown in the Results view
            if self.home || i != active || d.view != View::Results {
                d.rview.pause();
            }
        }
        for job in self.assistant.take_jobs() {
            self.docs[self.active].run_job(job);
        }
        {
            let d = &mut self.docs[self.active];
            let df = d.dirty();
            d.dirty_flag = df;
        }
        if self.docs.iter().enumerate().any(|(i, d)| d.running() || d.preview_rx.is_some() || (i == self.active && d.changed_at.is_some())) {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        self.handle_keys(&ctx);
        // ask before quitting with unsaved changes
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close && self.docs.iter().any(|d| d.dirty()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending = Some(Pending::Quit);
        }
        self.screenshot_step(&ctx);
        // windows of their own (native OS windows where the backend allows) and dialogs
        if !self.home {
            Self::fe_editor_window(&ctx, &mut self.docs[self.active]);
            Self::preview_window(&ctx, &mut self.docs[self.active], &mut self.show_preview);
        }
        self.manual_window(&ctx);
        self.assistant.show(&ctx);
        self.doc_dialog(&ctx);
        self.confirm_dialog(&ctx);
        // title bar, view bar, panels
        self.title_bar(ui);
        if self.home {
            self.home_page(ui);
        } else {
            self.view_bar(ui);
            let OmpApp { docs, active, lib_filter, lib_physics, bottom, doc_kind, new_param, msgs_open, msgs_seen, .. } = self;
            let d = &mut docs[*active];
            // a newly selected component / connection takes the side panel back from the messages;
            // a new error message (failed run, save error) opens them
            let nerr_msgs = d.messages.iter().filter(|m| m.0).count();
            if msgs_seen.0 == d.id {
                if d.canvas.selected.is_some() && d.canvas.selected != msgs_seen.2 {
                    *msgs_open = false;
                }
                if nerr_msgs > msgs_seen.1 {
                    *bottom = BottomTab::Messages;
                    *msgs_open = true;
                }
            }
            *msgs_seen = (d.id, nerr_msgs, d.canvas.selected.clone());
            if *msgs_open {
                let mut close = false;
                egui::Panel::right("props").default_size(380.0).resizable(true).show(ui, |ui| close = Self::messages_panel(ui, d, bottom));
                if close {
                    *msgs_open = false;
                }
            }
            let msgs_shown = *msgs_open;
            match d.view {
                View::Map => {
                    egui::Panel::left("library").default_size(270.0).resizable(true).show(ui, |ui| Self::library_panel(ui, d, lib_filter, lib_physics));
                    // a selection takes over the panel; dismissing it does not bring the model info back
                    if d.canvas.selected.is_some() {
                        d.canvas.show_info = false;
                    }
                    if !msgs_shown && (d.canvas.selected.is_some() || d.canvas.show_info) {
                        egui::Panel::right("props").default_size(380.0).resizable(true).show(ui, |ui| Self::props_panel(ui, d, doc_kind));
                    }
                    egui::CentralPanel::default().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let r = ui.toggle_value(&mut d.canvas.edit_conn, (icons::atom(ic::LINK), "Edit connections")).on_hover_text(
                                "Click a component, then another one, to connect them (the interfaces are chosen automatically, or in a popup when several fit). \
                                 The line attaches to the facing sides of the two boxes. Click a line to edit its interfaces.",
                            );
                            if r.changed() {
                                d.canvas.pick = None;
                            }
                            ui.separator();
                            if ui.add(icons::button(ic::FIT, "Fit")).on_hover_text("Fit the model map in the window").clicked() {
                                d.canvas.fit_request = true;
                            }
                            if ui.button("Tidy lines").on_hover_text("Attach every connection line to the facing sides of its two boxes (shortest lines)").clicked() {
                                for c in &mut d.project.connections {
                                    c.auto_sides = true;
                                    c.ends = None;
                                }
                                d.touch();
                            }
                            // subassemblies: group the selection, edit / ungroup a block, insert one
                            if subasm::buttons(ui, d) {
                                d.touch();
                            }
                        });
                        if subasm::breadcrumb(ui, d) {
                            d.touch();
                        }
                        let issues = d.issues.clone();
                        if d.canvas.show(ui, &mut d.project, &issues) {
                            d.touch();
                        }
                    });
                }
                View::Cases => {
                    egui::CentralPanel::default().show(ui, |ui| {
                        if props::case_setup(ui, &mut d.project, new_param) {
                            d.touch();
                        }
                    });
                }
                View::RunSetup => {
                    egui::CentralPanel::default().show(ui, |ui| {
                        ui.set_max_width(700.0);
                        if props::run_setup(ui, &mut d.project) {
                            d.touch();
                        }
                    });
                }
                View::Results => {
                    egui::CentralPanel::default().show(ui, |ui| {
                        if !d.results.is_empty() && d.results_name != d.project.name {
                            ui.label(RichText::new(format!("Results of '{}'", d.results_name)).weak());
                        }
                        let running = d.running();
                        d.rview.show(ui, &d.results, running);
                    });
                }
            }
            d.track_history(&ctx);
        }
        // window title: "OpenMultiPhysics - <model>" ("untitled" for a new model), "*" = unsaved
        let d = &self.docs[self.active];
        let title = format!("OpenMultiPhysics - {}{}", d.title(), if d.dirty_flag { "*" } else { "" });
        if title != self.window_title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.window_title = title;
        }
        self.resize_handles(&ctx);
    }
}

/// Attribute panel of a selected connection: the interfaces at both ends (only compatible ones are
/// offered), where the line attaches to the boxes, bend points. Returns true if the model changed.
fn connection_editor(ui: &mut egui::Ui, project: &mut Project, i: usize, canvas: &mut Canvas) -> bool {
    let mut changed = false;
    let Some(c) = project.connections.get(i).cloned() else { return false };
    let (name_a, name_b) = (project.comp(c.a.comp).map(|c| c.name.clone()).unwrap_or_default(), project.comp(c.b.comp).map(|c| c.name.clone()).unwrap_or_default());
    ui.label(RichText::new(format!("{name_a} ↔ {name_b}")).weak());
    ui.add_space(6.0);
    // candidate interfaces for each end, with the other end fixed (excluding this connection)
    let mut others = project.clone();
    others.connections.remove(i);
    let opts_a: Vec<String> = omp::validate::interface_pairs(&others, c.a.comp, None, c.b.comp, Some(&c.b.interface)).into_iter().map(|x| x.0).collect();
    let opts_b: Vec<String> = omp::validate::interface_pairs(&others, c.a.comp, Some(&c.a.interface), c.b.comp, None).into_iter().map(|x| x.1).collect();
    egui::Grid::new("conn_interfaces").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
        for (end, cname, interface, opts) in [(0, &name_a, c.a.interface.clone(), opts_a), (1, &name_b, c.b.interface.clone(), opts_b)] {
            ui.label(format!("{cname} interface"));
            let mut sel = interface.clone();
            egui::ComboBox::from_id_salt(("conn_interface", end)).selected_text(sel.clone()).show_ui(ui, |ui| {
                let mut all = opts.clone();
                if !all.contains(&interface) {
                    all.insert(0, interface.clone());
                }
                for o in all {
                    ui.selectable_value(&mut sel, o.clone(), o);
                }
            })
            .response
            .on_hover_text("Only interfaces that can be wired to the other end are listed");
            if sel != interface {
                let cn = &mut project.connections[i];
                if end == 0 {
                    cn.a.interface = sel;
                } else {
                    cn.b.interface = sel;
                }
                changed = true;
            }
            ui.end_row();
        }
    });
    ui.add_space(6.0);
    let cn = &mut project.connections[i];
    if ui.checkbox(&mut cn.auto_sides, "Attach to the facing sides (shortest line)").changed() {
        if cn.auto_sides {
            cn.ends = None;
        }
        changed = true;
    }
    if !cn.auto_sides {
        let mut at_interfaces = cn.ends.is_none();
        if ui.checkbox(&mut at_interfaces, "Attach at the interfaces").changed() {
            cn.ends = if at_interfaces { None } else { Some([omp::model::InterfacePlace { side: Side::Right, order: 0.5 }, omp::model::InterfacePlace { side: Side::Left, order: 0.5 }]) };
            changed = true;
        }
        if let Some(ends) = cn.ends.as_mut() {
            for (k, e) in ends.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(if k == 0 { "Side at A" } else { "Side at B" });
                    for (sd, lbl) in [(Side::Left, "left"), (Side::Right, "right"), (Side::Top, "top"), (Side::Bottom, "bottom")] {
                        if ui.selectable_label(e.side == sd, lbl).clicked() {
                            e.side = sd;
                            e.order = 0.5;
                            changed = true;
                        }
                    }
                });
            }
        }
    }
    ui.label(RichText::new(format!("{} bend point(s) — drag the line to add one; double-click one, or click it and press Del, to remove it", cn.pts.len())).small().weak());
    let mut delete = false;
    ui.horizontal(|ui| {
        if !cn.pts.is_empty() && ui.button("Straighten").clicked() {
            cn.pts.clear();
            changed = true;
        }
        delete = ui.add(icons::button(ic::TRASH, "Delete connection")).clicked();
    });
    if delete {
        canvas.delete_selected(project);
        changed = true;
    }
    changed
}
