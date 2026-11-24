//! OpenMultiPhysics GUI: model map builder (pre-processing) with a live 3D preview and
//! model checks, example library, FE part editor, and results (post-processing).

mod assistant;
mod audio;
mod canvas;
mod circuit_view;
mod curves;
mod fields;
mod flow;
mod harmonic;
mod icons;
mod vehicle_view;
mod mech_view;
mod motor_view;
mod thermal_view;
mod props;
mod results;
mod view3d;
mod viewkit;

use canvas::{Canvas, Selection};
use eframe::egui::{self, Color32, RichText};
use omp::library::{self, Cat, Dim, Side};
use omp::model::Project;
use omp::run::{self, CaseResult, Preview, RunMsg};
use omp::validate::Issue;
use results::ResultsView;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};
use view3d::{DrawOpts, View3D};

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Map,
    Cases,
    RunSetup,
    Results,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BottomTab {
    Messages,
    Checks,
}

/// Example library window state.
struct ExampleBrowser {
    open: bool,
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
            let dom = library::ports_of(a).iter().find(|x| x.name == c.a.port).map(|x| x.domain.color()).unwrap_or([120, 160, 230]);
            sk.lines.push((a.pos, b.pos, dom));
        }
    }
    sk
}

fn draw_sketch(ui: &mut egui::Ui, sk: &Sketch, rect: egui::Rect) {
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
            for (i, d) in omp::demos::demos().iter().enumerate() {
                let p = (d.build)();
                // the cache key changes when the example changes
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                serde_json::to_string(&p).unwrap_or_default().hash(&mut h);
                dark.hash(&mut h);
                // bump when the renderer or the visuals change
                "thumbs-v3".hash(&mut h);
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

/// FE part editor window state.
/// Action that discards the current model; asks first when there are unsaved changes.
#[derive(Clone)]
enum Pending {
    New,
    Open,
    Example(usize),
    Close,
}

struct FeEditor {
    comp: Option<u32>,
    view: View3D,
    area: usize,
    paint: bool,
    radius: f64,
    last: Option<[f64; 3]>,
}

pub struct OmpApp {
    project: Project,
    path: Option<PathBuf>,
    /// model as last saved / loaded (unsaved changes = project differs from it)
    saved: Project,
    /// undo / redo history of committed model states
    undo: Vec<Project>,
    redo: Vec<Project>,
    /// last committed state; edits in progress (drags, typing) are committed when they end
    base: Project,
    edit_at: Instant,
    pending: Option<Pending>,
    allow_close: bool,
    /// window title last sent to the OS
    window_title: String,
    view: View,
    canvas: Canvas,
    results: Vec<CaseResult>,
    results_name: String,
    rview: ResultsView,
    rx: Option<Receiver<RunMsg>>,
    cancel: Arc<AtomicBool>,
    progress: Vec<(usize, f32)>,
    /// names of the cases of the run in progress, by case index
    run_names: Vec<String>,
    messages: Vec<(bool, String)>,
    lib_filter: String,
    /// physics types shown in the component library (empty: all)
    lib_physics: std::collections::BTreeSet<omp::library::Physics>,
    new_param: String,
    chrono_version: String,
    autorun: bool,
    /// OMP_SCREENSHOT=<file.png>: save a screenshot once idle, then quit (scripted checks)
    shot: Option<(String, u32)>,
    // model checks and preview
    issues: Vec<Issue>,
    changed_at: Option<Instant>,
    preview: Option<Preview>,
    preview_rx: Option<Receiver<Preview>>,
    preview_view: View3D,
    show_preview: bool,
    bottom: BottomTab,
    examples: ExampleBrowser,
    fe_editor: FeEditor,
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
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let demos = omp::demos::demos();
        // OMP_DEMO=<n|id> opens a demo at start-up; OMP_AUTORUN=1 runs it (scripted checks)
        let di = std::env::var("OMP_DEMO")
            .ok()
            .and_then(|s| s.parse::<usize>().ok().or_else(|| demos.iter().position(|d| d.id == s)))
            .filter(|i| *i < demos.len())
            .unwrap_or_else(|| demos.iter().position(|d| d.id == "slider_crank").unwrap_or(0));
        let project = (demos[di].build)();
        let mut canvas = Canvas::default();
        if let Ok(n) = std::env::var("OMP_SELECT") {
            canvas.selected = project.components.iter().find(|c| c.name == n).map(|c| Selection::Comp(c.id));
        }
        let mut app = OmpApp {
            issues: omp::validate::validate(&project),
            saved: project.clone(),
            base: project.clone(),
            undo: vec![],
            redo: vec![],
            edit_at: Instant::now(),
            pending: None,
            allow_close: false,
            window_title: String::new(),
            project,
            path: None,
            // OMP_VIEW=run|cases|results: start in that view (scripted checks)
            view: match std::env::var("OMP_VIEW").as_deref() {
                Ok("run") => View::RunSetup,
                Ok("cases") => View::Cases,
                Ok("results") => View::Results,
                _ => View::Map,
            },
            canvas,
            results: vec![],
            results_name: String::new(),
            rview: ResultsView::default(),
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            progress: vec![],
            run_names: vec![],
            messages: vec![],
            lib_filter: String::new(),
            lib_physics: Default::default(),
            new_param: String::new(),
            chrono_version: omp::chrono::chrono_version(),
            autorun: std::env::var("OMP_AUTORUN").is_ok(),
            shot: std::env::var("OMP_SCREENSHOT").ok().map(|p| (p, 0)),
            changed_at: Some(Instant::now() - Duration::from_secs(10)),
            preview: None,
            preview_rx: None,
            preview_view: View3D { field: view3d::Field::None, ..Default::default() },
            show_preview: std::env::var("OMP_PREVIEW").is_ok(),
            bottom: BottomTab::Messages,
            examples: ExampleBrowser { open: std::env::var("OMP_EXAMPLES").is_ok(), filter: String::new(), physics: None, topic: None, selected: di, descriptions: Default::default(), thumbs: Default::default(), sketches: Default::default(), thumb_rx: None },
            doc_kind: None,
            manual: None,
            manual_filter: String::new(),
            assistant: assistant::Assistant::new(&cc.egui_ctx),
            fe_editor: FeEditor { comp: None, view: View3D { field: view3d::Field::None, ..Default::default() }, area: 0, paint: false, radius: 0.02, last: None },
        };
        // OMP_OPEN=<model file>: open a model (with results) at start-up (scripted checks)
        if let Ok(path) = std::env::var("OMP_OPEN")
            && let Ok((p, results)) = run::load_file(std::path::Path::new(&path)) {
                app.load_project(p, Some(PathBuf::from(&path)));
                if !results.is_empty() {
                    app.results = results;
                    app.results_name = app.project.name.clone();
                    app.rview.reset(&app.results);
                    // OMP_FRAME=<n>: result frame shown at start-up (scripted checks)
                    if let Some(f) = std::env::var("OMP_FRAME").ok().and_then(|v| v.parse::<usize>().ok()) {
                        app.rview.frame = f;
                    }
                    // OMP_RESULTS_TAB=<plots|animation|flow|circuit|motor|mechanics|thermal|spectra|…>: tab shown at start-up
                    if let Ok(t) = std::env::var("OMP_RESULTS_TAB") {
                        app.rview.set_tab_named(&t);
                    }
                    if std::env::var("OMP_VIEW").as_deref() == Ok("results") {
                        app.view = View::Results;
                    }
                }
            }
        if let Ok(id) = std::env::var("OMP_FE_EDITOR") {
            app.fe_editor.comp = app.project.components.iter().find(|c| c.name == id).map(|c| c.id);
        }
        app
    }

    fn running(&self) -> bool {
        self.rx.is_some()
    }

    /// Call after every edit of the project.
    fn touch(&mut self) {
        self.changed_at = Some(Instant::now());
        self.edit_at = Instant::now();
        self.issues = omp::validate::validate(&self.project);
    }

    fn dirty(&self) -> bool {
        self.project != self.saved
    }

    /// Records finished edits in the undo history. An edit is finished when no mouse button
    /// is held and no text field is being typed in (or typing paused for a second).
    fn track_history(&mut self, ctx: &egui::Context) {
        if self.project == self.base {
            return;
        }
        let down = ctx.input(|i| i.pointer.any_down());
        let typing = ctx.egui_wants_keyboard_input() && self.edit_at.elapsed() < Duration::from_millis(900);
        if down || typing {
            return;
        }
        self.commit();
    }

    fn commit(&mut self) {
        if self.project == self.base {
            return;
        }
        let prev = std::mem::replace(&mut self.base, self.project.clone());
        self.undo.push(prev);
        if self.undo.len() > 300 {
            self.undo.remove(0);
        }
        self.redo.clear();
        // edits that bypassed touch() (context menus) still refresh checks and preview
        self.touch();
    }

    fn undo(&mut self) {
        self.commit();
        if let Some(p) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.project, p));
            self.after_history();
        }
    }

    fn redo(&mut self) {
        self.commit();
        if let Some(p) = self.redo.pop() {
            self.undo.push(std::mem::replace(&mut self.project, p));
            self.after_history();
        }
    }

    fn after_history(&mut self) {
        self.base = self.project.clone();
        self.touch();
        // drop selections that no longer exist
        let keep = match &self.canvas.selected {
            Some(Selection::Comp(id)) => self.project.comp(*id).is_some(),
            Some(Selection::Conn(i)) => *i < self.project.connections.len(),
            Some(Selection::Note(i)) => *i < self.project.notes.len(),
            None => true,
        };
        if !keep {
            self.canvas.selected = None;
        }
        if self.fe_editor.comp.map(|id| self.project.comp(id).is_none()).unwrap_or(false) {
            self.fe_editor.comp = None;
        }
    }

    /// Applies the edits that the assistant and MCP clients queued (they arrive from other threads
    /// and run here, so they go through the normal change / undo path).
    fn run_mcp_jobs(&mut self) {
        for job in self.assistant.take_jobs() {
            let mut c = omp::mcp::tools::Ctx::new(&mut self.project, &mut self.path, &mut self.results, &mut self.results_name);
            let r = (job.f)(&mut c);
            let (touched, replaced, results_changed, saved_now) = (c.touched, c.replaced, c.results_changed, c.saved_now);
            let _ = job.reply.send(r);
            if touched {
                self.messages.push((false, format!("assistant: {}", job.label)));
                self.touch();
            }
            if replaced {
                self.rview.audio.stop();
                self.canvas.selected = None;
                self.canvas.fit_request = true;
                self.preview = None;
                self.preview_view.fitted = false;
                self.fe_editor.comp = None;
                self.view = View::Map;
                self.changed_at = Some(Instant::now() - Duration::from_secs(10));
            }
            if results_changed {
                self.rview.reset(&self.results);
                if !self.results.is_empty() && self.results_name == self.project.name && !replaced {
                    self.view = View::Results;
                }
            }
            if saved_now {
                self.saved = self.project.clone();
            }
            // keep the selection valid after removals
            if let Some(Selection::Comp(id)) = &self.canvas.selected
                && self.project.comp(*id).is_none()
            {
                self.canvas.selected = None;
            }
        }
    }

    /// Runs `a` now, or asks to save first when the model has unsaved changes.
    fn request(&mut self, a: Pending, ctx: &egui::Context) {
        if self.dirty() {
            self.pending = Some(a);
        } else {
            self.perform(a, ctx);
        }
    }

    fn perform(&mut self, a: Pending, ctx: &egui::Context) {
        match a {
            Pending::New => self.load_project(Project::default(), None),
            Pending::Open => {
                if let Some(path) = rfd::FileDialog::new().add_filter("OpenMultiPhysics model", &["json", "ompr"]).add_filter("Model with results", &["ompr"]).pick_file() {
                    match run::load_file(&path) {
                        Ok((p, results)) => {
                            self.load_project(p, Some(path));
                            if !results.is_empty() {
                                self.messages.push((false, format!("loaded {} saved result case(s)", results.len())));
                                self.results = results;
                                self.results_name = self.project.name.clone();
                                self.rview.reset(&self.results);
                                self.view = View::Results;
                            }
                        }
                        Err(e) => self.messages.push((true, format!("could not open: {e}"))),
                    }
                }
            }
            Pending::Example(i) => {
                let demos = omp::demos::demos();
                if let Some(d) = demos.get(i) {
                    self.load_project((d.build)(), None);
                    self.examples.open = false;
                }
            }
            Pending::Close => {
                self.allow_close = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    /// "Save changes?" dialog for a pending action.
    fn confirm_dialog(&mut self, ctx: &egui::Context) {
        let Some(a) = self.pending.clone() else { return };
        let what = match a {
            Pending::New => "creating a new model",
            Pending::Open => "opening another model",
            Pending::Example(_) => "opening the example",
            Pending::Close => "quitting",
        };
        let mut choice = None;
        egui::Modal::new(egui::Id::unique("confirm_unsaved")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.heading("Unsaved changes");
            ui.label(format!("'{}' has unsaved changes. Save them before {what}?", self.project.name));
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Save").strong()).clicked() {
                    choice = Some(0);
                }
                if ui.button("Don't save").clicked() {
                    choice = Some(1);
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    choice = Some(2);
                }
            });
        });
        match choice {
            Some(0) => {
                self.save(false);
                self.pending = None;
                if !self.dirty() {
                    self.perform(a, ctx);
                }
            }
            Some(1) => {
                self.pending = None;
                self.perform(a, ctx);
            }
            Some(2) => self.pending = None,
            _ => {}
        }
    }

    fn load_project(&mut self, mut p: Project, path: Option<PathBuf>) {
        for m in omp::migrate::migrate(&mut p) {
            self.messages.push((false, format!("upgraded: {m}")));
        }
        self.project = p;
        self.saved = self.project.clone();
        self.base = self.project.clone();
        self.undo.clear();
        self.redo.clear();
        self.path = path;
        self.canvas = Canvas::default();
        self.view = View::Map;
        self.preview = None;
        self.preview_view.fitted = false;
        self.issues = omp::validate::validate(&self.project);
        self.changed_at = Some(Instant::now() - Duration::from_secs(10));
        self.fe_editor.comp = None;
        // results (and any clip still playing) belong to the previous model
        self.results.clear();
        self.results_name = self.project.name.clone();
        self.rview.audio.stop();
        self.rview.live.clear();
        self.rview.reset(&self.results);
        self.messages.push((false, format!("loaded '{}'", self.project.name)));
    }

    fn start_run(&mut self) {
        if self.running() {
            return;
        }
        self.issues = omp::validate::validate(&self.project);
        let errors: Vec<String> = self.issues.iter().filter(|i| i.error).map(|i| i.text(&self.project)).collect();
        if !errors.is_empty() {
            self.messages.push((true, format!("cannot run: {} error(s) in the model — see Model check", errors.len())));
            for e in errors {
                self.messages.push((true, format!("  ✖ {e}")));
            }
            self.bottom = BottomTab::Checks;
            return;
        }
        let (tx, rx) = channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let p = self.project.clone();
        let c = self.cancel.clone();
        std::thread::spawn(move || run::run_all(p, c, tx));
        self.rx = Some(rx);
        self.results.clear();
        self.results_name = self.project.name.clone();
        self.progress = self.project.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| (i, 0.0)).collect();
        self.run_names = self.project.cases.cases.iter().map(|c| c.name.clone()).collect();
        self.rview.live.clear();
        self.rview.live_progress = self.progress.iter().map(|p| (self.run_names[p.0].clone(), 0.0)).collect();
        self.messages.push((false, format!("running '{}' ({}) …", self.project.name, self.project.study.kind.name())));
    }

    fn poll(&mut self) {
        // background preview
        if let Some(rx) = &self.preview_rx
            && let Ok(p) = rx.try_recv() {
                if !self.preview_view.fitted || self.preview.as_ref().map(|q| q.visuals.is_empty()).unwrap_or(true) {
                    self.preview_view.fitted = false;
                }
                self.preview = Some(p);
                self.preview_rx = None;
            }
        // the preview also resolves joint locations for the attribute editor, so it is rebuilt
        // on the model map even when its window is closed
        if self.preview_rx.is_none() && self.view == View::Map
            && let Some(t) = self.changed_at
                && t.elapsed() > Duration::from_millis(350) {
                    self.changed_at = None;
                    let (tx, rx) = channel();
                    let p = self.project.clone();
                    std::thread::Builder::new()
                        .stack_size(64 << 20)
                        .spawn(move || {
                            let _ = tx.send(run::preview(&p));
                        })
                        .ok();
                    self.preview_rx = Some(rx);
                }
        let Some(rx) = &self.rx else { return };
        let mut finished = false;
        while let Ok(m) = rx.try_recv() {
            match m {
                RunMsg::Progress { case, frac } => {
                    if let Some(p) = self.progress.iter_mut().find(|p| p.0 == case) {
                        p.1 = frac;
                    }
                }
                RunMsg::Log { case, line } => {
                    // the same lines end up in the Log tab of the case's results
                    let name = self.run_names.get(case).cloned().unwrap_or_default();
                    let prefix = if self.progress.len() > 1 { format!("{name}: ") } else { String::new() };
                    self.messages.push((results::log_kind(&line) == 2, format!("{prefix}{line}")));
                    self.rview.live.push((name, line));
                }
                RunMsg::Done(r) => {
                    // log lines were streamed already; a failure is repeated in red with its full text
                    if let Some(e) = &r.error {
                        self.messages.push((true, format!("{}: {e}", r.case_name)));
                    }
                    if let Some(p) = self.progress.iter_mut().find(|p| p.0 == r.case) {
                        p.1 = 1.0;
                    }
                    self.results.push(*r);
                }
                RunMsg::Finished => finished = true,
            }
        }
        self.rview.live_progress = self.progress.iter().map(|p| (self.run_names.get(p.0).cloned().unwrap_or_default(), p.1)).collect();
        if finished {
            self.rx = None;
            self.results.sort_by_key(|r| r.case);
            self.rview.reset(&self.results);
            match std::env::var("OMP_TAB").as_deref() {
                Ok("anim") => {
                    self.rview.tab = results::RTab::Animation;
                    self.rview.frame = usize::MAX;
                }
                Ok("plots") => self.rview.tab = results::RTab::Plots,
                Ok("table") => self.rview.tab = results::RTab::Table,
                Ok("spectra") => self.rview.tab = results::RTab::Spectra,
                Ok("fields") => self.rview.tab = results::RTab::Fields,
                _ => {}
            }
            if self.results.iter().any(|r| r.error.is_none() || !r.time.is_empty()) {
                self.view = View::Results;
            }
        }
    }

    /// Saves the model. A `.ompr` path (or `with_results`) also stores the simulation results.
    fn save(&mut self, as_new: bool) {
        self.save_impl(as_new, false)
    }

    fn save_impl(&mut self, as_new: bool, with_results: bool) {
        let cur_is_ompr = self.path.as_ref().map(|p| p.extension().map(|e| e == "ompr").unwrap_or(false)).unwrap_or(false);
        let path = if as_new || self.path.is_none() || (with_results && !cur_is_ompr) {
            let base = self.project.name.replace(' ', "_");
            if with_results {
                rfd::FileDialog::new().add_filter("Model with results", &["ompr"]).set_file_name(format!("{base}.ompr")).save_file()
            } else {
                rfd::FileDialog::new().add_filter("OpenMultiPhysics model", &["omp.json", "json"]).set_file_name(format!("{base}.omp.json")).save_file()
            }
        } else {
            self.path.clone()
        };
        let Some(path) = path else { return };
        let ompr = path.extension().map(|e| e == "ompr").unwrap_or(false);
        // results are only stored if they belong to this model
        let res = (ompr && !self.results.is_empty() && self.results_name == self.project.name).then_some(&self.results[..]);
        if ompr && res.is_none() && !self.results.is_empty() {
            self.messages.push((true, "the results belong to another model and were not saved".into()));
        }
        match run::save_file(&path, &self.project, if ompr { Some(res.unwrap_or(&[])) } else { None }) {
            Ok(()) => {
                let n = res.map(|r| r.len()).unwrap_or(0);
                self.messages.push((false, if n > 0 { format!("saved {} with {n} result case(s)", path.display()) } else { format!("saved {}", path.display()) }));
                self.path = Some(path);
                self.saved = self.project.clone();
            }
            Err(e) => self.messages.push((true, format!("save failed: {e}"))),
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("New model").clicked() {
                    ui.close();
                    self.request(Pending::New, &ui.ctx().clone());
                }
                if ui.button("Open…").clicked() {
                    ui.close();
                    self.request(Pending::Open, &ui.ctx().clone());
                }
                if ui.button("Example library…").clicked() {
                    self.examples.open = true;
                    ui.close();
                }
                if ui.button("Save").clicked() {
                    ui.close();
                    self.save(false);
                }
                if ui.button("Save as…").clicked() {
                    ui.close();
                    self.save(true);
                }
                let has_res = !self.results.is_empty() && self.results_name == self.project.name;
                if ui.add_enabled(has_res, egui::Button::new("Save with results…")).on_hover_text("store the model and its simulation results in one .ompr file").on_disabled_hover_text("run the model first").clicked() {
                    ui.close();
                    self.save_impl(true, true);
                }
                ui.separator();
                if ui.button("Quit").clicked() {
                    ui.close();
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("Edit", |ui| {
                let m = if cfg!(target_os = "macos") { "⌘" } else { "Ctrl+" };
                if ui.add_enabled(!self.undo.is_empty() || self.project != self.base, egui::Button::new("Undo").shortcut_text(format!("{m}Z"))).clicked() {
                    self.undo();
                    ui.close();
                }
                if ui.add_enabled(!self.redo.is_empty(), egui::Button::new("Redo").shortcut_text(format!("{m}⇧Z / {m}Y"))).clicked() {
                    self.redo();
                    ui.close();
                }
            });
            ui.menu_button("View", |ui| {
                if ui.button("Dark theme").clicked() {
                    ui.ctx().set_visuals(egui::Visuals::dark());
                    ui.close();
                }
                if ui.button("Light theme").clicked() {
                    ui.ctx().set_visuals(egui::Visuals::light());
                    ui.close();
                }
                if ui.button("Fit model map").clicked() {
                    self.canvas.fit_request = true;
                    ui.close();
                }
                ui.checkbox(&mut self.show_preview, "3D model preview window");
            });
            ui.menu_button("Help", |ui| {
                if ui.button("📖 Documentation").clicked() {
                    self.manual = Some((0, None));
                    ui.close();
                }
                ui.separator();
                ui.label(format!("OpenMultiPhysics — physics by Project Chrono {}", self.chrono_version));
                ui.label("Build: pick components from the library, wire ports, set attributes.");
                ui.label("Boundary conditions and loads are components wired to the parts they act on.");
                ui.label("Joints are placed automatically between the parts they connect (or relative to a part, or absolutely).");
                ui.label("Run Setup: transient / static / modal. Case Setup: parametric cases.");
                ui.label("Results: plots (time or FFT), 3D animation, modes, spectra, summary.");
            });
            ui.separator();
            let (cu, cr) = (!self.undo.is_empty() || self.project != self.base, !self.redo.is_empty());
            if ui.add_enabled(cu, egui::Button::new("↶")).on_hover_text("undo (⌘/Ctrl+Z)").clicked() {
                self.undo();
            }
            if ui.add_enabled(cr, egui::Button::new("↷")).on_hover_text("redo (⌘/Ctrl+Shift+Z, ⌘/Ctrl+Y)").clicked() {
                self.redo();
            }
            let nerr = self.issues.iter().filter(|i| i.error).count();
            let nwarn = self.issues.iter().filter(|i| !i.error).count();
            if ui.selectable_label(false, RichText::new(format!("✖ {nerr}  ⚠ {nwarn}")).color(if nerr > 0 { Color32::from_rgb(235, 100, 80) } else { Color32::GRAY })).on_hover_text("model check").clicked() {
                self.bottom = BottomTab::Checks;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.selectable_label(self.assistant.open, RichText::new("🤖 Assistant").size(14.0)).on_hover_text("chat with an AI assistant that builds and runs models, and set up MCP for Claude Desktop / Code / Cursor").clicked() {
                    self.assistant.open = !self.assistant.open;
                }
                if ui.button(RichText::new("📚 Examples").size(14.0)).on_hover_text("open the example library").clicked() {
                    self.examples.open = true;
                }
            });
        });
        ui.horizontal(|ui| {
            for (v, name) in [(View::Map, "🗺 Model Map"), (View::Cases, "▦ Case Setup"), (View::RunSetup, "⚙ Run Setup"), (View::Results, "📊 Results")] {
                ui.selectable_value(&mut self.view, v, RichText::new(name).size(14.0));
            }
            ui.separator();
            if ui.selectable_label(self.show_preview, RichText::new("🧊 3D preview").size(14.0)).on_hover_text("show the assembled model in 3D (parts, joints, boundary conditions)").clicked() {
                self.show_preview = !self.show_preview;
            }
            let running = self.running();
            let nerr = self.issues.iter().filter(|i| i.error).count();
            let run_btn = egui::Button::new(RichText::new("▶ Run").size(14.0).color(if nerr == 0 { Color32::from_rgb(120, 220, 120) } else { Color32::from_rgb(200, 120, 110) }));
            if ui.add_enabled(!running, run_btn).on_hover_text(if nerr == 0 { "run all active cases (F5)".to_string() } else { format!("{nerr} error(s) must be fixed first") }).clicked() {
                self.start_run();
            }
            if running {
                if self.cancel.load(Ordering::Relaxed) {
                    ui.add_enabled(false, egui::Button::new("■ Stopping…")).on_disabled_hover_text("waiting for the running solver step / factorization to return");
                } else if ui.button("■ Stop").clicked() {
                    self.cancel.store(true, Ordering::Relaxed);
                }
                let frac = self.progress.iter().map(|p| p.1).sum::<f32>() / self.progress.len().max(1) as f32;
                ui.add(egui::ProgressBar::new(frac).desired_width(160.0).show_percentage());
                ui.spinner();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("Chrono {}  ·  {}", self.chrono_version, self.project.study.kind.name())).small().weak());
            });
        });
    }

    /// One draggable / clickable library entry.
    fn library_item(&mut self, ui: &mut egui::Ui, d: &'static omp::library::CompDef) {
        let sel = self.canvas.placing == Some(d.kind);
        let r = ui
            .dnd_drag_source(egui::Id::unique(("lib_dnd", d.kind)), d.kind, |ui| ui.selectable_label(sel, format!("{}  {}", d.icon, d.name)))
            .inner
            .on_hover_text(format!("{}\n\nChrono: {}\n\nDrag onto the map, or click and then click on the map to place.", d.description, d.chrono));
        if r.clicked() {
            self.canvas.placing = if sel { None } else { Some(d.kind) };
            self.view = View::Map;
        }
    }

    fn library_panel(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.label(RichText::new("Component Library").strong());
        ui.add(egui::TextEdit::singleline(&mut self.lib_filter).hint_text("search…"));
        // physics-type filter (alphabetical; several can be on, none = all)
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if ui.selectable_label(self.lib_physics.is_empty(), "All").on_hover_text("show components of every physics type").clicked() {
                self.lib_physics.clear();
            }
            for ph in omp::library::Physics::ALL {
                let on = self.lib_physics.contains(&ph);
                let n = library::library().iter().filter(|d| d.physics().contains(&ph)).count();
                if ui.selectable_label(on, format!("{} {}", ph.icon(), ph.name())).on_hover_text(format!("{} components; click to toggle (several types can be combined)", n)).clicked() {
                    if on {
                        self.lib_physics.remove(&ph);
                    } else {
                        self.lib_physics.insert(ph);
                    }
                }
            }
        });
        ui.add_space(4.0);
        let f = self.lib_filter.to_lowercase();
        let phys = self.lib_physics.clone();
        let matches = |d: &omp::library::CompDef| {
            (phys.is_empty() || d.physics().iter().any(|p| phys.contains(p))) && (f.is_empty() || d.name.to_lowercase().contains(&f) || d.chrono.to_lowercase().contains(&f) || d.description.to_lowercase().contains(&f))
        };
        let filtering = !f.is_empty() || !phys.is_empty();
        egui::ScrollArea::vertical().id_salt("lib").show(ui, |ui| {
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
                                self.library_item(ui, d);
                            }
                        });
                    }
                });
            }
            // vehicle analysis: its own group (vehicles, subsystem templates, terrain / drivers, analyses)
            let veh: Vec<&'static omp::library::CompDef> = library::library().iter().filter(|d| d.cat == Cat::Vehicle && matches(d)).collect();
            if !veh.is_empty() {
                egui::CollapsingHeader::new(RichText::new("🚗 Vehicle · Chrono::Vehicle").color(Color32::from_rgb(110, 200, 140)).strong()).id_salt("veh_group").default_open(filtering).open(filtering.then_some(true)).show(ui, |ui| {
                    for g in ["Vehicles", "Subsystems (templates)", "Terrain & drivers", "Vehicle analyses"] {
                        let sub: Vec<_> = veh.iter().filter(|d| omp::vehicle::group(d.kind) == g).copied().collect();
                        if sub.is_empty() {
                            continue;
                        }
                        egui::CollapsingHeader::new(RichText::new(format!("{g} ({})", sub.len())).strong()).id_salt(format!("vehg_{g}")).default_open(filtering || g == "Vehicles").open(filtering.then_some(true)).show(ui, |ui| {
                            for d in sub {
                                self.library_item(ui, d);
                            }
                        });
                    }
                });
            }
        });
    }

    fn props_panel(&mut self, ui: &mut egui::Ui) {
        let resolved = self.preview.as_ref().map(|p| p.resolved.clone()).unwrap_or_default();
        let issues = self.issues.clone();
        let mut open_fe = None;
        let mut changed = false;
        egui::ScrollArea::vertical().id_salt("props").show(ui, |ui| match self.canvas.selected.clone() {
            Some(Selection::Comp(id)) => {
                let mut ctx = props::EditorCtx { resolved: &resolved, issues: &issues, open_fe_editor: &mut open_fe, open_doc: &mut self.doc_kind };
                changed |= props::component_editor(ui, &mut self.project, id, &mut ctx);
                ui.add_space(8.0);
                if ui.button("🗑 Delete component").clicked() {
                    self.canvas.delete_selected(&mut self.project);
                    changed = true;
                }
            }
            Some(Selection::Conn(i)) => {
                changed |= connection_editor(ui, &mut self.project, i, &mut self.canvas);
            }
            Some(Selection::Note(i)) => {
                if let Some(nt) = self.project.notes.get_mut(i) {
                    ui.label(RichText::new("Note").strong());
                    changed |= ui.add(egui::TextEdit::multiline(&mut nt.text).desired_width(f32::INFINITY)).changed();
                }
            }
            None => {
                ui.label(RichText::new("Model").strong());
                ui.horizontal(|ui| {
                    ui.label("Name");
                    changed |= ui.text_edit_singleline(&mut self.project.name).changed();
                });
                ui.label("Description");
                changed |= ui.add(egui::TextEdit::multiline(&mut self.project.description).desired_rows(5).desired_width(f32::INFINITY)).changed();
                ui.add_space(8.0);
                let mut counts = [0usize; 4];
                for c in &self.project.components {
                    if let Some(d) = library::def(&c.kind) {
                        counts[Dim::ALL.iter().position(|x| *x == d.dim).unwrap()] += 1;
                    }
                }
                ui.label(format!("{} components ({} 0D, {} 1D, {} 2D, {} 3D)", self.project.components.len(), counts[0], counts[1], counts[2], counts[3]));
                ui.label(format!("{} connections · {} case(s)", self.project.connections.len(), self.project.cases.cases.len()));
                ui.add_space(8.0);
                ui.label(RichText::new("Select a component to edit its attributes.").weak());
                ui.label(RichText::new("Supports, imposed motions, loads, temperatures and heat loads are boundary-condition components wired to the parts they act on. Wiring several owners (bodies, beam ends, faces, connection areas) to one node welds them together.").small().weak());
            }
        });
        if changed {
            self.touch();
        }
        if let Some(id) = open_fe {
            self.fe_editor.comp = Some(id);
            self.fe_editor.view.fitted = false;
        }
    }

    fn preview_window(&mut self, ctx: &egui::Context) {
        if !self.show_preview || self.view != View::Map {
            return;
        }
        let mut open = true;
        egui::Window::new("🧊 3D model preview").open(&mut open).default_size([560.0, 460.0]).resizable(true).show(ctx, |ui| {
            ui.set_min_size(egui::vec2(300.0, 240.0));
            self.preview_panel(ui);
        });
        self.show_preview = open;
    }

    fn preview_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if self.preview_rx.is_some() {
                ui.spinner();
            }
            ui.checkbox(&mut self.preview_view.show_names, "labels");
            ui.checkbox(&mut self.preview_view.show_ground, "ground");
            ui.checkbox(&mut self.preview_view.show_axes, "joint axes").on_hover_text("show each joint's axis direction");
            if let Some(p) = &self.preview {
                self.preview_view.follow_menu(ui, "preview_follow", &p.visuals);
            }
            if ui.small_button("Fit").clicked() {
                self.preview_view.fitted = false;
            }
        });
        let Some(p) = &self.preview else {
            ui.label(RichText::new("building…").weak());
            return;
        };
        if let Some(e) = &p.error {
            ui.colored_label(Color32::from_rgb(235, 110, 90), format!("cannot assemble the model: {e}"));
        }
        // highlight the selected component and the parts it connects
        let mut hl = vec![];
        if let Some(Selection::Comp(id)) = &self.canvas.selected {
            hl.push(*id);
            for c in &self.project.connections {
                if c.a.comp == *id {
                    hl.push(c.b.comp);
                }
                if c.b.comp == *id {
                    hl.push(c.a.comp);
                }
            }
        }
        let o = DrawOpts { highlight: hl, overlay: String::new(), hint: Some("click a part to select it · drag: orbit · scroll: zoom".into()), ..Default::default() };
        let ev = self.preview_view.show(ui, &p.visuals, &p.snap, &o);
        if let Some(c) = ev.clicked {
            self.canvas.selected = Some(Selection::Comp(c));
        }
    }

    fn messages_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.bottom, BottomTab::Messages, RichText::new("Messages").strong());
            let nerr = self.issues.iter().filter(|i| i.error).count();
            ui.selectable_value(&mut self.bottom, BottomTab::Checks, RichText::new(format!("Model check ({nerr} errors, {} warnings)", self.issues.len() - nerr)).strong());
            if self.bottom == BottomTab::Messages && ui.small_button("clear").clicked() {
                self.messages.clear();
            }
        });
        egui::ScrollArea::vertical().stick_to_bottom(self.bottom == BottomTab::Messages).id_salt("msgs").show(ui, |ui| match self.bottom {
            BottomTab::Messages => {
                for (err, m) in &self.messages {
                    if *err {
                        ui.colored_label(Color32::from_rgb(235, 100, 80), m);
                    } else {
                        ui.label(RichText::new(m).small());
                    }
                }
            }
            BottomTab::Checks => {
                if self.issues.is_empty() {
                    ui.label(RichText::new("✔ no issues: the model is ready to run").color(Color32::from_rgb(120, 200, 120)));
                }
                let mut sel = None;
                for i in &self.issues {
                    let t = format!("{} {}", if i.error { "✖" } else { "⚠" }, i.text(&self.project));
                    let r = ui.selectable_label(false, RichText::new(t).color(if i.error { Color32::from_rgb(235, 100, 80) } else { Color32::from_rgb(230, 170, 70) }));
                    if r.clicked() {
                        sel = i.comp.map(Selection::Comp).or(i.conn.map(Selection::Conn));
                    }
                }
                if let Some(s) = sel {
                    self.canvas.selected = Some(s);
                    self.view = View::Map;
                }
            }
        });
    }

    fn example_window(&mut self, ctx: &egui::Context) {
        if !self.examples.open {
            return;
        }
        let demos = omp::demos::demos();
        // physics groups of the examples are derived from the models (computed in the background)
        omp::demos::demo_physics_prefetch();
        let phys: Option<&'static [Vec<omp::library::Physics>]> = omp::demos::demo_physics_ready();
        if phys.is_none() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        if self.examples.thumb_rx.is_none() && self.examples.thumbs.len() < demos.len() {
            self.examples.thumb_rx = Some(spawn_thumbs(ctx.style_of(ctx.theme()).visuals.dark_mode, ctx.clone()));
        }
        if let Some(rx) = &self.examples.thumb_rx {
            while let Ok((i, img, sk)) = rx.try_recv() {
                let tex = img.map(|im| ctx.load_texture(format!("thumb_{i}"), im, egui::TextureOptions::LINEAR));
                self.examples.thumbs.insert(i, tex);
                self.examples.sketches.insert(i, sk);
            }
        }
        let sketches = self.examples.sketches.clone();
        let thumb = |ui: &mut egui::Ui, thumbs: &std::collections::HashMap<usize, Option<egui::TextureHandle>>, i: usize, size: egui::Vec2| match thumbs.get(&i) {
            Some(Some(t)) => {
                ui.add(egui::Image::new(t).fit_to_exact_size(size).corner_radius(4));
            }
            other => {
                let (r, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                match (other, sketches.get(&i)) {
                    (Some(None), Some(sk)) => draw_sketch(ui, sk, r),
                    _ => {
                        ui.painter().rect_filled(r, 4.0, ui.visuals().extreme_bg_color);
                        ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, "…", egui::FontId::proportional(size.y * 0.3), Color32::GRAY);
                    }
                }
            }
        };
        let mut open = true;
        let mut load = None;
        egui::Window::new("📚 Example Library").open(&mut open).default_size([900.0, 600.0]).max_width(1200.0).resizable(true).show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.examples.filter).hint_text("search all examples…").desired_width(240.0));
                if !self.examples.filter.is_empty() && ui.small_button("✖").on_hover_text("clear the search").clicked() {
                    self.examples.filter.clear();
                }
            });
            let searching = !self.examples.filter.trim().is_empty();
            // tier 1: physics groups (an example belongs to every physics it simulates)
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Physics").weak());
                if ui.selectable_label(self.examples.physics.is_none(), format!("All ({})", demos.len())).clicked() {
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
                            let r = ui.selectable_label(self.examples.physics == Some(p), format!("{} {} ({n})", p.icon(), p.name())).on_hover_text(format!("{n} examples simulate {}; an example can belong to several physics", p.name().to_lowercase()));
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
            ui.add_space(2.0);
            ui.separator();
            ui.add_space(2.0);
            // tier 2: problem types of the selected physics
            let topics = omp::demos::topics_in(&demos, phys.unwrap_or(&[]), if phys.is_some() { self.examples.physics } else { None });
            if self.examples.topic.is_some_and(|t| !topics.iter().any(|x| x.0 == t)) {
                self.examples.topic = None;
            }
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Problem type").weak());
                let total: usize = topics.iter().map(|t| t.1).sum();
                if ui.selectable_label(self.examples.topic.is_none(), format!("All ({total})")).clicked() {
                    self.examples.topic = None;
                }
                for (t, n) in &topics {
                    if ui.selectable_label(self.examples.topic == Some(*t), format!("{t} ({n})")).clicked() {
                        self.examples.topic = Some(t);
                    }
                }
            });
            if searching {
                ui.label(RichText::new("Searching all physics groups and problem types.").small().weak());
            }
            ui.separator();
            let f = self.examples.filter.trim().to_lowercase();
            let sel_phys = if phys.is_some() { self.examples.physics } else { None };
            let phys_names = |i: usize| -> String { phys.and_then(|v| v.get(i)).map(|v| v.iter().map(|p| p.name().to_lowercase()).collect::<Vec<_>>().join(" ")).unwrap_or_default() };
            let mut order: Vec<&'static str> = vec![];
            for d in &demos {
                if !order.contains(&d.topic) {
                    order.push(d.topic);
                }
            }
            let mut list: Vec<usize> = (0..demos.len())
                .filter(|i| {
                    let d = &demos[*i];
                    if searching {
                        return d.name.to_lowercase().contains(&f) || d.id.to_lowercase().contains(&f) || d.chrono.to_lowercase().contains(&f) || d.topic.to_lowercase().contains(&f) || phys_names(*i).contains(&f);
                    }
                    sel_phys.is_none_or(|p| phys.is_some_and(|v| v[*i].contains(&p))) && self.examples.topic.is_none_or(|t| t == d.topic)
                })
                .collect();
            list.sort_by_key(|i| order.iter().position(|t| *t == demos[*i].topic).unwrap_or(0));
            ui.columns(2, |cols| {
                egui::ScrollArea::vertical().id_salt("ex_list").max_height(470.0).show(&mut cols[0], |ui| {
                    let mut last = "";
                    for i in &list {
                        let d = &demos[*i];
                        if d.topic != last {
                            ui.label(RichText::new(d.topic).strong().color(Color32::from_rgb(140, 170, 230)));
                            last = d.topic;
                        }
                        let r = ui
                            .horizontal(|ui| {
                                thumb(ui, &self.examples.thumbs, *i, egui::vec2(64.0, 40.0));
                                ui.selectable_label(self.examples.selected == *i, format!("[{}] {}", d.dim, d.name))
                            })
                            .inner;
                        if r.clicked() {
                            self.examples.selected = *i;
                        }
                        if r.double_clicked() {
                            load = Some(*i);
                        }
                    }
                    if list.is_empty() {
                        ui.label(RichText::new("no example matches").weak());
                    }
                });
                let ui = &mut cols[1];
                if let Some(d) = demos.get(self.examples.selected) {
                    let (desc, nc, ncon) = self
                        .examples
                        .descriptions
                        .entry(self.examples.selected)
                        .or_insert_with(|| {
                            let p = (d.build)();
                            (p.description.clone(), p.components.len(), p.connections.len())
                        })
                        .clone();
                    let wpx = ui.available_width().min(420.0);
                    thumb(ui, &self.examples.thumbs, self.examples.selected, egui::vec2(wpx, wpx * 0.625));
                    ui.heading(d.name);
                    ui.label(RichText::new(format!("{} · {}", d.dim, d.topic)).weak());
                    if let Some(v) = phys.and_then(|v| v.get(self.examples.selected)) {
                        ui.label(RichText::new(v.iter().map(|p| format!("{} {}", p.icon(), p.name())).collect::<Vec<_>>().join("   ")).small().color(Color32::from_rgb(140, 170, 230)));
                    }
                    if !d.chrono.is_empty() {
                        ui.label(RichText::new(format!("Based on Project Chrono's {}", d.chrono)).small().color(Color32::from_rgb(120, 200, 255)));
                    }
                    ui.add_space(6.0);
                    ui.label(desc);
                    ui.add_space(6.0);
                    ui.label(RichText::new(format!("{nc} components · {ncon} connections")).small().weak());
                    ui.add_space(10.0);
                    if ui.button(RichText::new("Open example").strong()).clicked() {
                        load = Some(self.examples.selected);
                    }
                    if self.dirty() {
                        ui.label(RichText::new("The current model has unsaved changes.").small().color(Color32::from_rgb(230, 170, 70)));
                    }
                }
            });
        });
        if let Some(i) = load {
            self.request(Pending::Example(i), ctx);
            return;
        }
        self.examples.open = open;
    }

    fn fe_editor_window(&mut self, ctx: &egui::Context) {
        let Some(id) = self.fe_editor.comp else { return };
        let Some(comp) = self.project.comp(id).cloned() else {
            self.fe_editor.comp = None;
            return;
        };
        let Some(part) = comp.fe.clone() else {
            self.fe_editor.comp = None;
            return;
        };
        let p = omp::assemble::P { comp: &comp, project: &self.project, case: 0 };
        let label = p.choice("element");
        let shape = omp::fe::elem_info(&label).map(|e| e.shape).unwrap_or(omp::fe::ElemShape::Tet4);
        let shape = if p.choice("physics").contains("multiphysics") || p.choice("physics").starts_with("Scalar") { shape.linear() } else { shape };
        let params = omp::fe::MeshParams { shape, size: p.num("size").unwrap_or(0.05), min_size: p.num("min_size").unwrap_or(0.05), growth: p.num("growth").unwrap_or(1.3) };
        let mesh = omp::fe::mesh(&part, &params);
        let mut open = true;
        let mut new_part: Option<omp::fe::FePart> = None;
        egui::Window::new(format!("FE part: {}", comp.name)).id(egui::Id::unique("fe_editor")).open(&mut open).default_size([760.0, 600.0]).resizable(true).show(ctx, |ui| {
            let mesh = match &mesh {
                Ok(m) => m.clone(),
                Err(e) => {
                    ui.colored_label(Color32::from_rgb(235, 100, 80), format!("meshing failed: {e}"));
                    return;
                }
            };
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("{label} · {}", mesh.stats())).small());
            });
            for w in &mesh.warnings {
                let col = if w.starts_with("jagged") { Color32::from_rgb(240, 170, 50) } else { Color32::GRAY };
                ui.label(RichText::new(format!("⚠ {w}")).small().color(col));
            }
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.fe_editor.paint, "🖌 Paint");
                if part.areas.is_empty() {
                    ui.label(RichText::new("add a connection area to paint").weak());
                } else {
                    self.fe_editor.area = self.fe_editor.area.min(part.areas.len() - 1);
                    egui::ComboBox::from_id_salt("paint_area").selected_text(&part.areas[self.fe_editor.area].name).show_ui(ui, |ui| {
                        for (k, a) in part.areas.iter().enumerate() {
                            ui.selectable_value(&mut self.fe_editor.area, k, &a.name);
                        }
                    });
                }
                ui.label("brush");
                ui.add(egui::DragValue::new(&mut self.fe_editor.radius).speed(0.001).range(1e-5..=10.0));
                if ui.small_button("Fit").clicked() {
                    self.fe_editor.view.fitted = false;
                }
            });
            // area membership colors
            let palette = [Color32::from_rgb(255, 120, 80), Color32::from_rgb(90, 220, 120), Color32::from_rgb(110, 160, 255), Color32::from_rgb(240, 210, 70), Color32::from_rgb(220, 110, 220), Color32::from_rgb(80, 220, 220)];
            let mut points = vec![];
            for (k, a) in part.areas.iter().enumerate() {
                let n = mesh.select(a, part.dim);
                for i in n {
                    points.push((mesh.nodes[i as usize], palette[k % palette.len()], if k == self.fe_editor.area { 3.5 } else { 2.5 }));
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
            }];
            let legend = part.areas.iter().map(|a| format!("● {}", a.name)).collect::<Vec<_>>().join("   ");
            let o = DrawOpts {
                points,
                overlay: legend,
                paint_mode: self.fe_editor.paint,
                hint: Some(if self.fe_editor.paint { "left-drag: paint the selected area · right-drag: orbit · scroll: zoom".into() } else { "drag: orbit · scroll: zoom · tick Paint to paint connection areas".into() }),
                ..Default::default()
            };
            let ev = self.fe_editor.view.show(ui, &vis, &snap, &o);
            if self.fe_editor.paint && ev.dragging_primary && !part.areas.is_empty() {
                if let Some(w) = ev.hover_point {
                    let r = self.fe_editor.radius;
                    let far = self.fe_editor.last.map(|l| ((l[0] - w[0]).powi(2) + (l[1] - w[1]).powi(2) + (l[2] - w[2]).powi(2)).sqrt() > r * 0.4).unwrap_or(true);
                    if far {
                        let mut np = part.clone();
                        let a = &mut np.areas[self.fe_editor.area];
                        match a.sel.iter_mut().find_map(|s| if let omp::fe::Selector::Paint { pts, radius } = s { Some((pts, radius)) } else { None }) {
                            Some((pts, radius)) => {
                                *radius = r;
                                pts.push(w);
                            }
                            None => a.sel.push(omp::fe::Selector::Paint { pts: vec![w], radius: r }),
                        }
                        self.fe_editor.last = Some(w);
                        new_part = Some(np);
                    }
                }
            } else {
                self.fe_editor.last = None;
            }
        });
        if let Some(np) = new_part {
            if let Some(c) = self.project.comp_mut(id) {
                c.fe = Some(np);
            }
            self.touch();
        }
        if !open {
            self.fe_editor.comp = None;
        }
    }

    /// Reference page of one component.
    fn doc_page(ui: &mut egui::Ui, d: &omp::library::CompDef) {
        let doc = omp::docs::component_doc(d);
        ui.heading(format!("{}  {}", d.icon, doc.title));
        ui.label(RichText::new(format!("{} · {}", d.dim.name(), d.cat.name())).weak());
        ui.label(RichText::new(format!("Chrono: {}", doc.chrono)).color(Color32::from_rgb(120, 200, 255)));
        ui.add_space(6.0);
        ui.label(&doc.summary);
        if !doc.notes.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new(&doc.notes).italics());
        }
        ui.add_space(8.0);
        if !doc.ports.is_empty() {
            ui.label(RichText::new("Ports").strong());
            egui::Grid::new(("doc_ports", d.kind)).striped(true).spacing([12.0, 4.0]).show(ui, |ui| {
                for (n, t) in &doc.ports {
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
        egui::Window::new("📖 OpenMultiPhysics documentation").open(&mut open).default_size([900.0, 620.0]).resizable(true).show(ctx, |ui| {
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
                            if !f.is_empty() && !d.name.to_lowercase().contains(&f) && !d.chrono.to_lowercase().contains(&f) {
                                continue;
                            }
                            if ui.selectable_label(comp == Some(d.kind), format!("{} {}", d.icon, d.name)).clicked() {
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
        let running = self.running() || self.autorun || self.preview_rx.is_some();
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
    /// libomp shutdown, C++ destructors) under them crashes. Stop the run and give the workers
    /// a moment; if one is still busy, leave without the teardown. (Called from `on_exit`: on
    /// macOS, ⌘Q ends in AppKit's `exit()` without the app ever being dropped.)
    fn shutdown_workers(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        let mut idle = true;
        if let Some(rx) = self.rx.take() {
            idle &= wait_worker(&rx, |m| matches!(m, RunMsg::Finished), Duration::from_secs(3));
        }
        if let Some(rx) = self.preview_rx.take() {
            idle &= wait_worker(&rx, |_| true, Duration::from_secs(3));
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
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.assistant.shutdown();
        self.shutdown_workers();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.autorun {
            self.autorun = false;
            self.start_run();
        }
        self.poll();
        self.run_mcp_jobs();
        if self.running() || self.preview_rx.is_some() || self.changed_at.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
        if ui.input(|i| i.key_pressed(egui::Key::F5)) {
            self.start_run();
        }
        if ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::S)) {
            self.save(false);
        }
        // undo / redo (text fields keep their own undo while they have focus)
        if !ui.ctx().egui_wants_keyboard_input() {
            use egui::{KeyboardShortcut as K, Modifiers as M};
            let (r1, r2, u) = ui.input_mut(|i| {
                (i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, egui::Key::Z)), i.consume_shortcut(&K::new(M::COMMAND, egui::Key::Y)), i.consume_shortcut(&K::new(M::COMMAND, egui::Key::Z)))
            });
            if r1 || r2 {
                self.redo();
            } else if u {
                self.undo();
            }
        }
        // ask before quitting with unsaved changes
        if ui.input(|i| i.viewport().close_requested()) && !self.allow_close && self.dirty() {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending = Some(Pending::Close);
        }
        self.screenshot_step(ui.ctx());
        let ctx = ui.ctx().clone();
        self.example_window(&ctx);
        self.fe_editor_window(&ctx);
        self.preview_window(&ctx);
        self.manual_window(&ctx);
        self.assistant.show(&ctx);
        self.doc_dialog(&ctx);
        self.confirm_dialog(&ctx);
        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("msgs").default_size(110.0).resizable(true).show(ui, |ui| self.messages_panel(ui));
        match self.view {
            View::Map => {
                egui::Panel::left("library").default_size(270.0).resizable(true).show(ui, |ui| self.library_panel(ui));
                egui::Panel::right("props").default_size(380.0).resizable(true).show(ui, |ui| self.props_panel(ui));
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let r = ui.toggle_value(&mut self.canvas.edit_conn, RichText::new("🔗 Edit connections")).on_hover_text(
                            "Click a component, then another one, to connect them (the ports are chosen automatically, or in a popup when several fit). \
                             The line attaches to the facing sides of the two boxes. Click a line to edit its ports.",
                        );
                        if r.changed() {
                            self.canvas.pick = None;
                        }
                        ui.separator();
                        if ui.button("⊡ Fit").on_hover_text("fit the model map in the window").clicked() {
                            self.canvas.fit_request = true;
                        }
                        if ui.button("Tidy lines").on_hover_text("attach every connection line to the facing sides of its two boxes (shortest lines)").clicked() {
                            for c in &mut self.project.connections {
                                c.auto_sides = true;
                                c.ends = None;
                            }
                            self.touch();
                        }
                    });
                    let issues = self.issues.clone();
                    if self.canvas.show(ui, &mut self.project, &issues) {
                        self.touch();
                    }
                });
            }
            View::Cases => {
                egui::CentralPanel::default().show(ui, |ui| {
                    if props::case_setup(ui, &mut self.project, &mut self.new_param) {
                        self.touch();
                    }
                });
            }
            View::RunSetup => {
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.set_max_width(700.0);
                    if props::run_setup(ui, &mut self.project) {
                        self.touch();
                    }
                });
            }
            View::Results => {
                egui::CentralPanel::default().show(ui, |ui| {
                    if !self.results.is_empty() && self.results_name != self.project.name {
                        ui.label(RichText::new(format!("Results of '{}'", self.results_name)).weak());
                    }
                    let running = self.running();
                    self.rview.show(ui, &self.results, running);
                });
            }
        }
        self.track_history(&ctx);
        // window title: "OpenMultiPhysics - <model>" ("untitled" for a new model), "*" = unsaved
        let name = if self.project.name.trim().is_empty() { "untitled" } else { self.project.name.trim() };
        let title = format!("OpenMultiPhysics - {name}{}", if self.dirty() { "*" } else { "" });
        if title != self.window_title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.window_title = title;
        }
    }
}

/// Attribute panel of a selected connection: the ports at both ends (only compatible ones are
/// offered), where the line attaches to the boxes, bend points. Returns true if the model changed.
fn connection_editor(ui: &mut egui::Ui, project: &mut Project, i: usize, canvas: &mut Canvas) -> bool {
    let mut changed = false;
    let Some(c) = project.connections.get(i).cloned() else { return false };
    let (name_a, name_b) = (project.comp(c.a.comp).map(|c| c.name.clone()).unwrap_or_default(), project.comp(c.b.comp).map(|c| c.name.clone()).unwrap_or_default());
    ui.label(RichText::new("Connection").strong());
    ui.label(RichText::new(format!("{name_a} ↔ {name_b}")).weak());
    ui.add_space(6.0);
    // candidate ports for each end, with the other end fixed (excluding this connection)
    let mut others = project.clone();
    others.connections.remove(i);
    let opts_a: Vec<String> = omp::validate::port_pairs(&others, c.a.comp, None, c.b.comp, Some(&c.b.port)).into_iter().map(|x| x.0).collect();
    let opts_b: Vec<String> = omp::validate::port_pairs(&others, c.a.comp, Some(&c.a.port), c.b.comp, None).into_iter().map(|x| x.1).collect();
    egui::Grid::new("conn_ports").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
        for (end, cname, port, opts) in [(0, &name_a, c.a.port.clone(), opts_a), (1, &name_b, c.b.port.clone(), opts_b)] {
            ui.label(format!("{cname} port"));
            let mut sel = port.clone();
            egui::ComboBox::from_id_salt(("conn_port", end)).selected_text(sel.clone()).show_ui(ui, |ui| {
                let mut all = opts.clone();
                if !all.contains(&port) {
                    all.insert(0, port.clone());
                }
                for o in all {
                    ui.selectable_value(&mut sel, o.clone(), o);
                }
            })
            .response
            .on_hover_text("only ports that can be wired to the other end are listed");
            if sel != port {
                let cn = &mut project.connections[i];
                if end == 0 {
                    cn.a.port = sel;
                } else {
                    cn.b.port = sel;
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
        let mut at_ports = cn.ends.is_none();
        if ui.checkbox(&mut at_ports, "Attach at the ports").changed() {
            cn.ends = if at_ports { None } else { Some([omp::model::PortPlace { side: Side::Right, order: 0.5 }, omp::model::PortPlace { side: Side::Left, order: 0.5 }]) };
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
    ui.label(RichText::new(format!("{} bend point(s) — drag the line to add one, double-click one to remove it", cn.pts.len())).small().weak());
    let mut delete = false;
    ui.horizontal(|ui| {
        if !cn.pts.is_empty() && ui.button("Straighten").clicked() {
            cn.pts.clear();
            changed = true;
        }
        delete = ui.button("🗑 Delete connection").clicked();
    });
    if delete {
        canvas.delete_selected(project);
        changed = true;
    }
    changed
}
