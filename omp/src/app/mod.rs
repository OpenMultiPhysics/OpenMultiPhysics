//! OpenMultiPhysics GUI: model map builder (pre-processing) with a live 3D preview and
//! model checks, example library, FE part editor, and results (post-processing).
//! Several models can be open at once (one tab each); see `doc.rs` for the per-model state,
//! `titlebar.rs` for the custom title bar and `detach.rs` for windows that leave the main window.

mod assistant;
mod audio;
mod auto_hint;
mod availability;
mod cad_workspace;
mod cal_window;
mod canvas;
mod cfd3d;
mod cfd_view;
mod chem_view;
mod circuit_view;
mod code_editor;
mod comp_library;
mod curves;
mod detach;
mod doc;
mod engine_view;
mod export_menu;
mod fatigue_window;
mod fields;
mod fields3d;
mod flow;
mod geom_editor;
mod geom_nav;
mod hardware_prefs;
mod harmonic;
mod home;
mod icons;
mod input_script;
mod inverse_view;
mod mag3d;
mod mag_view;
mod markdown;
mod materials_editor;
mod mech_view;
mod model_info;
mod model_tree;
mod motor_view;
mod nozzle_view;
mod numfield;
mod opt_view;
mod pcb_view;
mod pde_view;
mod pino_view;
#[cfg(feature = "gui")]
mod plc_view;
mod props;
mod realtime_view;
mod reliability_window;
mod render_export;
mod render_panel;
mod results;
mod rf_view;
mod ribbon;
mod robotics_viz;
mod rom_explorer;
mod scene_baseline;
mod sensor_view;
mod subasm;
mod tables_window;
mod test_library;
mod theme;
mod thermal_view;
mod timing_view;
mod titlebar;
mod topopt_view;
mod vehicle_view;
mod view3d;
mod view3d_gpu;
mod viewer_layout;
mod viewkit;
mod waterfall;
mod worker_status;

use canvas::Canvas;
use canvas::Selection;
use doc::Doc;
use eframe::egui::{self, Color32, RichText};
use icons::ui as ic;
use omp::library::{self, Dim, Side};
use omp::model::Project;
use omp::run;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};
use view3d::DrawOpts;

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Map,
    Cases,
    RunSetup,
    Results,
    Realtime,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BottomTab {
    Messages,
    Checks,
    Jobs,
    AllModels,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefsTab {
    Appearance,
    Canvas,
    Hardware,
    Shortcuts,
    RemoteWorkers,
}

struct RobotImportDialog {
    path: PathBuf,
    controller: omp::robotics::RobotControllerKind,
    add_contact_sensors: bool,
    model_name: String,
}

/// Navigation action triggered from the "Examples using this component" section of component docs.
enum CompDocAction {
    /// Open example `idx` directly (closing modal/manual/home view cleanly).
    OpenExample(usize),
    /// Open Home -> Examples filtered to component `kind`.
    ShowInLibrary(&'static str),
}

/// Example library state (shown in the Examples tab of the home page).
struct ExampleBrowser {
    filter: String,
    /// first tier: default analysis workflow (None: all)
    workflow: Option<ribbon::Workflow>,
    /// physics group filter dropdown (None: all)
    physics: Option<omp::library::Physics>,
    /// second tier: problem type / category dropdown (None: all)
    topic: Option<&'static str>,
    /// component kinds (or `"stdcell:<name>"`) selected in the Components filter dropdown
    components: std::collections::BTreeSet<String>,
    /// false: match examples containing ANY selected component; true: match ALL selected components
    comp_match_all: bool,
    /// search text inside the Components filter dropdown
    comp_search: String,
    /// tree arrangement inside the Components filter dropdown (false: physics -> type; true: dimension -> type)
    comp_by_dim_tree: bool,
    /// dimension quick-filter bitmask inside the Components filter dropdown (physics tree mode; 0 = all)
    comp_dims: u8,
    /// physics quick-filter set inside the Components filter dropdown (dimension tree mode; empty = all)
    comp_phys: std::collections::BTreeSet<omp::library::Physics>,
    selected: usize,
    descriptions: std::collections::HashMap<usize, (String, usize, usize)>,
    /// 3D thumbnails (None: the example has no 3D geometry)
    thumbs: std::collections::HashMap<usize, Option<egui::TextureHandle>>,
    sketches: std::collections::HashMap<usize, Sketch>,
    /// Theme (`dark_mode`) that `thumbs` currently holds.
    thumbs_dark: Option<bool>,
    /// Demo indices visible on screen this frame whose thumbnail is not yet loaded.
    thumb_wanted: Vec<usize>,
    /// On-demand background thumbnail worker (single low-priority thread; idle when not on Home).
    thumb_worker: Option<ThumbWorker>,
}

/// Model-map sketch of an example (thumbnail of models without 3D geometry).
#[derive(Default, Clone)]
pub(super) struct Sketch {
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
            let dom = library::interfaces_of(a)
                .iter()
                .find(|x| x.name == c.a.interface)
                .map(|x| x.domain.color())
                .unwrap_or([120, 160, 230]);
            sk.lines.push((a.pos, b.pos, dom));
        }
    }
    sk
}

fn draw_sketch(ui: &egui::Ui, sk: &Sketch, rect: egui::Rect) {
    let dark = ui.visuals().dark_mode;
    let pnt = ui.painter().with_clip_rect(rect);
    pnt.rect_filled(rect, 4.0, theme::canvas_fill(dark));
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
        let col = theme::adapt_for_theme(Color32::from_rgb(c[0], c[1], c[2]), dark);
        pnt.line_segment([m(*a), m(*b)], egui::Stroke::new((s * 2.5).clamp(0.6, 2.0), col));
    }
    for (p, c) in &sk.boxes {
        let r = egui::Rect::from_center_size(m(*p), egui::vec2(76.0, 60.0) * s);
        let col = theme::adapt_for_theme(Color32::from_rgb(c[0], c[1], c[2]), dark);
        pnt.rect_filled(r, 2.0, ui.visuals().widgets.inactive.bg_fill);
        pnt.rect_stroke(r, 2.0, egui::Stroke::new(1.0, col), egui::StrokeKind::Inside);
    }
}

/// Directory for cached example thumbnails.
fn thumb_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let base = if cfg!(target_os = "macos") {
        PathBuf::from(&home).join("Library/Caches/omp")
    } else {
        std::env::var("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(&home).join(".cache"))
            .join("omp")
    };
    base.join("thumbs")
}

/// Deterministic 64-bit FNV-1a hasher used for disk cache keys (stable across Rust releases).
struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

impl std::io::Write for Fnv64 {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.write_bytes(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Geometry-only projection of `Component` for stable thumbnail cache keys (ignores 2D canvas
/// layout, notes, units, and non-visual metadata).
#[derive(serde::Serialize)]
struct ThumbCompRef<'a> {
    id: u32,
    kind: &'a str,
    name: &'a str,
    params: &'a std::collections::BTreeMap<String, omp::model::Value>,
    sub: &'a Option<omp::subassembly::SubRef>,
    geom: &'a Option<omp::geom::GeomRef>,
    mag_regions: &'a Option<String>,
    material: &'a Option<String>,
    table_links: &'a std::collections::BTreeMap<String, String>,
}

/// Geometry-only projection of `Project` for stable thumbnail cache keys (excludes `OMP_VERSION`,
/// `study`, `description`, `notes`, `opt`, `mc`, and `scripts` so version bumps and non-visual
/// edits do not invalidate cached thumbnails).
#[derive(serde::Serialize)]
struct ThumbProjectRef<'a> {
    components: Vec<ThumbCompRef<'a>>,
    connections: &'a [omp::model::Connection],
    subs: &'a [omp::subassembly::SubDef],
    geometries: &'a [omp::geom::GeometryAsset],
    materials: &'a [omp::materials::MaterialDef],
    tables: &'a [omp::materials::TableAsset],
    assemblies: &'a [omp_cad::AssemblyAsset],
    case_params: &'a [omp::model::CaseParam],
    choice_params: &'a [omp::model::ChoiceCaseParam],
    case0: Option<&'a omp::model::Case>,
}

fn thumb_cache_hash(p: &Project, dark: bool) -> u64 {
    let mut h = Fnv64::new();
    // bump when the renderer or the visuals change
    h.write_bytes(b"thumbs-v6:");
    h.write_bytes(if dark { b"dark:" } else { b"light:" });
    let view = ThumbProjectRef {
        components: p
            .components
            .iter()
            .map(|c| ThumbCompRef {
                id: c.id,
                kind: &c.kind,
                name: &c.name,
                params: &c.params,
                sub: &c.sub,
                geom: &c.geom,
                mag_regions: &c.mag_regions,
                material: &c.material,
                table_links: &c.table_links,
            })
            .collect(),
        connections: &p.connections,
        subs: &p.subs,
        geometries: &p.geometries,
        materials: &p.materials,
        tables: &p.tables,
        assemblies: &p.assemblies,
        case_params: &p.cases.params,
        choice_params: &p.cases.choice_params,
        case0: p.cases.cases.first(),
    };
    let _ = serde_json::to_writer(&mut h, &view);
    h.finish()
}

/// Lowers the current thread's OS scheduling priority so background thumbnail generation stays on
/// efficiency cores (macOS) and never competes with interactive UI or simulations.
fn set_background_thread_priority() {
    #[cfg(target_os = "macos")]
    {
        // QOS_CLASS_BACKGROUND = 0x09 (pthread/qos.h)
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        unsafe {
            pthread_set_qos_class_self_np(0x09, 0);
        }
    }
}

/// Indexes existing cache files in `dir` by demo id prefix so stale files can be pruned in O(1)
/// when a demo thumbnail is regenerated.
fn index_existing_thumbs(dir: &Path) -> std::collections::HashMap<String, Vec<PathBuf>> {
    let mut by_id: std::collections::HashMap<String, Vec<PathBuf>> = std::collections::HashMap::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return by_id };
    for entry in rd.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && let Some((id, _)) = name.split_once('-')
        {
            by_id.entry(id.to_string()).or_default().push(path);
        }
    }
    by_id
}

/// Removes stale cache files for `id` on the same theme (`tag` = `"d"` or `"l"`) as well as legacy
/// un-themed `{id}-<hex>.{png|none}` files, keeping `keep`.
fn prune_stale_thumbs(
    existing: &mut std::collections::HashMap<String, Vec<PathBuf>>,
    id: &str,
    tag: &str,
    keep: &Path,
) {
    let other_prefix = format!("{id}-{}-", if tag == "d" { "l" } else { "d" });
    if let Some(paths) = existing.get_mut(id) {
        paths.retain(|p| {
            if p == keep {
                return true;
            }
            if let Some(name) = p.file_name().and_then(|n| n.to_str())
                && name.starts_with(&other_prefix)
            {
                return true;
            }
            let _ = std::fs::remove_file(p);
            false
        });
        if !paths.iter().any(|p| p == keep) {
            paths.push(keep.to_path_buf());
        }
    } else {
        existing.insert(id.to_string(), vec![keep.to_path_buf()]);
    }
}

struct ThumbQueue {
    dark: bool,
    pending: Vec<usize>,
    in_flight: Option<(usize, bool)>,
    stop: bool,
}

/// On-demand, single-threaded, low-priority background worker for example thumbnails.
/// Only loads/renders examples currently visible in the Home/Examples views and executes all
/// rasterization inside a 1-thread Rayon pool so it never wakes up all CPU cores.
pub(super) struct ThumbWorker {
    state: std::sync::Arc<(std::sync::Mutex<ThumbQueue>, std::sync::Condvar)>,
    has_pending: std::sync::Arc<std::sync::atomic::AtomicBool>,
    busy: std::sync::Arc<std::sync::atomic::AtomicBool>,
    rx: Receiver<(usize, bool, Option<egui::ColorImage>, Option<Sketch>)>,
}

impl ThumbWorker {
    pub(super) fn spawn(ctx: egui::Context) -> Self {
        let (tx, rx) = channel();
        let state = std::sync::Arc::new((
            std::sync::Mutex::new(ThumbQueue { dark: true, pending: Vec::new(), in_flight: None, stop: false }),
            std::sync::Condvar::new(),
        ));
        let has_pending = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let st_bg = state.clone();
        let hp_bg = has_pending.clone();
        let busy_bg = busy.clone();
        let _ = std::thread::Builder::new().name("omp-thumbs".into()).stack_size(64 << 20).spawn(move || {
            set_background_thread_priority();
            // Scope all nested Rayon calls (scene extraction, projection, CPU rasterization)
            // to a single background-priority thread so thumbnail caching never pegs all cores.
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .stack_size(64 << 20)
                .thread_name(|_| "omp-thumb-rayon".into())
                .start_handler(|_| set_background_thread_priority())
                .build()
                .ok();
            let dir = thumb_dir();
            let _ = std::fs::create_dir_all(&dir);
            let mut existing = index_existing_thumbs(&dir);
            let demos = omp::demos::demos();
            loop {
                let (idx, dark) = {
                    let (lock, cv) = &*st_bg;
                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if q.stop {
                            q.in_flight = None;
                            hp_bg.store(false, std::sync::atomic::Ordering::Release);
                            return;
                        }
                        if !q.pending.is_empty() {
                            let i = q.pending.remove(0);
                            let d = q.dark;
                            q.in_flight = Some((i, d));
                            hp_bg.store(!q.pending.is_empty(), std::sync::atomic::Ordering::Release);
                            break (i, d);
                        }
                        q.in_flight = None;
                        hp_bg.store(false, std::sync::atomic::Ordering::Release);
                        q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                };
                busy_bg.store(true, std::sync::atomic::Ordering::Release);
                let (img, sk, rendered_miss) = match &pool {
                    Some(p) => p.install(|| build_one_thumb(&demos, idx, dark, &dir, &mut existing)),
                    None => build_one_thumb(&demos, idx, dark, &dir, &mut existing),
                };
                {
                    let (lock, _) = &*st_bg;
                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                    q.in_flight = None;
                }
                busy_bg.store(false, std::sync::atomic::Ordering::Release);
                if tx.send((idx, dark, img, sk)).is_err() {
                    return;
                }
                ctx.request_repaint();
                if rendered_miss {
                    std::thread::sleep(Duration::from_millis(4));
                }
            }
        });
        Self { state, has_pending, busy, rx }
    }

    pub(super) fn set_wanted(&self, dark: bool, wanted: &[usize]) {
        let (lock, cv) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        let next: Vec<usize> = wanted.iter().copied().filter(|&i| q.in_flight != Some((i, dark))).collect();
        if q.dark == dark && q.pending == next {
            return;
        }
        q.dark = dark;
        q.pending = next;
        let non_empty = !q.pending.is_empty();
        self.has_pending.store(non_empty, std::sync::atomic::Ordering::Release);
        if non_empty {
            cv.notify_one();
        }
    }

    pub(super) fn clear_wanted(&self) {
        if !self.has_pending.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let (lock, _) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.pending.clear();
        self.has_pending.store(false, std::sync::atomic::Ordering::Release);
    }

    pub(super) fn try_recv(
        &self,
    ) -> Result<(usize, bool, Option<egui::ColorImage>, Option<Sketch>), std::sync::mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    /// Signals the worker to stop and returns true if it is not currently executing Chrono/preview code.
    pub(super) fn shutdown(&self) -> bool {
        let (lock, cv) = &*self.state;
        {
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            q.stop = true;
            q.pending.clear();
            self.has_pending.store(false, std::sync::atomic::Ordering::Release);
            cv.notify_all();
        }
        !self.busy.load(std::sync::atomic::Ordering::Acquire)
    }
}

fn build_one_thumb(
    demos: &[omp::demos::Demo],
    idx: usize,
    dark: bool,
    dir: &Path,
    existing: &mut std::collections::HashMap<String, Vec<PathBuf>>,
) -> (Option<egui::ColorImage>, Option<Sketch>, bool) {
    let Some(d) = demos.get(idx) else { return (None, None, false) };
    // Skip 2D auto-layout unless the demo has no 3D visuals and needs a model-map sketch.
    let p_raw = omp::demos::build_raw(idx).unwrap_or_else(|| (d.build)());
    let hash = thumb_cache_hash(&p_raw, dark);
    let tag = if dark { "d" } else { "l" };
    let file = dir.join(format!("{}-{}-{:016x}.png", d.id, tag, hash));
    let none = dir.join(format!("{}-{}-{:016x}.none", d.id, tag, hash));
    if none.exists() {
        let sk = sketch_of(&(d.build)());
        return (None, Some(sk), false);
    }
    if let Ok(im) = image::open(&file) {
        let im = im.to_rgba8();
        let img = egui::ColorImage::from_rgba_unmultiplied([im.width() as usize, im.height() as usize], im.as_raw());
        return (Some(img), None, false);
    }
    let pv = run::preview(&p_raw);
    if pv.visuals.is_empty() {
        let _ = std::fs::write(&none, "");
        prune_stale_thumbs(existing, d.id, tag, &none);
        let sk = sketch_of(&(d.build)());
        (None, Some(sk), true)
    } else {
        let img = view3d::render_image(&pv.visuals, &pv.snap, 320, 200, dark);
        let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
        if let Some(buf) = image::RgbaImage::from_raw(320, 200, bytes) {
            if buf.save(&file).is_ok() {
                prune_stale_thumbs(existing, d.id, tag, &file);
            }
        }
        (Some(img), None, true)
    }
}

/// Action waiting for the user's answer in a dialog.
enum Pending {
    /// close the tab of this document (it has unsaved changes)
    CloseTab(u64),
    /// quit the application (some tabs have unsaved changes)
    Quit,
    /// run the study / optimization / DOE / Monte Carlo although some active cases already have up-to-date results
    Rerun { doc_id: u64, kind: doc::RunKind },
    /// pre-run system resource warning (Caution / HighRisk) requiring explicit user confirmation
    ResourceWarning {
        doc_id: u64,
        kind: doc::RunKind,
        cases: Vec<usize>,
        assessment: omp::preflight::PreflightAssessment,
    },
    /// first save of this document: with or without results?
    SaveChoice(u64, AfterSave),
    /// pre-launch complexity warning for real-time mode (Moderate / High risk)
    RealtimeWarning(u64, omp::realtime::RtAssessment),
    /// real-time mode is not supported for this model
    RealtimeUnsupported(String),
}

/// What follows a successful first save.
#[derive(Clone, Copy)]
enum AfterSave {
    Nothing,
    CloseTab,
    /// go on saving the other changed models, then quit
    Quit,
}

/// Formats an estimated runtime in seconds into a concise human-readable duration.
fn format_duration_secs(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "< 1 s".to_string();
    }
    if secs < 1.0 {
        "< 1 s".to_string()
    } else if secs < 60.0 {
        format!("{:.0} s", secs.round())
    } else if secs < 3600.0 {
        format!("{:.1} min", secs / 60.0)
    } else {
        format!("{:.1} h", secs / 3600.0)
    }
}

/// Where the list of recently used model files is kept.
fn recent_file() -> PathBuf {
    omp::mcp::config::config_dir().join("recent.txt")
}

/// Length of the recent-models list.
const MAX_RECENT: usize = 30;

fn load_recent() -> Vec<PathBuf> {
    std::fs::read_to_string(recent_file())
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).map(PathBuf::from).take(MAX_RECENT).collect())
        .unwrap_or_default()
}

/// Scripted check of the 3D scene without a window (`OMP_SCENE_BASELINE=<dir>`, see `scene_baseline.rs`).
pub fn run_scene_baseline(dir: &std::path::Path) -> std::io::Result<()> {
    scene_baseline::run(dir)
}

pub struct OmpApp {
    /// the last failed open, save or import, shown above every page until dismissed
    alert: Option<String>,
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
    /// action to resume once an async background save for `(doc_id, after)` completes
    pending_after_save: Option<(u64, AfterSave)>,
    allow_close: bool,
    /// window title last sent to the OS
    window_title: String,
    lib_filter: String,
    /// whether the Component Library side panel is expanded on the Map view
    lib_open: bool,
    /// physics types shown in the component library (empty: all)
    lib_physics: std::collections::BTreeSet<omp::library::Physics>,
    new_param: String,
    /// version lines of the application and the bundled libraries (`omp::versions::lines`), shown stacked
    version_lines: Vec<String>,
    autorun: bool,
    /// OMP_INPUT_SCRIPT=<file>: scripted mouse and keyboard input (scripted checks)
    input_script: Option<input_script::InputScript>,
    /// OMP_SCREENSHOT=<file.png>: save a screenshot once idle, then quit (scripted checks)
    shot: Option<(String, u32)>,
    show_preview: bool,
    show_geom_editor: bool,
    show_script_window: bool,
    script_cli_mode: bool,
    script_status: String,
    show_prefs: bool,
    prefs_tab: PrefsTab,
    /// Cmd/Ctrl+K Command Palette & Quick Insert modal state
    cmd_palette_open: bool,
    cmd_palette_query: String,
    cmd_palette_idx: usize,
    /// Pending robot import options modal
    robot_import: Option<RobotImportDialog>,
    /// Persistent collapsible bottom Diagnostics & Console drawer (Model Check, Run Log, All Models)
    msgs_open: bool,
    bottom: BottomTab,
    /// tab and selection seen last frame, and the number of error messages already counted
    msgs_seen: (u64, usize, Option<Selection>),
    /// count of unread error messages on the active tab while the Run Log drawer is minimized
    unseen_err_msgs: usize,
    examples: ExampleBrowser,
    tests: test_library::TestBrowser,
    /// component documentation dialog
    doc_kind: Option<&'static str>,
    /// user manual window: open, selected section (or component reference)
    manual: Option<(usize, Option<&'static str>)>,
    manual_filter: String,
    manual_last_query: String,
    manual_match: usize,
    manual_page_matches: usize,
    manual_scroll_to_match: bool,
    /// AI assistant window, MCP endpoint and tool-edit queue
    assistant: assistant::Assistant,
    /// Copied components and their internal connections (shared across open model tabs)
    clipboard: Option<canvas::ComponentClipboard>,
    /// Active content shown in the single right-hand inspector (`None`, `Selection`, `Library`, `Assistant`, `ModelInfo`).
    pub(super) inspector: ribbon::InspectorPage,
    /// Active full-height sheet covering the workspace beside the Project Tree (`Esc` closes).
    pub(super) sheet: ribbon::ActiveSheet,
    /// Whether the left unified Project Tree is expanded.
    pub(super) project_tree_open: bool,
    /// Tracks whether the Project Tree was automatically collapsed below 1240 px width.
    tree_auto_closed: bool,
    /// Concise hardware summary shown on the right end of the status bar.
    hw_label: String,
    /// Shared `eframe` wgpu render state (when running on wgpu), passed into the embedded SolidCraft editor.
    render_state: Option<eframe::egui_wgpu::RenderState>,
    /// Cache key `(doc_id, geom_rev, inv_count, inv_wall_bits)` for syncing active inverse playground to `rom_explorer`.
    inv_pg_cache_key: Option<(u64, u64, usize, u64)>,
}

/// Summary of the active GUI/3D GPU adapter and graphics backend (`wgpu` or `glow` OpenGL), shown in the info panels.
fn active_gpu_line(cc: &eframe::CreationContext<'_>) -> Option<String> {
    if let Some(rs) = cc.wgpu_render_state.as_ref() {
        let info = rs.adapter.get_info();
        let backend = match info.backend {
            eframe::wgpu::Backend::Metal => "Metal",
            eframe::wgpu::Backend::Vulkan => "Vulkan",
            eframe::wgpu::Backend::Dx12 => "DX12",
            eframe::wgpu::Backend::Gl => "OpenGL",
            eframe::wgpu::Backend::BrowserWebGpu => "WebGPU",
            eframe::wgpu::Backend::Noop => "Noop",
        };
        let name = info.name.trim();
        let driver = info.driver_info.trim();
        let details = if !driver.is_empty() { format!("{backend}, {driver}") } else { backend.to_string() };
        return Some(if name.is_empty() { details } else { format!("{name} ({details})") });
    }
    if let Some(gl) = cc.gl.as_ref() {
        use eframe::glow::HasContext as _;
        let renderer = unsafe { gl.get_parameter_string(eframe::glow::RENDERER) };
        let version = unsafe { gl.get_parameter_string(eframe::glow::VERSION) };
        let r = renderer.trim();
        let v = version.trim();
        if !r.is_empty() && !v.is_empty() {
            return Some(format!("{r} (OpenGL {v})"));
        } else if !v.is_empty() {
            return Some(format!("OpenGL {v}"));
        } else if !r.is_empty() {
            return Some(format!("{r} (OpenGL)"));
        }
    }
    None
}

impl OmpApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install(&cc.egui_ctx);
        hardware_prefs::init();
        icons::register_all_kit_icons();
        theme::sync_solidcraft(cc.egui_ctx.global_style().visuals.dark_mode);
        // Share the GUI's single wgpu adapter/device/queue with omp-render (pde_gpu, sph_gpu,
        // export, material previews) so background compute/render work never creates a competing device.
        if let Some(rs) = cc.wgpu_render_state.as_ref() {
            omp::render::device::seed_shared_device(&rs.adapter, &rs.device, &rs.queue);
        }
        // the 3D views render on the GPU through wgpu (software rasterizer otherwise)
        view3d_gpu::init(cc.wgpu_render_state.as_ref());
        let gpu_line = active_gpu_line(cc);
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let hw_label = match &gpu_line {
            Some(g) => {
                let short_gpu = g.split('(').next().unwrap_or(g).trim();
                format!("{cores} cores · {short_gpu}")
            }
            None => format!("{cores} cores"),
        };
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
            if doc.canvas.selected.is_some() {
                doc.canvas.props_open = true;
            }
        }
        // OMP_WORKFLOW=analysis|realtime|optimize|lifecycle|rom|integrate
        if let Ok(wf) = std::env::var("OMP_WORKFLOW") {
            match wf.to_ascii_lowercase().as_str() {
                "analysis" | "standard" => doc.set_workflow(ribbon::Workflow::Analysis),
                "realtime" | "real-time" | "live" => doc.set_workflow(ribbon::Workflow::Realtime),
                "optimize" | "optimization" | "opt" | "uq" => doc.set_workflow(ribbon::Workflow::Optimization),
                "lifecycle" | "life" | "fatigue" | "reliability" => doc.set_workflow(ribbon::Workflow::Lifecycle),
                "rom" | "pinn" | "pinns" | "pino" | "surrogate" | "surrogates" => doc.set_workflow(ribbon::Workflow::Rom),
                "inverse" | "inv" => doc.set_workflow(ribbon::Workflow::Inverse),
                "integrate" | "integration" | "external" | "fmu" => doc.set_workflow(ribbon::Workflow::Integration),
                _ => {}
            }
        }
        // OMP_VIEW=geometry|model|study|cases|optimize|lifecycle|rom|integrate|results|live|run (and optional OMP_SUBVIEW)
        match std::env::var("OMP_VIEW").as_deref() {
            Ok("geometry") | Ok("geom") | Ok("cad") => doc.set_workspace(ribbon::Workspace::Geometry),
            Ok("model") | Ok("map") => doc.set_workspace(ribbon::Workspace::Model),
            Ok("study") | Ok("run") => {
                doc.set_workspace(ribbon::Workspace::Study);
                doc.study_sub = ribbon::StudySubView::Run;
                doc.view = View::RunSetup;
            }
            Ok("cases") | Ok("case_setup") => {
                doc.set_workspace(ribbon::Workspace::CaseSetup);
                doc.case_sub = ribbon::CaseSubView::Cases;
                doc.view = View::Cases;
            }
            Ok("optimize") | Ok("opt") => doc.set_workspace(ribbon::Workspace::Optimize),
            Ok("lifecycle") | Ok("life") => doc.set_workspace(ribbon::Workspace::Lifecycle),
            Ok("rom") | Ok("pinn") | Ok("pinns") | Ok("pino") => doc.set_workspace(ribbon::Workspace::Rom),
            Ok("inverse") | Ok("inv") => doc.set_workspace(ribbon::Workspace::Inverse),
            Ok("integrate") | Ok("integration") => doc.set_workspace(ribbon::Workspace::Integrate),
            Ok("results") => doc.set_workspace(ribbon::Workspace::Results),
            Ok("live") | Ok("realtime") => doc.set_workspace(ribbon::Workspace::Live),
            _ if std::env::var("OMP_WORKFLOW").is_err() => {
                doc.workspace = ribbon::Workspace::Model;
                doc.view = View::Map;
            }
            _ => {}
        }
        if let Ok(sub) = std::env::var("OMP_SUBVIEW") {
            match sub.to_ascii_lowercase().as_str() {
                "cad" | "design" => doc.geom_sub = ribbon::GeomSubView::Cad,
                "sketch" => doc.geom_sub = ribbon::GeomSubView::Sketch,
                "assembly" | "physics" | "physics_setup" => doc.geom_sub = ribbon::GeomSubView::Assembly,
                "interfaces" | "regions" | "interfaces_regions" => doc.geom_sub = ribbon::GeomSubView::Interfaces,
                "mesh" => doc.geom_sub = ribbon::GeomSubView::Mesh,
                "map" => doc.model_sub = ribbon::ModelSubView::Map,
                "split" => {
                    doc.model_sub = ribbon::ModelSubView::Split;
                    doc.canvas.fit_request = true;
                }
                "3d" | "view3d" => doc.model_sub = ribbon::ModelSubView::View3d,
                "run" => {
                    doc.study_sub = ribbon::StudySubView::Run;
                    doc.view = View::RunSetup;
                }
                "cases" => {
                    doc.case_sub = ribbon::CaseSubView::Cases;
                    doc.view = View::Cases;
                }
                "outputs" => {
                    doc.study_sub = ribbon::StudySubView::Outputs;
                    doc.case_sub = ribbon::CaseSubView::Outputs;
                }
                "problem" | "opt_setup" => doc.opt_sub = ribbon::OptSubView::Problem,
                "mc_setup" | "uq_setup" => {
                    doc.opt_sub = ribbon::OptSubView::McSetup;
                    doc.life_sub = ribbon::LifeSubView::UqSetup;
                }
                "calibrate" => {
                    doc.opt_sub = ribbon::OptSubView::Calibrate;
                    doc.int_sub = ribbon::IntegrateSubView::Calibrate;
                }
                "designs" => doc.opt_sub = ribbon::OptSubView::Designs,
                "compare" => doc.opt_sub = ribbon::OptSubView::Compare,
                "surface" => doc.opt_sub = ribbon::OptSubView::Surface,
                "topology" => doc.opt_sub = ribbon::OptSubView::Topology,
                "convergence" => doc.opt_sub = ribbon::OptSubView::Convergence,
                "sensitivity" => doc.opt_sub = ribbon::OptSubView::Sensitivity,
                "matrix" => doc.opt_sub = ribbon::OptSubView::Matrix,
                "uncertainty" => doc.opt_sub = ribbon::OptSubView::Uncertainty,
                "fatigue" => doc.life_sub = ribbon::LifeSubView::Fatigue,
                "component_life" | "bearing" => doc.life_sub = ribbon::LifeSubView::ComponentLife,
                "codes" | "structural" => doc.life_sub = ribbon::LifeSubView::Codes,
                "reliability" => doc.life_sub = ribbon::LifeSubView::Reliability,
                "explorer" => doc.rom_sub = ribbon::RomSubView::Explorer,
                "pino" => doc.rom_sub = ribbon::RomSubView::Pino,
                "surrogates" | "mop" => doc.rom_sub = ribbon::RomSubView::Surrogates,
                "training" | "train" => doc.rom_sub = ribbon::RomSubView::Training,
                "inverse_setup" | "inv_setup" => doc.inverse_sub = ribbon::InverseSubView::Setup,
                "inverse_results" | "inv_results" => doc.inverse_sub = ribbon::InverseSubView::Results,
                "inverse_field" | "inv_field" => doc.inverse_sub = ribbon::InverseSubView::Field,
                "export" | "exchange" => export_menu::open(&cc.egui_ctx, export_menu::ExportKind::Vtu),
                "fmu" => export_menu::open(&cc.egui_ctx, export_menu::ExportKind::Fmu),
                "code" | "plc" => doc.int_sub = ribbon::IntegrateSubView::Code,
                "scripts" | "pyomp" => doc.int_sub = ribbon::IntegrateSubView::Scripts,
                "workers" => doc.int_sub = ribbon::IntegrateSubView::Workers,
                _ => {}
            }
        }
        let init_demo_summary = (
            doc.project.description.clone(),
            doc.project.components.len(),
            doc.project.connections.len(),
        );
        let mut app = OmpApp {
            alert: None,
            docs: vec![doc],
            active: 0,
            // OMP_HOME=start|recent|examples|tests (or OMP_EXAMPLES): start on that home page (scripted checks)
            home: std::env::var("OMP_HOME").is_ok() || std::env::var("OMP_EXAMPLES").is_ok(),
            home_tab: match std::env::var("OMP_HOME").as_deref() {
                Ok("recent") => home::HomeTab::Recent,
                Ok("examples") => home::HomeTab::Examples,
                Ok("tests") => home::HomeTab::Tests,
                _ if std::env::var("OMP_EXAMPLES").is_ok() => home::HomeTab::Examples,
                _ => home::HomeTab::Start,
            },
            recent_filter: String::new(),
            scroll_tab: true,
            recent: load_recent(),
            pending: None,
            pending_after_save: None,
            allow_close: false,
            window_title: String::new(),
            lib_filter: String::new(),
            lib_open: false,
            lib_physics: Default::default(),
            new_param: String::new(),
            version_lines: omp::versions::lines_with_gpu(gpu_line),
            autorun: std::env::var("OMP_AUTORUN").is_ok(),
            shot: std::env::var("OMP_SCREENSHOT").ok().map(|p| (p, 0)),
            input_script: input_script::InputScript::from_env(),
            show_preview: std::env::var("OMP_PREVIEW").is_ok(),
            show_geom_editor: omp_env::present("OMP_GEOM_EDITOR"),
            show_script_window: false,
            script_cli_mode: false,
            script_status: String::new(),
            show_prefs: false,
            prefs_tab: PrefsTab::Appearance,
            cmd_palette_open: false,
            cmd_palette_query: String::new(),
            cmd_palette_idx: 0,
            robot_import: None,
            msgs_open: false,
            bottom: BottomTab::Messages,
            msgs_seen: (0, 0, None),
            unseen_err_msgs: 0,
            tests: Default::default(),
            examples: ExampleBrowser {
                filter: String::new(),
                workflow: None,
                physics: None,
                topic: None,
                components: Default::default(),
                comp_match_all: false,
                comp_search: String::new(),
                comp_by_dim_tree: false,
                comp_dims: 0,
                comp_phys: Default::default(),
                selected: di,
                descriptions: std::collections::HashMap::from([(di, init_demo_summary)]),
                thumbs: Default::default(),
                sketches: Default::default(),
                thumbs_dark: None,
                thumb_wanted: Vec::new(),
                thumb_worker: None,
            },
            doc_kind: None,
            manual: None,
            manual_filter: String::new(),
            manual_last_query: String::new(),
            manual_match: 0,
            manual_page_matches: 0,
            manual_scroll_to_match: false,
            assistant: assistant::Assistant::new(&cc.egui_ctx),
            clipboard: None,
            inspector: ribbon::InspectorPage::None,
            sheet: ribbon::ActiveSheet::None,
            project_tree_open: true,
            tree_auto_closed: false,
            hw_label,
            render_state: cc.wgpu_render_state.clone(),
            inv_pg_cache_key: None,
        };
        // OMP_OPEN=<model file>: open a model (with results) at start-up (scripted checks)
        if let Ok(path) = std::env::var("OMP_OPEN")
            && let Ok((p, results, opt_res, mc_res)) = run::load_file_full(Path::new(&path))
        {
            let mut d = Doc::loaded(p, Some(PathBuf::from(&path)));
            let has_res = !results.is_empty();
            let has_opt_mc = opt_res.is_some() || mc_res.is_some();
            if has_res {
                d.set_loaded_results(results);
                // OMP_FRAME=<n>: result frame shown at start-up (scripted checks)
                if let Some(f) = std::env::var("OMP_FRAME").ok().and_then(|v| v.parse::<usize>().ok()) {
                    if let Some(r0) = d.results.first() {
                        if let Some(snap) = r0.frames.get(f.min(r0.frames.len().saturating_sub(1))) {
                            d.rview.frame = f.min(r0.frames.len().saturating_sub(1));
                            d.rview.play_time = snap.t;
                        } else {
                            d.rview.frame = f;
                        }
                    } else {
                        d.rview.frame = f;
                    }
                }
            }
            if has_opt_mc {
                d.set_loaded_opt_mc(opt_res, mc_res);
                if !has_res {
                    d.rview.tab = results::RTab::DesignSpace;
                }
            }
            if has_res || has_opt_mc {
                // OMP_RESULTS_TAB=<plots|animation|flow|circuit|motor|mechanics|thermal|spectra|design_space|…>: tab shown at start-up
                if let Ok(t) = std::env::var("OMP_RESULTS_TAB") {
                    d.rview.set_tab_named(&t);
                }
                if std::env::var("OMP_VIEW").as_deref() == Ok("results") {
                    d.set_workspace(ribbon::Workspace::Results);
                }
            }
            app.docs[0] = d;
        }
        if let Some(id) = omp_env::value("OMP_GEOM_EDITOR") {
            let d = &mut app.docs[0];
            if let Some(c) = d.project.components.iter().find(|c| c.name == id) {
                d.geom_editor.selected_asset = c.geom.as_ref().map(|g| g.asset_id);
            } else if let Ok(aid) = id.parse::<u32>() {
                d.geom_editor.selected_asset = Some(aid);
            }
            d.geom_editor.fit_requested = true;
        }
        // OMP_OPEN_PANEL=prefs|export|materials|tables|pcb|diagnostics|cmd_palette|library|manual (scripted checks)
        if let Ok(panel) = std::env::var("OMP_OPEN_PANEL") {
            match panel.to_ascii_lowercase().as_str() {
                "prefs" | "preferences" => app.sheet = ribbon::ActiveSheet::Preferences,
                "hardware" | "compute" => {
                    app.prefs_tab = PrefsTab::Hardware;
                    app.sheet = ribbon::ActiveSheet::Preferences;
                }
                "export" => app.sheet = ribbon::ActiveSheet::Export,
                "materials" => app.sheet = ribbon::ActiveSheet::Materials,
                "tables" => app.sheet = ribbon::ActiveSheet::Tables,
                "pcb" | "pcb_review" => app.sheet = ribbon::ActiveSheet::PcbReview,
                "code" | "plc" => app.sheet = ribbon::ActiveSheet::Code,
                "diagnostics" | "messages" => app.msgs_open = true,
                "cmd_palette" | "palette" => app.cmd_palette_open = true,
                "library" => {
                    app.lib_open = true;
                    app.inspector = ribbon::InspectorPage::Library;
                }
                "manual" | "docs" => {
                    app.manual = Some((0, None));
                    app.sheet = ribbon::ActiveSheet::Manual;
                }
                _ => {}
            }
        }
        if app.docs[0].canvas.selected.is_some() {
            app.inspector = ribbon::InspectorPage::Selection;
            app.lib_open = false;
        }
        if app.show_geom_editor {
            app.docs[0].set_workspace(ribbon::Workspace::Geometry);
            app.show_geom_editor = false;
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

    /// Opens the centralized Preferences sheet on `tab`.
    pub(super) fn open_prefs(&mut self, tab: PrefsTab) {
        self.prefs_tab = tab;
        self.sheet = ribbon::ActiveSheet::Preferences;
        self.show_prefs = false;
    }

    /// Closes the currently open full-height sheet and syncs legacy window flags.
    pub(super) fn close_active_sheet(&mut self, ctx: &egui::Context) {
        match self.sheet {
            ribbon::ActiveSheet::None => {}
            ribbon::ActiveSheet::Materials => materials_editor::set_open(ctx, false),
            ribbon::ActiveSheet::Tables => tables_window::set_open(ctx, false),
            ribbon::ActiveSheet::Code => code_editor::set_open(ctx, false),
            ribbon::ActiveSheet::PcbReview => pcb_view::set_open(ctx, false),
            ribbon::ActiveSheet::Export => export_menu::set_open(ctx, false),
            ribbon::ActiveSheet::Preferences => self.show_prefs = false,
            ribbon::ActiveSheet::Manual => self.manual = None,
        }
        self.sheet = ribbon::ActiveSheet::None;
    }

    /// Applies actions emitted by the workflow ribbon, status bar, or command palette.
    fn dispatch_ribbon_actions(&mut self, ctx: &egui::Context, actions: Vec<ribbon::RibbonAction>) {
        use ribbon::{
            ActiveSheet, CaseSubView, GeomSubView, InspectorPage, ModelSubView, RibbonAction, RomSubView, StudySubView,
            Workspace,
        };
        for act in actions {
            match act {
                RibbonAction::SetWorkflow(wf) => {
                    self.close_active_sheet(ctx);
                    self.home = false;
                    let d = &mut self.docs[self.active];
                    let prev_ws = d.workspace;
                    d.set_workflow(wf);
                    if prev_ws == Workspace::Geometry
                        && d.workspace != Workspace::Geometry
                        && cad_workspace::leave_geometry(d, self.render_state.as_ref())
                    {
                        d.touch();
                        d.commit();
                    }
                }
                RibbonAction::SwitchWorkspace(ws) => {
                    self.close_active_sheet(ctx);
                    self.home = false;
                    let d = &mut self.docs[self.active];
                    if d.workspace == Workspace::Geometry
                        && ws != Workspace::Geometry
                        && cad_workspace::leave_geometry(d, self.render_state.as_ref())
                    {
                        d.touch();
                        d.commit();
                    }
                    d.set_workspace(ws);
                }
                RibbonAction::SetGeomSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Geometry);
                    d.geom_sub = sub;
                    d.geom_editor.stage = match sub {
                        GeomSubView::Cad | GeomSubView::Sketch => geom_editor::GeomEditorStage::SketchCad,
                        GeomSubView::Assembly => geom_editor::GeomEditorStage::AssemblyMaterials,
                        GeomSubView::Interfaces => geom_editor::GeomEditorStage::InterfacesRegions,
                        GeomSubView::Mesh => geom_editor::GeomEditorStage::MeshingInterfaces,
                    };
                }
                RibbonAction::SetModelSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Model);
                    if sub == ModelSubView::Split && d.model_sub != ModelSubView::Split {
                        d.canvas.fit_request = true;
                    }
                    d.model_sub = sub;
                    d.view = View::Map;
                }
                RibbonAction::SetStudySub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.study_sub = sub;
                    d.set_workspace(Workspace::Study);
                    if matches!(sub, StudySubView::Run | StudySubView::Outputs) {
                        d.run_mode = doc::RunMode::Study;
                    }
                }
                RibbonAction::SetCaseSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.case_sub = sub;
                    d.set_workspace(Workspace::CaseSetup);
                }
                RibbonAction::SetOptSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.opt_sub = sub;
                    d.set_workspace(Workspace::Optimize);
                }
                RibbonAction::SetLifeSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.life_sub = sub;
                    d.set_workspace(Workspace::Lifecycle);
                }
                RibbonAction::SetRomSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.rom_sub = sub;
                    d.set_workspace(Workspace::Rom);
                }
                RibbonAction::SetInverseSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.inverse_sub = sub;
                    d.set_workspace(Workspace::Inverse);
                }
                RibbonAction::SetIntegrateSub(sub) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.int_sub = sub;
                    d.set_workspace(Workspace::Integrate);
                }
                RibbonAction::ExploreInverseInRom => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    let submitted_pino = d
                        .inverse_result
                        .as_deref()
                        .and_then(|r| r.trained_pino.as_ref())
                        .filter(|m| !m.param_names().is_empty())
                        .map(|m| m.as_ref().clone());
                    if let Some(mdl) = submitted_pino {
                        rom_explorer::submit(Box::new(mdl));
                    } else if pino_view::project_has_bc_lab_source(
                        &d.project,
                        d.project.inverse.as_ref(),
                        d.inverse_result.as_deref(),
                    ) {
                        let pg = omp::opt::inverse::build_interactive_playground(
                            &d.project,
                            d.project.inverse.as_ref(),
                            d.inverse_result.as_deref(),
                        );
                        rom_explorer::submit_inverse_playground(pg);
                    }
                    d.rom_sub = RomSubView::Explorer;
                    d.set_workspace(Workspace::Rom);
                }
                RibbonAction::ExploreInverseInPino => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    pino_view::seed_from_inverse(
                        d.id,
                        &d.project,
                        d.project.inverse.as_ref(),
                        d.inverse_result.as_deref(),
                    );
                    d.rom_sub = RomSubView::Pino;
                    d.set_workspace(Workspace::Rom);
                }
                RibbonAction::OpenPinoBcLab => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    pino_view::open_bc_lab(
                        d.id,
                        &d.project,
                        d.project.inverse.as_ref(),
                        d.inverse_result.as_deref(),
                    );
                    d.rom_sub = RomSubView::Pino;
                    d.set_workspace(Workspace::Rom);
                }
                RibbonAction::ApplyInverseToModel => {
                    let d = &mut self.docs[self.active];
                    if let Some(res) = d.inverse_result.clone() {
                        match res.apply_to_project_report(&mut d.project) {
                            Ok((notes, mutated)) => {
                                let msg = if notes.is_empty() {
                                    "Applied recovered inverse estimates to model.".to_string()
                                } else {
                                    format!("Applied inverse estimates to model: {}", notes.join("; "))
                                };
                                d.messages.push((false, msg));
                                if mutated {
                                    d.touch();
                                    d.commit();
                                }
                            }
                            Err(e) => {
                                d.messages.push((true, format!("Apply inverse estimates failed: {e}")));
                            }
                        }
                    }
                }
                RibbonAction::SetResultsTab(tab) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Results);
                    d.rview.tab = tab;
                }
                RibbonAction::SetDesignSpaceTab(t) => {
                    self.close_active_sheet(ctx);
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Results);
                    d.rview.tab = results::RTab::DesignSpace;
                    d.rview.opt_view.tab = t;
                }
                RibbonAction::OpenDesignExplorer => {
                    self.close_active_sheet(ctx);
                    let d = &self.docs[self.active];
                    if let Some(opt) = d.rview.opt_view.active_opt(&d.opt_results) {
                        rom_explorer::load_from_opt(opt);
                        rom_explorer::set_open(ctx, true);
                    }
                }
                RibbonAction::ApplySelectedCandidate => {
                    let d = &mut self.docs[self.active];
                    if let Some((case, cand)) = d.rview.opt_view.active_candidate(&d.opt_results) {
                        d.apply_candidate(case, cand);
                    }
                }
                RibbonAction::AddSelectedCandidateAsCase => {
                    let d = &mut self.docs[self.active];
                    if let Some((case, cand)) = d.rview.opt_view.active_candidate(&d.opt_results) {
                        d.add_candidate_as_case(case, cand);
                    }
                }
                RibbonAction::InspectSelectedCandidateFull => {
                    let d = &mut self.docs[self.active];
                    if let Some((case, cand)) = d.rview.opt_view.active_candidate(&d.opt_results) {
                        d.inspect_candidate_full(case, cand);
                    }
                }
                RibbonAction::SetStudyKind(k) => {
                    let d = &mut self.docs[self.active];
                    if matches!(availability::Availability::of(d).gate(&RibbonAction::SetStudyKind(k)), availability::Gate::Ready)
                        && d.project.study.kind != k
                    {
                        d.project.study.kind = k;
                        if matches!(
                            d.workflow,
                            ribbon::Workflow::Analysis | ribbon::Workflow::Lifecycle | ribbon::Workflow::Integration
                        ) {
                            d.run_mode = doc::RunMode::Study;
                        } else if d.workflow == ribbon::Workflow::Realtime && !d.live_supported() {
                            d.run_mode = doc::RunMode::Study;
                        }
                        d.touch();
                        if !d.live_supported() && d.rt_running() {
                            d.stop_run();
                        }
                    }
                }
                RibbonAction::OpenSheet(s) => {
                    if self.sheet == s {
                        self.close_active_sheet(ctx);
                    } else {
                        self.close_active_sheet(ctx);
                        self.sheet = s;
                        if s == ActiveSheet::Manual {
                            self.manual = Some((0, None));
                        }
                    }
                }
                RibbonAction::ToggleInspector(page) => {
                    if self.inspector == page {
                        self.inspector = InspectorPage::None;
                        if page == InspectorPage::Library {
                            self.lib_open = false;
                        } else if page == InspectorPage::ModelInfo {
                            self.docs[self.active].canvas.show_info = false;
                        } else if page == InspectorPage::Selection {
                            self.docs[self.active].canvas.props_open = false;
                        }
                    } else {
                        self.inspector = page;
                        self.lib_open = page == InspectorPage::Library;
                        let d = &mut self.docs[self.active];
                        d.canvas.show_info = page == InspectorPage::ModelInfo;
                        if page == InspectorPage::Selection {
                            d.canvas.props_open = true;
                        }
                        if page == InspectorPage::Assistant {
                            self.assistant.open = false;
                        }
                    }
                }
                RibbonAction::OpenCommandPalette => {
                    self.cmd_palette_open = !self.cmd_palette_open;
                    if self.cmd_palette_open {
                        self.cmd_palette_query.clear();
                        self.cmd_palette_idx = 0;
                    }
                }
                RibbonAction::ToggleDrawer(tab) => {
                    if self.msgs_open && self.bottom == tab {
                        self.msgs_open = false;
                    } else {
                        self.open_msgs(tab);
                    }
                }
                RibbonAction::RunSelected => self.run_selected(ctx),
                RibbonAction::RunStudy => {
                    self.docs[self.active].run_mode = doc::RunMode::Study;
                    self.run_clicked();
                }
                RibbonAction::RunLive => {
                    let d = &mut self.docs[self.active];
                    if d.workflow != ribbon::Workflow::Realtime {
                        d.set_workflow(ribbon::Workflow::Realtime);
                    }
                    d.run_mode = doc::RunMode::Live;
                    self.realtime_clicked(ctx);
                }
                RibbonAction::RunOptimization => {
                    self.docs[self.active].run_mode = doc::RunMode::Optimization;
                    self.request_run(doc::RunKind::Optimization);
                }
                RibbonAction::RunDoe => {
                    self.docs[self.active].run_mode = doc::RunMode::Doe;
                    self.request_run(doc::RunKind::Doe);
                }
                RibbonAction::RunMonteCarlo => {
                    self.docs[self.active].run_mode = doc::RunMode::MonteCarlo;
                    self.request_run(doc::RunKind::MonteCarlo);
                }
                RibbonAction::RunInverse => {
                    self.docs[self.active].run_mode = doc::RunMode::Inverse;
                    self.run_inverse_clicked();
                }
                RibbonAction::StopRun => self.docs[self.active].stop_run(),
                RibbonAction::ToggleConnectMode => {
                    let d = &mut self.docs[self.active];
                    d.canvas.edit_conn = false;
                    d.canvas.pick = None;
                }
                RibbonAction::ToggleEditRoutes => {
                    let d = &mut self.docs[self.active];
                    d.canvas.edit_conn = !d.canvas.edit_conn;
                    d.canvas.pick = None;
                }
                RibbonAction::AutoConnect => {
                    let d = &mut self.docs[self.active];
                    let next = !d.canvas.tidy_lines;
                    if d.canvas.set_tidy_lines(&mut d.project, next) {
                        d.touch();
                    }
                }
                RibbonAction::DisconnectSelected => {
                    let d = &mut self.docs[self.active];
                    if matches!(d.canvas.selected, Some(Selection::Conn(_)))
                        && d.canvas.delete_selected(&mut d.project)
                    {
                        d.touch();
                    }
                }
                RibbonAction::TidyMap => {
                    let d = &mut self.docs[self.active];
                    omp::layout_flow::route(&mut d.project);
                    omp::layout_flow::simplify(&mut d.project);
                    d.canvas.fit_request = true;
                    d.touch();
                }
                RibbonAction::AlignSelected => {
                    let d = &mut self.docs[self.active];
                    if d.canvas.align_selected(&mut d.project) {
                        d.touch();
                    }
                }
                RibbonAction::ZoomFitMap => {
                    self.docs[self.active].canvas.fit_request = true;
                }
                RibbonAction::ToggleSnap => {
                    let d = &mut self.docs[self.active];
                    d.canvas.snap = !d.canvas.snap;
                }
                RibbonAction::AddNote => {
                    let d = &mut self.docs[self.active];
                    let pos = Self::stdcell_place_pos(d);
                    d.project.notes.push(omp::model::Note { pos, text: "Note".into() });
                    let idx = d.project.notes.len() - 1;
                    d.canvas.selected = Some(Selection::Note(idx));
                    d.canvas.props_open = true;
                    self.inspector = InspectorPage::Selection;
                    self.lib_open = false;
                    d.touch();
                }
                RibbonAction::EnterSubassembly => {
                    let d = &mut self.docs[self.active];
                    if d.canvas.multi.len() > 1 {
                        if d.canvas.group_selected(&mut d.project) {
                            d.touch();
                        }
                    } else if let Some(Selection::Comp(id)) = d.canvas.selected
                        && d.canvas.enter_instance(&mut d.project, id)
                    {
                        d.model_sub = ModelSubView::Subassembly;
                        d.touch();
                    }
                }
                RibbonAction::FinishSubassembly => {
                    let d = &mut self.docs[self.active];
                    if !d.project.nav.is_empty() && d.canvas.leave_to(&mut d.project, 0) {
                        d.model_sub = ModelSubView::Map;
                        d.touch();
                    } else {
                        d.model_sub = ModelSubView::Map;
                    }
                }
                RibbonAction::OpenSubExposure => {
                    let d = &mut self.docs[self.active];
                    if matches!(d.canvas.selected, Some(Selection::Comp(_))) {
                        d.canvas.props_open = true;
                        d.canvas.props_decided = true;
                        self.inspector = InspectorPage::Selection;
                        self.lib_open = false;
                        ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_open_sub_exposure"), true));
                    } else {
                        d.messages.push((
                            false,
                            "Select a component inside the subassembly to expose its interfaces or parameters.".into(),
                        ));
                    }
                }
                RibbonAction::SetMapColorMode(mode) => {
                    self.docs[self.active].canvas.color_mode = mode;
                }
                RibbonAction::AddCase => {
                    let d = &mut self.docs[self.active];
                    d.case_sub = CaseSubView::Cases;
                    d.set_workspace(Workspace::CaseSetup);
                    d.project.cases.add_case();
                    d.touch();
                }
                RibbonAction::AddParameter => {
                    let d = &mut self.docs[self.active];
                    d.case_sub = CaseSubView::Cases;
                    d.set_workspace(Workspace::CaseSetup);
                    let cases = &d.project.cases;
                    let mut n = cases.params.len() + 1;
                    while cases.params.iter().any(|p| p.name == format!("p{n}")) {
                        n += 1;
                    }
                    d.project.cases.add_param(&format!("p{n}"), 0.0);
                    d.touch();
                }
                RibbonAction::ToggleRecordScript => {
                    let d = &mut self.docs[self.active];
                    if d.recorder.recording {
                        d.recorder.stop();
                    } else {
                        d.recorder.start();
                    }
                }
                RibbonAction::OpenScriptDialog => {
                    self.show_script_window = !self.show_script_window;
                }
                RibbonAction::OpenHardware => {
                    if self.sheet == ActiveSheet::Preferences && self.prefs_tab == PrefsTab::Hardware {
                        self.close_active_sheet(ctx);
                    } else {
                        self.open_prefs(PrefsTab::Hardware);
                    }
                }
                RibbonAction::OpenRemoteWorkers => {
                    if self.sheet == ActiveSheet::Preferences && self.prefs_tab == PrefsTab::RemoteWorkers {
                        self.close_active_sheet(ctx);
                    } else {
                        self.open_prefs(PrefsTab::RemoteWorkers);
                    }
                }
                RibbonAction::AddGeometry => {
                    self.close_active_sheet(ctx);
                    self.home = false;
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Geometry);
                    d.geom_sub = GeomSubView::Cad;
                    d.geom_editor.stage = geom_editor::GeomEditorStage::SketchCad;
                }
                RibbonAction::CadCommand(cmd) => {
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Geometry);
                    if matches!(cmd, "sketch.finish" | "sketch.cancel") {
                        d.geom_sub = GeomSubView::Cad;
                        d.geom_editor.stage = geom_editor::GeomEditorStage::SketchCad;
                    } else if cmd.starts_with("sketch.") {
                        d.geom_sub = GeomSubView::Sketch;
                        d.geom_editor.stage = geom_editor::GeomEditorStage::SketchCad;
                    } else if cmd.starts_with("asm.") || cmd.starts_with("prep.") {
                        d.geom_sub = GeomSubView::Assembly;
                        d.geom_editor.stage = geom_editor::GeomEditorStage::AssemblyMaterials;
                    } else if cmd == "mesh.add_interface" || cmd.starts_with("mesh.pick.") || cmd == "mesh.region" {
                        d.geom_sub = GeomSubView::Interfaces;
                        d.geom_editor.stage = geom_editor::GeomEditorStage::InterfacesRegions;
                    } else if cmd.starts_with("mesh.") {
                        d.geom_sub = GeomSubView::Mesh;
                        d.geom_editor.stage = geom_editor::GeomEditorStage::MeshingInterfaces;
                    }
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_cad_cmd"), cmd.to_string()));
                }
                RibbonAction::ImportGeometry => {
                    self.docs[self.active].set_workspace(Workspace::Geometry);
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_cad_cmd"), "file.import".to_string()));
                }
                RibbonAction::GenerateMesh => {
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Geometry);
                    d.geom_sub = GeomSubView::Mesh;
                    d.geom_editor.stage = geom_editor::GeomEditorStage::MeshingInterfaces;
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_cad_cmd"), "mesh.generate".to_string()));
                }
                RibbonAction::AddGeomInterface => {
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Geometry);
                    d.geom_sub = GeomSubView::Interfaces;
                    d.geom_editor.stage = geom_editor::GeomEditorStage::InterfacesRegions;
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_cad_cmd"), "mesh.add_interface".to_string()));
                }
                RibbonAction::AddGeomToMap => {
                    self.docs[self.active].set_workspace(Workspace::Model);
                }
                RibbonAction::ToggleGeomModelPreview => {
                    let d = &mut self.docs[self.active];
                    d.geom_editor.show_model_preview = !d.geom_editor.show_model_preview;
                    if d.geom_editor.show_model_preview {
                        d.ensure_preview();
                    }
                }
                RibbonAction::ToggleResultFilter(filter) => {
                    let d = &mut self.docs[self.active];
                    if let Some(cfd) = d.rview.cfd3.as_deref_mut() {
                        match filter {
                            "slices" => {
                                if cfd.cfg.slices.is_empty() {
                                    cfd.cfg.slices.push(cfd3d::SliceCfg {
                                        on: true,
                                        axis: cfd3d::SliceAxis::Y,
                                        pos: 0.5,
                                        field: cfd3d::VField::Speed,
                                    });
                                } else {
                                    cfd.cfg.slices.clear();
                                }
                            }
                            "iso" => {
                                cfd.cfg.vol_mode = if cfd.cfg.vol_mode == cfd3d::VolMode::Iso {
                                    cfd3d::VolMode::None
                                } else {
                                    cfd3d::VolMode::Iso
                                };
                            }
                            "vectors" => {
                                cfd.cfg.arrows = !cfd.cfg.arrows;
                            }
                            "streamlines" => {
                                cfd.cfg.streams = !cfd.cfg.streams;
                            }
                            "particles" => {
                                let on = !(cfd.cfg.particles || cfd.cfg.lag_particles);
                                cfd.cfg.particles = on;
                            }
                            _ => {}
                        }
                    } else if filter == "vectors" {
                        let any = d.rview.forces.forces || d.rview.forces.moments || d.rview.forces.contacts;
                        d.rview.forces.forces = !any;
                    }
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_result_filter_focus"), filter.to_string()));
                    self.inspector = InspectorPage::Selection;
                    self.lib_open = false;
                }
                RibbonAction::OpenRenderExport => {
                    let d = &mut self.docs[self.active];
                    d.set_workspace(Workspace::Results);
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_open_render_export"), true));
                }
                RibbonAction::CopyScreenshot => {
                    let ctx_cb = ctx.clone();
                    let ts = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis())
                        .unwrap_or(0);
                    let dir = std::env::var_os("HOME")
                        .map(|h| PathBuf::from(h).join("Pictures"))
                        .filter(|p| p.is_dir())
                        .unwrap_or_else(|| PathBuf::from("."));
                    let out_path = dir.join(format!("openmultiphysics_{ts}.png"));
                    ctx.request_screenshot(move |img| {
                        let [w, h] = img.size;
                        ctx_cb.copy_image(img.as_ref().clone());
                        let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                        let msg = match image::RgbaImage::from_raw(w as u32, h as u32, bytes) {
                            Some(buf) => match buf.save(&out_path) {
                                Ok(()) => (
                                    false,
                                    format!("Copied the window to the clipboard and saved it to {}", out_path.display()),
                                ),
                                Err(e) => (true, format!("Failed to save screenshot: {e}")),
                            },
                            None => (true, "Failed to encode screenshot image buffer".to_string()),
                        };
                        ctx_cb.data_mut(|m| m.insert_temp(egui::Id::unique("omp_shot_msg"), msg));
                        ctx_cb.request_repaint();
                    });
                }
                RibbonAction::OpenExport(kind) => export_menu::open(ctx, kind),
                RibbonAction::Preferences(tab) => self.open_prefs(tab),
                RibbonAction::NewModel => self.new_tab(),
                RibbonAction::OpenModel => self.open_dialog(),
                RibbonAction::Save => self.save_active(false, false),
                RibbonAction::SaveAs => self.save_active(true, false),
                RibbonAction::SaveWithResults => self.save_active(true, true),
                RibbonAction::CloseTab => self.request_close_tab(self.active),
                RibbonAction::GoHome => {
                    self.close_active_sheet(ctx);
                    self.home = true;
                }
                RibbonAction::Undo => self.docs[self.active].undo_last(),
                RibbonAction::Redo => self.docs[self.active].redo_last(),
                RibbonAction::CopySelected => {
                    self.show_map();
                    self.copy_components();
                }
                RibbonAction::PasteClipboard => {
                    self.show_map();
                    self.paste_components();
                }
                RibbonAction::DuplicateSelected => {
                    self.show_map();
                    self.docs[self.active].duplicate_selected();
                }
                RibbonAction::ToggleModelPreview => self.show_preview = !self.show_preview,
                RibbonAction::OpenRobotImport => {
                    self.import_robot_dialog();
                }
                RibbonAction::LiveTogglePause => {
                    let d = &mut self.docs[self.active];
                    if d.rt.has_session() {
                        d.rt.toggle_pause();
                    }
                }
                RibbonAction::LiveReset => {
                    let d = &mut self.docs[self.active];
                    if d.rt.has_session() {
                        d.rt.trigger_reset();
                    }
                }
                RibbonAction::LiveToggleRecord => {
                    let d = &mut self.docs[self.active];
                    if d.rt.has_session() {
                        d.rt.toggle_recording();
                    }
                }
                RibbonAction::LiveToggleOption(opt) => {
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_live_toggle"), opt.to_string()));
                }
            }
        }
    }

    /// Carries out what the export sheet or window asked for.
    fn finish_export(&mut self, ctx: &egui::Context, req: ExportRequest) {
        if req.recorder {
            self.show_script_window = true;
        }
        if req.extra.render {
            self.close_active_sheet(ctx);
            self.dispatch_ribbon_actions(ctx, vec![ribbon::RibbonAction::OpenRenderExport]);
        }
        if let Some(action) = req.extra.design {
            let d = &mut self.docs[self.active];
            let results = d.results.clone();
            design_action(d, &results, action);
        }
    }

    /// Brings the model map forward for a command that acts on it.
    fn show_map(&mut self) {
        let d = &mut self.docs[self.active];
        if d.workspace != ribbon::Workspace::Model {
            d.set_workspace(ribbon::Workspace::Model);
        }
    }

    fn copy_components(&mut self) {
        let d = &mut self.docs[self.active];
        if let Some(clip) = d.copy_selected() {
            let n = clip.components.len();
            self.clipboard = Some(clip);
            d.canvas.info = Some(format!("Copied {}", viewkit::plural(n, "component")));
        }
    }

    fn paste_components(&mut self) {
        let d = &mut self.docs[self.active];
        if let Some(clip) = self.clipboard.as_mut()
            && d.paste_clipboard(clip, None)
        {
            let n = clip.components.len();
            d.canvas.info = Some(format!("Pasted {}", viewkit::plural(n, "component")));
        }
    }

    /// An empty model in a new tab (auto-opens the Component Library so building can start immediately).
    fn new_tab(&mut self) {
        self.inspector = ribbon::InspectorPage::Library;
        self.lib_open = true;
        let cur = &mut self.docs[self.active];
        if cur.pristine() && cur.project == Project::default() {
            cur.set_workflow(ribbon::Workflow::Analysis);
            cur.set_workspace(ribbon::Workspace::Model);
            self.home = false;
            return;
        }
        let mut d = Doc::new(Project::default(), None);
        d.fresh = true;
        d.messages.push((false, "New model".into()));
        self.add_doc(d, false);
    }

    fn open_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("OpenMultiPhysics model", &["json", "ompr", "vtkhdf", "h5", "hdf5"])
            .add_filter("Model with results (HDF5)", &["ompr", "vtkhdf", "h5", "hdf5"])
            .pick_file()
        {
            self.open_path(path);
        }
    }

    pub(super) fn import_robot_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Import Robot (MJCF / URDF / UsdPhysics)")
            .add_filter(
                "Robot models (MJCF, URDF, UsdPhysics)",
                &["xml", "mjcf", "urdf", "usd", "usda", "usdc", "usdz"],
            )
            .pick_file()
        {
            let default_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported Robot").to_string();
            self.robot_import = Some(RobotImportDialog {
                path,
                controller: omp::robotics::RobotControllerKind::None,
                add_contact_sensors: true,
                model_name: default_name,
            });
        }
    }

    fn robot_import_modal(&mut self, ctx: &egui::Context) {
        let Some(mut dlg) = self.robot_import.take() else { return };
        let confirm = detach::Confirm {
            title: "Import robot model",
            primary: "Import robot",
            primary_destructive: false,
            secondary: None,
            secondary_destructive: false,
            enter_primary: true,
        };
        let answer = detach::confirm(ctx, "robot_import_modal", &confirm, |ui| {
            let fname = dlg.path.file_name().and_then(|s| s.to_str()).unwrap_or("robot");
            let ext = dlg.path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            let fmt_lbl = match ext.as_str() {
                "urdf" => "URDF",
                "usda" | "usd" | "usdc" | "usdz" => "UsdPhysics",
                "mjcf" => "MJCF",
                "xml" => "MJCF / URDF XML",
                _ => "Auto-detect",
            };
            ui.label(RichText::new(format!("File: {fname} ({fmt_lbl})")).small().weak());
            ui.add_space(theme::SP_SM);

            egui::Grid::new("robot_import_grid").num_columns(2).spacing([10.0, 8.0]).show(ui, |ui| {
                ui.label("Model name");
                ui.add(
                    egui::TextEdit::singleline(&mut dlg.model_name)
                        .hint_text("Leave blank to use file name")
                        .desired_width(260.0),
                );
                ui.end_row();

                ui.label("Controller scaffold");
                egui::ComboBox::from_id_salt("robot_ctrl_kind")
                    .selected_text(match dlg.controller {
                        omp::robotics::RobotControllerKind::None => "None (mechanism only)",
                        omp::robotics::RobotControllerKind::Ik => "Inverse Kinematics (ctl_ik + servos)",
                        omp::robotics::RobotControllerKind::Onnx => "ONNX Policy Placeholder (ctl_onnx)",
                    })
                    .width(260.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut dlg.controller,
                            omp::robotics::RobotControllerKind::None,
                            "None (mechanism only)",
                        )
                        .on_hover_text("Import bodies, joints, actuators, and tendons without adding a control loop");
                        ui.selectable_value(
                            &mut dlg.controller,
                            omp::robotics::RobotControllerKind::Ik,
                            "Inverse Kinematics (ctl_ik + servos)",
                        )
                        .on_hover_text("Auto-wire a serial-chain IK solver and joint velocity servos (up to 8 DOF)");
                        ui.selectable_value(
                            &mut dlg.controller,
                            omp::robotics::RobotControllerKind::Onnx,
                            "ONNX Policy Placeholder (ctl_onnx)",
                        )
                        .on_hover_text(
                            "Auto-wire joint sensors and a placeholder MLP policy block driving joint actuators",
                        );
                    });
                ui.end_row();
            });

            ui.add_space(theme::SP_XS);
            ui.checkbox(&mut dlg.add_contact_sensors, "Attach contact sensors to leaf links (end-effectors / feet)")
                .on_hover_text(
                    "Enables collision on discovered end-effector/foot rigid bodies and wires sensor_contact blocks",
                );
        });
        let action = answer.map(|a| a == detach::ConfirmChoice::Primary);

        match action {
            Some(true) => {
                let model_name = {
                    let t = dlg.model_name.trim();
                    (!t.is_empty()).then(|| t.to_string())
                };
                let opts = omp::robotics::RobotImportOptions {
                    controller: dlg.controller,
                    add_contact_sensors: dlg.add_contact_sensors,
                    model_name,
                };
                let path_for_thread = dlg.path.clone();
                let import_res = std::thread::Builder::new()
                    .name("omp-robot-import".into())
                    .stack_size(16 * 1024 * 1024)
                    .spawn(move || {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            omp::robotics::import_robot_from_path(&path_for_thread, &opts)
                        }))
                        .unwrap_or_else(|payload| {
                            let msg = payload
                                .downcast_ref::<&str>()
                                .copied()
                                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                                .unwrap_or("unexpected internal panic");
                            Err(format!("internal error during robot import: {msg}"))
                        })
                    })
                    .map_err(|e| format!("failed to spawn robot import worker: {e}"))
                    .and_then(|h| h.join().map_err(|_| "robot import worker terminated unexpectedly".to_string()))
                    .and_then(|inner| inner);
                match import_res {
                    Ok((p, rep)) => {
                        let mut d = Doc::new(p, None);
                        d.messages.push((
                            false,
                            format!(
                                "Imported {} [{}]: {} bodies, {} joints, {} motors, {}",
                                dlg.path.display(),
                                rep.format,
                                rep.bodies,
                                rep.joints,
                                rep.motors,
                                viewkit::plural(rep.contact_sensors.len(), "contact sensor")
                            ),
                        ));
                        for note in rep.notes {
                            d.messages.push((false, note));
                        }
                        self.add_doc(d, true);
                    }
                    Err(e) => {
                        let file = dlg.path.file_name().unwrap_or(dlg.path.as_os_str()).to_string_lossy();
                        self.fail(format!("Could not import {file}: {e}"));
                        self.open_msgs(BottomTab::Messages);
                    }
                }
            }
            Some(false) => {}
            None => self.robot_import = Some(dlg),
        }
    }

    /// Opens a model file in a new tab (or shows the tab it is already open in).
    fn open_path(&mut self, path: PathBuf) {
        if let Some(i) = self.docs.iter().position(|d| d.path.as_ref() == Some(&path)) {
            self.activate(i);
            return;
        }
        match run::load_file_full(&path) {
            Ok((p, results, opt_res, mc_res)) => {
                let mut d = Doc::loaded(p, Some(path.clone()));
                let has_res = !results.is_empty();
                let has_opt_mc = opt_res.is_some() || mc_res.is_some();
                if has_res {
                    d.set_loaded_results(results);
                }
                if has_opt_mc {
                    d.set_loaded_opt_mc(opt_res, mc_res);
                    if !has_res {
                        d.rview.tab = results::RTab::DesignSpace;
                    }
                }
                if has_res || has_opt_mc {
                    d.view = View::Results;
                }
                self.add_doc(d, true);
                self.add_recent(&path);
            }
            Err(e) => {
                let file = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy();
                self.fail(format!("Could not open {file}: {e}"));
            }
        }
    }

    fn open_example(&mut self, i: usize) {
        let demos = omp::demos::demos();
        if let Some(d) = demos.get(i) {
            self.open_library_model((d.build)());
        }
    }

    /// Opens a model of the built-in libraries (no file of its own) in a new tab.
    fn open_library_model(&mut self, p: Project) {
        let mut doc = Doc::loaded(p, None);
        doc.fresh = false;
        self.add_doc(doc, true);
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

    /// Reports a failure in the message log and in the banner above every page.
    fn fail(&mut self, text: String) {
        self.docs[self.active].messages.push((true, text.clone()));
        self.alert = Some(text);
    }

    /// The banner of the last failure.
    fn alert_banner(&mut self, ui: &mut egui::Ui) {
        let Some(text) = &self.alert else { return };
        let dark = ui.visuals().dark_mode;
        let (mut dismiss, mut show_log) = (false, false);
        egui::Panel::top("error_banner")
            .frame(egui::Frame::new().fill(theme::error_bg(dark)).inner_margin(egui::Margin::symmetric(10, 4)))
            .show(ui, |ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    dismiss = viewkit::row_action(ui, ic::CLOSE, "Dismiss").clicked();
                    show_log = ui.button("Show log").clicked();
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        icons::show(ui, ic::ERROR, 14.0, theme::error(dark));
                        ui.add(egui::Label::new(text.as_str()).truncate()).on_hover_text(text.as_str());
                    });
                });
            });
        if show_log {
            self.home = false;
            self.open_msgs(BottomTab::Messages);
        }
        if dismiss || show_log {
            self.alert = None;
        }
    }

    /// Asks first when closing would lose changes, results or a run.
    fn request_close_tab(&mut self, i: usize) {
        if i >= self.docs.len() {
            return;
        }
        if self.docs[i].has_unsaved_work() {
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

    /// Saves tab `i`, returning its [`doc::SaveOutcome`].
    fn save_doc(&mut self, i: usize, as_new: bool, with_results: bool) -> doc::SaveOutcome {
        let out = self.docs[i].save(as_new, with_results);
        if let doc::SaveOutcome::Saved(ref p) = out {
            self.add_recent(p);
        }
        out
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
    /// without a file (the first-save dialog resumes here) or an in-flight async `.ompr` save;
    /// stops when a save does not succeed.
    fn save_all_and_quit(&mut self, ctx: &egui::Context) {
        self.pending = None;
        // the partial results of a run in progress cannot be stored: do not wait for them
        while let Some(i) =
            self.docs.iter().position(|d| d.dirty() || (d.results_unsaved() && d.has_saveable_results()))
        {
            if self.docs[i].saving() {
                self.pending_after_save = Some((self.docs[i].id, AfterSave::Quit));
                return;
            }
            if self.docs[i].path.is_none() {
                self.activate(i);
                self.pending = Some(Pending::SaveChoice(self.docs[i].id, AfterSave::Quit));
                return;
            }
            let with_results = self.docs[i].results_unsaved() && self.docs[i].has_saveable_results();
            match self.save_doc(i, false, with_results) {
                doc::SaveOutcome::Saved(_) => {}
                doc::SaveOutcome::StartedAsync => {
                    self.pending_after_save = Some((self.docs[i].id, AfterSave::Quit));
                    return;
                }
                doc::SaveOutcome::CancelledOrFailed => return,
            }
        }
        self.allow_close = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    /// The first-save dialog. Neither choice is a default: the user has to click one.
    fn save_choice_dialog(ctx: &egui::Context, d: &Doc) -> Option<Option<bool>> {
        let has_res = d.has_saveable_results();
        let why = if d.running() {
            "Results can be stored once the run has finished."
        } else if d.results.is_empty()
            && d.opt_results.is_empty()
            && d.mc_results.is_empty()
            && d.opt_result.is_none()
            && d.mc_result.is_none()
        {
            "There are no results to store yet."
        } else {
            "The results belong to another model and cannot be stored."
        };
        let confirm = detach::Confirm {
            title: "Save model",
            primary: if has_res { "Save with results" } else { "Save model" },
            primary_destructive: false,
            secondary: has_res.then_some("Model only"),
            secondary_destructive: false,
            enter_primary: false,
        };
        let answer = detach::confirm(ctx, "save_choice", &confirm, |ui| {
            ui.label(format!("Choose what to store in the file of '{}'.", d.title()));
            ui.add_space(theme::SP_SM);
            let note = if has_res {
                "With results: the model and its simulation results in one compressed file (.ompr).\n\
                 Model only: the model as JSON (.omp.json)."
            } else {
                why
            };
            ui.label(RichText::new(note).small().weak());
        });
        answer.map(|a| match a {
            detach::ConfirmChoice::Primary => Some(has_res),
            detach::ConfirmChoice::Secondary => Some(false),
            detach::ConfirmChoice::Cancel => None,
        })
    }

    /// Launches `kind` on `cases` for `docs[doc_idx]`, opening Diagnostics only if validation
    /// blocks starting the run.
    fn launch_run_cases(&mut self, doc_idx: usize, kind: doc::RunKind, cases: Vec<usize>) {
        let err_tab = {
            let d = &mut self.docs[doc_idx];
            match kind {
                doc::RunKind::Regular => d.start_run_cases(cases),
                doc::RunKind::Optimization => d.start_optimization_cases(cases),
                doc::RunKind::Doe => d.start_doe_cases(cases),
                doc::RunKind::MonteCarlo => d.start_monte_carlo_cases(cases),
                doc::RunKind::Inverse => d.start_inverse(),
            }
        };
        if let Some(b) = err_tab {
            self.open_msgs(b);
        }
    }

    /// Evaluation count multiplier for pre-run resource estimation across run kinds.
    fn eval_multiplier(project: &Project, kind: doc::RunKind) -> usize {
        match kind {
            doc::RunKind::Regular => 1,
            doc::RunKind::Optimization => project
                .opt
                .as_ref()
                .map(|o| {
                    let base = o.settings.max_evals.max(1);
                    if o.settings.rdo_sigma_weight > 0.0 {
                        base.saturating_mul(o.settings.rdo_samples.max(1))
                    } else {
                        base
                    }
                })
                .unwrap_or(1),
            doc::RunKind::Doe => project.opt.as_ref().map(|o| o.settings.doe_samples.max(1)).unwrap_or(1),
            doc::RunKind::MonteCarlo => project
                .mc
                .as_ref()
                .map(|m| {
                    if m.settings.use_surrogate {
                        m.settings.surrogate_train_samples.max(1)
                    } else {
                        m.settings.n_samples.max(1)
                    }
                })
                .unwrap_or(1),
            doc::RunKind::Inverse => project.inverse.as_ref().map(|i| i.settings.max_evals.max(1)).unwrap_or(1),
        }
    }

    /// Checks system capability via `omp::preflight::assess_run` before launching `cases`.
    /// Launches immediately if validation errors will already block the run or if severity is `Ok`;
    /// otherwise opens the `ResourceWarning` confirmation modal.
    fn proceed_or_warn_resources(&mut self, doc_idx: usize, kind: doc::RunKind, cases: Vec<usize>) {
        let Some((doc_id, blocked, assessment)) = self.docs.get(doc_idx).map(|d| {
            let blocked = cases.is_empty() || omp::subassembly::validate(&d.project).iter().any(|i| i.error);
            let assessment = if blocked {
                None
            } else {
                let mult = Self::eval_multiplier(&d.project, kind);
                Some(omp::preflight::assess_run(&d.project, &cases, mult))
            };
            (d.id, blocked, assessment)
        }) else {
            return;
        };
        if blocked || !omp::exec::hardware_settings().preflight_warnings {
            self.launch_run_cases(doc_idx, kind, cases);
            return;
        }
        let Some(assessment) = assessment else {
            self.launch_run_cases(doc_idx, kind, cases);
            return;
        };
        if matches!(assessment.severity, omp::preflight::PreflightSeverity::Ok) {
            self.launch_run_cases(doc_idx, kind, cases);
        } else {
            self.pending = Some(Pending::ResourceWarning { doc_id, kind, cases, assessment });
        }
    }

    /// Unified entry point for Regular, Optimization, DOE, and Monte Carlo runs.
    /// Runs preflight capability check when no active case already has an unmodified result;
    /// otherwise opens the case-aware overwrite warning modal first.
    pub(super) fn request_run(&mut self, kind: doc::RunKind) {
        let idx = self.active;
        if self.docs[idx].running() || self.docs[idx].rt_running() {
            return;
        }
        let plan = self.docs[idx].plan_run(kind);
        if plan.up_to_date.is_empty() {
            self.proceed_or_warn_resources(idx, kind, plan.active_cases);
        } else {
            self.pending = Some(Pending::Rerun { doc_id: self.docs[idx].id, kind });
        }
    }

    /// The Run button / F5: asks first when any active case already has up-to-date results.
    fn run_clicked(&mut self) {
        self.request_run(doc::RunKind::Regular);
    }

    /// Launches the active document's inverse analysis problem.
    fn run_inverse_clicked(&mut self) {
        let err_tab = self.docs[self.active].start_inverse();
        if let Some(b) = err_tab {
            self.open_msgs(b);
        }
    }

    /// Launches whichever study mode is currently selected on the active document's Run button.
    fn run_selected(&mut self, ctx: &egui::Context) {
        match self.docs[self.active].effective_run_mode() {
            doc::RunMode::Study => self.request_run(doc::RunKind::Regular),
            doc::RunMode::Live => self.realtime_clicked(ctx),
            doc::RunMode::Optimization => self.request_run(doc::RunKind::Optimization),
            doc::RunMode::Doe => self.request_run(doc::RunKind::Doe),
            doc::RunMode::MonteCarlo => self.request_run(doc::RunKind::MonteCarlo),
            doc::RunMode::Inverse => self.run_inverse_clicked(),
        }
    }

    /// The Real-Time button: assesses model suitability and either launches immediately,
    /// warns on Moderate/High complexity, or explains why real-time mode is unsupported.
    pub(super) fn realtime_clicked(&mut self, ctx: &egui::Context) {
        let d = &mut self.docs[self.active];
        if d.running() || d.rt_running() {
            return;
        }
        d.issues = omp::subassembly::validate(&d.project);
        let errors: Vec<String> = d.issues.iter().filter(|i| i.error).map(|i| i.text(&d.project)).collect();
        if !errors.is_empty() {
            d.messages.push((
                true,
                format!(
                    "cannot start live mode: {} in the model — see Model check",
                    viewkit::plural(errors.len(), "error")
                ),
            ));
            for e in errors {
                d.messages.push((true, format!("  • {e}")));
            }
            self.open_msgs(BottomTab::Checks);
            return;
        }
        let assessment = omp::realtime::assess_realtime(&d.project, d.active_case());
        match assessment.risk {
            omp::realtime::RtRisk::Unsupported => {
                let mut msg = assessment.summary.clone();
                for w in &assessment.warnings {
                    msg.push_str(&format!("\n\n• {}: {}", w.title, w.detail));
                }
                self.pending = Some(Pending::RealtimeUnsupported(msg));
            }
            omp::realtime::RtRisk::Moderate | omp::realtime::RtRisk::High => {
                let id = d.id;
                self.pending = Some(Pending::RealtimeWarning(id, assessment));
            }
            omp::realtime::RtRisk::Low => {
                d.start_realtime(ctx, assessment);
            }
        }
    }

    /// Shows the persistent bottom Diagnostics & Console drawer on `tab` without disturbing Properties.
    pub(super) fn open_msgs(&mut self, tab: BottomTab) {
        self.bottom = tab;
        self.msgs_open = true;
        if matches!(tab, BottomTab::Messages | BottomTab::AllModels) {
            self.unseen_err_msgs = 0;
        }
    }

    /// Global & workspace keyboard shortcuts.
    fn handle_keys(&mut self, ctx: &egui::Context) {
        use egui::{Key, KeyboardShortcut as K, Modifiers as M};
        if self.pending.is_some() || self.robot_import.is_some() {
            return;
        }
        // Cmd/Ctrl+K toggles the Command Palette & Quick Insert modal
        if ctx.input_mut(|i| i.consume_shortcut(&K::new(M::COMMAND, Key::K))) {
            self.cmd_palette_open = !self.cmd_palette_open;
            if self.cmd_palette_open {
                self.cmd_palette_query.clear();
                self.cmd_palette_idx = 0;
            }
            return;
        }
        if self.cmd_palette_open {
            return;
        }

        let kb_busy = ctx.egui_wants_keyboard_input();
        let (new, close, open, next, prev, save_as, save) = ctx.input_mut(|i| {
            (
                i.consume_shortcut(&K::new(M::COMMAND, Key::N)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::W)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::O)),
                i.consume_key(M::CTRL, Key::Tab),
                i.consume_key(M::CTRL | M::SHIFT, Key::Tab),
                // Check Cmd+Shift+S BEFORE Cmd+S so Save As is never swallowed by Save
                i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::S)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::S)),
            )
        });
        // Esc precedence: Palette -> Dialog -> Manual -> Home -> active tool (sheets close themselves)
        if !kb_busy && ctx.input(|i| i.key_pressed(Key::Escape)) {
            if self.doc_kind.is_some() {
                ctx.input_mut(|i| i.consume_key(M::NONE, Key::Escape));
                self.doc_kind = None;
                return;
            }
            if self.sheet == ribbon::ActiveSheet::Manual {
                ctx.input_mut(|i| i.consume_key(M::NONE, Key::Escape));
                self.close_active_sheet(ctx);
                return;
            }
            if self.home && !detach::blocks_shortcuts(ctx) {
                ctx.input_mut(|i| i.consume_key(M::NONE, Key::Escape));
                self.home = false;
                return;
            }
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
        if save_as {
            self.save_active(true, false);
        } else if save {
            self.save_active(false, false);
        }

        // Model-specific shortcuts are disabled on Home or while typing in a text field
        if self.home || kb_busy {
            return;
        }
        let run = ctx.input_mut(|i| i.consume_key(M::NONE, Key::F5));
        if run {
            self.run_selected(ctx);
        }
        // Workspace switching: Cmd/Ctrl+1..6 follow the visible ribbon tabs of the active workflow
        let (w1, w2, w3, w4, w5, w6) = ctx.input_mut(|i| {
            (
                i.consume_shortcut(&K::new(M::COMMAND, Key::Num1)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::Num2)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::Num3)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::Num4)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::Num5)),
                i.consume_shortcut(&K::new(M::COMMAND, Key::Num6)),
            )
        });
        let tab_idx = if w1 {
            Some(0)
        } else if w2 {
            Some(1)
        } else if w3 {
            Some(2)
        } else if w4 {
            Some(3)
        } else if w5 {
            Some(4)
        } else if w6 {
            Some(5)
        } else {
            None
        };
        let ws_target = tab_idx.and_then(|idx| {
            let d = &self.docs[self.active];
            ribbon::visible_workspaces(d).get(idx).copied()
        });
        if let Some(ws) = ws_target {
            self.close_active_sheet(ctx);
            let d = &mut self.docs[self.active];
            if d.workspace == ribbon::Workspace::Geometry
                && ws != ribbon::Workspace::Geometry
                && cad_workspace::leave_geometry(d, self.render_state.as_ref())
            {
                d.touch();
                d.commit();
            }
            d.set_workspace(ws);
        }

        // Undo / redo (text fields and the embedded SolidCraft CAD editor keep their own undo history)
        let cad_owns_undo = self.docs[self.active].cad_owns_undo();
        if !self.docs[self.active].geom_editor.interacting && !cad_owns_undo {
            let (r1, r2, u) = ctx.input_mut(|i| {
                (
                    i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::Z)),
                    i.consume_shortcut(&K::new(M::COMMAND, Key::Y)),
                    i.consume_shortcut(&K::new(M::COMMAND, Key::Z)),
                )
            });
            let d = &mut self.docs[self.active];
            if r1 || r2 {
                d.redo_last();
            } else if u {
                d.undo_last();
            }
        }

        // Model Map canvas shortcuts (F = Fit, Cmd+C = Copy, Cmd+V = Paste, Cmd+D = Duplicate, Cmd+G = Group, Cmd+A = Select All)
        if self.docs[self.active].view == View::Map
            && self.docs[self.active].workspace == ribbon::Workspace::Model
            && !detach::blocks_shortcuts(ctx)
            && self.doc_kind.is_none()
            && !self.docs[self.active].geom_editor.interacting
            && !egui::Popup::is_any_open(ctx)
        {
            let has_sel = self.docs[self.active].canvas.has_component_selection();
            let has_clip = self.clipboard.is_some();
            let (fit, copy, paste, dup, grp, sel_all) = ctx.input_mut(|i| {
                let fit = i.consume_key(M::NONE, Key::F);
                let mut copy = has_sel && i.consume_shortcut(&K::new(M::COMMAND, Key::C));
                let mut paste = has_clip && i.consume_shortcut(&K::new(M::COMMAND, Key::V));
                let dup = i.consume_shortcut(&K::new(M::COMMAND, Key::D));
                let grp = i.consume_shortcut(&K::new(M::COMMAND, Key::G));
                let sel_all = i.consume_shortcut(&K::new(M::COMMAND, Key::A));
                if has_sel || has_clip {
                    i.events.retain(|e| match e {
                        egui::Event::Copy if has_sel => {
                            copy = true;
                            false
                        }
                        egui::Event::Paste(_) if has_clip => {
                            paste = true;
                            false
                        }
                        _ => true,
                    });
                }
                (fit, copy, paste, dup, grp, sel_all)
            });
            if fit {
                self.docs[self.active].canvas.fit_request = true;
            }
            if copy {
                self.copy_components();
            }
            if paste {
                self.paste_components();
            }
            if dup {
                self.docs[self.active].duplicate_selected();
            }
            let d = &mut self.docs[self.active];
            if grp && d.canvas.group_selected(&mut d.project) {
                d.touch();
            }
            if sel_all {
                d.canvas.select_all(&d.project);
            }
        }
    }

    /// Dialogs for a pending action: unsaved changes on closing a tab / quitting, the first
    /// save of a model, re-run of an already calculated model, and real-time pre-launch warnings.
    fn confirm_dialog(&mut self, ctx: &egui::Context) {
        let Some(a) = self.pending.take() else { return };
        match a {
            Pending::CloseTab(id) => {
                let Some(i) = self.docs.iter().position(|d| d.id == id) else {
                    return;
                };
                let d = &self.docs[i];
                let title = d.title();
                let changed = d.dirty();
                let results = d.results_unsaved();
                let running = d.running() || d.rt_running();
                let can_save = changed || results;
                let confirm = detach::Confirm {
                    title: "Close tab",
                    primary: if can_save { "Save" } else { "Stop and close" },
                    primary_destructive: !can_save,
                    secondary: can_save.then_some("Don't save"),
                    secondary_destructive: true,
                    enter_primary: can_save,
                };
                let answer = detach::confirm(ctx, ("close_tab", id), &confirm, |ui| {
                    if changed {
                        ui.label(format!("'{title}' has unsaved changes."));
                    }
                    if results {
                        ui.label(format!("The results of '{title}' have not been saved."));
                    }
                    if running {
                        ui.label(format!("A run of '{title}' is in progress. Closing the tab stops it."));
                    }
                });
                match answer {
                    Some(detach::ConfirmChoice::Primary) if can_save => {
                        if self.docs[i].path.is_none() {
                            self.pending = Some(Pending::SaveChoice(id, AfterSave::CloseTab));
                        } else {
                            let with_results = results && self.docs[i].has_saveable_results();
                            match self.save_doc(i, false, with_results) {
                                doc::SaveOutcome::Saved(_) => self.close_doc(i),
                                doc::SaveOutcome::StartedAsync => {
                                    self.pending_after_save = Some((id, AfterSave::CloseTab))
                                }
                                doc::SaveOutcome::CancelledOrFailed => {}
                            }
                        }
                    }
                    Some(detach::ConfirmChoice::Primary | detach::ConfirmChoice::Secondary) => self.close_doc(i),
                    Some(detach::ConfirmChoice::Cancel) => {}
                    None => self.pending = Some(Pending::CloseTab(id)),
                }
            }
            Pending::Quit => {
                let named = |keep: fn(&Doc) -> bool| -> String {
                    let names: Vec<String> =
                        self.docs.iter().filter(|d| keep(d)).map(|d| format!("'{}'", d.title())).collect();
                    names.join(", ")
                };
                let changed = named(|d| d.dirty());
                let results = named(|d| d.results_unsaved());
                let running = named(|d| d.running() || d.rt_running());
                let can_save = !changed.is_empty() || !results.is_empty();
                let confirm = detach::Confirm {
                    title: "Quit",
                    primary: if can_save { "Save all" } else { "Stop and quit" },
                    primary_destructive: !can_save,
                    secondary: can_save.then_some("Don't save"),
                    secondary_destructive: true,
                    enter_primary: can_save,
                };
                let answer = detach::confirm(ctx, "quit_confirm", &confirm, |ui| {
                    if !changed.is_empty() {
                        ui.label(format!("Unsaved changes: {changed}"));
                    }
                    if !results.is_empty() {
                        ui.label(format!("Unsaved results: {results}"));
                    }
                    if !running.is_empty() {
                        ui.label(format!("Runs in progress, which quitting stops: {running}"));
                    }
                });
                match answer {
                    Some(detach::ConfirmChoice::Primary) if can_save => self.save_all_and_quit(ctx),
                    Some(detach::ConfirmChoice::Primary | detach::ConfirmChoice::Secondary) => {
                        self.allow_close = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    Some(detach::ConfirmChoice::Cancel) => {}
                    None => self.pending = Some(Pending::Quit),
                }
            }
            Pending::SaveChoice(id, then) => {
                let Some(i) = self.docs.iter().position(|d| d.id == id) else {
                    return;
                };
                let Some(choice) = Self::save_choice_dialog(ctx, &self.docs[i]) else {
                    self.pending = Some(Pending::SaveChoice(id, then));
                    return;
                };
                let Some(with_results) = choice else { return };
                match self.save_doc(i, true, with_results) {
                    doc::SaveOutcome::Saved(_) => match then {
                        AfterSave::Nothing => {}
                        AfterSave::CloseTab => self.close_doc(i),
                        AfterSave::Quit => self.save_all_and_quit(ctx),
                    },
                    doc::SaveOutcome::StartedAsync => {
                        if !matches!(then, AfterSave::Nothing) {
                            self.pending_after_save = Some((id, then));
                        }
                    }
                    doc::SaveOutcome::CancelledOrFailed => {}
                }
            }
            Pending::Rerun { doc_id, kind } => {
                let Some(i) = self.docs.iter().position(|d| d.id == doc_id) else {
                    return;
                };
                let plan = self.docs[i].plan_run(kind);
                if plan.up_to_date.is_empty() {
                    return;
                }
                #[derive(Clone, Copy)]
                enum RerunChoice {
                    RunPendingOnly,
                    RerunAllActive,
                    OpenRunSetup,
                    Cancel,
                }
                let rerun_title = format!("Overwrite existing {} results?", kind.label());
                let all = format!("Re-run all active ({})", plan.active_cases.len());
                let only_new = format!("Run new or modified ({})", plan.pending.len());
                let has_pending = !plan.pending.is_empty();
                let confirm = detach::Confirm {
                    title: &rerun_title,
                    primary: if has_pending { &only_new } else { &all },
                    primary_destructive: !has_pending,
                    secondary: has_pending.then_some(all.as_str()),
                    secondary_destructive: true,
                    enter_primary: has_pending,
                };
                let mut open_setup = false;
                let answer = detach::confirm(ctx, "rerun_cases_confirm", &confirm, |ui| {
                    let dark = ui.visuals().dark_mode;
                    let up_names: Vec<&str> = plan.up_to_date.iter().map(|(_, n)| n.as_str()).collect();
                    let pend_names: Vec<&str> = plan.pending.iter().map(|(_, n)| n.as_str()).collect();
                    ui.label(format!(
                        "{} already up to date for the current settings ({} results):",
                        viewkit::plural_with(plan.up_to_date.len(), "active case is", "active cases are"),
                        kind.label()
                    ));
                    ui.add_space(4.0);
                    egui::Frame::new()
                        .fill(ui.visuals().faint_bg_color)
                        .corner_radius(theme::R_SM)
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical().max_height(110.0).id_salt("rerun_case_lists").show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Already up to date:").strong().color(theme::success(dark)));
                                    ui.label(up_names.join(", "));
                                });
                                if !pend_names.is_empty() {
                                    ui.add_space(3.0);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("New or modified:").strong());
                                        ui.label(pend_names.join(", "));
                                    });
                                }
                            });
                        });
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Cases switched off in Run setup or Case setup keep their results.").small().weak(),
                    );
                    open_setup = ui.link("Open Run setup").clicked();
                });
                let choice = if open_setup {
                    Some(RerunChoice::OpenRunSetup)
                } else {
                    answer.map(|a| match a {
                        detach::ConfirmChoice::Primary if has_pending => RerunChoice::RunPendingOnly,
                        detach::ConfirmChoice::Primary | detach::ConfirmChoice::Secondary => {
                            RerunChoice::RerunAllActive
                        }
                        detach::ConfirmChoice::Cancel => RerunChoice::Cancel,
                    })
                };

                match choice {
                    Some(RerunChoice::RunPendingOnly) => {
                        self.activate(i);
                        let cases: Vec<usize> = plan.pending.into_iter().map(|(ci, _)| ci).collect();
                        self.proceed_or_warn_resources(i, kind, cases);
                    }
                    Some(RerunChoice::RerunAllActive) => {
                        self.activate(i);
                        self.proceed_or_warn_resources(i, kind, plan.active_cases);
                    }
                    Some(RerunChoice::OpenRunSetup) => {
                        self.activate(i);
                        self.docs[i].view = View::RunSetup;
                    }
                    Some(RerunChoice::Cancel) => {}
                    None => self.pending = Some(Pending::Rerun { doc_id, kind }),
                }
            }
            Pending::ResourceWarning { doc_id, kind, cases, assessment } => {
                let Some(i) = self.docs.iter().position(|d| d.id == doc_id) else {
                    return;
                };
                #[derive(Clone, Copy)]
                enum ResourceChoice {
                    RunAnyway,
                    OpenRunSetup,
                    Cancel,
                }
                let is_high_hdr = matches!(assessment.severity, omp::preflight::PreflightSeverity::HighRisk);
                let res_title = if is_high_hdr { "High system resource demand" } else { "System performance warning" };
                let confirm = detach::Confirm {
                    title: res_title,
                    primary: "Run anyway",
                    primary_destructive: is_high_hdr,
                    secondary: Some("Open Run setup"),
                    secondary_destructive: false,
                    enter_primary: false,
                };
                let answer = detach::confirm(ctx, "preflight_resource_warning", &confirm, |ui| {
                    let dark = ui.visuals().dark_mode;
                    let is_high = is_high_hdr;
                    let col = if is_high { theme::error(dark) } else { theme::warn(dark) };
                    if !assessment.summary.is_empty() {
                        ui.label(&assessment.summary);
                        ui.add_space(6.0);
                    }

                    // Hardware vs. estimated footprint comparison table
                    egui::Frame::new()
                        .fill(ui.visuals().faint_bg_color)
                        .corner_radius(theme::R_SM)
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            egui::Grid::new("preflight_hw_est_grid")
                                .num_columns(2)
                                .spacing([14.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label(RichText::new("Detected system").strong());
                                    ui.label("");
                                    ui.end_row();

                                    ui.label(RichText::new("System memory").small().weak());
                                    ui.label(
                                        RichText::new(format!(
                                            "{} total · {} available",
                                            omp::preflight::format_bytes(assessment.host.total_ram_bytes),
                                            omp::preflight::format_bytes(assessment.host.available_ram_bytes),
                                        ))
                                        .small(),
                                    );
                                    ui.end_row();

                                    ui.label(RichText::new("CPU threads").small().weak());
                                    ui.label(RichText::new(viewkit::plural(assessment.host.logical_cpus, "logical thread")).small());
                                    ui.end_row();

                                    if assessment.host.gpu_name.is_some() || assessment.host.gpu_vram_bytes.is_some() {
                                        let gpu_text = match (&assessment.host.gpu_name, assessment.host.gpu_vram_bytes) {
                                            (Some(name), Some(vram)) => {
                                                format!("{name} ({})", hardware_prefs::gpu_memory_text(vram))
                                            }
                                            (Some(name), None) => name.clone(),
                                            (None, Some(vram)) => {
                                                hardware_prefs::gpu_memory_text(vram)
                                            }
                                            (None, None) => String::new(),
                                        };
                                        ui.label(RichText::new("GPU").small().weak());
                                        ui.label(RichText::new(gpu_text).small());
                                        ui.end_row();
                                    }

                                    ui.label(RichText::new(format!("Estimated {} footprint ({})", kind.label(), viewkit::plural(cases.len(), "case"))).strong());
                                    ui.label("");
                                    ui.end_row();

                                    let ram_over = assessment.estimate.peak_ram_bytes > assessment.host.available_ram_bytes;
                                    ui.label(RichText::new("Estimated peak RAM").small().weak());
                                    let ram_txt = omp::preflight::format_bytes(assessment.estimate.peak_ram_bytes);
                                    let ram_rt = if ram_over || is_high {
                                        RichText::new(ram_txt).small().strong().color(col)
                                    } else {
                                        RichText::new(ram_txt).small().strong()
                                    };
                                    ui.label(ram_rt);
                                    ui.end_row();

                                    if assessment.estimate.gpu_vram_bytes > 0 {
                                        ui.label(RichText::new("Estimated GPU VRAM").small().weak());
                                        ui.label(
                                            RichText::new(omp::preflight::format_bytes(assessment.estimate.gpu_vram_bytes))
                                                .small()
                                                .strong(),
                                        );
                                        ui.end_row();
                                    }

                                    if assessment.estimate.recommended_threads > 0 {
                                        ui.label(RichText::new("Recommended threads").small().weak());
                                        ui.label(RichText::new(format!("{}", assessment.estimate.recommended_threads)).small());
                                        ui.end_row();
                                    }

                                    if let Some(secs) = assessment.estimate.estimated_wall_secs {
                                        ui.label(RichText::new("Estimated runtime").small().weak());
                                        ui.label(RichText::new(format_duration_secs(secs)).small());
                                        ui.end_row();
                                    }

                                    if !assessment.estimate.primary_driver.is_empty() {
                                        ui.label(RichText::new("Primary driver").small().weak());
                                        ui.label(RichText::new(&assessment.estimate.primary_driver).small());
                                        ui.end_row();
                                    }
                                });
                        });

                    if !assessment.warnings.is_empty() {
                        ui.add_space(8.0);
                        egui::ScrollArea::vertical()
                            .id_salt("preflight_warnings_scroll")
                            .max_height(210.0)
                            .show(ui, |ui| {
                                for w in &assessment.warnings {
                                    let wc = match w.severity {
                                        omp::preflight::PreflightSeverity::HighRisk => theme::error(dark),
                                        omp::preflight::PreflightSeverity::Caution => theme::warn(dark),
                                        omp::preflight::PreflightSeverity::Ok => ui.visuals().text_color(),
                                    };
                                    egui::Frame::group(ui.style()).show(ui, |ui| {
                                        ui.label(RichText::new(&w.title).color(wc).strong());
                                        if !w.detail.is_empty() {
                                            ui.label(RichText::new(&w.detail).small());
                                        }
                                        if !w.mitigation.is_empty() {
                                            ui.label(RichText::new(format!("Mitigation: {}", w.mitigation)).small().weak());
                                        }
                                    });
                                    ui.add_space(4.0);
                                }
                            });
                    }

                    ui.add_space(6.0);
                    let banner_bg = if is_high { theme::error_bg(dark) } else { theme::warn_bg(dark) };
                    egui::Frame::new()
                        .fill(banner_bg)
                        .stroke(egui::Stroke::new(1.0, col))
                        .corner_radius(theme::R_SM)
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(
                                    "Proceeding may cause the application or system to slow down, become unresponsive, lock up, or crash if system memory is exhausted.",
                                )
                                .small()
                                .color(col),
                            );
                        });
                });
                let choice = answer.map(|a| match a {
                    detach::ConfirmChoice::Primary => ResourceChoice::RunAnyway,
                    detach::ConfirmChoice::Secondary => ResourceChoice::OpenRunSetup,
                    detach::ConfirmChoice::Cancel => ResourceChoice::Cancel,
                });

                match choice {
                    Some(ResourceChoice::RunAnyway) => {
                        self.activate(i);
                        self.launch_run_cases(i, kind, cases);
                    }
                    Some(ResourceChoice::OpenRunSetup) => {
                        self.activate(i);
                        self.docs[i].view = View::RunSetup;
                    }
                    Some(ResourceChoice::Cancel) => {}
                    None => {
                        self.pending = Some(Pending::ResourceWarning { doc_id, kind, cases, assessment });
                    }
                }
            }
            Pending::RealtimeUnsupported(msg) => {
                let mut close = false;
                let hdr_close = detach::styled_modal(ctx, "rt_unsupported", "Live mode unavailable", 450.0, |ui| {
                    ui.label(&msg);
                    ui.add_space(12.0);
                    if ui.button(theme::semibold("OK")).clicked()
                        || ui.input(|i| i.key_pressed(egui::Key::Escape) || i.key_pressed(egui::Key::Enter))
                    {
                        close = true;
                    }
                });
                if !close && !hdr_close {
                    self.pending = Some(Pending::RealtimeUnsupported(msg));
                }
            }
            Pending::RealtimeWarning(id, assessment) => {
                let Some(i) = self.docs.iter().position(|d| d.id == id) else {
                    return;
                };
                let is_high = matches!(assessment.risk, omp::realtime::RtRisk::High);
                let rt_title = if is_high {
                    "High complexity — live mode may lag"
                } else {
                    "Moderate complexity — live mode notice"
                };
                let confirm = detach::Confirm {
                    title: rt_title,
                    primary: "Launch anyway",
                    primary_destructive: false,
                    secondary: None,
                    secondary_destructive: false,
                    enter_primary: !is_high,
                };
                let answer = detach::confirm(ctx, "rt_warning", &confirm, |ui| {
                    let dark = ui.visuals().dark_mode;
                    ui.label(&assessment.summary);
                    if !assessment.warnings.is_empty() {
                        ui.add_space(8.0);
                        egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                            for w in &assessment.warnings {
                                let wc = match w.level {
                                    omp::realtime::RtRisk::High | omp::realtime::RtRisk::Unsupported => {
                                        theme::error(dark)
                                    }
                                    omp::realtime::RtRisk::Moderate => theme::warn(dark),
                                    omp::realtime::RtRisk::Low => ui.visuals().text_color(),
                                };
                                egui::Frame::group(ui.style()).show(ui, |ui| {
                                    ui.label(RichText::new(&w.title).color(wc).strong());
                                    ui.label(RichText::new(&w.detail).small());
                                });
                                ui.add_space(4.0);
                            }
                        });
                    }
                });
                let choice = answer.map(|a| a == detach::ConfirmChoice::Primary);
                match choice {
                    Some(true) => {
                        self.activate(i);
                        self.docs[i].start_realtime(ctx, assessment);
                    }
                    Some(false) => {}
                    None => self.pending = Some(Pending::RealtimeWarning(id, assessment)),
                }
            }
        }
    }

    /// Metadata `(display_label, concise_summary)` for a built-in CMOS standard cell.
    pub(super) fn stdcell_meta(name: &'static str) -> (&'static str, &'static str) {
        match name {
            "cmos_inv" => ("CMOS Inverter", "Complementary PMOS/NMOS inverter (in, out)"),
            "cmos_nand2" => ("CMOS 2-Input NAND", "Static 2-input NAND gate (a, b → out)"),
            "cmos_nor2" => ("CMOS 2-Input NOR", "Static 2-input NOR gate (a, b → out)"),
            "cmos_tg" => ("CMOS Transmission Gate", "Parallel NMOS/PMOS pass switch (en, en_n)"),
            "cmos_sram6t" => ("CMOS 6T SRAM Bitcell", "6-transistor SRAM cell (bl, blb, wl, q, qn)"),
            "cmos_dff" => ("CMOS D Flip-Flop", "Edge-triggered DFF with Q/Qn & timing checks"),
            "cmos_ha" => ("CMOS Half Adder", "1-bit half adder (a, b → sum, cout)"),
            "cmos_fa" => ("CMOS Full Adder", "1-bit full adder (a, b, cin → sum, cout)"),
            _ => (name, "Built-in CMOS standard-cell subassembly"),
        }
    }

    /// Picks a grid-snapped, non-overlapping map position near the current viewport center (`last_rect.center()`).
    fn stdcell_place_pos(doc: &Doc) -> [f32; 2] {
        let z = doc.canvas.zoom.max(0.1);
        let half = if doc.canvas.last_rect.is_positive() {
            doc.canvas.last_rect.size() * 0.5
        } else {
            egui::vec2(360.0, 220.0)
        };
        let raw_x = (half.x - doc.canvas.pan.x) / z;
        let raw_y = (half.y - doc.canvas.pan.y) / z;
        let ax = if raw_x.is_finite() { (raw_x / 10.0).round() * 10.0 } else { 200.0 };
        let ay = if raw_y.is_finite() { (raw_y / 10.0).round() * 10.0 } else { 200.0 };
        let step_x = ((canvas::BOX_W + 40.0) / 10.0).ceil() * 10.0;
        let step_y = ((canvas::BOX_H + 40.0) / 10.0).ceil() * 10.0;
        for row in 0..12 {
            for col in 0..6 {
                let cand = [ax + col as f32 * step_x, ay + row as f32 * step_y];
                let overlaps = doc.project.components.iter().any(|c| {
                    let sz = canvas::comp_size(c);
                    (cand[0] - c.pos[0]).abs() < canvas::BOX_W.max(sz.x) + 20.0
                        && (cand[1] - c.pos[1]).abs() < canvas::BOX_H.max(sz.y) + 20.0
                });
                if !overlaps {
                    return cand;
                }
            }
        }
        [ax, ay]
    }

    /// Ensures built-in standard cell `name` is loaded in the project and places an instance on the
    /// open map level with an undo snapshot and selection.
    fn place_stdcell(doc: &mut Doc, name: &str) {
        doc.commit();
        match omp::circuit::stdcells::ensure_stdcell(&mut doc.project, name) {
            Ok(def_name) => {
                let pos = Self::stdcell_place_pos(doc);
                match omp::subassembly::add_instance(&mut doc.project, &def_name, pos, None) {
                    Ok(id) => {
                        doc.canvas.selected = Some(Selection::Comp(id));
                        doc.canvas.multi.clear();
                        doc.canvas.placing = None;
                        doc.canvas.placing_sub = None;
                        doc.canvas.message = None;
                        doc.canvas.info = Some(format!("Placed '{def_name}' standard-cell instance on the map"));
                        doc.view = View::Map;
                        doc.commit();
                    }
                    Err(e) => {
                        doc.canvas.message = Some(e);
                    }
                }
            }
            Err(e) => {
                doc.canvas.message = Some(e);
            }
        }
    }

    fn props_panel(
        ui: &mut egui::Ui,
        d: &mut Doc,
        doc_kind: &mut Option<&'static str>,
        show_geom_editor: &mut bool,
        bottom: &mut BottomTab,
        msgs_open: &mut bool,
    ) {
        let dark = ui.visuals().dark_mode;
        let resolved = d.preview.as_ref().map(|p| p.resolved.clone()).unwrap_or_default();
        let issues = d.issues.clone();
        let mut open_geom = None;
        let mut sub_action: Option<(u32, props::SubAct)> = None;
        let mut changed = false;
        let sel = if d.canvas.props_open { d.canvas.selected.clone() } else { None };
        let (title, dim_tag, doc_of): (String, Option<(&'static str, Color32)>, Option<&'static str>) = match sel {
            Some(Selection::Comp(id)) => match d.project.comp(id) {
                Some(c) if c.sub.is_some() => {
                    let sub_def = c.sub.as_ref().map(|s| s.def.as_str()).unwrap_or("");
                    let title = if sub_def.is_empty() {
                        "Subassembly".to_string()
                    } else {
                        format!("Subassembly · {sub_def}")
                    };
                    (title, None, None)
                }
                Some(c) => match library::def(&c.kind) {
                    Some(def) => {
                        (def.name.to_string(), Some((def.dim.short(), theme::dim_color(def.dim, dark))), Some(def.kind))
                    }
                    None => ("Component".to_string(), None, None),
                },
                None => ("Component".to_string(), None, None),
            },
            Some(Selection::Conn(_)) => ("Connection".to_string(), None, None),
            Some(Selection::Note(_)) => ("Note".to_string(), None, None),
            None => ("Model info".to_string(), None, None),
        };
        let mut close = false;
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                close = ui
                    .add(egui::Button::new(icons::atom(ic::CLOSE)).frame_when_inactive(false))
                    .on_hover_text("Dismiss panel (click a component to reopen)")
                    .clicked();
                if sel.is_some() {
                    let pin_tip = if d.canvas.props_pinned {
                        "Pinned: panel stays open when clicking empty canvas (click to unpin)"
                    } else {
                        "Pin panel open when clicking empty canvas"
                    };
                    if ui
                        .add(
                            egui::Button::selectable(d.canvas.props_pinned, icons::atom_sized(ic::PIN, 14.0))
                                .frame_when_inactive(false),
                        )
                        .on_hover_text(pin_tip)
                        .clicked()
                    {
                        d.canvas.props_pinned = !d.canvas.props_pinned;
                    }
                }
                if let Some(kind) = doc_of
                    && ui
                        .add(egui::Button::new(icons::atom(ic::BOOK)).frame_when_inactive(false))
                        .on_hover_text("Component documentation: interfaces, attributes and modelling notes")
                        .clicked()
                {
                    *doc_kind = Some(kind);
                }
                // the title takes the space left of the buttons
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    if let Some((dim_short, col)) = dim_tag {
                        ui.label(RichText::new(dim_short).strong().color(col));
                    }
                    ui.add(egui::Label::new(RichText::new(&title).strong()).truncate()).on_hover_text(&title);
                });
            });
        });
        ui.separator();
        if close {
            d.canvas.props_open = false;
            d.canvas.props_pinned = false;
            d.canvas.show_info = false;
            // the panel was laid out for this frame: draw it away on the next one
            ui.ctx().request_repaint();
            return;
        }
        // Constrain content width to the panel's current width and allow horizontal scroll as a
        // fallback so wide grids, labels, or async auto-hints never ratchet Panel::right wider.
        let inner_w = ui.available_width().max(200.0);
        egui::ScrollArea::both()
            .id_salt("props")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_max_width((inner_w - 10.0).max(180.0));
                match sel.clone() {
                    Some(Selection::Comp(id)) => {
                        let mut ctx = props::EditorCtx { resolved: &resolved, issues: &issues, open_geom_editor: &mut open_geom, sub_action: &mut sub_action };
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
                        changed |= model_info::description(ui, d, doc_kind);
                        ui.add_space(8.0);
                        let mut counts = [0usize; 4];
                        for c in &d.project.components {
                            if let Some(d) = library::def(&c.kind) {
                                counts[Dim::ALL.iter().position(|x| *x == d.dim).unwrap()] += 1;
                            }
                        }
                        ui.label(format!("{} components ({} 0D, {} 1D, {} 2D, {} 3D)", d.project.components.len(), counts[0], counts[1], counts[2], counts[3]));
                        ui.label(format!(
                            "{} · {}",
                            viewkit::plural(d.project.connections.len(), "connection"),
                            viewkit::plural(d.project.cases.cases.len(), "case")
                        ));
                        ui.add_space(8.0);
                        ui.label(RichText::new("Select a component to edit its attributes.").weak());
                        ui.label(RichText::new("Supports, imposed motions, loads, temperatures and heat loads are boundary-condition components wired to the parts they act on. Wiring several owners (bodies, beam ends, faces, connection areas) to one node welds them together.").small().weak());
                        ui.add_space(8.0);
                        ui.separator();
                        model_info::diagnostics_summary(ui, d, bottom, msgs_open);
                    }
                }
            });
        if let Some((id, act)) = sub_action {
            changed |= subasm::apply_panel_action(d, id, act);
        }
        if changed {
            omp::geom::sync::sync_geometries(&mut d.project);
            omp::geom::sync::prune_dangling_geom_connections(&mut d.project);
            d.touch();
        }
        if let Some(asset_id) = open_geom {
            d.geom_editor.select_asset(&d.project, asset_id);
            d.geom_editor.fit_requested = true;
            d.set_workspace(ribbon::Workspace::Geometry);
            d.geom_sub = ribbon::GeomSubView::Cad;
            *show_geom_editor = false;
        }
    }

    fn preview_window(ctx: &egui::Context, d: &mut Doc, open: &mut bool) {
        if !*open {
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
        ui.horizontal_wrapped(|ui| {
            if d.preview_rx.is_some() {
                ui.spinner();
            }
            ui.checkbox(&mut d.preview_view.show_names, "Labels");
            ui.checkbox(&mut d.preview_view.show_ground, "Ground");
            ui.checkbox(&mut d.preview_view.show_axes, "Joint axes").on_hover_text("Show each joint's axis direction");
            ui.checkbox(&mut d.preview_view.show_glyphs, "Joint / drive glyphs")
                .on_hover_text("Revolute, prismatic and spherical joints, motors, gears and belts drawn as parts");
            if ui.small_button("Fit").clicked() {
                d.preview_view.fitted = false;
            }
        });
        let Some(p) = &d.preview else {
            ui.label(RichText::new("Building preview…").weak());
            return;
        };
        if let Some(e) = &p.error {
            viewkit::status_banner(ui, viewkit::Severity::Error, &format!("Cannot assemble model: {e}"));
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
        let mut lines3d: Vec<([f64; 3], [f64; 3], Color32)> =
            p.cfd.edges.iter().map(|(a, b)| (*a, *b, box_c)).collect();
        lines3d.extend(p.cfd.lines.iter().map(|(a, b, c)| (*a, *b, c4(*c))));
        let surfaces = p
            .cfd
            .faces
            .iter()
            .map(|(v, t, c)| (v.clone(), t.clone(), c.iter().map(|x| c4(*x)).collect()))
            .map(|(v, t, c): (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>)| (v, t, c, false))
            .collect();
        let o = DrawOpts {
            highlight: hl,
            overlay: String::new(),
            hint: Some(format!("Click a part to select it · {}", viewkit::nav_hint(viewkit::NavMode::Results))),
            lines3d,
            surfaces,
            bounds: p.cfd.bounds,
            ..Default::default()
        };
        let ev = d.preview_view.show(ui, &p.visuals, &p.snap, &o);
        if let Some(c) = ev.clicked {
            d.canvas.selected = Some(Selection::Comp(c));
            d.canvas.props_open = true;
            d.canvas.props_clicked = true;
        }
    }

    /// Reference page of one component: headered sections (overview, interfaces, attributes, notes,
    /// and examples using this component). Returns the link the user clicked in the text.
    fn doc_page(
        ui: &mut egui::Ui,
        d: &omp::library::CompDef,
        action: &mut Option<CompDocAction>,
    ) -> Option<markdown::DocLink> {
        let mut none = markdown::SearchHighlight::none();
        Self::doc_page_search(ui, d, &mut none, action)
    }

    fn doc_page_search(
        ui: &mut egui::Ui,
        d: &omp::library::CompDef,
        search: &mut markdown::SearchHighlight<'_>,
        action: &mut Option<CompDocAction>,
    ) -> Option<markdown::DocLink> {
        let doc = omp::docs::component_doc(d);
        let mut link = None;
        ui.horizontal(|ui| {
            let col = ui.visuals().strong_text_color();
            icons::show(ui, icons::kind(d.kind), 24.0, col);
            ui.heading(&doc.title);
        });
        ui.label(RichText::new(format!("{} · {}", d.dim.name(), d.cat.name())).weak());
        ui.horizontal_wrapped(|ui| {
            let phys: Vec<&str> = d.physics().iter().map(|p| p.name()).collect();
            ui.label(RichText::new(doc.physics.clone()).color(theme::info(ui.visuals().dark_mode)));
            if !phys.is_empty() {
                ui.label(RichText::new(format!("· {}", phys.join(", "))).weak());
            }
        });
        let head = |ui: &mut egui::Ui, t: &str| {
            ui.add_space(10.0);
            ui.label(RichText::new(t).size(18.0).strong().color(ui.visuals().strong_text_color()));
            ui.separator();
        };
        if !doc.summary.is_empty() {
            head(ui, "Overview");
            link = link.or(markdown::show_search(ui, ("doc_summary", d.kind), &doc.summary, search));
        }
        if !doc.interfaces.is_empty() {
            head(ui, "Interfaces");
            egui::Grid::new(("doc_interfaces", d.kind)).striped(true).spacing([12.0, 4.0]).show(ui, |ui| {
                for (n, t) in &doc.interfaces {
                    ui.label(RichText::new(n).monospace());
                    ui.label(t);
                    ui.end_row();
                }
            });
        }
        if !doc.params.is_empty() {
            head(ui, "Attributes");
            let mut last = String::new();
            for (i, (g, l, t, def, h)) in doc.params.iter().enumerate() {
                if *g != last {
                    ui.add_space(6.0);
                    ui.label(RichText::new(g).strong().underline());
                    last = g.clone();
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(l).strong());
                    ui.label(RichText::new(format!("— {t}, default {def}")).small().weak());
                });
                if !h.is_empty() {
                    ui.indent(("doc_attr_help", d.kind, i), |ui| {
                        link = link.take().or(markdown::show_search(ui, ("doc_attr", d.kind, i), h, search));
                    });
                }
            }
        }
        if let Some(ch) = omp::mcp::channels::channels_of(d.kind)
            && !ch.is_empty()
        {
            head(ui, "Result channels");
            egui::Grid::new(("doc_channels", d.kind)).striped(true).spacing([12.0, 4.0]).show(ui, |ui| {
                for (n, u) in &ch {
                    ui.label(n);
                    ui.label(RichText::new(if u.is_empty() { "-" } else { u.as_str() }).weak());
                    ui.end_row();
                }
            });
        }
        if !doc.notes.is_empty() {
            head(ui, "Notes");
            link = link.or(markdown::show_search(ui, ("doc_notes", d.kind), &doc.notes, search));
        }
        // Examples using this component
        home::demo_component_index_prefetch();
        match home::demo_component_index_ready() {
            None => {
                head(ui, "Examples using this component");
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new("Indexing examples…").weak());
                });
                ui.ctx().request_repaint_after(Duration::from_millis(100));
            }
            Some(idx) => {
                let matches = idx.demos_using(d.kind);
                if matches.is_empty() {
                    head(ui, "Examples using this component");
                    ui.label(RichText::new("No bundled examples use this component.").weak());
                } else {
                    head(ui, &format!("Examples using this component ({})", matches.len()));
                    let accent = theme::accent(ui.visuals().dark_mode);
                    ui.horizontal_wrapped(|ui| {
                        let lib_btn = egui::Button::new((
                            icons::atom_colored(ic::LIBRARY, 14.0, accent),
                            RichText::new(format!("Show all {} in Example Library", matches.len()))
                                .color(accent)
                                .strong(),
                        ));
                        if ui
                            .add(lib_btn)
                            .on_hover_text("Open the Example Library filtered to examples containing this component")
                            .clicked()
                        {
                            *action = Some(CompDocAction::ShowInLibrary(d.kind));
                        }
                    });
                    ui.add_space(6.0);
                    let demos = omp::demos::demos();
                    const INLINE_LIMIT: usize = 24;
                    let expand_id = egui::Id::unique(("comp_doc_expand_examples", d.kind));
                    let mut expanded = ui.data(|m| m.get_temp::<bool>(expand_id)).unwrap_or(false);
                    let shown =
                        if expanded || matches.len() <= INLINE_LIMIT { matches } else { &matches[..INLINE_LIMIT] };
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                        for &demo_idx in shown {
                            if let Some(demo) = demos.get(demo_idx) {
                                let tip = format!(
                                    "{}\n{} · {} · {}\n\nClick to open this example directly.",
                                    demo.name,
                                    demo.dim,
                                    demo.topic,
                                    demo.complexity.name()
                                );
                                if ui
                                    .add(egui::Button::new((icons::atom_sized(ic::MAP, 13.0), demo.name)))
                                    .on_hover_text(tip)
                                    .clicked()
                                {
                                    *action = Some(CompDocAction::OpenExample(demo_idx));
                                }
                            }
                        }
                    });
                    if matches.len() > INLINE_LIMIT {
                        ui.add_space(4.0);
                        let toggle_lbl = if expanded {
                            "Show fewer".to_string()
                        } else {
                            format!("Show {} more…", matches.len() - INLINE_LIMIT)
                        };
                        if ui
                            .add(
                                egui::Button::new(RichText::new(toggle_lbl).small().color(accent))
                                    .frame_when_inactive(false),
                            )
                            .clicked()
                        {
                            expanded = !expanded;
                            ui.data_mut(|m| m.insert_temp(expand_id, expanded));
                        }
                    }
                }
            }
        }
        link
    }

    fn handle_comp_doc_action(&mut self, ctx: &egui::Context, act: CompDocAction) {
        match act {
            CompDocAction::OpenExample(idx) => {
                self.doc_kind = None;
                self.manual = None;
                self.open_example(idx);
            }
            CompDocAction::ShowInLibrary(kind) => {
                self.doc_kind = None;
                self.manual = None;
                self.open_examples_filtered_by_component(ctx, kind);
            }
        }
        ctx.request_repaint();
    }

    fn open_examples_filtered_by_component(&mut self, ctx: &egui::Context, kind: &str) {
        self.examples.filter.clear();
        self.examples.workflow = None;
        self.examples.physics = None;
        self.examples.topic = None;
        self.examples.components.clear();
        self.examples.components.insert(kind.to_string());
        self.examples.comp_match_all = false;
        home::clear_ex_filters(ctx);
        if let Some(idx) = home::demo_component_index_ready()
            && let Some(&first) = idx.demos_using(kind).first()
        {
            self.examples.selected = first;
        }
        self.show_home(home::HomeTab::Examples);
    }

    /// Opens what a documentation link points at: a component page, a manual section, an example in the
    /// example library or a web page.
    fn follow_doc_link(&mut self, ctx: &egui::Context, link: markdown::DocLink) {
        match link {
            markdown::DocLink::Component(k) => {
                if let Some(d) = omp::library::def(&k) {
                    let sec = self.manual.map(|m| m.0).unwrap_or(0);
                    self.manual = Some((sec, Some(d.kind)));
                    self.doc_kind = None;
                    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_man_reveal"), d.kind.to_string()));
                }
            }
            markdown::DocLink::Manual(title) => {
                let t = title.to_lowercase();
                if let Some(i) = omp::docs::manual().iter().position(|(s, _)| s.to_lowercase() == t) {
                    self.manual = Some((i, None));
                    self.doc_kind = None;
                }
            }
            markdown::DocLink::Example(id) => {
                if let Some(i) = omp::demos::demos().iter().position(|d| d.id == id) {
                    self.examples.selected = i;
                    self.show_home(home::HomeTab::Examples);
                }
            }
            markdown::DocLink::Url(u) => ctx.open_url(egui::OpenUrl::new_tab(u)),
        }
    }

    fn doc_dialog(&mut self, ctx: &egui::Context) {
        let Some(kind) = self.doc_kind else { return };
        let Some(d) = omp::library::def(kind) else {
            self.doc_kind = None;
            return;
        };
        let mut close = false;
        let mut nav = None;
        let mut comp_act = None;
        let close = detach::styled_modal(ctx, "comp_doc", d.name, 640.0, |ui| {
            egui::ScrollArea::vertical()
                .max_height(ctx.content_rect().height() * 0.72)
                .show(ui, |ui| nav = Self::doc_page(ui, d, &mut comp_act));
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
        if let Some(act) = comp_act {
            self.handle_comp_doc_action(ctx, act);
        } else if let Some(l) = nav {
            self.follow_doc_link(ctx, l);
        }
    }

    fn opt_live_banner(ui: &mut egui::Ui, d: &Doc) {
        let (done, total, stage) = d.opt_progress.clone().unwrap_or((0, 0, String::new()));
        let live = d.opt_live.result.as_deref();
        egui::Frame::new()
            .fill(ui.visuals().faint_bg_color)
            .corner_radius(6)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(format!("{stage} running")).strong());
                    ui.add(
                        egui::ProgressBar::new(done as f32 / total.max(1) as f32)
                            .desired_width(160.0)
                            .text(format!("{done} / {total} evaluations")),
                    );
                    let failed = d
                        .opt_live
                        .cands
                        .iter()
                        .filter(|c| matches!(c.status, omp::opt::schema::EvalStatus::Failed(_)))
                        .count();
                    if failed > 0 {
                        ui.label(RichText::new(format!("{failed} failed")).color(theme::warn(ui.visuals().dark_mode)));
                    }
                    if let Some(o) = live
                        && let Some(c) = o.best_index.and_then(|i| o.candidates.get(i))
                    {
                        ui.separator();
                        let objs: Vec<String> = o
                            .obj_names
                            .iter()
                            .zip(&c.objectives)
                            .enumerate()
                            .map(|(k, (n, v))| {
                                format!(
                                    "{n} = {}",
                                    viewkit::fmt_unit(*v, o.obj_units.get(k).map(|u| u.as_str()).unwrap_or(""))
                                )
                            })
                            .collect();
                        ui.label(RichText::new(format!("best so far (#{}): {}", c.id, objs.join(", "))).weak());
                    }
                });
            });
        ui.add_space(4.0);
    }

    /// Detached native window displaying the recorded `pyomp` Python / `omp-cli` script.
    fn script_recorder_body(
        ui: &mut egui::Ui,
        d: &mut Doc,
        script_cli_mode: &mut bool,
        script_status: &mut String,
    ) {
        let dark = ui.visuals().dark_mode;
        ui.horizontal_wrapped(|ui| {
            if d.recorder.recording {
                let err_bg = theme::solid_error_bg(dark);
                let err_ink = theme::on_solid(err_bg);
                if ui
                    .add(
                        egui::Button::new((
                            icons::atom_colored(ic::STOP, 13.0, err_ink),
                            RichText::new("Stop").color(err_ink).strong(),
                        ))
                        .fill(err_bg),
                    )
                    .clicked()
                {
                    d.recorder.stop();
                }
            } else if ui.button((icons::atom_colored(ic::DOT, 12.0, theme::error(dark)), "Record")).clicked() {
                d.recorder.start();
            }
            ui.label(RichText::new(viewkit::plural(d.recorder.actions.len(), "action")).small().weak());
            let cleared = !d.recorder.actions.is_empty()
                && viewkit::confirm_action(
                    ui,
                    egui::Id::unique(("script_clear", d.id)),
                    None,
                    "Clear",
                    "Clear script",
                    "Discard the recorded actions",
                );
            if cleared {
                d.recorder.clear();
                *script_status = "Cleared recorded actions".into();
            }
            ui.separator();
            ui.selectable_value(script_cli_mode, false, "pyomp Python");
            ui.selectable_value(script_cli_mode, true, "omp-cli Commands");
        });
        ui.separator();

        let script = if *script_cli_mode { d.recorder.to_cli_commands() } else { d.recorder.to_pyomp_script() };

        ui.horizontal_wrapped(|ui| {
            if ui.add(icons::button(ic::COPY, "Copy")).on_hover_text("Copy script to clipboard").clicked() {
                ui.ctx().copy_text(script.clone());
                *script_status = "Copied to clipboard".into();
            }
            let ext = if *script_cli_mode { "sh" } else { "py" };
            if ui.add(icons::button(ic::SAVE, format!("Save .{ext}…"))).clicked()
                && let Some(path) = viewkit::save_dialog(
                    if *script_cli_mode { "Shell script" } else { "Python script" },
                    &[ext],
                    format!("{}_recorded.{ext}", d.title().replace(' ', "_")),
                )
            {
                match std::fs::write(&path, script.as_bytes()) {
                    Ok(()) => *script_status = format!("Saved {}", path.display()),
                    Err(e) => *script_status = format!("Save failed: {e}"),
                }
            }
            if !script_status.is_empty() {
                ui.label(RichText::new(script_status.as_str()).small().weak());
            }
        });
        ui.add_space(4.0);
        egui::ScrollArea::vertical().id_salt("m3_script_scroll").show(ui, |ui| {
            let mut ro = script.as_str();
            ui.add(
                egui::TextEdit::multiline(&mut ro)
                    .code_editor()
                    .desired_rows(20)
                    .desired_width(f32::INFINITY),
            );
        });
    }

    fn script_recorder_window(&mut self, ctx: &egui::Context) {
        if !self.show_script_window {
            return;
        }
        let mut open = self.show_script_window;
        let d = &mut self.docs[self.active];

        detach::native_window(
            ctx,
            "script_recorder",
            "Recorded script (pyomp)",
            [700.0, 480.0],
            &mut open,
            |ui| {
                Self::script_recorder_body(ui, d, &mut self.script_cli_mode, &mut self.script_status);
            },
        );

        self.show_script_window = open;
    }

    /// Centralized detached Preferences window (used when popped out of the inline sheet).
    fn prefs_window(&mut self, ctx: &egui::Context) {
        if !self.show_prefs {
            return;
        }
        let mut open = self.show_prefs;
        detach::native_window(ctx, "preferences", "Preferences", [880.0, 620.0], &mut open, |ui| {
            self.prefs_contents(ui);
        });
        self.show_prefs = open;
    }

    fn prefs_contents(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        egui::Panel::left("prefs_nav")
            .exact_size(176.0)
            .resizable(false)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::panel_alt_fill(dark))
                    .inner_margin(egui::Margin::symmetric(8, 10)),
            )
            .show(ui, |ui| {
                let r = ui.max_rect();
                ui.painter().vline(r.right(), r.y_range(), egui::Stroke::new(1.0, theme::border_subtle(dark)));
                ui.spacing_mut().item_spacing.y = 3.0;
                for (tab, icon, label) in [
                    (PrefsTab::Appearance, ic::SUN, "Appearance"),
                    (PrefsTab::Canvas, ic::MAP, "Canvas"),
                    (PrefsTab::Hardware, ic::COMPUTE, "Hardware"),
                    (PrefsTab::Shortcuts, ic::HELP, "Shortcuts"),
                    (PrefsTab::RemoteWorkers, ic::SLIDERS, "Remote workers"),
                ] {
                    if ui
                        .add(
                            icons::selectable(self.prefs_tab == tab, icon, label)
                                .min_size(egui::vec2(ui.available_width(), 30.0)),
                        )
                        .clicked()
                    {
                        self.prefs_tab = tab;
                    }
                }
            });

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme::page_fill(dark))
                    .inner_margin(egui::Margin::symmetric(16, 14)),
            )
            .show(ui, |ui| {
                match self.prefs_tab {
                    PrefsTab::Appearance => {
                        egui::ScrollArea::vertical()
                            .id_salt("prefs_appearance")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                            ui.label(theme::semibold("Appearance").size(16.0).color(theme::ink_primary(dark)));
                            ui.label(
                                RichText::new("Theme, interface scale, ribbon density, and visual styling.")
                                    .small()
                                    .color(theme::ink_muted(dark)),
                            );
                            ui.add_space(theme::SP_SM);

                            let cur = theme::prefs();
                            let ctx_ref = ui.ctx().clone();

                            viewkit::card(ui, "Theme & scale", None, |ui| {
                                ui.label(theme::medium("Color theme"));
                                ui.horizontal_wrapped(|ui| {
                                    theme::picker(ui);
                                });
                                ui.add_space(theme::SP_SM);
                                ui.label(theme::medium("Interface scale"));
                                ui.label(
                                    RichText::new(format!("Current zoom: {:.0}%", ui.ctx().zoom_factor() * 100.0))
                                        .small()
                                        .color(theme::ink_muted(dark)),
                                );
                                ui.add_space(theme::SP_XS);
                                ui.horizontal_wrapped(|ui| {
                                    let key = |k: &str| format!("{}{k}", viewkit::cmd_key());
                                    if ui.add(egui::Button::new("Zoom in").shortcut_text(key("+"))).clicked() {
                                        egui::gui_zoom::zoom_in(ui.ctx());
                                    }
                                    if ui.add(egui::Button::new("Zoom out").shortcut_text(key("-"))).clicked() {
                                        egui::gui_zoom::zoom_out(ui.ctx());
                                    }
                                    let zoomed = ui.ctx().zoom_factor() != 1.0;
                                    let reset = egui::Button::new("Reset zoom").shortcut_text(key("0"));
                                    if ui.add_enabled(zoomed, reset).clicked() {
                                        ui.ctx().set_zoom_factor(1.0);
                                    }
                                });
                            });
                            ui.add_space(theme::SP_SM);

                            viewkit::card(ui, "Layout & density", None, |ui| {
                                ui.label(theme::medium("Ribbon mode"));
                                let mut v = cur.ribbon;
                                if viewkit::segmented(
                                    ui,
                                    &mut v,
                                    &[
                                        (theme::RibbonMode::Full, "Full"),
                                        (theme::RibbonMode::Compact, "Compact"),
                                        (theme::RibbonMode::TabsOnly, "Tabs only"),
                                    ],
                                ) {
                                    theme::update_prefs(&ctx_ref, |p| p.ribbon = v);
                                }
                                ui.add_space(theme::SP_SM);

                                ui.label(theme::medium("Density"));
                                let mut v = cur.density;
                                if viewkit::segmented(
                                    ui,
                                    &mut v,
                                    &[
                                        (theme::Density::Compact, "Compact"),
                                        (theme::Density::Regular, "Regular"),
                                        (theme::Density::Roomy, "Roomy"),
                                    ],
                                ) {
                                    theme::update_prefs(&ctx_ref, |p| p.density = v);
                                }
                            });
                            ui.add_space(theme::SP_SM);

                            viewkit::card(ui, "Advanced appearance", Some("Palette, corners, panels, and viewport"), |ui| {
                                egui::CollapsingHeader::new(theme::medium("Show advanced options"))
                                    .id_salt("prefs_advanced_appearance")
                                    .default_open(false)
                                    .show(ui, |ui| {
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("Chrome palette"));
                                        let mut v = cur.chrome;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::ChromeStyle::Neutral, "Neutral grey"),
                                                (theme::ChromeStyle::Slate, "Slate (dark app bar)"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.chrome = v);
                                        }
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("Accent"));
                                        let mut v = cur.accent;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::AccentStyle::Blue, "Blue"),
                                                (theme::AccentStyle::Current, "Cobalt"),
                                                (theme::AccentStyle::Teal, "Teal"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.accent = v);
                                        }
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("Corner radius"));
                                        let mut v = cur.corners;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::CornerStyle::Tight, "Tight"),
                                                (theme::CornerStyle::Regular, "Regular"),
                                                (theme::CornerStyle::Round, "Round"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.corners = v);
                                        }
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("Project tree"));
                                        let mut v = cur.tree_layout;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::PanelLayout::Floating, "Floating over canvas"),
                                                (theme::PanelLayout::Docked, "Docked"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.tree_layout = v);
                                        }
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("Inspector placement"));
                                        let mut v = cur.inspector;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::InspectorPlacement::Right, "Right (floating)"),
                                                (theme::InspectorPlacement::ByTree, "Beside tree"),
                                                (theme::InspectorPlacement::Docked, "Docked"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.inspector = v);
                                        }
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("Model map node style"));
                                        let mut v = cur.map_node;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::MapNodeStyle::Band, "Category band"),
                                                (theme::MapNodeStyle::Tile, "Icon tile"),
                                                (theme::MapNodeStyle::Outline, "Outline"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.map_node = v);
                                        }
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("Colorbar legend position"));
                                        let mut v = cur.legend_pos;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::LegendPos::Bottom, "Bottom center"),
                                                (theme::LegendPos::Right, "Right vertical"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.legend_pos = v);
                                        }
                                        ui.add_space(theme::SP_XS);
                                        ui.label(theme::medium("3D viewport backdrop"));
                                        let mut v = cur.vp_backdrop;
                                        if viewkit::segmented(
                                            ui,
                                            &mut v,
                                            &[
                                                (theme::VpBackdrop::Gradient, "Studio gradient"),
                                                (theme::VpBackdrop::Flat, "Flat"),
                                            ],
                                        ) {
                                            theme::update_prefs(&ctx_ref, |p| p.vp_backdrop = v);
                                        }
                                        ui.add_space(theme::SP_SM);
                                        if ui.button("Reset appearance to defaults").clicked() {
                                            theme::update_prefs(&ctx_ref, |p| *p = theme::AppearancePrefs::default());
                                        }
                                    });
                            });
                        });
                    }
                    PrefsTab::Canvas => {
                        egui::ScrollArea::vertical()
                            .id_salt("prefs_canvas")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                            ui.label(theme::semibold("Model map and canvas").size(16.0).color(theme::ink_primary(dark)));
                            ui.label(
                                RichText::new("Wire routing, alignment snapping, and component coloring.")
                                    .small()
                                    .color(theme::ink_muted(dark)),
                            );
                            ui.add_space(theme::SP_SM);
                            viewkit::card(ui, "Diagram behavior", None, |ui| {
                                let d = &mut self.docs[self.active];
                                let mut tidy = d.canvas.tidy_lines;
                                if ui
                                    .checkbox(&mut tidy, "Tidy lines (automatically attach wires to facing box sides)")
                                    .changed()
                                    && d.canvas.set_tidy_lines(&mut d.project, tidy)
                                {
                                    d.touch();
                                }
                                ui.checkbox(&mut d.canvas.snap, "Snap component edges and centers to alignment guides");
                                ui.checkbox(
                                    &mut d.canvas.props_pinned,
                                    "Pin Properties panel open when clicking empty canvas",
                                );
                                ui.checkbox(&mut self.show_preview, "Show 3D model preview window");
                                ui.add_space(theme::SP_SM);
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Component color mode:");
                                    egui::ComboBox::from_id_salt("prefs_color_mode")
                                        .selected_text(d.canvas.color_mode.name())
                                        .show_ui(ui, |ui| {
                                            for mode in canvas::MapColorMode::ALL {
                                                ui.selectable_value(&mut d.canvas.color_mode, mode, mode.name())
                                                    .on_hover_text(mode.tip());
                                            }
                                        });
                                });
                                ui.add_space(theme::SP_SM);
                                if ui.add(icons::button(ic::FIT, "Fit model map to view")).clicked() {
                                    d.canvas.fit_request = true;
                                }
                            });
                        });
                    }
                    PrefsTab::Hardware => {
                        let hw_act = {
                            let d = &mut self.docs[self.active];
                            let act = hardware_prefs::show_contents(
                                ui,
                                &mut d.project,
                                &self.hw_label,
                                &self.version_lines,
                            );
                            if act.project_changed {
                                d.touch();
                            }
                            act
                        };
                        if hw_act.open_study_setup {
                            self.sheet = ribbon::ActiveSheet::None;
                            self.show_prefs = false;
                            self.home = false;
                            let d = &mut self.docs[self.active];
                            d.study_sub = ribbon::StudySubView::Run;
                            d.set_workspace(ribbon::Workspace::Study);
                        }
                    }
                    PrefsTab::Shortcuts => {
                        let rows = ribbon::shortcut_rows(&self.docs[self.active]);
                        egui::ScrollArea::vertical()
                            .id_salt("prefs_shortcuts")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                            ui.label(theme::semibold("Keyboard shortcuts").size(16.0).color(theme::ink_primary(dark)));
                            ui.label(
                                RichText::new("Commands, map, viewport and Live keys.")
                                    .small()
                                    .color(theme::ink_muted(dark)),
                            );
                            ui.add_space(theme::SP_SM);
                            viewkit::card(ui, "Shortcuts", None, |ui| {
                                egui::Grid::new("prefs_shortcuts_grid")
                                    .num_columns(2)
                                    .spacing([24.0, 6.0])
                                    .show(ui, |ui| {
                                        ui.label(theme::semibold("Action"));
                                        ui.label(theme::semibold("Shortcut"));
                                        ui.end_row();
                                        for &(act, key) in &rows {
                                            ui.label(act);
                                            ui.label(RichText::new(key).monospace().color(theme::ink_secondary(dark)));
                                            ui.end_row();
                                        }
                                    });
                            });
                        });
                    }
                    PrefsTab::RemoteWorkers => {
                        worker_status::show_contents(ui);
                    }
                }
            });
    }

    /// `Cmd/Ctrl+K` Command Palette & Quick Insert modal: launch views/tools, jump to placed
    /// components in the active model, or search and place components / CMOS standard cells.
    fn command_palette_modal(&mut self, ctx: &egui::Context) {
        if !self.cmd_palette_open {
            return;
        }
        #[derive(Clone)]
        enum Cmd {
            Actions(Vec<ribbon::RibbonAction>),
            JumpComp(u32),
            InsertKind(&'static str),
            InsertStdCell(&'static str),
        }
        struct Entry {
            group: &'static str,
            icon: icons::Icon,
            label: String,
            detail: String,
            shortcut: Option<&'static str>,
            /// why the entry cannot be used now
            disabled: Option<&'static str>,
            cmd: Cmd,
        }

        let q = self.cmd_palette_query.trim().to_lowercase();
        let mut entries: Vec<Entry> = Vec::new();

        // 1. Every command of the ribbon and the app
        let dark = ctx.global_style().visuals.dark_mode;
        for c in ribbon::palette_commands(&self.docs[self.active], self.inspector, dark) {
            if q.is_empty() || [c.label.as_str(), c.group, c.detail].iter().any(|t| t.to_lowercase().contains(&q)) {
                entries.push(Entry {
                    group: c.group,
                    icon: c.icon,
                    label: c.label,
                    detail: c.detail.to_string(),
                    shortcut: c.shortcut,
                    disabled: c.disabled,
                    cmd: Cmd::Actions(c.actions),
                });
            }
        }

        // 2. Placed components in active model
        if !self.home {
            let d = &self.docs[self.active];
            let mut placed: Vec<_> = d
                .project
                .components
                .iter()
                .filter(|c| !q.is_empty() && (c.name.to_lowercase().contains(&q) || c.kind.to_lowercase().contains(&q)))
                .collect();
            placed.sort_by_key(|c| c.name.to_lowercase());
            for c in placed.into_iter().take(12) {
                let kind_lbl = library::def(&c.kind).map(|def| def.name).unwrap_or(c.kind.as_str());
                entries.push(Entry {
                    group: "Jump",
                    icon: icons::kind(&c.kind),
                    label: c.name.clone(),
                    detail: kind_lbl.to_string(),
                    shortcut: None,
                    disabled: None,
                    cmd: Cmd::JumpComp(c.id),
                });
            }
        }

        // 3. Quick Insert components from library + CMOS standard cells
        if !q.is_empty() {
            let mut inserted = 0;
            for e in comp_library::index() {
                if e.hay.contains(&q) {
                    entries.push(Entry {
                        group: "Insert",
                        icon: icons::kind(e.def.kind),
                        label: e.def.name.to_string(),
                        detail: format!("{} · {}", e.def.dim.short(), e.def.cat.name()),
                        shortcut: None,
                        disabled: None,
                        cmd: Cmd::InsertKind(e.def.kind),
                    });
                    inserted += 1;
                    if inserted >= 48 {
                        break;
                    }
                }
            }
            for &name in omp::circuit::stdcells::STDCELL_NAMES {
                let (lbl, summary) = Self::stdcell_meta(name);
                if name.contains(&q) || lbl.to_lowercase().contains(&q) || summary.to_lowercase().contains(&q) {
                    entries.push(Entry {
                        group: "Insert",
                        icon: icons::physics(omp::library::Physics::Electric),
                        label: lbl.to_string(),
                        detail: "CMOS standard cell".into(),
                        shortcut: None,
                        disabled: None,
                        cmd: Cmd::InsertStdCell(name),
                    });
                }
            }
        }

        if !entries.is_empty() {
            self.cmd_palette_idx = self.cmd_palette_idx.min(entries.len() - 1);
        } else {
            self.cmd_palette_idx = 0;
        }

        let mut close = false;
        let mut chosen: Option<Cmd> = None;

        let dark_pal = ctx.global_style().visuals.dark_mode;
        let pal_frame = egui::Frame::new()
            .fill(theme::panel_fill(dark_pal))
            .stroke(egui::Stroke::new(1.0, theme::border_default(dark_pal)))
            .corner_radius(theme::r_lg())
            .shadow(theme::shadow_sheet(dark_pal))
            .inner_margin(egui::Margin::same(12));
        egui::Modal::new(egui::Id::unique("cmd_palette_modal"))
            .frame(pal_frame)
            .backdrop_color(Color32::from_black_alpha(if dark_pal { 112 } else { 64 }))
            .show(ctx, |ui| {
            let dark = ui.visuals().dark_mode;
            ui.set_width(520.0);
            let input_id = egui::Id::unique("cmd_palette_input");
            let mut input_changed = false;
            ui.horizontal(|ui| {
                icons::show(ui, ic::SEARCH, 16.0, theme::accent(dark));
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.cmd_palette_query)
                        .id(input_id)
                        .hint_text("Type a command, view, placed component, or component to insert…")
                        .desired_width(ui.available_width()),
                );
                resp.request_focus();
                input_changed = resp.changed();
            });
            if input_changed {
                self.cmd_palette_idx = 0;
            }
            let mut moved = input_changed;
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                close = true;
            }
            if !entries.is_empty() {
                if ui.input(|i| i.key_pressed(egui::Key::ArrowDown)) {
                    self.cmd_palette_idx = (self.cmd_palette_idx + 1) % entries.len();
                    moved = true;
                }
                if ui.input(|i| i.key_pressed(egui::Key::ArrowUp)) {
                    self.cmd_palette_idx = (self.cmd_palette_idx + entries.len() - 1) % entries.len();
                    moved = true;
                }
                if ui.input(|i| i.key_pressed(egui::Key::Enter)) && entries[self.cmd_palette_idx].disabled.is_none() {
                    chosen = Some(entries[self.cmd_palette_idx].cmd.clone());
                }
            }
            ui.separator();
            egui::ScrollArea::vertical().id_salt("cmd_palette_list").max_height(340.0).show(ui, |ui| {
                if entries.is_empty() {
                    ui.label(RichText::new("No matching commands or components.").weak());
                }
                for (i, e) in entries.iter().enumerate() {
                    let sel = i == self.cmd_palette_idx;
                    let row = ui.horizontal(|ui| {
                        let bg = if sel { Some(theme::tree_sel_bg_for(dark)) } else { None };
                        let fg = if e.disabled.is_some() {
                            ui.visuals().weak_text_color()
                        } else if sel {
                            theme::tree_sel_fg(dark)
                        } else {
                            ui.visuals().text_color()
                        };
                        let r = ui.add(
                            egui::Button::selectable(
                                sel,
                                (icons::atom_colored(e.icon, 15.0, fg), RichText::new(&e.label).color(fg)),
                            )
                            .fill(bg.unwrap_or(Color32::TRANSPARENT)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if let Some(key) = e.shortcut {
                                ui.label(RichText::new(key).small().monospace().weak());
                            }
                            ui.label(RichText::new(e.disabled.unwrap_or(&e.detail)).small().weak());
                            ui.label(RichText::new(e.group).small().color(theme::accent(dark)));
                        });
                        r
                    });
                    if sel && moved {
                        row.response.scroll_to_me(None);
                    }
                    if row.inner.clicked() && e.disabled.is_none() {
                        chosen = Some(e.cmd.clone());
                    }
                }
            });
            ui.separator();
            ui.label(RichText::new("↑↓ navigate · Enter run/place · Esc close").small().weak());
        });

        if close || chosen.is_some() {
            self.cmd_palette_open = false;
        }
        if let Some(cmd) = chosen {
            match cmd {
                Cmd::Actions(actions) => {
                    use ribbon::RibbonAction as A;
                    let stays_home = actions.iter().all(|a| {
                        matches!(
                            a,
                            A::OpenSheet(_)
                                | A::Preferences(_)
                                | A::NewModel
                                | A::OpenModel
                                | A::GoHome
                                | A::OpenHardware
                                | A::OpenRemoteWorkers
                        )
                    });
                    if !stays_home {
                        self.home = false;
                    }
                    self.dispatch_ribbon_actions(ctx, actions);
                }
                Cmd::JumpComp(id) => {
                    self.home = false;
                    self.inspector = ribbon::InspectorPage::Selection;
                    self.lib_open = false;
                    let d = &mut self.docs[self.active];
                    d.set_workspace(ribbon::Workspace::Model);
                    if d.model_sub == ribbon::ModelSubView::View3d {
                        d.model_sub = if d.has_geometry() {
                            d.canvas.fit_request = true;
                            ribbon::ModelSubView::Split
                        } else {
                            ribbon::ModelSubView::Map
                        };
                    }
                    d.view = View::Map;
                    d.canvas.selected = Some(Selection::Comp(id));
                    d.canvas.multi.clear();
                    d.canvas.props_open = true;
                    d.canvas.props_decided = true;
                    d.canvas.focus_comp = Some(id);
                    d.canvas.focus_if_offscreen = false;
                }
                Cmd::InsertKind(kind) => {
                    self.home = false;
                    let d = &mut self.docs[self.active];
                    d.set_workspace(ribbon::Workspace::Model);
                    if d.model_sub == ribbon::ModelSubView::View3d {
                        d.model_sub = if d.has_geometry() {
                            d.canvas.fit_request = true;
                            ribbon::ModelSubView::Split
                        } else {
                            ribbon::ModelSubView::Map
                        };
                    }
                    d.view = View::Map;
                    d.canvas.placing = Some(kind);
                    d.canvas.placing_sub = None;
                }
                Cmd::InsertStdCell(name) => {
                    self.home = false;
                    Self::place_stdcell(&mut self.docs[self.active], name);
                }
            }
        }
    }

    /// Component reference grouped by primary physics (the first physics of a component, which lists
    /// the primary one first for multi-physics components): (physics name, indexes into the library),
    /// both sorted alphabetically. Cached for the session.
    fn comp_groups(ctx: &egui::Context) -> std::sync::Arc<Vec<(&'static str, Vec<usize>)>> {
        let key = egui::Id::unique("omp_comp_groups");
        if let Some(g) = ctx.data_mut(|d| d.get_temp::<std::sync::Arc<Vec<(&'static str, Vec<usize>)>>>(key)) {
            return g;
        }
        let lib = library::library();
        let mut groups: Vec<(&'static str, Vec<usize>)> = vec![];
        for (i, d) in lib.iter().enumerate() {
            let name = d.physics().first().map(|p| p.name()).unwrap_or("Other");
            match groups.iter_mut().find(|(n, _)| *n == name) {
                Some((_, v)) => v.push(i),
                None => groups.push((name, vec![i])),
            }
        }
        groups.sort_by_key(|(n, _)| n.to_lowercase());
        for (_, v) in groups.iter_mut() {
            v.sort_by_key(|i| lib[*i].name.to_lowercase());
        }
        let g = std::sync::Arc::new(groups);
        ctx.data_mut(|d| d.insert_temp(key, g.clone()));
        g
    }

    /// Pre-lowercased full-text search index for manual sections and component reference pages.
    /// Built once per session and cached in egui temporary data.
    fn manual_search_index(ctx: &egui::Context) -> std::sync::Arc<(Vec<(String, String)>, Vec<String>)> {
        let key = egui::Id::unique("omp_manual_search_index");
        if let Some(idx) = ctx.data_mut(|d| d.get_temp::<std::sync::Arc<(Vec<(String, String)>, Vec<String>)>>(key)) {
            return idx;
        }
        let sections: Vec<(String, String)> = omp::docs::manual()
            .into_iter()
            .map(|(t, body)| {
                let mut text = body.to_lowercase();
                if t == "Finite element parts" {
                    for e in omp::fe::ELEMENTS {
                        text.push('\n');
                        text.push_str(&e.label.to_lowercase());
                        text.push(' ');
                        text.push_str(&e.chrono.to_lowercase());
                    }
                }
                (t.to_lowercase(), text)
            })
            .collect();
        let lib = library::library();
        let comps: Vec<String> = lib
            .iter()
            .map(|d| {
                let doc = omp::docs::component_doc(d);
                let mut buf = String::with_capacity(512);
                buf.push_str(&d.name.to_lowercase());
                buf.push('\n');
                buf.push_str(&d.kind.to_lowercase());
                buf.push('\n');
                buf.push_str(&d.physics_ref().to_lowercase());
                buf.push('\n');
                buf.push_str(&d.dim.name().to_lowercase());
                buf.push(' ');
                buf.push_str(&d.cat.name().to_lowercase());
                if !doc.summary.is_empty() {
                    buf.push('\n');
                    buf.push_str(&doc.summary.to_lowercase());
                }
                for (n, t) in &doc.interfaces {
                    buf.push('\n');
                    buf.push_str(&n.to_lowercase());
                    buf.push(' ');
                    buf.push_str(&t.to_lowercase());
                }
                for (g, l, t, def, h) in &doc.params {
                    buf.push('\n');
                    buf.push_str(&g.to_lowercase());
                    buf.push(' ');
                    buf.push_str(&l.to_lowercase());
                    buf.push(' ');
                    buf.push_str(&t.to_lowercase());
                    buf.push(' ');
                    buf.push_str(&def.to_lowercase());
                    if !h.is_empty() {
                        buf.push(' ');
                        buf.push_str(&h.to_lowercase());
                    }
                }
                if let Some(ch) = omp::mcp::channels::channels_of(d.kind) {
                    for (n, u) in &ch {
                        buf.push('\n');
                        buf.push_str(&n.to_lowercase());
                        if !u.is_empty() {
                            buf.push(' ');
                            buf.push_str(&u.to_lowercase());
                        }
                    }
                }
                if !doc.notes.is_empty() {
                    buf.push('\n');
                    buf.push_str(&doc.notes.to_lowercase());
                }
                buf
            })
            .collect();
        let idx = std::sync::Arc::new((sections, comps));
        ctx.data_mut(|d| d.insert_temp(key, idx.clone()));
        idx
    }

    fn manual_window(&mut self, ctx: &egui::Context) {
        // links clicked in the example descriptions of the example library
        if let Some(l) = ctx.data_mut(|d| d.remove_temp::<markdown::DocLink>(egui::Id::unique("omp_doc_nav"))) {
            self.follow_doc_link(ctx, l);
        }
        let Some((mut sec, mut comp)) = self.manual else { return };
        let mut open = true;
        let mut nav: Option<markdown::DocLink> = None;
        let mut comp_act: Option<CompDocAction> = None;
        let sections = omp::docs::manual();
        let groups = Self::comp_groups(ctx);
        let search_index = Self::manual_search_index(ctx);
        // a component opened by a link: unfold its group once
        let reveal: Option<String> = ctx.data_mut(|d| d.remove_temp::<String>(egui::Id::unique("omp_man_reveal")));
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ManualPage {
            Section(usize),
            Comp(&'static str),
        }
        detach::native_window(ctx, "manual", "OpenMultiPhysics documentation", [980.0, 680.0], &mut open, |ui| {
            let lib = library::library();
            let (ref sec_index, ref comp_index) = *search_index;
            let search_id = egui::Id::unique("manual_search_input");
            if ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::F)) {
                ui.memory_mut(|m| m.request_focus(search_id));
            }
            let mut matching_sections: Vec<(usize, usize)> = Vec::new();
            let mut matching_groups: Vec<(&'static str, Vec<usize>)> = Vec::new();
            let mut matching_pages: Vec<ManualPage> = Vec::new();
            let mut q = String::new();

            ui.horizontal_wrapped(|ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut self.manual_filter)
                        .id(search_id)
                        .hint_text("Search manual sections and component docs…")
                        .desired_width(280.0_f32.min((ui.available_width() - 40.0).max(140.0))),
                );
                if !self.manual_filter.is_empty() {
                    let esc_clear = resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape));
                    if esc_clear || icons::tool_button(ui, ic::CLOSE, 13.0, "Clear search (Esc)").clicked() {
                        self.manual_filter.clear();
                        self.manual_match = 0;
                        self.manual_page_matches = 0;
                        self.manual_scroll_to_match = false;
                    }
                }

                q = self.manual_filter.trim().to_lowercase();
                if q.is_empty() {
                    for i in 0..sections.len() {
                        matching_sections.push((i, 0));
                    }
                    for (gname, idx) in groups.iter() {
                        matching_groups.push((*gname, idx.clone()));
                    }
                } else {
                    for (i, (title_l, body_l)) in sec_index.iter().enumerate() {
                        let hits = markdown::count_ci_matches(title_l, &q) + markdown::count_ci_matches(body_l, &q);
                        if hits > 0 {
                            matching_sections.push((i, hits));
                            matching_pages.push(ManualPage::Section(i));
                        }
                    }
                    for (gname, idx) in groups.iter() {
                        let shown: Vec<usize> = idx
                            .iter()
                            .copied()
                            .filter(|&i| comp_index.get(i).is_some_and(|text| text.contains(&q)))
                            .collect();
                        if !shown.is_empty() {
                            for &i in &shown {
                                matching_pages.push(ManualPage::Comp(lib[i].kind));
                            }
                            matching_groups.push((*gname, shown));
                        }
                    }
                }

                if q != self.manual_last_query {
                    self.manual_last_query = q.clone();
                    self.manual_match = 0;
                    self.manual_scroll_to_match = !q.is_empty();
                    if !q.is_empty() {
                        let cur = match comp {
                            Some(k) => ManualPage::Comp(k),
                            None => ManualPage::Section(sec),
                        };
                        if !matching_pages.contains(&cur)
                            && let Some(&first) = matching_pages.first()
                        {
                            match first {
                                ManualPage::Section(i) => {
                                    sec = i;
                                    comp = None;
                                }
                                ManualPage::Comp(k) => {
                                    comp = Some(k);
                                }
                            }
                        }
                    }
                }

                if !q.is_empty() {
                    let enter_pressed = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let shift = ui.input(|i| i.modifiers.shift);
                    let mut step_prev = enter_pressed && shift;
                    let mut step_next = enter_pressed && !shift;
                    if enter_pressed {
                        resp.request_focus();
                    }
                    let has_any = !matching_pages.is_empty();
                    if ui
                        .add_enabled(
                            has_any,
                            egui::Button::new(icons::atom_sized(ic::CHEVRON_LEFT, 13.0)).frame_when_inactive(false),
                        )
                        .on_hover_text("Previous match (Shift+Enter)")
                        .clicked()
                    {
                        step_prev = true;
                    }
                    if ui
                        .add_enabled(
                            has_any,
                            egui::Button::new(icons::atom_sized(ic::CHEVRON_RIGHT, 13.0)).frame_when_inactive(false),
                        )
                        .on_hover_text("Next match (Enter)")
                        .clicked()
                    {
                        step_next = true;
                    }
                    let cur_page = match comp {
                        Some(k) => ManualPage::Comp(k),
                        None => ManualPage::Section(sec),
                    };
                    if step_next && has_any {
                        if self.manual_page_matches > 0 && self.manual_match + 1 < self.manual_page_matches {
                            self.manual_match += 1;
                            self.manual_scroll_to_match = true;
                        } else {
                            let pos = matching_pages.iter().position(|p| *p == cur_page);
                            let next = match pos {
                                Some(k) => matching_pages[(k + 1) % matching_pages.len()],
                                None => matching_pages[0],
                            };
                            match next {
                                ManualPage::Section(i) => {
                                    sec = i;
                                    comp = None;
                                }
                                ManualPage::Comp(k) => {
                                    comp = Some(k);
                                }
                            }
                            self.manual_match = 0;
                            self.manual_scroll_to_match = true;
                        }
                    } else if step_prev && has_any {
                        if self.manual_page_matches > 0 && self.manual_match > 0 {
                            self.manual_match -= 1;
                            self.manual_scroll_to_match = true;
                        } else {
                            let pos = matching_pages.iter().position(|p| *p == cur_page);
                            let prev = match pos {
                                Some(k) => matching_pages[(k + matching_pages.len() - 1) % matching_pages.len()],
                                None => matching_pages[matching_pages.len() - 1],
                            };
                            match prev {
                                ManualPage::Section(i) => {
                                    sec = i;
                                    comp = None;
                                }
                                ManualPage::Comp(k) => {
                                    comp = Some(k);
                                }
                            }
                            self.manual_match = 0;
                            self.manual_scroll_to_match = true;
                        }
                    }

                    let n_pages = matching_pages.len();
                    let status = if n_pages == 0 {
                        "No matches".to_string()
                    } else if self.manual_page_matches > 0 {
                        let cur_m = self.manual_match.min(self.manual_page_matches - 1) + 1;
                        format!(
                            "{cur_m}/{} on page · {n_pages} matching {}",
                            self.manual_page_matches,
                            if n_pages == 1 { "page" } else { "pages" }
                        )
                    } else {
                        format!("{n_pages} matching {}", if n_pages == 1 { "page" } else { "pages" })
                    };
                    ui.label(RichText::new(status).small().weak());
                }
            });
            ui.separator();

            egui::Panel::left("man_toc").default_size(260.0).resizable(true).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if !matching_sections.is_empty() || q.is_empty() {
                        ui.label(RichText::new("Manual").strong());
                        for &(i, hits) in &matching_sections {
                            let title = sections[i].0;
                            let label =
                                if !q.is_empty() && hits > 0 { format!("{title} ({hits})") } else { title.to_string() };
                            if ui.selectable_label(comp.is_none() && sec == i, label).clicked() {
                                sec = i;
                                comp = None;
                                self.manual_match = 0;
                                self.manual_scroll_to_match = !q.is_empty();
                            }
                        }
                    }
                    if !matching_groups.is_empty() || q.is_empty() {
                        if !matching_sections.is_empty() || q.is_empty() {
                            ui.add_space(8.0);
                        }
                        ui.label(RichText::new("Component reference").strong());
                        for (gname, shown) in &matching_groups {
                            let id = egui::Id::unique(("man_phys_group", *gname));
                            // `reveal` is taken once, so a link unfolds the group in one frame and the user can fold it again
                            let revealed =
                                reveal.as_ref().is_some_and(|k| shown.iter().any(|i| lib[*i].kind == k.as_str()));
                            let mut h = egui::CollapsingHeader::new(
                                RichText::new(format!("{gname} ({})", shown.len())).strong(),
                            )
                            .id_salt(id)
                            .default_open(false);
                            if !q.is_empty() || revealed {
                                h = h.open(Some(true));
                            }
                            h.show(ui, |ui| {
                                for i in shown {
                                    let d = &lib[*i];
                                    if ui
                                        .selectable_label(
                                            comp == Some(d.kind),
                                            (icons::atom(icons::kind(d.kind)), d.name),
                                        )
                                        .clicked()
                                    {
                                        comp = Some(d.kind);
                                        self.manual_match = 0;
                                        self.manual_scroll_to_match = !q.is_empty();
                                    }
                                }
                            });
                        }
                    }
                    if !q.is_empty() && matching_sections.is_empty() && matching_groups.is_empty() {
                        ui.label(RichText::new("No matching sections or components.").weak());
                    }
                });
            });
            let mut search = markdown::SearchHighlight {
                query_lower: &q,
                active: self.manual_match,
                scroll_to_active: self.manual_scroll_to_match,
                count: 0,
            };
            egui::ScrollArea::vertical().id_salt("man_body").show(ui, |ui| match comp.and_then(omp::library::def) {
                Some(d) => nav = Self::doc_page_search(ui, d, &mut search, &mut comp_act),
                None => {
                    if let Some((t, body)) = sections.get(sec) {
                        ui.heading(*t);
                        ui.add_space(6.0);
                        nav = markdown::show_search(ui, ("man_sec", sec), body, &mut search);
                        if *t == "Finite element parts" {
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
            self.manual_page_matches = search.count;
            if self.manual_page_matches > 0 && self.manual_match >= self.manual_page_matches {
                self.manual_match = self.manual_page_matches - 1;
            }
            self.manual_scroll_to_match = false;
        });
        self.manual = if open { Some((sec, comp)) } else { None };
        if let Some(act) = comp_act {
            self.handle_comp_doc_action(ctx, act);
        } else if let Some(l) = nav {
            self.follow_doc_link(ctx, l);
        }
    }

    fn screenshot_step(&mut self, ctx: &egui::Context) {
        let running = self.docs.iter().any(|d| d.running() || d.rt_running() || d.saving() || d.preview_rx.is_some())
            || self.autorun;
        let Some((path, frames)) = &mut self.shot else { return };
        if *frames == u32::MAX {
            if !std::path::Path::new(path.as_str()).exists() {
                ctx.request_repaint();
                return;
            }
            self.allow_close = true;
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
        if let Some(w) = self.examples.thumb_worker.take() {
            idle &= w.shutdown();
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
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        if let Some(script) = &mut self.input_script {
            script.feed(ctx, raw);
            if script.take_quit_requested() {
                self.allow_close = true;
            }
        }
    }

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
        let mut completed_saves: Vec<(u64, PathBuf)> = Vec::new();
        for (i, d) in self.docs.iter_mut().enumerate() {
            d.poll(i == active);
            if let Some(p) = d.just_saved.take() {
                completed_saves.push((d.id, p));
            }
            // pause animations, frame export and audio of models not shown in the Results view
            if self.home || i != active || d.view != View::Results {
                d.rview.pause();
            }
        }
        for (doc_id, p) in completed_saves {
            self.add_recent(&p);
            if let Some((pid, then)) = self.pending_after_save
                && pid == doc_id
            {
                self.pending_after_save = None;
                match then {
                    AfterSave::Nothing => {}
                    AfterSave::CloseTab => {
                        if let Some(idx) = self.docs.iter().position(|d| d.id == doc_id) {
                            self.close_doc(idx);
                        }
                    }
                    AfterSave::Quit => self.save_all_and_quit(&ctx),
                }
            }
        }
        if let Some((pid, _)) = self.pending_after_save
            && !self.docs.iter().any(|d| d.id == pid && d.saving())
        {
            self.pending_after_save = None;
        }
        if let Some(shot_msg) = ctx.data_mut(|m| m.remove_temp::<(bool, String)>(egui::Id::unique("omp_shot_msg"))) {
            self.docs[self.active].messages.push(shot_msg);
        }
        if !self.docs[self.active].saving() {
            let jobs = self.assistant.take_jobs();
            if !jobs.is_empty() {
                self.home = false;
                for job in jobs {
                    self.docs[self.active].run_job(job);
                }
            }
        }
        {
            let may_have_edited = ctx.input(|i| {
                i.pointer.any_down()
                    || i.pointer.any_pressed()
                    || i.pointer.any_released()
                    || i.events
                        .iter()
                        .any(|e| !matches!(e, egui::Event::PointerMoved(_) | egui::Event::MouseWheel { .. }))
            });
            let d = &mut self.docs[self.active];
            d.refresh_flags(may_have_edited);
        }
        if !self.home
            && self.docs[self.active].view == View::Realtime
            && self.docs[self.active].rt_running()
            && !self.docs[self.active].rt.paused
        {
            ctx.request_repaint();
        } else if self.docs.iter().enumerate().any(|(i, d)| {
            d.running()
                || d.rt_running()
                || d.saving()
                || d.preview_rx.is_some()
                || (i == self.active
                    && (d.changed_at.is_some()
                        || ((self.show_geom_editor || d.workspace == ribbon::Workspace::Geometry)
                            && d.geom_editor.has_active_job())))
        }) {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        self.handle_keys(&ctx);
        self.handle_drops(&ctx);
        // ask before quitting with unsaved changes
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close && self.docs.iter().any(|d| d.has_unsaved_work()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending = Some(Pending::Quit);
        }
        self.screenshot_step(&ctx);
        viewkit::poll_chart_image(&ctx);
        if viewkit::take_show_log_request(&ctx) {
            self.home = false;
            self.open_msgs(BottomTab::Messages);
        }
        if viewkit::take_run_request(&ctx) {
            self.request_run(doc::RunKind::Regular);
        }
        if export_menu::take_open_request(&ctx) {
            self.close_active_sheet(&ctx);
            self.sheet = ribbon::ActiveSheet::Export;
        }
        for d in &mut self.docs {
            if let Some(text) = d.alert.take() {
                self.alert = Some(text);
            }
        }
        // 1) Top application bar (brand, File, Save/Undo/Redo, tabs, +, Assistant, Prefs, Help)
        self.title_bar(ui);
        self.alert_banner(ui);
        let mut ribbon_actions: Vec<ribbon::RibbonAction> = Vec::new();
        // 2) Bottom 26 px status bar (always visible at the very bottom)
        {
            let cad_problem = {
                let d = &mut self.docs[self.active];
                cad_workspace::cad_problem_for_project(&mut d.geom_editor, &d.project)
            };
            let d = &self.docs[self.active];
            ribbon::show_status_bar(
                ui,
                d,
                self.home,
                self.msgs_open,
                self.bottom,
                &self.hw_label,
                self.unseen_err_msgs,
                cad_problem.as_deref(),
                &mut ribbon_actions,
            );
        }
        if self.home {
            self.home_page(ui);
        } else {
            if let Some(w) = &self.examples.thumb_worker {
                w.clear_wanted();
            }
            {
                let d = &mut self.docs[self.active];
                d.sync_workspace_from_view();
                let nerr_msgs = d.messages.iter().filter(|m| m.0).count();
                if self.msgs_seen.0 == d.id {
                    if d.canvas.props_clicked {
                        d.canvas.props_clicked = false;
                        d.canvas.props_open = true;
                        self.inspector = ribbon::InspectorPage::Selection;
                        self.lib_open = false;
                    } else if d.canvas.selected.is_some()
                        && d.canvas.selected != self.msgs_seen.2
                        && !d.canvas.props_decided
                    {
                        d.canvas.props_open = true;
                        self.inspector = ribbon::InspectorPage::Selection;
                        self.lib_open = false;
                    }
                    if nerr_msgs > self.msgs_seen.1
                        && !(self.msgs_open && matches!(self.bottom, BottomTab::Messages | BottomTab::AllModels))
                    {
                        self.unseen_err_msgs = self.unseen_err_msgs.saturating_add(nerr_msgs - self.msgs_seen.1);
                    }
                } else {
                    self.unseen_err_msgs = 0;
                }
                if (self.msgs_open && matches!(self.bottom, BottomTab::Messages | BottomTab::AllModels))
                    || nerr_msgs == 0
                {
                    self.unseen_err_msgs = 0;
                }
                d.canvas.props_decided = false;
                self.msgs_seen = (d.id, nerr_msgs, d.canvas.selected.clone());
            }
            // Leave Live workspace only outside the Realtime workflow when unsupported.
            {
                let d = &mut self.docs[self.active];
                if d.workspace == ribbon::Workspace::Live
                    && !d.rt_running()
                    && d.workflow != ribbon::Workflow::Realtime
                    && (d.project.study.kind != omp::model::StudyKind::Transient || !d.live_supported())
                {
                    d.set_workspace(ribbon::Workspace::Model);
                }
            }
            // 3) Workflow ribbon (Study block | Tabs + Groups | Run block)
            ribbon::show_ribbon(
                ui,
                &self.docs[self.active],
                self.inspector,
                self.render_state.is_some(),
                &mut ribbon_actions,
            );
            let modal_open = self.pending.is_some()
                || self.doc_kind.is_some()
                || self.cmd_palette_open
                || self.robot_import.is_some();
            let mut rt_launch = false;
            let mut open_examples_home = false;
            let OmpApp {
                docs,
                active,
                lib_filter,
                lib_open,
                lib_physics,
                bottom,
                doc_kind,
                new_param,
                msgs_open,
                show_geom_editor,
                clipboard,
                inspector,
                project_tree_open,
                tree_auto_closed,
                assistant,
                render_state,
                sheet,
                script_cli_mode,
                script_status,
                ..
            } = self;
            // Strict single-source sync between lib_open and InspectorPage::Library.
            *lib_open = *inspector == ribbon::InspectorPage::Library;
            // 4) Collapsible 216 px bottom drawer above the status bar (Model check / Log / Jobs / Open models)
            if *msgs_open {
                let max_h = (ctx.content_rect().height() * 0.45).max(160.0);
                let mut close = false;
                let mut goto = None;
                let mut issue_focus = None;
                egui::Panel::bottom("diagnostics_drawer")
                    .default_size(theme::H_DRAWER.min(max_h))
                    .min_size(120.0)
                    .max_size(max_h)
                    .resizable(true)
                    .show(ui, |ui| {
                        (goto, close, issue_focus) = model_info::bottom_drawer(ui, docs, *active, bottom);
                    });
                if let Some(i) = goto {
                    *active = i;
                }
                if let Some(focus) = issue_focus {
                    *sheet = ribbon::ActiveSheet::None;
                    if focus == model_info::IssueFocus::Selection {
                        *inspector = ribbon::InspectorPage::Selection;
                        *lib_open = false;
                    }
                }
                if close {
                    *msgs_open = false;
                }
            }
            let d = &mut docs[*active];
            let is_canvas = d.is_canvas_view();
            let show_tree = d.workspace == ribbon::Workspace::Model;
            // 5) Project Tree on the left (only accessible when the Model tab is active).
            if show_tree {
                let tree_out = model_tree::show_project_tree(
                    ui,
                    d,
                    project_tree_open,
                    tree_auto_closed,
                    is_canvas,
                    &mut ribbon_actions,
                );
                if let Some(aid) = tree_out.open_geom {
                    d.geom_editor.select_asset(&d.project, aid);
                    d.geom_editor.fit_requested = true;
                    d.set_workspace(ribbon::Workspace::Geometry);
                }
                if let Some(sub_id) = tree_out.enter_sub
                    && d.canvas.enter_instance(&mut d.project, sub_id)
                {
                    d.model_sub = ribbon::ModelSubView::Subassembly;
                    d.touch();
                }
                if tree_out.open_model_info {
                    d.canvas.selected = None;
                    d.canvas.multi.clear();
                    d.canvas.show_info = true;
                    *inspector = ribbon::InspectorPage::ModelInfo;
                    *lib_open = false;
                }
                if d.canvas.props_clicked {
                    d.canvas.props_clicked = false;
                    d.canvas.props_open = true;
                    *inspector = ribbon::InspectorPage::Selection;
                    *lib_open = false;
                }
            }
            // Compute unobstructed free canvas rectangle for camera/map fitting.
            let insp_active = *lib_open
                || d.canvas.props_showing()
                || d.canvas.show_info
                || *inspector != ribbon::InspectorPage::None;
            let stage_avail = ui.available_rect_before_wrap();
            let free_rect = viewkit::free_canvas_rect(stage_avail, show_tree && *project_tree_open, insp_active);
            ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_free_canvas_rect"), free_rect));
            // 6) Inline AI Assistant inside the single right-hand inspector (available across all workspaces).
            if *inspector == ribbon::InspectorPage::Assistant {
                let max_w = (ctx.content_rect().width() * 0.45).max(300.0);
                let active_ctx = assistant::ActiveModelCtx {
                    doc_id: d.id,
                    geom_rev: d.geom_rev,
                    project: &d.project,
                    path: d.path.as_deref(),
                    design_log: d.design_log.as_slice(),
                };
                egui::Panel::right(egui::Id::unique("assistant_inspector_panel"))
                    .default_size(theme::W_INSPECTOR.min(max_w))
                    .min_size(280.0)
                    .max_size(max_w)
                    .resizable(true)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(theme::semibold("Assistant").size(13.0).color(theme::ink_primary(ui.visuals().dark_mode)));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 12.0)).frame_when_inactive(false))
                                    .on_hover_text("Close assistant")
                                    .clicked()
                                {
                                    *inspector = ribbon::InspectorPage::None;
                                }
                                if ui
                                    .add(egui::Button::new(icons::atom_sized(ic::POP_OUT, 12.0)).frame_when_inactive(false))
                                    .on_hover_text("Pop out into a separate window")
                                    .clicked()
                                {
                                    *inspector = ribbon::InspectorPage::None;
                                    assistant.open = true;
                                }
                            });
                        });
                        ui.separator();
                        assistant.show_contents(ui, Some(&active_ctx));
                    });
            }
            match d.workspace {
                ribbon::Workspace::Geometry => {
                    geom_editor::show_embedded(ui, d, render_state.as_ref(), *inspector, &mut ribbon_actions);
                }
                ribbon::Workspace::Model => {
                    if *inspector == ribbon::InspectorPage::Assistant {
                        // Inline Assistant occupies the single right-hand inspector slot.
                    } else if *inspector == ribbon::InspectorPage::Library {
                        let lib_max = (ctx.content_rect().width() * 0.40).max(260.0);
                        let mut open_flag = true;
                        egui::Panel::right(egui::Id::unique("library_inspector_panel"))
                            .default_size(theme::W_INSPECTOR.min(lib_max))
                            .min_size(240.0)
                            .max_size(lib_max)
                            .resizable(true)
                            .show(ui, |ui| Self::library_panel(ui, d, lib_filter, lib_physics, &mut open_flag));
                        if !open_flag {
                            *lib_open = false;
                            *inspector = ribbon::InspectorPage::None;
                        }
                    } else if d.canvas.props_showing()
                        || d.canvas.show_info
                        || matches!(*inspector, ribbon::InspectorPage::Selection | ribbon::InspectorPage::ModelInfo)
                    {
                        if d.canvas.props_showing() {
                            d.canvas.show_info = false;
                        }
                        let max_w = (ctx.content_rect().width() * 0.45).max(280.0);
                        egui::Panel::right(egui::Id::unique("props_side_panel"))
                            .default_size(theme::W_INSPECTOR.min(max_w))
                            .min_size(240.0)
                            .max_size(max_w)
                            .resizable(true)
                            .show(ui, |ui| Self::props_panel(ui, d, doc_kind, show_geom_editor, bottom, msgs_open));
                        if !d.canvas.props_showing() && !d.canvas.show_info {
                            if matches!(*inspector, ribbon::InspectorPage::Selection | ribbon::InspectorPage::ModelInfo) {
                                *inspector = ribbon::InspectorPage::None;
                            }
                        }
                    }
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::canvas_fill(ui.visuals().dark_mode)))
                        .show(ui, |ui| {
                            if subasm::breadcrumb(ui, d) {
                                d.touch();
                            }
                            if !d.results.is_empty() {
                                d.canvas.rlt_toolbar(ui, &d.results);
                            }
                            if !d.has_geometry()
                                && matches!(d.model_sub, ribbon::ModelSubView::Split | ribbon::ModelSubView::View3d)
                            {
                                d.model_sub = ribbon::ModelSubView::Map;
                            }
                            match d.model_sub {
                                ribbon::ModelSubView::View3d => {
                                    Self::preview_panel(ui, d);
                                }
                                ribbon::ModelSubView::Split => {
                                    let dark_s = ui.visuals().dark_mode;
                                    let avail = ui.available_rect_before_wrap();
                                    let w = avail.width().max(1.0);
                                    d.model_split = d.model_split.clamp(0.18, 0.82);
                                    let split_x = (avail.left() + w * d.model_split).round();
                                    let left_r = egui::Rect::from_min_max(avail.min, egui::pos2((split_x - 2.0).max(avail.left() + 60.0), avail.max.y));
                                    let right_r = egui::Rect::from_min_max(egui::pos2((split_x + 2.0).min(avail.right() - 60.0), avail.min.y), avail.max);
                                    let issues = d.issues.clone();
                                    d.canvas.set_rlt_data(&d.results);
                                    ui.scope_builder(egui::UiBuilder::new().max_rect(left_r), |ui| {
                                        if d.canvas.show(ui, &mut d.project, &issues, clipboard) {
                                            d.touch();
                                        }
                                    });
                                    let cout = d.canvas.out;
                                    if cout.open_library {
                                        ribbon_actions.push(ribbon::RibbonAction::ToggleInspector(ribbon::InspectorPage::Library));
                                    }
                                    if cout.add_geometry {
                                        ribbon_actions.push(ribbon::RibbonAction::AddGeometry);
                                    }
                                    if cout.open_examples {
                                        open_examples_home = true;
                                    }
                                    if cout.import_robot {
                                        ribbon_actions.push(ribbon::RibbonAction::OpenRobotImport);
                                    }
                                    if cout.open_pcb_review {
                                        ribbon_actions.push(ribbon::RibbonAction::OpenSheet(ribbon::ActiveSheet::PcbReview));
                                    }
                                    ui.scope_builder(egui::UiBuilder::new().max_rect(right_r), |ui| {
                                        Self::preview_panel(ui, d);
                                    });
                                    // Interactive draggable vertical split divider with hover grip handle
                                    let sep_rect = egui::Rect::from_min_max(
                                        egui::pos2(split_x - 4.0, avail.top()),
                                        egui::pos2(split_x + 4.0, avail.bottom()),
                                    );
                                    let sep_resp = ui.interact(
                                        sep_rect,
                                        egui::Id::unique(("model_split_handle", d.id)),
                                        egui::Sense::click_and_drag(),
                                    );
                                    let active_sep = sep_resp.hovered() || sep_resp.dragged();
                                    if active_sep {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                                    }
                                    if sep_resp.double_clicked() {
                                        d.model_split = 0.5;
                                    } else if sep_resp.dragged()
                                        && let Some(pos) = ui.ctx().pointer_interact_pos()
                                    {
                                        d.model_split = ((pos.x - avail.left()) / w).clamp(0.18, 0.82);
                                    }
                                    let line_col = if active_sep {
                                        theme::accent(dark_s)
                                    } else {
                                        theme::border_default(dark_s)
                                    };
                                    let line_w = if active_sep { 2.0 } else { 1.0 };
                                    ui.painter().vline(split_x, avail.y_range(), egui::Stroke::new(line_w, line_col));
                                    if active_sep {
                                        let pill = egui::Rect::from_center_size(
                                            egui::pos2(split_x, avail.center().y),
                                            egui::vec2(10.0, 40.0),
                                        );
                                        ui.painter().rect(
                                            pill,
                                            theme::r_md() as f32,
                                            theme::panel_fill(dark_s),
                                            egui::Stroke::new(1.0, theme::accent(dark_s)),
                                            egui::StrokeKind::Inside,
                                        );
                                        for dy in [-7.0_f32, 0.0, 7.0] {
                                            ui.painter().circle_filled(
                                                egui::pos2(split_x, pill.center().y + dy),
                                                1.3,
                                                theme::accent(dark_s),
                                            );
                                        }
                                    }
                                    let _ = sep_resp.on_hover_text("Drag to resize split · Double-click to reset");
                                }
                                ribbon::ModelSubView::Map | ribbon::ModelSubView::Subassembly => {
                                    let issues = d.issues.clone();
                                    d.canvas.set_rlt_data(&d.results);
                                    if d.canvas.show(ui, &mut d.project, &issues, clipboard) {
                                        d.touch();
                                    }
                                    let cout = d.canvas.out;
                                    if cout.open_library {
                                        ribbon_actions.push(ribbon::RibbonAction::ToggleInspector(ribbon::InspectorPage::Library));
                                    }
                                    if cout.add_geometry {
                                        ribbon_actions.push(ribbon::RibbonAction::AddGeometry);
                                    }
                                    if cout.open_examples {
                                        open_examples_home = true;
                                    }
                                    if cout.import_robot {
                                        ribbon_actions.push(ribbon::RibbonAction::OpenRobotImport);
                                    }
                                    if cout.open_pcb_review {
                                        ribbon_actions.push(ribbon::RibbonAction::OpenSheet(ribbon::ActiveSheet::PcbReview));
                                    }
                                }
                            }
                            if d.canvas.props_clicked {
                                d.canvas.props_clicked = false;
                                d.canvas.props_open = true;
                                *inspector = ribbon::InspectorPage::Selection;
                                *lib_open = false;
                                ui.ctx().request_repaint();
                            }
                        });
                }
                ribbon::Workspace::Study => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)).inner_margin(egui::Margin::same(14)))
                        .show(ui, |ui| match d.study_sub {
                            ribbon::StudySubView::Run => {
                                let completed = d.completed_cases();
                                if props::run_setup_with_status(ui, &mut d.project, &completed, d.id) {
                                    d.touch();
                                }
                            }
                            ribbon::StudySubView::Outputs => {
                                if props::outputs_setup(ui, &mut d.project) {
                                    d.touch();
                                }
                            }
                        });
                }
                ribbon::Workspace::CaseSetup => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)).inner_margin(egui::Margin::same(14)))
                        .show(ui, |ui| match d.case_sub {
                            ribbon::CaseSubView::Cases => {
                                if props::case_setup_cases_only(ui, &mut d.project, new_param, d.id) {
                                    d.touch();
                                }
                            }
                            ribbon::CaseSubView::Outputs => {
                                if props::outputs_setup(ui, &mut d.project) {
                                    d.touch();
                                }
                            }
                        });
                }
                ribbon::Workspace::Optimize => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)).inner_margin(egui::Margin::same(14)))
                        .show(ui, |ui| {
                            let opt_running = d.opt_rx.is_some();
                            let mc_running = d.mc_rx.is_some();
                            if opt_running && d.opt_sub != ribbon::OptSubView::Problem {
                                Self::opt_live_banner(ui, d);
                            }
                            match d.opt_sub {
                                ribbon::OptSubView::Problem => {
                                    let opt_prog = d.opt_progress.as_ref().map(|(a, b, s)| (*a, *b, s.as_str()));
                                    let results_arc = d.results.clone();
                                    let act = props::opt_setup_ui(
                                        ui,
                                        d.id,
                                        &mut d.project,
                                        &results_arc,
                                        opt_running,
                                        mc_running,
                                        opt_prog,
                                    );
                                    if act.changed {
                                        d.touch();
                                    }
                                    if act.open_cases {
                                        ribbon_actions.push(ribbon::RibbonAction::SwitchWorkspace(
                                            ribbon::Workspace::CaseSetup,
                                        ));
                                    }
                                    if act.run_opt {
                                        ribbon_actions.push(ribbon::RibbonAction::RunOptimization);
                                    }
                                    if act.run_doe {
                                        ribbon_actions.push(ribbon::RibbonAction::RunDoe);
                                    }
                                }
                                ribbon::OptSubView::McSetup => {
                                    let mc_prog = d.mc_progress.as_ref().map(|(a, b, s)| (*a, *b, s.as_str()));
                                    let results_arc = d.results.clone();
                                    let act = props::mc_setup_ui(
                                        ui,
                                        d.id,
                                        &mut d.project,
                                        &results_arc,
                                        opt_running,
                                        mc_running,
                                        mc_prog,
                                    );
                                    if act.changed {
                                        d.touch();
                                    }
                                    if act.open_cases {
                                        ribbon_actions.push(ribbon::RibbonAction::SwitchWorkspace(
                                            ribbon::Workspace::CaseSetup,
                                        ));
                                    }
                                    if act.run_mc {
                                        ribbon_actions.push(ribbon::RibbonAction::RunMonteCarlo);
                                    }
                                }
                                ribbon::OptSubView::Calibrate => {
                                    let results_arc = d.results.clone();
                                    if cal_window::show_contents(ui, d.id, &mut d.project, &results_arc) {
                                        d.touch();
                                    }
                                }
                                ribbon::OptSubView::Surface => {
                                    rom_explorer::show_embedded_contents(ui);
                                    if let Some(nav) = rom_explorer::take_nav_action() {
                                        match nav {
                                            rom_explorer::RomNavAction::None => {}
                                            rom_explorer::RomNavAction::OpenPinoBcLab => {
                                                ribbon_actions.push(ribbon::RibbonAction::OpenPinoBcLab);
                                            }
                                            rom_explorer::RomNavAction::GoToInverseField => {
                                                ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                                    ribbon::InverseSubView::Field,
                                                ));
                                            }
                                            rom_explorer::RomNavAction::GoToInverseSetup => {
                                                ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                                    ribbon::InverseSubView::Setup,
                                                ));
                                            }
                                        }
                                    }
                                }
                                sub => {
                                    let opt_shown_vec = d.shown_opt_results();
                                    let results_arc = d.results.clone();
                                    let topopt_shown = results_arc
                                        .get(d.rview.anim_case)
                                        .and_then(|r| r.topopt.as_ref())
                                        .or_else(|| results_arc.iter().find_map(|r| r.topopt.as_ref()));
                                    d.rview.opt_view.set_preferred_subview(sub);
                                    if let Some(action) = d.rview.opt_view.show_with_project(
                                        ui,
                                        &mut d.project,
                                        &opt_shown_vec,
                                        &d.mc_results,
                                        topopt_shown,
                                    ) {
                                        design_action(d, &results_arc, action);
                                    }
                                    if d.rview.opt_view.take_project_changed() {
                                        d.touch();
                                    }
                                    if let Some(empty_act) = d.rview.opt_view.take_empty_action() {
                                        match empty_act {
                                            opt_view::EmptyRunAction::RunOpt => {
                                                ribbon_actions.push(ribbon::RibbonAction::RunOptimization);
                                            }
                                            opt_view::EmptyRunAction::RunDoe => {
                                                ribbon_actions.push(ribbon::RibbonAction::RunDoe);
                                            }
                                            opt_view::EmptyRunAction::RunMc => {
                                                ribbon_actions.push(ribbon::RibbonAction::RunMonteCarlo);
                                            }
                                            opt_view::EmptyRunAction::RunStudy => {
                                                ribbon_actions.push(ribbon::RibbonAction::RunStudy);
                                            }
                                            opt_view::EmptyRunAction::OpenSetup => {
                                                d.opt_sub = ribbon::OptSubView::Problem;
                                            }
                                        }
                                    }
                                    if d.rview.opt_view.topopt.take_jump_to_geometry() {
                                        ribbon_actions.push(ribbon::RibbonAction::SwitchWorkspace(
                                            ribbon::Workspace::Geometry,
                                        ));
                                    }
                                }
                            }
                        });
                }
                ribbon::Workspace::Lifecycle => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)).inner_margin(egui::Margin::same(14)))
                        .show(ui, |ui| {
                            match d.life_sub {
                                ribbon::LifeSubView::Fatigue => {
                                    fatigue_window::show_contents(ui, d.id, &d.results, Some(fatigue_window::FatigueTab::Channel));
                                }
                                ribbon::LifeSubView::ComponentLife => {
                                    fatigue_window::show_contents(ui, d.id, &d.results, Some(fatigue_window::FatigueTab::Component));
                                }
                                ribbon::LifeSubView::Codes => {
                                    let results_arc = d.results.clone();
                                    d.rview.show_structural_post_contents(ui, &results_arc);
                                }
                                ribbon::LifeSubView::Reliability => {
                                    if reliability_window::show_contents(ui, d.id, &d.project, Some(reliability_window::RelTab::Reliability)) {
                                        ribbon_actions.push(ribbon::RibbonAction::SetLifeSub(ribbon::LifeSubView::UqSetup));
                                    }
                                }
                                ribbon::LifeSubView::UqSetup => {
                                    let opt_running = d.opt_rx.is_some();
                                    let mc_running = d.mc_rx.is_some();
                                    let mc_prog = d.mc_progress.as_ref().map(|(a, b, s)| (*a, *b, s.as_str()));
                                    let results_arc = d.results.clone();
                                    let act = props::mc_setup_ui(
                                        ui,
                                        d.id,
                                        &mut d.project,
                                        &results_arc,
                                        opt_running,
                                        mc_running,
                                        mc_prog,
                                    );
                                    if act.changed {
                                        d.touch();
                                    }
                                    if act.open_cases {
                                        ribbon_actions.push(ribbon::RibbonAction::SwitchWorkspace(
                                            ribbon::Workspace::CaseSetup,
                                        ));
                                    }
                                    if act.run_mc {
                                        ribbon_actions.push(ribbon::RibbonAction::RunMonteCarlo);
                                    }
                                }
                            }
                        });
                }
                ribbon::Workspace::Rom => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)).inner_margin(egui::Margin::same(14)))
                        .show(ui, |ui| match d.rom_sub {
                            ribbon::RomSubView::Explorer => {
                                rom_explorer::show_embedded_contents(ui);
                                if let Some(nav) = rom_explorer::take_nav_action() {
                                    match nav {
                                        rom_explorer::RomNavAction::None => {}
                                        rom_explorer::RomNavAction::OpenPinoBcLab => {
                                            ribbon_actions.push(ribbon::RibbonAction::OpenPinoBcLab);
                                        }
                                        rom_explorer::RomNavAction::GoToInverseField => {
                                            ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                                ribbon::InverseSubView::Field,
                                            ));
                                        }
                                        rom_explorer::RomNavAction::GoToInverseSetup => {
                                            ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                                ribbon::InverseSubView::Setup,
                                            ));
                                        }
                                    }
                                }
                            }
                            ribbon::RomSubView::Pino => {
                                let results_arc = d.results.clone();
                                let inv_res = d.inverse_result.clone();
                                match pino_view::show_contents(
                                    ui,
                                    d.id,
                                    &mut d.project,
                                    &results_arc,
                                    inv_res.as_deref(),
                                ) {
                                    pino_view::PinoUiAction::None => {}
                                    pino_view::PinoUiAction::OpenInExplorer => {
                                        d.rom_sub = ribbon::RomSubView::Explorer;
                                    }
                                    pino_view::PinoUiAction::GoToInverseField => {
                                        ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                            ribbon::InverseSubView::Field,
                                        ));
                                    }
                                    pino_view::PinoUiAction::GoToInverseSetup => {
                                        ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                            ribbon::InverseSubView::Setup,
                                        ));
                                    }
                                    pino_view::PinoUiAction::ProjectModified => {
                                        d.touch();
                                        d.commit();
                                    }
                                }
                            }
                            ribbon::RomSubView::Surrogates => {
                                if reliability_window::show_contents(ui, d.id, &d.project, Some(reliability_window::RelTab::Mop)) {
                                    ribbon_actions.push(ribbon::RibbonAction::SetOptSub(ribbon::OptSubView::McSetup));
                                }
                            }
                            ribbon::RomSubView::Training => {
                                let dark = ui.visuals().dark_mode;
                                let is_pinn = d
                                    .project
                                    .opt
                                    .as_ref()
                                    .is_some_and(|o| o.settings.surrogate.kind == omp::opt::schema::SurrogateKind::MlpPinn);
                                viewkit::page_column(ui, |ui| {
                                egui::Frame::new()
                                    .fill(theme::panel_alt_fill(dark))
                                    .stroke(egui::Stroke::new(1.0, theme::border_default(dark)))
                                    .corner_radius(theme::r_md())
                                    .inner_margin(egui::Margin::symmetric(12, 8))
                                    .show(ui, |ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(theme::semibold("PINN & Surrogate Training").size(13.0).color(theme::ink_primary(dark)));
                                            ui.label(
                                                RichText::new(if is_pinn {
                                                    "Physics-Informed Neural Network (PINN) surrogate selected — define design variables, outputs, and run DOE to train."
                                                } else {
                                                    "Choose Physics-Informed Neural Network (PINN), GP, PCE, RBF, or External ONNX in Surrogate settings below."
                                                })
                                                .small()
                                                .color(theme::ink_muted(dark)),
                                            );
                                            if !is_pinn && ui.button("Use PINN surrogate").clicked() {
                                                let opt = d.project.opt.get_or_insert_with(Default::default);
                                                opt.settings.surrogate.kind = omp::opt::schema::SurrogateKind::MlpPinn;
                                                d.touch();
                                            }
                                        });
                                    });
                                });
                                ui.add_space(theme::SP_SM);
                                let opt_running = d.opt_rx.is_some();
                                let mc_running = d.mc_rx.is_some();
                                let opt_prog = d.opt_progress.as_ref().map(|(a, b, s)| (*a, *b, s.as_str()));
                                let results_arc = d.results.clone();
                                let act = props::opt_setup_ui(
                                    ui,
                                    d.id,
                                    &mut d.project,
                                    &results_arc,
                                    opt_running,
                                    mc_running,
                                    opt_prog,
                                );
                                if act.changed {
                                    d.touch();
                                }
                                if act.open_cases {
                                    ribbon_actions.push(ribbon::RibbonAction::SwitchWorkspace(
                                        ribbon::Workspace::CaseSetup,
                                    ));
                                }
                                if act.run_opt {
                                    ribbon_actions.push(ribbon::RibbonAction::RunOptimization);
                                }
                                if act.run_doe {
                                    ribbon_actions.push(ribbon::RibbonAction::RunDoe);
                                }
                            }
                        });
                }
                ribbon::Workspace::Inverse => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)).inner_margin(egui::Margin::same(14)))
                        .show(ui, |ui| {
                            let inv_ui_act = match d.inverse_sub {
                                ribbon::InverseSubView::Setup => {
                                    let inv_running = d.inverse_rx.is_some();
                                    let inv_prog = d
                                        .inverse_progress
                                        .as_ref()
                                        .map(|(a, b, loss, s)| (*a, *b, *loss, s.as_str()));
                                    let inv_err = d.inverse_error.clone();
                                    let inv_res = d.inverse_result.clone();
                                    let results_arc = d.results.clone();
                                    let mut start_inv = false;
                                    let (edited, act) = inverse_view::show_setup(
                                        ui,
                                        d.id,
                                        &mut d.project,
                                        &results_arc,
                                        inv_res.as_deref(),
                                        inv_running,
                                        inv_prog,
                                        inv_err.as_deref(),
                                        || start_inv = true,
                                    );
                                    if edited {
                                        d.touch();
                                    }
                                    if start_inv {
                                        ribbon_actions.push(ribbon::RibbonAction::RunInverse);
                                    }
                                    act
                                }
                                ribbon::InverseSubView::Results => {
                                    let inv_res = d.inverse_result.clone();
                                    let (applied, act) =
                                        inverse_view::show_results(ui, d.id, &mut d.project, inv_res.as_deref());
                                    if applied {
                                        d.touch();
                                        d.commit();
                                    }
                                    act
                                }
                                ribbon::InverseSubView::Field => {
                                    let inv_res = d.inverse_result.clone();
                                    inverse_view::show_field(
                                        ui,
                                        d.id,
                                        &d.project.name,
                                        inv_res.as_deref(),
                                        d.project.inverse.as_ref(),
                                    )
                                }
                            };
                            match inv_ui_act {
                                inverse_view::InverseUiAction::None => {}
                                inverse_view::InverseUiAction::GoSetup => {
                                    ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                        ribbon::InverseSubView::Setup,
                                    ));
                                }
                                inverse_view::InverseUiAction::GoResults => {
                                    ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                        ribbon::InverseSubView::Results,
                                    ));
                                }
                                inverse_view::InverseUiAction::GoField => {
                                    ribbon_actions.push(ribbon::RibbonAction::SetInverseSub(
                                        ribbon::InverseSubView::Field,
                                    ));
                                }
                                inverse_view::InverseUiAction::ExploreInRom => {
                                    ribbon_actions.push(ribbon::RibbonAction::ExploreInverseInRom);
                                }
                                inverse_view::InverseUiAction::ExploreInPino => {
                                    ribbon_actions.push(ribbon::RibbonAction::ExploreInverseInPino);
                                }
                                inverse_view::InverseUiAction::StopSolve => {
                                    d.inverse_cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        });
                }
                ribbon::Workspace::Integrate => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)).inner_margin(egui::Margin::same(14)))
                        .show(ui, |ui| match d.int_sub {
                            ribbon::IntegrateSubView::Calibrate => {
                                let results_arc = d.results.clone();
                                if cal_window::show_contents(ui, d.id, &mut d.project, &results_arc) {
                                    d.touch();
                                }
                            }
                            ribbon::IntegrateSubView::Code => {
                                if code_editor::show_contents(ui, d.id, &mut d.project) {
                                    d.touch();
                                }
                            }
                            ribbon::IntegrateSubView::Scripts => {
                                viewkit::page_column(ui, |ui| {
                                    viewkit::page_header(ui, "Scripts", "The recorded actions as a pyomp or omp-cli script");
                                    Self::script_recorder_body(ui, d, script_cli_mode, script_status);
                                });
                            }
                            ribbon::IntegrateSubView::Workers => {
                                viewkit::page_column(ui, |ui| {
                                    worker_status::show_contents(ui);
                                });
                            }
                        });
                }
                ribbon::Workspace::Results => {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::new().fill(theme::page_fill(ui.visuals().dark_mode)))
                        .show(ui, |ui| {
                            let opt_running = d.opt_rx.is_some();
                            if opt_running {
                                Self::opt_live_banner(ui, d);
                            }
                            let opt_shown_vec = d.shown_opt_results();
                            if opt_running && opt_shown_vec.is_empty() && d.results.is_empty() && d.mc_results.is_empty() {
                                ui.add_space(24.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(RichText::new("Waiting for the first evaluation — designs appear as candidates finish.").weak());
                                });
                                return;
                            }
                            let running = if opt_running { d.rx.is_some() } else { d.running() };
                            d.rview.set_cases(&d.project.cases);
                            d.rview.view.apply_project_materials(&d.project);
                            d.rview.view.model_dir = d.path.as_ref().and_then(|p| omp::render::export::model_dir(p));
                            let results_arc = d.results.clone();
                            let topopt_shown = results_arc
                                .get(d.rview.anim_case)
                                .and_then(|r| r.topopt.as_ref())
                                .or_else(|| results_arc.iter().find_map(|r| r.topopt.as_ref()));
                            d.rview.set_frame_context(
                                Some(&d.project),
                                theme::prefs().ribbon == theme::RibbonMode::TabsOnly,
                            );
                            if let Some(action) = d.rview.show(ui, &results_arc, running, &opt_shown_vec, &d.mc_results, topopt_shown) {
                                design_action(d, &results_arc, action);
                            }
                        });
                }
                ribbon::Workspace::Live => {
                    let is_static = d.project.study.kind == omp::model::StudyKind::Static;
                    let model_empty = d.project.components.is_empty();
                    match d.rt.show(ui, modal_open, is_static, model_empty) {
                        realtime_view::RtUiAction::None => {}
                        realtime_view::RtUiAction::LaunchRequested => rt_launch = true,
                        realtime_view::RtUiAction::StopRequested { save } => d.stop_realtime(save),
                        realtime_view::RtUiAction::SaveResults => d.save_realtime_results(),
                        realtime_view::RtUiAction::SwitchToTransient => {
                            d.project.study.kind = omp::model::StudyKind::Transient;
                            d.touch();
                        }
                        realtime_view::RtUiAction::BackToModel => {
                            d.set_workspace(ribbon::Workspace::Model);
                        }
                    }
                }
            }
            if rt_launch {
                self.realtime_clicked(&ctx);
            }
            if open_examples_home {
                self.home = true;
                self.home_tab = home::HomeTab::Examples;
            }
        }
        if !ribbon_actions.is_empty() {
            self.dispatch_ribbon_actions(&ctx, ribbon_actions);
        }
        // Inline modal sheets (with Pop-Out button to detach into a native OS window).
        match self.sheet {
            ribbon::ActiveSheet::None => {}
            ribbon::ActiveSheet::Materials => {
                materials_editor::set_model_dir(
                    &ctx,
                    self.docs[self.active].path.as_ref().and_then(|p| p.parent()).map(|p| p.to_path_buf()),
                );
                let mut changed = false;
                let doc_id = self.docs[self.active].id;
                let act = detach::modal_sheet(&ctx, "sheet_materials", "Materials", [1000.0, 680.0], |ui| {
                    changed = materials_editor::show_contents(ui, doc_id, &mut self.docs[self.active].project);
                });
                if changed {
                    self.docs[self.active].touch();
                }
                if act.popped_out {
                    self.sheet = ribbon::ActiveSheet::None;
                    materials_editor::set_open(&ctx, true);
                } else if act.closed {
                    self.sheet = ribbon::ActiveSheet::None;
                }
            }
            ribbon::ActiveSheet::Tables => {
                let mut changed = false;
                let doc_id = self.docs[self.active].id;
                let act = detach::modal_sheet(&ctx, "sheet_tables", "Tables", [940.0, 640.0], |ui| {
                    changed = tables_window::show_contents(ui, doc_id, &mut self.docs[self.active].project);
                });
                if changed {
                    self.docs[self.active].touch();
                }
                if act.popped_out {
                    self.sheet = ribbon::ActiveSheet::None;
                    tables_window::set_open(&ctx, true);
                } else if act.closed {
                    self.sheet = ribbon::ActiveSheet::None;
                }
            }
            ribbon::ActiveSheet::Code => {
                let mut changed = false;
                let doc_id = self.docs[self.active].id;
                let act = detach::modal_sheet(&ctx, "sheet_code", "PLC and code", [980.0, 660.0], |ui| {
                    changed = code_editor::show_contents(ui, doc_id, &mut self.docs[self.active].project);
                });
                if changed {
                    self.docs[self.active].touch();
                }
                if act.popped_out {
                    self.sheet = ribbon::ActiveSheet::None;
                    code_editor::set_open(&ctx, true);
                } else if act.closed {
                    self.sheet = ribbon::ActiveSheet::None;
                }
            }
            ribbon::ActiveSheet::PcbReview => {
                let mut changed = false;
                let mut created_thermal = false;
                let doc_id = self.docs[self.active].id;
                let act = detach::modal_sheet(
                    &ctx,
                    "sheet_pcb_review",
                    "PCB Review (KiCad / IPC-2581)",
                    [1040.0, 720.0],
                    |ui| {
                        let (ch, created) = pcb_view::show_contents(ui, doc_id, &mut self.docs[self.active].project);
                        changed = ch;
                        created_thermal = created;
                    },
                );
                if created_thermal {
                    let d = &mut self.docs[self.active];
                    omp::layout_flow::route(&mut d.project);
                    omp::layout_flow::simplify(&mut d.project);
                    d.canvas.fit_request = true;
                    d.commit();
                } else if changed {
                    self.docs[self.active].touch();
                }
                if act.popped_out {
                    self.sheet = ribbon::ActiveSheet::None;
                    pcb_view::set_open(&ctx, true);
                } else if act.closed {
                    self.sheet = ribbon::ActiveSheet::None;
                }
            }
            ribbon::ActiveSheet::Export => {
                let mut req = ExportRequest::default();
                let act = detach::modal_sheet(&ctx, "sheet_export", "Export", [660.0, 560.0], |ui| {
                    let d = &mut self.docs[self.active];
                    let (title, results, actions) = (d.title(), d.results.clone(), d.recorder.actions.len());
                    let (rview, project) = (&mut d.rview, &d.project);
                    req.recorder = export_menu::show_contents(
                        ui,
                        project,
                        &results,
                        d.path.as_deref(),
                        actions,
                        &mut |ui, kind| export_part(ui, kind, rview, project, &results, &title, &mut req.extra),
                    );
                });
                if act.popped_out {
                    self.sheet = ribbon::ActiveSheet::None;
                    export_menu::pop_out(&ctx);
                } else if act.closed {
                    self.sheet = ribbon::ActiveSheet::None;
                }
                self.finish_export(&ctx, req);
            }
            ribbon::ActiveSheet::Preferences => {
                let act = detach::modal_sheet(&ctx, "sheet_prefs", "Preferences", [880.0, 620.0], |ui| {
                    self.prefs_contents(ui);
                });
                if act.popped_out {
                    self.sheet = ribbon::ActiveSheet::None;
                    self.show_prefs = true;
                } else if act.closed {
                    self.sheet = ribbon::ActiveSheet::None;
                }
            }
            ribbon::ActiveSheet::Manual => {
                // Manual renders via manual_window when open; clear sheet flag if closed.
                if self.manual.is_none() {
                    self.sheet = ribbon::ActiveSheet::None;
                }
            }
        }
        // Windows of their own (native OS windows where the backend allows, or embedded windows)
        // and modals: called after main panels + map overlays so embedded windows open cleanly on top.
        if !self.home {
            let geom_embedded = self.docs[self.active].workspace == ribbon::Workspace::Geometry;
            if !self.show_geom_editor && !geom_embedded && geom_editor::poll_background_watch(&ctx, &mut self.docs[self.active]) {
                self.docs[self.active].commit();
            }
            if !geom_embedded || self.show_geom_editor {
                geom_editor::geom_editor_window(
                    &ctx,
                    &mut self.docs[self.active],
                    &mut self.show_geom_editor,
                    self.render_state.as_ref(),
                );
            }
            Self::preview_window(&ctx, &mut self.docs[self.active], &mut self.show_preview);
            materials_editor::set_model_dir(
                &ctx,
                self.docs[self.active].path.as_ref().and_then(|p| p.parent()).map(|p| p.to_path_buf()),
            );
            let (mat_changed, tbl_changed, code_changed, pcb_res) = {
                let doc_id = self.docs[self.active].id;
                let sheet = self.sheet;
                let project = &mut self.docs[self.active].project;
                (
                    if sheet == ribbon::ActiveSheet::Materials {
                        false
                    } else {
                        materials_editor::show(&ctx, doc_id, project)
                    },
                    if sheet == ribbon::ActiveSheet::Tables {
                        false
                    } else {
                        tables_window::show(&ctx, doc_id, project)
                    },
                    if sheet == ribbon::ActiveSheet::Code {
                        false
                    } else {
                        code_editor::show(&ctx, doc_id, project)
                    },
                    if sheet == ribbon::ActiveSheet::PcbReview {
                        (false, false)
                    } else {
                        pcb_view::show(&ctx, doc_id, project)
                    },
                )
            };
            if pcb_res.1 {
                let d = &mut self.docs[self.active];
                omp::layout_flow::route(&mut d.project);
                omp::layout_flow::simplify(&mut d.project);
                d.canvas.fit_request = true;
                d.commit();
            } else if mat_changed || tbl_changed || code_changed || pcb_res.0 {
                self.docs[self.active].touch();
            }
            {
                let mut req = ExportRequest::default();
                let d = &mut self.docs[self.active];
                let (title, results, actions) = (d.title(), d.results.clone(), d.recorder.actions.len());
                let (rview, project) = (&mut d.rview, &d.project);
                req.recorder = export_menu::show(
                    &ctx,
                    project,
                    &results,
                    d.path.as_deref(),
                    actions,
                    &mut |ui, kind| export_part(ui, kind, rview, project, &results, &title, &mut req.extra),
                );
                self.finish_export(&ctx, req);
            }
            self.script_recorder_window(&ctx);
            self.docs[self.active].track_history(&ctx);
            if let Some(exp_act) = rom_explorer::take_action() {
                let d = &mut self.docs[self.active];
                let (var_names, params, add_as_case) = match exp_act {
                    rom_explorer::ExplorerAction::ApplyCursorToModel { var_names, params } => {
                        (var_names, params, false)
                    }
                    rom_explorer::ExplorerAction::AddCursorAsCase { var_names, params } => {
                        (var_names, params, true)
                    }
                };
                if !var_names.is_empty() && var_names.len() == params.len() {
                    d.commit();
                    if d.project.cases.cases.is_empty() {
                        d.project.cases.add_case();
                    }
                    let ci = if add_as_case {
                        d.project.cases.add_case();
                        d.project.cases.cases.len() - 1
                    } else {
                        0
                    };
                    let ncase = d.project.cases.cases.len();
                    for (name, val) in var_names.into_iter().zip(params.into_iter()) {
                        if let Some(p) = d.project.cases.params.iter_mut().find(|p| p.name == name) {
                            p.values.resize(ncase, p.values.last().copied().unwrap_or(0.0));
                            p.values[ci] = val;
                        } else {
                            d.project.cases.add_param(&name, val);
                        }
                    }
                    d.touch();
                    d.commit();
                    d.messages.push((
                        false,
                        if add_as_case {
                            format!("Added ROM cursor design as Case {}", ci + 1)
                        } else {
                            "Applied ROM cursor design to Case 1".to_string()
                        },
                    ));
                }
            }
            if let Some(nav) = rom_explorer::take_nav_action() {
                let act = match nav {
                    rom_explorer::RomNavAction::None => None,
                    rom_explorer::RomNavAction::OpenPinoBcLab => Some(ribbon::RibbonAction::OpenPinoBcLab),
                    rom_explorer::RomNavAction::GoToInverseField => {
                        Some(ribbon::RibbonAction::SetInverseSub(ribbon::InverseSubView::Field))
                    }
                    rom_explorer::RomNavAction::GoToInverseSetup => {
                        Some(ribbon::RibbonAction::SetInverseSub(ribbon::InverseSubView::Setup))
                    }
                };
                if let Some(a) = act {
                    self.dispatch_ribbon_actions(&ctx, vec![a]);
                }
            }
        }
        match self.docs.get(self.active).filter(|_| !self.home) {
            Some(d) => {
                rom_explorer::set_active(Some((d.id, d.project.name.clone())), d.opt_result.clone());
                let inv_count = d
                    .inverse_result
                    .as_ref()
                    .map(|r| r.estimates.len().wrapping_add(r.field_values.len()))
                    .unwrap_or(0);
                let inv_wall_bits = d.inverse_result.as_ref().map(|r| r.wall_time.to_bits()).unwrap_or(0);
                let inv_key = (d.id, d.geom_rev, inv_count, inv_wall_bits);
                if self.inv_pg_cache_key != Some(inv_key) {
                    self.inv_pg_cache_key = Some(inv_key);
                    let has_inv = d.inverse_result.is_some()
                        || d.project.inverse.as_ref().is_some_and(|s| !s.sensors.is_empty() || !s.unknowns.is_empty());
                    let pg = if has_inv {
                        Some(omp::opt::inverse::build_interactive_playground(
                            &d.project,
                            d.project.inverse.as_ref(),
                            d.inverse_result.as_deref(),
                        ))
                    } else {
                        None
                    };
                    rom_explorer::set_active_inverse(has_inv, pg);
                }
            }
            None => {
                rom_explorer::set_active(None, None);
                if self.inv_pg_cache_key.take().is_some() {
                    rom_explorer::set_active_inverse(false, None);
                }
            }
        }
        let open_ids: Vec<u64> = self.docs.iter().map(|d| d.id).collect();
        rom_explorer::retain_models(&open_ids);
        pino_view::retain_models(&open_ids);
        rom_explorer::show(&ctx);
        if !self.home
            && let Some(nav) = rom_explorer::take_nav_action()
        {
            let mapped = match nav {
                rom_explorer::RomNavAction::None => None,
                rom_explorer::RomNavAction::OpenPinoBcLab => Some(ribbon::RibbonAction::OpenPinoBcLab),
                rom_explorer::RomNavAction::GoToInverseField => {
                    Some(ribbon::RibbonAction::SetInverseSub(ribbon::InverseSubView::Field))
                }
                rom_explorer::RomNavAction::GoToInverseSetup => {
                    Some(ribbon::RibbonAction::SetInverseSub(ribbon::InverseSubView::Setup))
                }
            };
            if let Some(act) = mapped {
                self.dispatch_ribbon_actions(&ctx, vec![act]);
            }
        }
        self.prefs_window(&ctx);
        self.manual_window(&ctx);
        let active_doc = if self.home {
            None
        } else {
            self.docs.get(self.active).map(|d| assistant::ActiveModelCtx {
                doc_id: d.id,
                geom_rev: d.geom_rev,
                project: &d.project,
                path: d.path.as_deref(),
                design_log: d.design_log.as_slice(),
            })
        };
        self.assistant.show(&ctx, active_doc);
        self.doc_dialog(&ctx);
        self.robot_import_modal(&ctx);
        self.command_palette_modal(&ctx);
        self.confirm_dialog(&ctx);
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
    let (name_a, name_b) = (
        project.comp(c.a.comp).map(|c| c.name.clone()).unwrap_or_default(),
        project.comp(c.b.comp).map(|c| c.name.clone()).unwrap_or_default(),
    );
    ui.label(RichText::new(format!("{name_a} ↔ {name_b}")).weak());
    ui.add_space(6.0);
    // candidate interfaces for each end, with the other end fixed (excluding this connection)
    let mut others = project.clone();
    others.connections.remove(i);
    let opts_a: Vec<String> = omp::validate::interface_pairs(&others, c.a.comp, None, c.b.comp, Some(&c.b.interface))
        .into_iter()
        .map(|x| x.0)
        .collect();
    let opts_b: Vec<String> = omp::validate::interface_pairs(&others, c.a.comp, Some(&c.a.interface), c.b.comp, None)
        .into_iter()
        .map(|x| x.1)
        .collect();
    egui::Grid::new("conn_interfaces").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
        for (end, cname, interface, opts) in
            [(0, &name_a, c.a.interface.clone(), opts_a), (1, &name_b, c.b.interface.clone(), opts_b)]
        {
            ui.label(format!("{cname} interface"));
            let mut sel = interface.clone();
            egui::ComboBox::from_id_salt(("conn_interface", end))
                .selected_text(sel.clone())
                .show_ui(ui, |ui| {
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
            cn.ends = if at_interfaces {
                None
            } else {
                Some([
                    omp::model::InterfacePlace { side: Side::Right, order: 0.5 },
                    omp::model::InterfacePlace { side: Side::Left, order: 0.5 },
                ])
            };
            changed = true;
        }
        if let Some(ends) = cn.ends.as_mut() {
            for (k, e) in ends.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(if k == 0 { "Side at A" } else { "Side at B" });
                    let sides =
                        [(Side::Left, "Left"), (Side::Right, "Right"), (Side::Top, "Top"), (Side::Bottom, "Bottom")];
                    if viewkit::segmented(ui, &mut e.side, &sides) {
                        e.order = 0.5;
                        changed = true;
                    }
                });
            }
        }
    }
    let free_note =
        if cn.free_segs.is_empty() { String::new() } else { format!(", {}", viewkit::plural(cn.free_segs.len(), "free-angle segment")) };
    ui.label(RichText::new(format!("{}{free_note} — drag H/V segments in default mode, or use Edit connections to add/move points and toggle free angles", viewkit::plural(cn.pts.len(), "bend point"))).small().weak());
    let mut delete = false;
    ui.horizontal_wrapped(|ui| {
        if (!cn.pts.is_empty() || !cn.free_segs.is_empty()) && ui.button("Reset to right-angle").clicked() {
            cn.pts.clear();
            cn.free_segs.clear();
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

fn sanitize_export_slug(name: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    let mut prev_sep = true;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep && (ch == '_' || ch == '-' || ch.is_whitespace()) {
            slug.push('_');
            prev_sep = true;
        }
    }
    while slug.ends_with('_') {
        slug.pop();
    }
    if slug.is_empty() { "topopt".to_string() } else { slug }
}

fn snapshot_bbox_2d(snap: &omp::topopt::TopologySnapshot) -> ([f64; 2], [f64; 2]) {
    let (a, b) = snap.bbox_2d;
    if a[0].is_finite()
        && a[1].is_finite()
        && b[0].is_finite()
        && b[1].is_finite()
        && (b[0] - a[0]).abs() > 1e-12
        && (b[1] - a[1]).abs() > 1e-12
    {
        ([a[0].min(b[0]), a[1].min(b[1])], [a[0].max(b[0]), a[1].max(b[1])])
    } else {
        ([0.0, 0.0], [1.0, 1.0])
    }
}

fn snapshot_extract_2d_layers(
    snap: &omp::topopt::TopologySnapshot,
) -> std::collections::BTreeMap<String, Vec<omp::geom::export_implicit::Contour2D>> {
    use omp::geom::export_implicit::{Contour2D, extract_contours_2d};
    use omp::geom::implicit::Implicit2D;
    use std::collections::BTreeMap;

    let mut layers: BTreeMap<String, Vec<Contour2D>> = BTreeMap::new();
    if !snap.contours.is_empty() {
        for poly in &snap.contours {
            if poly.pts.len() >= 2 {
                let key = if poly.region.trim().is_empty() { "contour".to_string() } else { poly.region.clone() };
                layers.entry(key).or_default().push(Contour2D { points: poly.pts.clone(), closed: poly.closed });
            }
        }
    } else if snap.grid_nx >= 2 && snap.grid_ny >= 2 && snap.primary_field.len() == snap.grid_nx * snap.grid_ny {
        let nx = snap.grid_nx;
        let ny = snap.grid_ny;
        let (bmin, bmax) = snapshot_bbox_2d(snap);
        let dx = (bmax[0] - bmin[0]) / (nx - 1) as f64;
        let dy = (bmax[1] - bmin[1]) / (ny - 1) as f64;
        let mut rho_col = vec![0.0_f64; nx * ny];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for j in 0..ny {
            for i in 0..nx {
                let v = snap.primary_field[j * nx + i];
                let vf = if v.is_finite() { v } else { 0.0 };
                lo = lo.min(vf);
                hi = hi.max(vf);
                rho_col[i * ny + j] = vf;
            }
        }
        let iso = if lo < 0.5 && hi > 0.5 {
            0.5
        } else if lo < 0.0 && hi > 0.0 {
            0.0
        } else {
            0.5 * (lo + hi)
        };
        let grid_sdf = Implicit2D::DensityGrid2D { origin: bmin, dx, dy, nx, ny, rho: rho_col, iso };
        let extracted = extract_contours_2d(
            &grid_sdf,
            [bmin, bmax],
            nx.saturating_sub(1).max(2),
            ny.saturating_sub(1).max(2),
            0.0,
            0,
        );
        let layer_name = if snap.primary_label.trim().is_empty() {
            "density_0p5".to_string()
        } else {
            sanitize_export_slug(&snap.primary_label)
        };
        if !extracted.is_empty() {
            layers.insert(layer_name, extracted);
        }
    }
    layers
}

fn handle_topopt_action(
    results: &[run::CaseResult],
    active_case: usize,
    model_path: Option<&Path>,
    project: &mut Project,
    action: topopt_view::TopOptViewAction,
) -> (bool, String, bool) {
    use omp::geom::export_implicit::{
        Contour2D, ThreeMfUnit, export_3mf_zip_bytes, export_dxf_multi_2d, export_glb_3d, export_stl_binary_3d,
        export_vtu_scalar_field_2d,
    };
    use omp::geom::implicit::Implicit2D;
    use omp::topopt::{
        CachedStatorMotorHarness, GearboxHousingTopOpt, MotorHarnessOptions, MotorParamMode, MotorTopOptSpec,
        export_contours_2d_to_step, gearbox_params_to_solidcraft_host, promote_snapshot_to_assembly,
        snapshot_to_surface_mesh_3d,
    };
    use std::sync::atomic::AtomicBool;

    let Some(study) = results
        .get(active_case)
        .and_then(|r| r.topopt.as_ref())
        .or_else(|| results.iter().find_map(|r| r.topopt.as_ref()))
    else {
        return (true, "No topology optimization study is active.".to_string(), false);
    };

    let out_dir = model_path.and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(std::env::temp_dir);
    let slug = sanitize_export_slug(&study.problem_name);

    match action {
        topopt_view::TopOptViewAction::ExportStep(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("STEP export failed: candidate index {cand_idx} out of range."), false);
            };
            let Some(snap) = cand.snapshot.as_ref() else {
                return (true, format!("STEP export failed: Candidate #{} has no geometry snapshot.", cand.id), false);
            };
            let part_name = format!("{slug}_cand{}", cand.id);
            let path = out_dir.join(format!("{part_name}.step"));

            // 1. Exact parametric 3D B-Rep STEP for the ribbed cast gearbox housing study.
            if study.problem_name.to_ascii_lowercase().contains("gearbox") && cand.theta.len() >= 8 {
                match GearboxHousingTopOpt::default()
                    .params_from_theta(&cand.theta[..8])
                    .and_then(|p| gearbox_params_to_solidcraft_host(&p, &part_name))
                {
                    Ok(mut host) => match host.export_step(&path.to_string_lossy()) {
                        Ok(_) => {
                            return (
                                false,
                                format!("Exported parametric 3D B-Rep STEP ('{part_name}') to {}", path.display()),
                                false,
                            );
                        }
                        Err(e) => {
                            return (true, format!("STEP export failed ({}): {e}", path.display()), false);
                        }
                    },
                    Err(e) => {
                        return (
                            true,
                            format!(
                                "STEP B-Rep rebuild failed for '{}' Candidate #{}: {e}",
                                study.problem_name, cand.id
                            ),
                            false,
                        );
                    }
                }
            }

            // 2. Extruded exact B-Rep STEP from 2D contours (only for genuine 2D / extruded studies;
            // do not silently extrude a 2D mid-plane slice of an arbitrary 3D TPMS/lattice mesh).
            let can_extrude_2d = snap.extrusion_thickness_m.is_some() || snap.mesh_3d.is_none();
            if !can_extrude_2d {
                return (
                    false,
                    format!(
                        "Exact B-Rep STEP export is unavailable for 3D lattice/surface geometry '{}' Candidate #{} — use STL, 3MF, or GLB export instead.",
                        study.problem_name, cand.id
                    ),
                    false,
                );
            }

            let mut layers = snapshot_extract_2d_layers(snap);
            let rotor_iron_contours = layers
                .iter()
                .find(|(k, v)| k.eq_ignore_ascii_case("rotor_iron") && !v.is_empty())
                .map(|(k, _)| k.clone())
                .and_then(|k| layers.remove(&k));
            let (export_contours, region_note) = if let Some(ri) = rotor_iron_contours {
                (ri, ", rotor_iron lamination")
            } else {
                (layers.into_values().flatten().collect::<Vec<Contour2D>>(), "")
            };
            if !export_contours.is_empty() {
                let thickness_m = snap.extrusion_thickness_m.filter(|t| t.is_finite() && *t > 1e-6).unwrap_or(0.010);
                match export_contours_2d_to_step(&export_contours, thickness_m, &part_name, &path) {
                    Ok(saved_path) => (
                        false,
                        format!(
                            "Exported extruded B-Rep STEP ({}{region_note}, thickness {} mm) to {saved_path}",
                            viewkit::plural(export_contours.len(), "contour"),
                            viewkit::fmt2(thickness_m * 1e3),
                        ),
                        false,
                    ),
                    Err(e) => (true, format!("STEP export failed ({}): {e}", path.display()), false),
                }
            } else {
                (
                    false,
                    format!(
                        "STEP B-Rep export is not available for '{}' Candidate #{} (no 2D contours or parametric B-Rep recipe) — use STL, 3MF, or GLB export instead.",
                        study.problem_name, cand.id
                    ),
                    false,
                )
            }
        }
        topopt_view::TopOptViewAction::ExportDxf(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("DXF export failed: candidate index {cand_idx} out of range."), false);
            };
            let Some(snap) = cand.snapshot.as_ref() else {
                return (true, format!("DXF export failed: Candidate #{} has no geometry snapshot.", cand.id), false);
            };

            let layers = snapshot_extract_2d_layers(snap);
            if layers.is_empty() {
                return (
                    true,
                    format!(
                        "DXF export failed: Candidate #{} has no 2D contours or extractable scalar field.",
                        cand.id
                    ),
                    false,
                );
            }

            let layer_refs: Vec<(&str, &[Contour2D])> =
                layers.iter().map(|(k, v)| (k.as_str(), v.as_slice())).collect();
            let n_polys: usize = layers.values().map(Vec::len).sum();
            // Export in millimeters ($INSUNITS = 4, scale = 1000.0) for standard CAD/CAM import.
            let dxf = export_dxf_multi_2d(&layer_refs, 1000.0, 4);
            let path = out_dir.join(format!("{slug}_cand{}.dxf", cand.id));
            match std::fs::write(&path, dxf) {
                Ok(()) => (
                    false,
                    format!(
                        "Exported millimeter DXF ({} across {}, mm) to {}",
                        viewkit::plural(n_polys, "contour"),
                        viewkit::plural(layers.len(), "layer"),
                        path.display()
                    ),
                    false,
                ),
                Err(e) => (true, format!("DXF export failed ({}): {e}", path.display()), false),
            }
        }
        topopt_view::TopOptViewAction::ExportStl(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("STL export failed: candidate index {cand_idx} out of range."), false);
            };
            let Some(snap) = cand.snapshot.as_ref() else {
                return (true, format!("STL export failed: Candidate #{} has no geometry snapshot.", cand.id), false);
            };
            let Some(mesh3d) = snapshot_to_surface_mesh_3d(snap) else {
                return (
                    true,
                    format!(
                        "STL export failed: Candidate #{} has no 3D surface mesh or extrudable 2D profile.",
                        cand.id
                    ),
                    false,
                );
            };
            let header = format!("OpenMultiPhysics {slug} cand{}", cand.id);
            let stl_bytes = export_stl_binary_3d(&mesh3d, &header);
            let wt = if mesh3d.is_watertight_manifold() { "watertight" } else { "open" };
            let path = out_dir.join(format!("{slug}_cand{}.stl", cand.id));
            match std::fs::write(&path, stl_bytes) {
                Ok(()) => (
                    false,
                    format!(
                        "Exported binary STL ({} vertices, {} triangles, {wt}) to {}",
                        mesh3d.verts.len(),
                        mesh3d.tris.len(),
                        path.display()
                    ),
                    false,
                ),
                Err(e) => (true, format!("STL export failed ({}): {e}", path.display()), false),
            }
        }
        topopt_view::TopOptViewAction::Export3mf(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("3MF export failed: candidate index {cand_idx} out of range."), false);
            };
            let Some(snap) = cand.snapshot.as_ref() else {
                return (true, format!("3MF export failed: Candidate #{} has no geometry snapshot.", cand.id), false);
            };
            let Some(mesh3d) = snapshot_to_surface_mesh_3d(snap) else {
                return (
                    true,
                    format!(
                        "3MF export failed: Candidate #{} has no 3D surface mesh or extrudable 2D profile.",
                        cand.id
                    ),
                    false,
                );
            };
            let part_name = format!("{slug}_cand{}", cand.id);
            let zip_bytes = export_3mf_zip_bytes(&mesh3d, ThreeMfUnit::Millimeter, &part_name);
            let path = out_dir.join(format!("{part_name}.3mf"));
            match std::fs::write(&path, &zip_bytes) {
                Ok(()) => (
                    false,
                    format!(
                        "Exported OPC-ZIP 3MF ({} vertices, {} triangles, mm, {} KB) to {}",
                        mesh3d.verts.len(),
                        mesh3d.tris.len(),
                        (zip_bytes.len() + 512) / 1024,
                        path.display()
                    ),
                    false,
                ),
                Err(e) => (true, format!("3MF export failed ({}): {e}", path.display()), false),
            }
        }
        topopt_view::TopOptViewAction::ExportGlb(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("GLB export failed: candidate index {cand_idx} out of range."), false);
            };
            let Some(snap) = cand.snapshot.as_ref() else {
                return (true, format!("GLB export failed: Candidate #{} has no geometry snapshot.", cand.id), false);
            };
            let Some(mesh3d) = snapshot_to_surface_mesh_3d(snap) else {
                return (
                    true,
                    format!(
                        "GLB export failed: Candidate #{} has no 3D surface mesh or extrudable 2D profile.",
                        cand.id
                    ),
                    false,
                );
            };
            let part_name = format!("{slug}_cand{}", cand.id);
            let color = snap.mesh_3d.as_ref().map(|m| m.color).filter(|c| c[3] > 0).unwrap_or([160, 180, 200, 255]);
            let vertex_scalars = snap
                .mesh_3d
                .as_ref()
                .map(|m| m.vertex_scalars.as_slice())
                .filter(|s| !s.is_empty() && s.len() == mesh3d.verts.len());
            let glb_bytes = export_glb_3d(&mesh3d, color, vertex_scalars, &part_name);
            let scalar_note = if vertex_scalars.is_some() { ", Turbo vertex scalars" } else { "" };
            let path = out_dir.join(format!("{part_name}.glb"));
            match std::fs::write(&path, &glb_bytes) {
                Ok(()) => (
                    false,
                    format!(
                        "Exported binary glTF GLB ({} vertices, {} triangles{scalar_note}, {} KB) to {}",
                        mesh3d.verts.len(),
                        mesh3d.tris.len(),
                        (glb_bytes.len() + 512) / 1024,
                        path.display()
                    ),
                    false,
                ),
                Err(e) => (true, format!("GLB export failed ({}): {e}", path.display()), false),
            }
        }
        topopt_view::TopOptViewAction::ExportVtu(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("VTU export failed: candidate index {cand_idx} out of range."), false);
            };
            let Some(snap) = cand.snapshot.as_ref() else {
                return (true, format!("VTU export failed: Candidate #{} has no field snapshot.", cand.id), false);
            };
            let nx = snap.grid_nx;
            let ny = snap.grid_ny;
            if nx < 2 || ny < 2 || snap.primary_field.len() != nx * ny {
                return (
                    true,
                    format!("VTU export failed: Candidate #{} has no 2D scalar field grid.", cand.id),
                    false,
                );
            }
            let (bmin, bmax) = snapshot_bbox_2d(snap);
            // Slightly pad dx/dy by 1e-12 so boundary samples at i = nx-1, j = ny-1 stay inside grid.
            let dx = ((bmax[0] - bmin[0]) / (nx - 1) as f64) * (1.0 + 1e-12);
            let dy = ((bmax[1] - bmin[1]) / (ny - 1) as f64) * (1.0 + 1e-12);
            // DensityGrid2D evaluates `iso - rho(p)`, so negating values with `iso = 0` emits exact field values.
            let mut rho_neg = vec![0.0_f64; nx * ny];
            for j in 0..ny {
                for i in 0..nx {
                    let v = snap.primary_field[j * nx + i];
                    rho_neg[i * ny + j] = if v.is_finite() { -v } else { 0.0 };
                }
            }
            let field_sdf = Implicit2D::DensityGrid2D { origin: bmin, dx, dy, nx, ny, rho: rho_neg, iso: 0.0 };
            let field_name =
                if snap.primary_label.trim().is_empty() { "primary_field" } else { snap.primary_label.trim() };
            let vtu = export_vtu_scalar_field_2d(&field_sdf, [bmin, bmax], nx - 1, ny - 1, field_name);
            let path = out_dir.join(format!("{slug}_cand{}.vtu", cand.id));
            match std::fs::write(&path, vtu) {
                Ok(()) => (
                    false,
                    format!("Exported VTU scalar field '{}' ({nx}x{ny}) to {}", field_name, path.display()),
                    false,
                ),
                Err(e) => (true, format!("VTU export failed ({}): {e}", path.display()), false),
            }
        }
        topopt_view::TopOptViewAction::PromoteToCad(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("Send to CAD failed: candidate index {cand_idx} out of range."), false);
            };
            let Some(snap) = cand.snapshot.as_ref() else {
                return (true, format!("Send to CAD failed: Candidate #{} has no geometry snapshot.", cand.id), false);
            };
            let base_name = format!("{slug}_cand{}", cand.id);
            let mut asm_name = base_name.clone();
            let mut suffix = 2usize;
            while project.assemblies.iter().any(|a| a.name == asm_name) {
                asm_name = format!("{base_name}_{suffix}");
                suffix += 1;
            }
            match promote_snapshot_to_assembly(snap, &asm_name, None) {
                Ok((asm, meta)) => {
                    let report = omp_cad::verify_asset_physics_report(&asm, &meta);
                    let n_parts = asm.parts.len();
                    let has_brep = asm.solidcraft_json.is_some();
                    let vol_note = snapshot_to_surface_mesh_3d(snap)
                        .map(|m| format!(", V = {} cm³", viewkit::fmt2(m.volume().abs() * 1e6)))
                        .unwrap_or_default();
                    let brep_note =
                        if has_brep { "exact parametric B-Rep attached" } else { "watertight mesh solid attached" };
                    project.assemblies.push(asm);
                    (
                        false,
                        format!(
                            "Added CAD assembly '{}' ({}{vol_note}, mass = {} kg, {brep_note}) to project assemblies.",
                            asm_name,
                            viewkit::plural(n_parts, "part"),
                            viewkit::fmt2(report.total_mass_kg)
                        ),
                        true,
                    )
                }
                Err(e) => (
                    true,
                    format!("Send to CAD failed for '{}' Candidate #{}: {e}", study.problem_name, cand.id),
                    false,
                ),
            }
        }
        topopt_view::TopOptViewAction::RunHighFidelity(cand_idx) => {
            let Some(cand) = study.candidates.get(cand_idx) else {
                return (true, format!("High-fidelity verification: candidate index {cand_idx} out of range."), false);
            };
            let feas = if cand.feasible {
                "meets optimization criteria".to_string()
            } else {
                format!("max violation {}", viewkit::fmt2(cand.max_violation))
            };
            let obj_summary: Vec<String> = study
                .objective_specs
                .iter()
                .enumerate()
                .filter_map(|(k, (name, _, unit))| {
                    cand.objectives
                        .get(k)
                        .copied()
                        .filter(|v| v.is_finite())
                        .map(|v| format!("{name} = {}", viewkit::fmt_unit(v, unit)))
                })
                .collect();
            let tightest = cand
                .constraints
                .iter()
                .filter(|c| c.violation.is_finite())
                .max_by(|a, b| a.violation.total_cmp(&b.violation))
                .map(|c| {
                    format!(
                        "tightest margin {} = {} vs {} (viol {})",
                        c.name,
                        viewkit::fmt_unit(c.measured, &c.unit),
                        viewkit::fmt_unit(c.limit, &c.unit),
                        viewkit::fmt_unit(c.violation, &c.unit)
                    )
                });

            let mut parts = vec![format!("Verified '{}' Candidate #{} ({feas})", study.problem_name, cand.id)];

            if let Some(snap) = cand.snapshot.as_ref() {
                if let Some(mesh3d) = snapshot_to_surface_mesh_3d(snap) {
                    let wt = if mesh3d.is_watertight_manifold() { "watertight" } else { "open" };
                    let vol_cm3 = mesh3d.volume().abs() * 1e6;
                    let area_cm2 = mesh3d.surface_area() * 1e4;
                    let wall_str = omp::opt::kpi::estimate_mesh_min_wall_thickness(&mesh3d.verts, &mesh3d.tris)
                        .filter(|w| w.is_finite() && *w > 0.0)
                        .map(|w| format!(", min wall = {} mm", viewkit::fmt2(w * 1e3)))
                        .unwrap_or_default();
                    parts.push(format!(
                        "3D geometry: {wt} ({} tris, V = {} cm³, A = {} cm²{wall_str})",
                        mesh3d.tris.len(),
                        viewkit::fmt2(vol_cm3),
                        viewkit::fmt2(area_cm2)
                    ));
                }

                let check_name = format!("{slug}_cand{}_verify", cand.id);
                if let Ok((asm, meta)) = promote_snapshot_to_assembly(snap, &check_name, None) {
                    let report = omp_cad::verify_asset_physics_report(&asm, &meta);
                    let crit =
                        if report.meets_criteria { "meets geometry criteria" } else { "review geometry criteria" };
                    parts.push(format!(
                        "CAD physics: mass = {} kg, interferences = {} ({crit})",
                        viewkit::fmt2(report.total_mass_kg),
                        report.interference_count
                    ));
                }
            }

            // Refined Tri6 + active-set gap contact + full 1800-s WLTC verification for IPM motor studies.
            let pname_lc = study.problem_name.to_ascii_lowercase();
            if (pname_lc.contains("ipm") || pname_lc.contains("motor")) && !cand.theta.is_empty() {
                let mut spec = if pname_lc.contains("prius") {
                    MotorTopOptSpec::prius_2010_ipm()
                } else {
                    MotorTopOptSpec::ev_150kw_hairpin_ipm()
                };
                let mode = if cand.theta.len() == 17 {
                    MotorParamMode::BSplineVShape { nu: 4, nv: 3, theta_margin_rad: 0.04 }
                } else {
                    let n_layers = (cand.theta.len() / 11).clamp(1, 3);
                    MotorParamMode::MmvVShape { n_layers }
                };
                spec = spec.with_mode(mode);
                if cand.theta.len() == spec.var_bounds().len() {
                    let opts = MotorHarnessOptions {
                        stator_mesh_size_m: 0.0038,
                        rotor_mesh_size_m: 0.0030,
                        stator_n_arc: 24,
                        stator_n_rad: 8,
                        rotor_n_arc: 24,
                        rotor_n_rad: 8,
                        rotor_refine_passes: 2,
                        n_angles: 3,
                        id_grid_n: 4,
                        iq_grid_n: 4,
                        effmap_n_speed: 17,
                        effmap_n_torque: 15,
                        snapshot_nx: 48,
                        snapshot_ny: 48,
                    };
                    let cancel = AtomicBool::new(false);
                    match CachedStatorMotorHarness::new(spec, opts)
                        .and_then(|h| h.verify_candidate_high_fidelity(&cand.theta, &cancel))
                    {
                        Ok(hf) => {
                            parts.push(format!(
                                "Motor Tri6+WLTC: σ_max = {} MPa (SF {}), T_peak = {} N·m, demag margin = {}%, WLTC η = {}%, PM mass = {} kg",
                                viewkit::fmt2(hf.stress.max_von_mises_pa * 1e-6),
                                viewkit::fmt2(hf.stress.safety_factor),
                                viewkit::fmt2(hf.peak_torque_nm),
                                viewkit::fmt2(hf.min_demag_margin_pct),
                                viewkit::fmt2(hf.wltc_full.mean_motor_efficiency * 100.0),
                                viewkit::fmt2(hf.magnet_mass_kg)
                            ));
                        }
                        Err(e) => {
                            parts.push(format!("Motor Tri6+WLTC check note: {e}"));
                        }
                    }
                }
            }

            if !obj_summary.is_empty() {
                parts.push(format!("objectives: {}", obj_summary.join(", ")));
            }
            if let Some(t) = tightest {
                parts.push(t);
            }
            (false, parts.join(" — "), false)
        }
    }
}

/// Carries out an action of the design-space views.
fn design_action(d: &mut Doc, results: &[run::CaseResult], action: opt_view::DesignSpaceAction) {
    match action {
        opt_view::DesignSpaceAction::ApplyToModel { case, cand } => d.apply_candidate(case, cand),
        opt_view::DesignSpaceAction::AddAsCase { case, cand } => d.add_candidate_as_case(case, cand),
        opt_view::DesignSpaceAction::InspectFull { case, cand } => d.inspect_candidate_full(case, cand),
        opt_view::DesignSpaceAction::TopOpt(act) => {
            let (err, msg, mutated_project) =
                handle_topopt_action(results, d.rview.anim_case, d.path.as_deref(), &mut d.project, act);
            if mutated_project {
                d.touch();
            }
            d.rview.opt_view.topopt.set_action_status(err, msg.clone());
            d.messages.push((err, msg));
        }
    }
}

/// What the parts of the export sheet drawn here ask the app to do.
#[derive(Default)]
struct ExportExtra {
    render: bool,
    design: Option<opt_view::DesignSpaceAction>,
}

#[derive(Default)]
struct ExportRequest {
    recorder: bool,
    extra: ExportExtra,
}

/// The kinds of the export sheet that need the results views or the app.
fn export_part(
    ui: &mut egui::Ui,
    kind: export_menu::ExportKind,
    rview: &mut results::ResultsView,
    project: &omp::model::Project,
    results: &[run::CaseResult],
    title: &str,
    out: &mut ExportExtra,
) {
    use export_menu::ExportKind;
    match kind {
        ExportKind::ResultsCsv => rview.export_csv_ui(ui, results),
        ExportKind::Report => export_report_ui(ui, project, results, title),
        ExportKind::Image => {
            ui.label("Pictures and videos are rendered from the animation view.");
            out.render |= ui.button("Open render export…").clicked();
        }
        ExportKind::Rom => rom_explorer::export_rom_ui(ui),
        ExportKind::Topology => {
            let study = results
                .get(rview.anim_case)
                .and_then(|r| r.topopt.as_ref())
                .or_else(|| results.iter().find_map(|r| r.topopt.as_ref()));
            if let Some(action) = results::export_topology_ui(ui, rview, study) {
                out.design = Some(action);
            }
        }
        _ => {}
    }
}

/// Writes the channel and metric summary of one case as an HTML and Markdown report.
fn export_report_ui(ui: &mut egui::Ui, project: &omp::model::Project, results: &[run::CaseResult], title: &str) {
    if results.is_empty() {
        ui.label("Run the model to write a report of its results.");
        return;
    }
    let case_id = egui::Id::unique("report_case");
    let status_id = egui::Id::unique("report_status");
    let mut ix = ui.data(|m| m.get_temp::<usize>(case_id)).unwrap_or(0).min(results.len() - 1);
    ui.horizontal(|ui| {
        ui.label("Result case");
        egui::ComboBox::from_id_salt(case_id).selected_text(results[ix].case_name.as_str()).show_ui(ui, |ui| {
            for (i, r) in results.iter().enumerate() {
                ui.selectable_value(&mut ix, i, r.case_name.as_str());
            }
        });
    });
    ui.data_mut(|m| m.insert_temp(case_id, ix));
    ui.label(RichText::new("Channel ranges, metrics and modes, with the plots as files next to it.").small().weak());
    if ui.button("Save report…").clicked()
        && let Some(path) = viewkit::save_dialog("HTML report", &["html"], format!("{}.html", title.replace(' ', "_")))
    {
        let ctx = omp::report::ReportContext {
            project: Some(project),
            result: Some(&results[ix]),
            ..Default::default()
        };
        let template = format!(
            "# {title}\n\nCase: {}\n\n## Channels\n\n{{{{channels}}}}\n\n## Metrics\n\n{{{{metrics}}}}\n\n## Modes\n\n{{{{modes}}}}\n",
            results[ix].case_name
        );
        let base = path.file_stem().map_or_else(|| "report".into(), |n| n.to_string_lossy().into_owned());
        let dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));
        let written = omp::report::render_report_with(&template, &ctx, &Default::default())
            .and_then(|r| r.write_to_dir(dir, &base).map(|_| r.warnings.len()));
        let status = match written {
            Ok(0) => (false, format!("Saved the report to {}", path.display())),
            Ok(n) => (
                false,
                format!("Saved the report to {} with {}", path.display(), viewkit::plural(n, "warning")),
            ),
            Err(e) => (true, format!("Could not save the report: {e}")),
        };
        ui.data_mut(|m| m.insert_temp(status_id, status));
    }
    if let Some((failed, msg)) = ui.data(|m| m.get_temp::<(bool, String)>(status_id)) {
        let severity = if failed { viewkit::Severity::Error } else { viewkit::Severity::Success };
        viewkit::status_banner(ui, severity, &msg);
    }
}

