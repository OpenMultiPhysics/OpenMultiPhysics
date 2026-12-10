//! Render export dialog of the 3D animation tab: stills and image sequences (PNG, 16-bit PNG, OpenEXR with AOVs) and videos
//! (MP4, GIF) made by the headless renderer (`omp::render::export`) at a resolution that does not depend on the window, with any
//! preset (raster, enhanced, path traced, offline), a fixed, orbiting, keyframed or body-following camera and optional OIDN
//! denoising. The job runs on its own thread and reports progress, ETA and the files written; "Cancel" stops it after the image in
//! progress. The screen-capture export of the playback bar remains the fallback when the renderer reports an error.

use super::view3d::View3D;
use eframe::egui::{self, RichText};
use omp::assemble::Visual;
use omp::render::export::{
    Aovs, CameraKey, CameraParams, CameraPath, CameraSpec, ExportJob, ExportProgress, ExportReport, FrameSel, ImageFormat, MagDisplay, MagSetting, Ortho, Preset,
    StillRequest, StillSource, VideoFormat, ffmpeg_path, run_export_cancellable,
};
use omp::render::pt::ColorMode;
use omp::run::CaseResult;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};

/// What the caller has to do after the dialog was shown.
#[derive(PartialEq, Eq)]
pub enum Action {
    None,
    /// the user chose the screen-capture export after a renderer error
    Fallback,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fmt {
    Png8,
    Png16,
    Exr,
}

impl Fmt {
    fn image(self) -> ImageFormat {
        match self {
            Fmt::Png8 => ImageFormat::Png8,
            Fmt::Png16 => ImageFormat::Png16,
            Fmt::Exr => ImageFormat::Exr,
        }
    }

    fn ext(self) -> &'static str {
        if self == Fmt::Exr { "exr" } else { "png" }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Frames {
    Current,
    All,
    Range,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cam {
    Current,
    Orbit,
    Keys,
    Follow,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Vid {
    None,
    Mp4,
    Gif,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Samples {
    Spp,
    Budget,
}

const SIZES: [(&str, usize, usize); 3] = [("1080p (1920 × 1080)", 1920, 1080), ("1440p (2560 × 1440)", 2560, 1440), ("4K (3840 × 2160)", 3840, 2160)];

enum Msg {
    Progress(ExportProgress),
    Done(Result<ExportReport, String>),
}

/// A running export.
struct Job {
    rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
    progress: ExportProgress,
    cancelling: bool,
}

/// State of the dialog.
pub struct RenderExport {
    pub open: bool,
    /// the settings were copied from the view since the dialog was opened
    seeded: bool,
    preset: Preset,
    /// index in `SIZES`, or `SIZES.len()` for a custom size
    size: usize,
    width: usize,
    height: usize,
    samples: Samples,
    spp: u32,
    budget_s: f64,
    color_mode: ColorMode,
    exposure_ev: f32,
    env: omp::render::env::EnvSettings,
    format: Fmt,
    aovs: Aovs,
    frames: Frames,
    first: usize,
    last: usize,
    step: usize,
    cam: Cam,
    turns: f64,
    elevation: Option<f64>,
    keys: Vec<(f64, CameraParams)>,
    key_t: f64,
    follow_body: String,
    follow_offset: [f64; 3],
    video: Vid,
    fps: f64,
    crf: u8,
    oidn: bool,
    out: Option<PathBuf>,
    /// ffmpeg / OIDN found (looked up when the dialog opens)
    ffmpeg: bool,
    oidn_ok: bool,
    job: Option<Job>,
    report: Option<Result<ExportReport, String>>,
}

impl Default for RenderExport {
    fn default() -> Self {
        RenderExport {
            open: false,
            seeded: false,
            preset: Preset::Offline,
            size: 0,
            width: 1920,
            height: 1080,
            samples: Samples::Spp,
            spp: 0,
            budget_s: 10.0,
            color_mode: ColorMode::DataFaithful,
            exposure_ev: 0.0,
            env: Default::default(),
            format: Fmt::Png8,
            aovs: Aovs::default(),
            frames: Frames::Current,
            first: 0,
            last: 0,
            step: 1,
            cam: Cam::Current,
            turns: 1.0,
            elevation: None,
            keys: vec![],
            key_t: 0.0,
            follow_body: String::new(),
            follow_offset: [2.0, -2.0, 1.0],
            video: Vid::None,
            fps: 30.0,
            crf: 18,
            oidn: false,
            out: None,
            ffmpeg: false,
            oidn_ok: false,
            job: None,
            report: None,
        }
    }
}

fn preset_label(p: Preset) -> &'static str {
    match p {
        Preset::Raster => "Raster",
        Preset::Enhanced => "Enhanced",
        Preset::Pt => "Path traced",
        Preset::Offline => "Offline",
    }
}

fn color_label(c: ColorMode) -> &'static str {
    match c {
        ColorMode::DataFaithful => "Data-faithful",
        ColorMode::DataFlat => "Data-flat",
        ColorMode::Cinematic => "Cinematic",
    }
}

/// "1 h 02 min", "3 min 05 s" or "12 s".
fn fmt_dur(s: f64) -> String {
    if !s.is_finite() || s < 0.0 {
        return "-".into();
    }
    let s = s.round() as u64;
    if s >= 3600 {
        format!("{} h {:02} min", s / 3600, s % 3600 / 60)
    } else if s >= 60 {
        format!("{} min {:02} s", s / 60, s % 60)
    } else {
        format!("{s} s")
    }
}

/// The names of the parts of the model (the bodies a camera can follow), sorted.
fn body_names(visuals: &[Visual]) -> Vec<String> {
    let mut v: Vec<String> = visuals
        .iter()
        .filter_map(|x| match x {
            Visual::Body { name, .. } | Visual::Mesh { name, .. } | Visual::Particles { name, .. } if !name.is_empty() => Some(name.clone()),
            _ => None,
        })
        .collect();
    v.sort();
    v.dedup();
    v
}

/// The camera of the view as a custom camera (the angles in degrees).
fn view_camera(view: &View3D) -> CameraParams {
    CameraParams {
        yaw: Some(view.yaw.to_degrees()),
        pitch: Some(view.pitch.to_degrees()),
        dist: Some(view.dist),
        target: Some(view.target),
        ortho: view.ortho.then_some(Ortho::Fit(true)),
        ..Default::default()
    }
}

fn open_folder(dir: &Path) {
    #[cfg(target_os = "macos")]
    let cmd = "open";
    #[cfg(target_os = "windows")]
    let cmd = "explorer";
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let cmd = "xdg-open";
    let _ = std::process::Command::new(cmd).arg(dir).spawn();
}

impl RenderExport {
    /// Opens the dialog; the settings of the view are copied in on the next `show`.
    pub fn open(&mut self) {
        self.open = true;
        self.seeded = false;
    }

    /// Whether an export is running.
    #[allow(dead_code)]
    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn seed(&mut self, view: &View3D, n: usize, frame: usize) {
        self.seeded = true;
        self.ffmpeg = ffmpeg_path().is_some();
        self.oidn_ok = omp::render::oidn::available();
        if !self.oidn_ok {
            self.oidn = false;
        }
        if !self.ffmpeg && self.video == Vid::Mp4 {
            self.video = Vid::None;
        }
        self.color_mode = view.live.color_mode;
        self.exposure_ev = view.live.exposure_ev;
        self.env = view.live.env.clone();
        self.last = n.saturating_sub(1);
        self.first = self.first.min(self.last);
        let _ = frame;
    }

    /// Draws the dialog (when open) and polls a running job. `case` is the result of the 3D view, `frame` the frame it shows.
    pub fn show(&mut self, ctx: &egui::Context, case: &CaseResult, view: &View3D, frame: usize) -> Action {
        self.poll();
        if !self.open {
            return Action::None;
        }
        let n = case.frames.len().max(1);
        if !self.seeded {
            self.seed(view, n, frame);
        }
        if self.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let mut open = self.open;
        let mut action = Action::None;
        egui::Window::new("Render export").open(&mut open).default_width(430.0).default_height(560.0).resizable(true).show(ctx, |ui| {
            let busy = self.job.is_some();
            egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
                ui.add_enabled_ui(!busy, |ui| self.form(ui, case, view, n, frame));
                ui.add_space(6.0);
                ui.separator();
                action = self.run_panel(ui, case, view, n, frame);
            });
        });
        // a running export keeps the dialog open; closing the window only hides it
        self.open = open;
        action
    }

    fn form(&mut self, ui: &mut egui::Ui, case: &CaseResult, view: &View3D, n: usize, frame: usize) {
        let last = n - 1;
        ui.label(RichText::new(format!("Case {} - {} frame(s)", case.case_name, n)).small().weak());
        egui::Grid::new("render_export_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Preset");
            egui::ComboBox::from_id_salt("rexp_preset").selected_text(preset_label(self.preset)).show_ui(ui, |ui| {
                for p in [Preset::Raster, Preset::Enhanced, Preset::Pt, Preset::Offline] {
                    ui.selectable_value(&mut self.preset, p, preset_label(p));
                }
            });
            ui.end_row();

            ui.label("Size");
            ui.horizontal(|ui| {
                let cur = if self.size < SIZES.len() { SIZES[self.size].0.to_string() } else { format!("Custom ({} × {})", self.width, self.height) };
                egui::ComboBox::from_id_salt("rexp_size").selected_text(cur).show_ui(ui, |ui| {
                    for (i, (name, w, h)) in SIZES.iter().enumerate() {
                        if ui.selectable_label(self.size == i, *name).clicked() {
                            (self.size, self.width, self.height) = (i, *w, *h);
                        }
                    }
                    if ui.selectable_label(self.size == SIZES.len(), "Custom").clicked() {
                        self.size = SIZES.len();
                    }
                });
                if self.size == SIZES.len() {
                    super::numfield::bounded_drag(ui, &mut self.width, 64.0, 16384.0, |d| d.speed(8.0));
                    ui.label("×");
                    super::numfield::bounded_drag(ui, &mut self.height, 64.0, 16384.0, |d| d.speed(8.0));
                }
            });
            ui.end_row();

            if self.preset != Preset::Raster {
                ui.label("Quality");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.samples, Samples::Spp, "samples");
                    ui.radio_value(&mut self.samples, Samples::Budget, "time per frame");
                    match self.samples {
                        Samples::Spp => {
                            if self.spp == 0 {
                                self.spp = StillRequest::default_spp(self.preset);
                            }
                            super::numfield::bounded_drag(ui, &mut self.spp, 1.0, 65536.0, |d| d.speed(1.0).suffix(" spp"));
                        }
                        Samples::Budget => {
                            super::numfield::bounded_drag(ui, &mut self.budget_s, 0.1, 3600.0, |d| d.speed(0.2).suffix(" s"));
                        }
                    }
                });
                ui.end_row();

                ui.label("Color");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("rexp_color").selected_text(color_label(self.color_mode)).show_ui(ui, |ui| {
                        for c in [ColorMode::DataFaithful, ColorMode::DataFlat, ColorMode::Cinematic] {
                            ui.selectable_value(&mut self.color_mode, c, color_label(c));
                        }
                    });
                    if self.color_mode == ColorMode::Cinematic {
                        ui.add(egui::DragValue::new(&mut self.exposure_ev).speed(0.05).range(-8.0..=8.0).suffix(" EV"));
                    }
                });
                ui.end_row();

                ui.label("Environment");
                ui.vertical(|ui| {
                    super::render_panel::env_controls(ui, &mut self.env, "rexp");
                });
                ui.end_row();
            }

            ui.label("Format");
            ui.horizontal(|ui| {
                ui.radio_value(&mut self.format, Fmt::Png8, "PNG");
                ui.radio_value(&mut self.format, Fmt::Png16, "PNG 16-bit");
                ui.radio_value(&mut self.format, Fmt::Exr, "EXR");
            });
            ui.end_row();

            ui.label("");
            ui.add_enabled_ui(self.format == Fmt::Exr, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.aovs.albedo, "albedo");
                    ui.checkbox(&mut self.aovs.normal, "normal");
                    ui.checkbox(&mut self.aovs.depth, "depth");
                    ui.checkbox(&mut self.aovs.value, "field value");
                })
                .response
                .on_disabled_hover_text("AOV layers are stored in OpenEXR files only");
            });
            ui.end_row();

            ui.label("Frames");
            ui.horizontal(|ui| {
                ui.radio_value(&mut self.frames, Frames::Current, format!("current ({frame})"));
                ui.add_enabled_ui(n > 1, |ui| {
                    ui.radio_value(&mut self.frames, Frames::All, "all");
                    ui.radio_value(&mut self.frames, Frames::Range, "range");
                });
            });
            ui.end_row();
            if self.frames == Frames::Range && n > 1 {
                ui.label("");
                ui.horizontal(|ui| {
                    self.last = self.last.min(last);
                    self.first = self.first.min(self.last);
                    if super::numfield::bounded_drag(ui, &mut self.first, 0.0, last as f64, |d| d.speed(0.5).prefix("from ")).changed() && self.first > self.last {
                        self.last = self.first;
                    }
                    if super::numfield::bounded_drag(ui, &mut self.last, 0.0, last as f64, |d| d.speed(0.5).prefix("to ")).changed() && self.last < self.first {
                        self.first = self.last;
                    }
                    super::numfield::bounded_drag(ui, &mut self.step, 1.0, n as f64, |d| d.speed(0.2).prefix("every "));
                });
                ui.end_row();
            }

            ui.label("Camera");
            ui.horizontal_wrapped(|ui| {
                ui.radio_value(&mut self.cam, Cam::Current, "current view");
                ui.radio_value(&mut self.cam, Cam::Orbit, "orbit");
                ui.radio_value(&mut self.cam, Cam::Keys, "keyframes");
                ui.radio_value(&mut self.cam, Cam::Follow, "follow body");
            });
            ui.end_row();
        });

        match self.cam {
            Cam::Current => {}
            Cam::Orbit => {
                ui.horizontal(|ui| {
                    ui.label("turns");
                    ui.add(egui::DragValue::new(&mut self.turns).speed(0.05).range(-20.0..=20.0));
                    let mut fixed = self.elevation.is_some();
                    if ui.checkbox(&mut fixed, "elevation").changed() {
                        self.elevation = fixed.then_some(view.pitch.to_degrees());
                    }
                    if let Some(e) = &mut self.elevation {
                        ui.add(egui::DragValue::new(e).speed(0.5).range(-89.0..=89.0).suffix("°"));
                    }
                });
                ui.label(RichText::new("One orbit around the model over the exported frames (the elevation of the view when off).").small().weak());
            }
            Cam::Keys => {
                ui.horizontal(|ui| {
                    ui.label("time");
                    ui.add(egui::DragValue::new(&mut self.key_t).speed(0.01).suffix(" s"));
                    if ui.button("Add current view as key").clicked() {
                        self.keys.retain(|(t, _)| (*t - self.key_t).abs() > 1e-12);
                        self.keys.push((self.key_t, view_camera(view)));
                        self.keys.sort_by(|a, b| a.0.total_cmp(&b.0));
                    }
                });
                let mut del = None;
                for (i, (t, c)) in self.keys.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!("t = {} s: yaw {:.0}°, pitch {:.0}°, dist {:.2} m", omp::model::fmt_sci(*t), c.yaw.unwrap_or(0.0), c.pitch.unwrap_or(0.0), c.dist.unwrap_or(0.0)));
                        if ui.small_button("✕").clicked() {
                            del = Some(i);
                        }
                    });
                }
                if let Some(i) = del {
                    self.keys.remove(i);
                }
                if self.keys.is_empty() {
                    ui.label(RichText::new("Move the 3D view, then add it as a key at a time of the result. The camera is interpolated between keys.").small().weak());
                }
            }
            Cam::Follow => {
                let names = body_names(&case.visuals);
                if !names.iter().any(|x| *x == self.follow_body) {
                    self.follow_body = names.first().cloned().unwrap_or_default();
                }
                egui::ComboBox::from_id_salt("rexp_follow").selected_text(if self.follow_body.is_empty() { "no body".to_string() } else { self.follow_body.clone() }).show_ui(ui, |ui| {
                    for nm in &names {
                        ui.selectable_value(&mut self.follow_body, nm.clone(), nm);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("offset");
                    for (v, l) in self.follow_offset.iter_mut().zip(["x", "y", "z"]) {
                        ui.add(egui::DragValue::new(v).speed(0.05).prefix(format!("{l} ")).suffix(" m"));
                    }
                });
            }
        }

        ui.add_space(4.0);
        egui::Grid::new("render_export_grid2").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            let multi = self.frames != Frames::Current && n > 1;
            ui.label("Video");
            ui.horizontal(|ui| {
                ui.add_enabled_ui(multi, |ui| {
                    ui.radio_value(&mut self.video, Vid::None, "none");
                    ui.add_enabled_ui(self.ffmpeg, |ui| ui.radio_value(&mut self.video, Vid::Mp4, "MP4").on_disabled_hover_text("MP4 needs ffmpeg (macOS: brew install ffmpeg, Linux: your package manager, Windows: winget install ffmpeg; release packages bundle it)"));
                    ui.radio_value(&mut self.video, Vid::Gif, "GIF");
                });
            });
            ui.end_row();
            if !self.ffmpeg {
                ui.label("");
                ui.label(RichText::new("ffmpeg was not found: MP4 is off (install it and restart); GIF works without it.").small().weak());
                ui.end_row();
            } else if !multi {
                self.video = Vid::None;
            }
            if self.video != Vid::None && multi {
                ui.label("");
                ui.horizontal(|ui| {
                    super::numfield::bounded_drag(ui, &mut self.fps, 1.0, 120.0, |d| d.speed(0.5).suffix(" frames/s"));
                    if self.video == Vid::Mp4 {
                        super::numfield::bounded_drag(ui, &mut self.crf, 0.0, 51.0, |d| d.speed(0.2).prefix("CRF "));
                    }
                });
                ui.end_row();
            }

            ui.label("Denoise");
            ui.add_enabled_ui(self.oidn_ok && self.preset != Preset::Raster, |ui| {
                ui.checkbox(&mut self.oidn, "OIDN (Intel Open Image Denoise)");
            })
            .response
            .on_disabled_hover_text(if self.oidn_ok { "The raster has no noise to remove" } else { "OIDN library not found (see the documentation of the render presets)" });
            ui.end_row();

            ui.label("Output");
            ui.horizontal(|ui| {
                let label = self.out.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not chosen".into());
                if ui.button("Choose…").clicked() {
                    let multi_img = multi;
                    let stem = if multi_img { "frame" } else { "render" };
                    let mut dlg = rfd::FileDialog::new().set_title("Output file").set_file_name(format!("{stem}.{}", self.format.ext()));
                    dlg = dlg.add_filter(self.format.ext().to_uppercase(), &[self.format.ext()]);
                    if let Some(p) = dlg.save_file() {
                        self.out = Some(p);
                    }
                }
                ui.label(RichText::new(label).small().weak());
            });
            ui.end_row();
        });
        if self.frames != Frames::Current && n > 1 {
            ui.label(RichText::new("With several frames the frame number is added to the file name.").small().weak());
        }
    }

    fn run_panel(&mut self, ui: &mut egui::Ui, case: &CaseResult, view: &View3D, n: usize, frame: usize) -> Action {
        let mut action = Action::None;
        if let Some(job) = &self.job {
            let p = &job.progress;
            let f = if p.total > 0 { p.done as f32 / p.total as f32 } else { 0.0 };
            ui.add(egui::ProgressBar::new(f).show_percentage().text(format!("{} / {} images", p.done, p.total)));
            ui.horizontal(|ui| {
                if !p.stage.is_empty() {
                    ui.label(RichText::new(&p.stage).small());
                }
                if let Some(eta) = p.eta_s {
                    ui.label(RichText::new(format!("about {} left", fmt_dur(eta))).small().weak());
                }
            });
            if let Some(f) = &p.last_file {
                ui.label(RichText::new(f.display().to_string()).small().weak());
            }
            let mut stop = !job.cancelling && ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
            ui.horizontal(|ui| {
                ui.spinner();
                if ui.add_enabled(!job.cancelling, egui::Button::new("Stop export")).on_hover_text("Stop the export mid-render (Esc)").clicked() {
                    stop = true;
                }
                if job.cancelling {
                    ui.label(RichText::new("stopping …").small().weak());
                }
            });
            if stop && let Some(j) = &mut self.job {
                j.cancel.store(true, Ordering::Relaxed);
                j.cancelling = true;
            }
            return action;
        }
        let can_start = self.out.is_some() && (self.cam != Cam::Keys || !self.keys.is_empty()) && (self.cam != Cam::Follow || !self.follow_body.is_empty());
        ui.horizontal(|ui| {
            if ui.add_enabled(can_start, egui::Button::new("Start export")).on_disabled_hover_text("Choose the output file first (and add a key or a body for those cameras)").clicked() {
                self.start(ui.ctx(), case, view, n, frame);
            }
            if ui.button("Close").clicked() {
                self.open = false;
            }
        });
        match &self.report {
            Some(Ok(r)) => {
                ui.add_space(4.0);
                ui.label(RichText::new(format!("Done: {} image(s) in {}", r.files.len(), fmt_dur(r.seconds))).strong());
                if let Some(v) = &r.video {
                    ui.label(RichText::new(format!("video {}", v.display())).small());
                }
                if let Some(f) = r.files.last() {
                    ui.label(RichText::new(f.display().to_string()).small().weak());
                }
                for w in &r.warnings {
                    ui.label(RichText::new(w).small().color(ui.visuals().warn_fg_color));
                }
                let dir = r.video.as_ref().or(r.files.first()).and_then(|p| p.parent().map(Path::to_path_buf));
                if let Some(d) = dir
                    && ui.button("Open folder").clicked()
                {
                    open_folder(&d);
                }
            }
            Some(Err(e)) => {
                ui.add_space(4.0);
                ui.label(RichText::new(format!("The renderer failed: {e}")).color(ui.visuals().error_fg_color));
                if ui.button("Use screen capture instead").on_hover_text("The capture export of the playback bar: it grabs the viewer window frame by frame at the window resolution").clicked() {
                    self.open = false;
                    action = Action::Fallback;
                }
            }
            None => {}
        }
        action
    }

    fn start(&mut self, ctx: &egui::Context, case: &CaseResult, view: &View3D, n: usize, frame: usize) {
        self.report = None;
        let Some(out) = self.out.clone() else { return };
        let src = match StillSource::from_result(&case.case_name, case) {
            Ok(mut s) => {
                // the material appearances of the viewer (transmission, emission, textures)
                s.appearances = view.comp_appearances.clone();
                s.base_dir = view.model_dir.clone();
                s
            }
            Err(e) => {
                self.report = Some(Err(e));
                return;
            }
        };
        let preset = self.preset;
        let spp = if self.spp == 0 { StillRequest::default_spp(preset) } else { self.spp };
        let cur = frame.min(n - 1);
        let frames = match self.frames {
            Frames::Current => FrameSel::One(cur),
            Frames::All => FrameSel::All,
            Frames::Range => FrameSel::Range { first: self.first.min(n - 1), last: self.last.min(n - 1).max(self.first.min(n - 1)), step: self.step.max(1) },
        };
        let request = StillRequest {
            frame: Some(cur),
            preset,
            width: self.width,
            height: self.height,
            spp,
            camera: CameraSpec::Custom(view_camera(view)),
            mag3d: MagSetting::Custom(MagDisplay { opts: view.mag3d, phase: None }),
            color_mode: Some(self.color_mode),
            exposure_ev: self.exposure_ev,
            time_budget_ms: (preset != Preset::Raster && self.samples == Samples::Budget).then_some(self.budget_s * 1000.0),
            volume: view.live.volume.clone(),
            env: self.env.clone(),
            ..Default::default()
        };
        let camera_path = match self.cam {
            Cam::Current => CameraPath::Fixed(CameraSpec::Custom(view_camera(view))),
            Cam::Orbit => CameraPath::Orbit { turns: self.turns, elevation_deg: self.elevation },
            Cam::Keys => CameraPath::Keyframes(self.keys.iter().map(|(t, c)| CameraKey { t: *t, cam: c.clone() }).collect()),
            Cam::Follow => CameraPath::Follow { body: self.follow_body.clone(), offset: self.follow_offset },
        };
        let multi = !matches!(frames, FrameSel::One(_) | FrameSel::Last);
        let video = match (self.video, multi) {
            (Vid::Mp4, true) => VideoFormat::Mp4 { fps: self.fps, crf: self.crf },
            (Vid::Gif, true) => VideoFormat::Gif { fps: self.fps },
            _ => VideoFormat::None,
        };
        let job = ExportJob { frames, request, format: self.format.image(), aovs: if self.format == Fmt::Exr { Aovs { albedo: self.aovs.albedo, normal: self.aovs.normal, depth: self.aovs.depth, value: self.aovs.value } } else { Aovs::default() }, camera_path, out, video, oidn: self.oidn && self.oidn_ok && preset != Preset::Raster };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let ctx = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("render-export".into())
            .spawn(move || {
                let tx2 = tx.clone();
                let ctx2 = ctx.clone();
                let res = run_export_cancellable(&src, &job, Some(flag.clone()), &mut |p: &ExportProgress| {
                    let _ = tx2.send(Msg::Progress(ExportProgress { done: p.done, total: p.total, eta_s: p.eta_s, last_file: p.last_file.clone(), stage: p.stage.clone() }));
                    ctx2.request_repaint();
                    !flag.load(Ordering::Relaxed)
                });
                let _ = tx.send(Msg::Done(res));
                ctx.request_repaint();
            });
        match spawned {
            Ok(_) => self.job = Some(Job { rx, cancel, progress: ExportProgress { done: 0, total: 0, eta_s: None, last_file: None, stage: "starting".into() }, cancelling: false }),
            Err(e) => self.report = Some(Err(format!("cannot start the export thread: {e}"))),
        }
    }

    /// Takes the messages of the running job.
    fn poll(&mut self) {
        let Some(job) = &mut self.job else { return };
        let mut done = None;
        loop {
            match job.rx.try_recv() {
                Ok(Msg::Progress(p)) => job.progress = p,
                Ok(Msg::Done(r)) => done = Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    // the worker ended without a result: it panicked
                    if done.is_none() {
                        done = Some(Err("the export stopped unexpectedly (internal error in the render thread); see the log".to_string()));
                    }
                    break;
                }
            }
        }
        if let Some(r) = done {
            let cancelled = job.cancelling;
            self.job = None;
            self.report = Some(match r {
                Err(e) if cancelled => Err(format!("cancelled ({e})")),
                r => r,
            });
        }
    }
}
