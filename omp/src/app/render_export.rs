//! Render export dialog of the 3D animation tab: stills and image sequences (PNG, 16-bit PNG, OpenEXR with AOVs) and videos
//! (MP4, GIF) made by the headless renderer (`omp::render::export`) at a resolution that does not depend on the window, with any
//! preset (raster, enhanced, path traced, offline), a fixed, orbiting, keyframed or body-following camera and optional OIDN
//! denoising. The job runs on its own thread and reports progress, ETA and the files written; "Cancel" stops it after the image in
//! progress. The screen-capture export of the playback bar remains the fallback when the renderer reports an error.

use super::detach;
use super::render_panel;
use super::theme;
use super::view3d::View3D;
use eframe::egui::{self, Align2, RichText, Stroke};
use omp::assemble::Visual;
use omp::render::export::{
    AnimationOptions, Aovs, CameraKey, CameraParams, CameraPath, CameraSpec, ExportJob, ExportProgress, ExportReport,
    FrameSel, ImageFormat, LazyStillSource, MagDisplay, MagSetting, Ortho, Preset, StillRequest, StillSource,
    VideoFormat, ffmpeg_path, follow_case_pos, run_export_lazy,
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

const SIZES: [(&str, usize, usize); 3] =
    [("1080p (1920 × 1080)", 1920, 1080), ("1440p (2560 × 1440)", 2560, 1440), ("4K (3840 × 2160)", 3840, 2160)];

enum Msg {
    Progress(ExportProgress),
    Done(Result<ExportReport, String>),
}

enum ExportSrc<'a> {
    Case(&'a Arc<Vec<CaseResult>>, usize),
    Preview(&'a omp::model::Project),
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
    spectral: bool,
    phys_cam: omp::render::pt::PhysicalCameraSettings,
    env: omp::render::env::EnvSettings,
    format: Fmt,
    aovs: Aovs,
    frames: Frames,
    first: usize,
    last: usize,
    step: usize,
    /// the frame range is entered in seconds (transient results)
    range_in_time: bool,
    cam: Cam,
    turns: f64,
    elevation: Option<f64>,
    keys: Vec<(f64, CameraParams)>,
    key_t: f64,
    follow_body: String,
    follow_offset: [f64; 3],
    video: Vid,
    /// also keep individual PNG / EXR frame images when exporting MP4 or GIF
    keep_frames: bool,
    /// include active CFD / 3D magnetics cut slices in exported frames
    export_slices: bool,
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
            spectral: false,
            phys_cam: omp::render::pt::PhysicalCameraSettings::default(),
            env: Default::default(),
            format: Fmt::Png8,
            aovs: Aovs::default(),
            frames: Frames::Current,
            first: 0,
            last: 0,
            step: 1,
            range_in_time: false,
            cam: Cam::Current,
            turns: 1.0,
            elevation: None,
            keys: vec![],
            key_t: 0.0,
            follow_body: String::new(),
            follow_offset: [2.0, -2.0, 1.0],
            video: Vid::None,
            keep_frames: false,
            export_slices: true,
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

/// Index of the frame whose time is closest to `t`; `times` ascend and are not empty.
fn nearest_frame(times: &[f64], t: f64) -> usize {
    let i = times.partition_point(|&x| x < t).min(times.len() - 1);
    if i > 0 && t - times[i - 1] <= times[i] - t { i - 1 } else { i }
}

fn preset_label(p: Preset) -> &'static str {
    match p {
        Preset::Raster => "Raster",
        Preset::Enhanced => "Enhanced",
        Preset::Pt => "Path traced",
        Preset::Offline => "Offline",
        Preset::Pbr => "Physically Based (Spectral)",
    }
}

fn color_label(c: ColorMode) -> &'static str {
    render_panel::color_mode_label(c)
}

/// Shortens long filesystem paths for compact display while preserving the filename.
fn short_path(p: &Path, max_chars: usize) -> String {
    let s = p.display().to_string();
    if s.chars().count() <= max_chars {
        return s;
    }
    if let Some(name) = p.file_name().map(|f| f.to_string_lossy()) {
        let name_len = name.chars().count();
        if name_len + 4 <= max_chars {
            let keep = max_chars - name_len - 4;
            let prefix: String = s.chars().take(keep).collect();
            return format!("{prefix}…/{name}");
        }
    }
    let tail: String = s.chars().rev().take(max_chars.saturating_sub(1)).collect::<String>().chars().rev().collect();
    format!("…{tail}")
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

/// The names of the parts of the model (the bodies a camera can follow, including CFD immersed bodies), sorted.
fn body_names(visuals: &[Visual], cfd: Option<&omp::cfd::viz::CfdViz>) -> Vec<String> {
    let mut v: Vec<String> = visuals
        .iter()
        .filter_map(|x| match x {
            Visual::Body { name, .. } | Visual::Mesh { name, .. } | Visual::Particles { name, .. }
                if !name.is_empty() =>
            {
                Some(name.clone())
            }
            _ => None,
        })
        .collect();
    if let Some(c) = cfd {
        for d in &c.domains {
            if d.size[0] <= 0.0 || d.frames.is_empty() {
                continue;
            }
            for s in &d.shapes {
                if !s.comp.is_empty() {
                    v.push(s.comp.clone());
                }
            }
        }
    }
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

    fn seed(&mut self, view: &View3D, n: usize, frame_t: f64) {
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
        self.spectral = view.live.spectral;
        self.phys_cam = view.live.phys_cam;
        self.env = view.live.env.clone();
        self.last = n.saturating_sub(1);
        self.first = self.first.min(self.last);
        if frame_t.is_finite() && frame_t >= 0.0 {
            self.key_t = frame_t;
        }
    }

    /// Compact floating progress badge shown when a background export runs while the dialog is closed.
    fn show_background_badge(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.job else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        let p = &job.progress;
        let f = if p.total > 0 { p.done as f32 / p.total as f32 } else { 0.0 };
        let dark = ctx.theme() == egui::Theme::Dark;
        let mut reopen = false;
        egui::Area::new(egui::Id::unique("omp_render_export_bg_badge"))
            .order(egui::Order::Foreground)
            .anchor(Align2::RIGHT_BOTTOM, egui::vec2(-14.0, -14.0))
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(theme::popover_fill(dark))
                    .stroke(Stroke::new(1.0, theme::popover_stroke(dark)))
                    .corner_radius(theme::R_MD)
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(
                                RichText::new(format!("Rendering {}/{}", p.done, p.total.max(1))).small().strong(),
                            );
                            if let Some(eta) = p.eta_s {
                                ui.label(RichText::new(format!("~{}", fmt_dur(eta))).small().weak());
                            }
                            ui.add(egui::ProgressBar::new(f).desired_width(72.0));
                            if ui.small_button("Show").on_hover_text("Reopen the Render Export window").clicked() {
                                reopen = true;
                            }
                        });
                    });
            });
        if reopen {
            self.open = true;
        }
    }

    /// Draws the dialog (when open) and polls a running job. `results[case_idx]` is the result of the 3D view, `frame` the frame it shows.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        results: &Arc<Vec<CaseResult>>,
        case_idx: usize,
        view: &View3D,
        frame: usize,
        cfd_slices: Option<super::cfd3d::SliceExportCfg>,
    ) -> Action {
        self.poll();
        if !self.open {
            self.show_background_badge(ctx);
            return Action::None;
        }
        let Some(case) = results.get(case_idx) else {
            return Action::None;
        };
        let n = case.frame_count().max(1);
        if !self.seeded {
            let frame_t = case.frame_at(frame.min(n - 1)).map(|f| f.t).unwrap_or(0.0);
            self.seed(view, n, frame_t);
        }
        if self.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let mut open = self.open;
        let mut action = Action::None;
        detach::styled_window(ctx, "render_export_win", "Render export", [430.0, 560.0], &mut open, |ui| {
            let busy = self.job.is_some();
            egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
                ui.add_enabled_ui(!busy, |ui| self.form(ui, case, view, n, frame, cfd_slices.as_ref()));
                ui.add_space(6.0);
                ui.separator();
                action = self.run_panel(ui, results, case_idx, view, n, frame, cfd_slices.as_ref());
            });
        });
        // a running export keeps running in the background; closing the window hides it behind a compact progress badge
        self.open = open;
        action
    }

    /// Draws the render export dialog for a Geometry Editor / model preview scene (single-frame still export).
    pub fn show_project_preview(
        &mut self,
        ctx: &egui::Context,
        project: &omp::model::Project,
        preview_visuals: &[Visual],
        view: &View3D,
    ) {
        self.poll();
        if !self.open {
            self.show_background_badge(ctx);
            return;
        }
        if !self.seeded {
            self.seed(view, 1, 0.0);
        }
        if self.job.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        let mut open = self.open;
        detach::styled_window(ctx, "render_export_preview_win", "Render export", [430.0, 560.0], &mut open, |ui| {
            let busy = self.job.is_some();
            egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
                ui.add_enabled_ui(!busy, |ui| {
                    self.form_inner(ui, "Geometry preview", preview_visuals, None, view, 1, 0, None)
                });
                ui.add_space(6.0);
                ui.separator();
                let _ = self.run_panel_inner(ui, ExportSrc::Preview(project), view, 1, 0, None);
            });
        });
        self.open = open;
    }

    fn form(
        &mut self,
        ui: &mut egui::Ui,
        case: &CaseResult,
        view: &View3D,
        n: usize,
        frame: usize,
        cfd_slices: Option<&super::cfd3d::SliceExportCfg>,
    ) {
        self.form_inner(ui, &case.case_name, &case.visuals, Some(case), view, n, frame, cfd_slices);
    }

    fn form_inner(
        &mut self,
        ui: &mut egui::Ui,
        case_name: &str,
        visuals: &[Visual],
        case: Option<&CaseResult>,
        view: &View3D,
        n: usize,
        frame: usize,
        cfd_slices: Option<&super::cfd3d::SliceExportCfg>,
    ) {
        let last = n - 1;
        ui.label(RichText::new(format!("Case {case_name} - {}", super::viewkit::plural(n, "frame"))).small().weak());
        egui::Grid::new("render_export_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Preset");
            egui::ComboBox::from_id_salt("rexp_preset").selected_text(preset_label(self.preset)).show_ui(ui, |ui| {
                for p in [Preset::Raster, Preset::Enhanced, Preset::Pt, Preset::Offline, Preset::Pbr] {
                    ui.selectable_value(&mut self.preset, p, preset_label(p));
                }
            });
            ui.end_row();

            ui.label("Size");
            ui.horizontal_wrapped(|ui| {
                let cur = if self.size < SIZES.len() {
                    SIZES[self.size].0.to_string()
                } else {
                    format!("Custom ({} × {})", self.width, self.height)
                };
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
                ui.horizontal_wrapped(|ui| {
                    ui.radio_value(&mut self.samples, Samples::Spp, "Samples");
                    ui.radio_value(&mut self.samples, Samples::Budget, "Time per frame");
                    match self.samples {
                        Samples::Spp => {
                            if self.spp == 0 {
                                self.spp = StillRequest::default_spp(self.preset);
                            }
                            super::numfield::bounded_drag(ui, &mut self.spp, 1.0, 65536.0, |d| {
                                d.speed(1.0).suffix(" spp")
                            });
                        }
                        Samples::Budget => {
                            super::numfield::bounded_drag(ui, &mut self.budget_s, 0.1, 3600.0, |d| {
                                d.speed(0.2).suffix(" s")
                            });
                        }
                    }
                });
                ui.end_row();

                ui.label("Color");
                ui.horizontal_wrapped(|ui| {
                    egui::ComboBox::from_id_salt("rexp_color").selected_text(color_label(self.color_mode)).show_ui(
                        ui,
                        |ui| {
                            for c in [
                                ColorMode::DataFaithful,
                                ColorMode::DataFlat,
                                ColorMode::Cinematic,
                                ColorMode::PhysicalSensor,
                            ] {
                                ui.selectable_value(&mut self.color_mode, c, color_label(c));
                            }
                        },
                    );
                    if self.color_mode == ColorMode::Cinematic {
                        super::numfield::bounded_drag(ui, &mut self.exposure_ev, -8.0, 8.0, |d| {
                            d.speed(0.05).suffix(" EV")
                        });
                    }
                    ui.checkbox(&mut self.spectral, "Spectral 380–780 nm");
                });
                ui.end_row();
                if self.color_mode == ColorMode::PhysicalSensor || self.preset == Preset::Pbr {
                    ui.label("Camera");
                    ui.vertical(|ui| {
                        super::render_panel::phys_cam_controls(ui, &mut self.phys_cam, "rexp");
                    });
                    ui.end_row();
                }

                ui.label("Environment");
                ui.vertical(|ui| {
                    super::render_panel::env_controls(ui, &mut self.env, "rexp");
                });
                ui.end_row();
            }

            let multi_now = self.frames != Frames::Current && n > 1;
            let video_only_now = multi_now && self.video != Vid::None && !self.keep_frames;
            ui.label("Format");
            ui.add_enabled_ui(!video_only_now, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.radio_value(&mut self.format, Fmt::Png8, "PNG");
                    ui.radio_value(&mut self.format, Fmt::Png16, "PNG 16-bit");
                    ui.radio_value(&mut self.format, Fmt::Exr, "EXR");
                });
            })
            .response
            .on_disabled_hover_text("Enable 'Keep image frames' under Video to also save individual PNG / EXR frames");
            ui.end_row();

            ui.label("");
            ui.add_enabled_ui(!video_only_now && self.format == Fmt::Exr, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.aovs.albedo, "Albedo");
                    ui.checkbox(&mut self.aovs.normal, "Normal");
                    ui.checkbox(&mut self.aovs.depth, "Depth");
                    ui.checkbox(&mut self.aovs.value, "Field value");
                })
                .response
                .on_disabled_hover_text("AOV layers are stored in OpenEXR files only");
            });
            ui.end_row();

            ui.label("Frames");
            ui.horizontal_wrapped(|ui| {
                ui.radio_value(&mut self.frames, Frames::Current, format!("Current ({frame})"));
                ui.add_enabled_ui(n > 1, |ui| {
                    ui.radio_value(&mut self.frames, Frames::All, "All");
                    ui.radio_value(&mut self.frames, Frames::Range, "Range");
                })
                .response
                .on_disabled_hover_text("The result has a single frame");
            });
            ui.end_row();
            if self.frames == Frames::Range && n > 1 {
                ui.label("");
                ui.horizontal_wrapped(|ui| {
                    self.last = self.last.min(last);
                    self.first = self.first.min(self.last);
                    // frame times of a transient result, to enter the range in seconds
                    let times = case
                        .filter(|c| c.kind == omp::model::StudyKind::Transient)
                        .map(|c| c.frame_times())
                        .filter(|t| t.len() == n && t[last] > t[0]);
                    if times.is_some() {
                        super::viewkit::segmented(ui, &mut self.range_in_time, &[(false, "Frames"), (true, "Time")]);
                    }
                    if let Some(t) = times.as_ref().filter(|_| self.range_in_time) {
                        let (start, end) = (t[0], t[last]);
                        let speed = (end - start) / 200.0;
                        let (mut from, mut to) = (t[self.first], t[self.last]);
                        if super::numfield::bounded_drag(ui, &mut from, start, end, |d| {
                            d.speed(speed).prefix("from ").suffix(" s").max_decimals(6)
                        })
                        .changed()
                        {
                            self.first = nearest_frame(t, from);
                            self.last = self.last.max(self.first);
                        }
                        if super::numfield::bounded_drag(ui, &mut to, start, end, |d| {
                            d.speed(speed).prefix("to ").suffix(" s").max_decimals(6)
                        })
                        .changed()
                        {
                            self.last = nearest_frame(t, to);
                            self.first = self.first.min(self.last);
                        }
                    } else {
                        if super::numfield::bounded_drag(ui, &mut self.first, 0.0, last as f64, |d| {
                            d.speed(0.5).prefix("from ")
                        })
                        .changed()
                            && self.first > self.last
                        {
                            self.last = self.first;
                        }
                        if super::numfield::bounded_drag(ui, &mut self.last, 0.0, last as f64, |d| {
                            d.speed(0.5).prefix("to ")
                        })
                        .changed()
                            && self.last < self.first
                        {
                            self.first = self.last;
                        }
                    }
                    super::numfield::bounded_drag(ui, &mut self.step, 1.0, n as f64, |d| d.speed(0.2).prefix("every "));
                });
                ui.end_row();
            }

            if self.frames != Frames::Current && n > 1 && self.video != Vid::None {
                let span = match self.frames {
                    Frames::Range => self.last.saturating_sub(self.first),
                    _ => last,
                };
                let step = if self.frames == Frames::Range { self.step.max(1) } else { 1 };
                let count = span / step + 1;
                ui.label("");
                ui.label(
                    RichText::new(format!(
                        "Video: {}, {:.2} s at {:.0} frames/s",
                        super::viewkit::plural(count, "frame"),
                        count as f64 / self.fps.max(1.0),
                        self.fps
                    ))
                    .small()
                    .weak(),
                );
                ui.end_row();
            }

            ui.label("Camera");
            ui.horizontal_wrapped(|ui| {
                ui.radio_value(&mut self.cam, Cam::Current, "Current view");
                ui.radio_value(&mut self.cam, Cam::Orbit, "Orbit");
                ui.radio_value(&mut self.cam, Cam::Keys, "Keyframes");
                ui.radio_value(&mut self.cam, Cam::Follow, "Follow body");
            });
            ui.end_row();
        });

        match self.cam {
            Cam::Current => {}
            Cam::Orbit => {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Turns");
                    super::numfield::bounded_drag(ui, &mut self.turns, -20.0, 20.0, |d| d.speed(0.05));
                    let mut fixed = self.elevation.is_some();
                    if ui.checkbox(&mut fixed, "Elevation").changed() {
                        self.elevation = fixed.then_some(view.pitch.to_degrees());
                    }
                    if let Some(e) = &mut self.elevation {
                        super::numfield::bounded_drag(ui, e, -89.0, 89.0, |d| d.speed(0.5).suffix("°"));
                    }
                });
                ui.label(
                    RichText::new(
                        "One orbit around the model over the exported frames (the elevation of the view when off).",
                    )
                    .small()
                    .weak(),
                );
            }
            Cam::Keys => {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Time");
                    super::numfield::bounded_drag(ui, &mut self.key_t, 0.0, 1.0e9, |d| d.speed(0.01).suffix(" s"));
                    if ui.button("Add current view as key").clicked() {
                        self.keys.retain(|(t, _)| (*t - self.key_t).abs() > 1e-12);
                        self.keys.push((self.key_t, view_camera(view)));
                        self.keys.sort_by(|a, b| a.0.total_cmp(&b.0));
                    }
                });
                let mut del = None;
                for (i, (t, c)) in self.keys.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!(
                            "t = {} s: yaw {:.0}°, pitch {:.0}°, dist {:.2} m",
                            omp::model::fmt_sci(*t),
                            c.yaw.unwrap_or(0.0),
                            c.pitch.unwrap_or(0.0),
                            c.dist.unwrap_or(0.0)
                        ));
                        if super::viewkit::row_action(ui, super::icons::ui::TRASH, "Delete this key").clicked() {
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
                let names = body_names(visuals, case.and_then(|c| c.cfd.as_ref()));
                if !names.iter().any(|x| *x == self.follow_body) {
                    self.follow_body = names.first().cloned().unwrap_or_default();
                }
                let body_pos = case
                    .filter(|_| !self.follow_body.is_empty())
                    .and_then(|c| follow_case_pos(c, frame, &self.follow_body));
                ui.horizontal_wrapped(|ui| {
                    egui::ComboBox::from_id_salt("rexp_follow")
                        .selected_text(if self.follow_body.is_empty() {
                            "No body".to_string()
                        } else {
                            self.follow_body.clone()
                        })
                        .show_ui(ui, |ui| {
                            for nm in &names {
                                ui.selectable_value(&mut self.follow_body, nm.clone(), nm);
                            }
                        });
                    if ui
                        .add_enabled(body_pos.is_some(), egui::Button::new("Use current camera"))
                        .on_hover_text(
                            "Capture the current 3D view camera position relative to this body at the current frame",
                        )
                        .on_disabled_hover_text("Selected body has no pose at the current frame")
                        .clicked()
                        && let Some(p) = body_pos
                    {
                        let (_, _, _, eye) =
                            omp::render::project::Cam::basis(view.yaw, view.pitch, view.dist, view.target);
                        self.follow_offset = [eye[0] - p[0], eye[1] - p[1], eye[2] - p[2]];
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label("offset");
                    for (v, l) in self.follow_offset.iter_mut().zip(["x", "y", "z"]) {
                        super::numfield::bounded_drag(ui, v, -1.0e5, 1.0e5, |d| {
                            d.speed(0.05).prefix(format!("{l} ")).suffix(" m")
                        });
                    }
                });
                ui.label(
                    RichText::new("Camera tracks the body at body + offset. Position the 3D view and click 'Use current camera' to capture the offset.")
                        .small()
                        .weak(),
                );
            }
        }

        ui.add_space(4.0);
        let prev_video = self.video;
        let prev_keep = self.keep_frames;
        let has_cfd = cfd_slices.is_some();
        let has_mag3d =
            case.and_then(|c| c.mag_3d.as_ref()).is_some_and(|m| m.domains.iter().any(|d| !d.frames.is_empty()));
        let active_slices =
            cfd_slices.map_or(0, |c| c.active_count()) + usize::from(has_mag3d && view.mag3d.show_slice);
        egui::Grid::new("render_export_grid2").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            if has_cfd || has_mag3d {
                ui.label("Slices");
                let lbl = if active_slices > 0 {
                    format!("Export active slices ({active_slices} active)")
                } else {
                    "Export active slices (none enabled)".to_string()
                };
                ui.add_enabled_ui(active_slices > 0, |ui| {
                    ui.checkbox(&mut self.export_slices, lbl)
                        .on_hover_text("Include the active CFD / 3D magnetics cut slice planes of the Results view");
                })
                .response
                .on_disabled_hover_text("Turn on a slice in the Results tab, under Filters");
                ui.end_row();
            }

            let multi = self.frames != Frames::Current && n > 1;
            ui.label("Video");
            ui.horizontal_wrapped(|ui| {
                let group = ui.add_enabled_ui(multi, |ui| {
                    ui.radio_value(&mut self.video, Vid::None, "None");
                    ui.add_enabled_ui(self.ffmpeg, |ui| ui.radio_value(&mut self.video, Vid::Mp4, "MP4").on_disabled_hover_text("MP4 needs ffmpeg (macOS: brew install ffmpeg, Linux: your package manager, Windows: winget install ffmpeg; release packages bundle it)"));
                    ui.radio_value(&mut self.video, Vid::Gif, "GIF");
                });
                group.response.on_disabled_hover_text("A video needs more than one frame");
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
                ui.horizontal_wrapped(|ui| {
                    super::numfield::bounded_drag(ui, &mut self.fps, 1.0, 120.0, |d| d.speed(0.5).suffix(" frames/s"));
                    if self.video == Vid::Mp4 {
                        super::numfield::bounded_drag(ui, &mut self.crf, 0.0, 51.0, |d| d.speed(0.2).prefix("CRF "));
                    }
                    ui.checkbox(&mut self.keep_frames, "Keep image frames")
                        .on_hover_text("Also keep the individual PNG / EXR frame files alongside the encoded video");
                });
                ui.end_row();
            }

            let video_only = multi && self.video != Vid::None && !self.keep_frames;
            if (self.video != prev_video || self.keep_frames != prev_keep)
                && let Some(p) = &mut self.out
            {
                let ext = if video_only {
                    match self.video {
                        Vid::Mp4 => "mp4",
                        Vid::Gif => "gif",
                        Vid::None => self.format.ext(),
                    }
                } else {
                    self.format.ext()
                };
                *p = p.with_extension(ext);
            }

            ui.label("Denoise");
            ui.add_enabled_ui(self.oidn_ok && self.preset != Preset::Raster, |ui| {
                ui.checkbox(&mut self.oidn, "OIDN (Intel Open Image Denoise)");
            })
            .response
            .on_disabled_hover_text(if self.oidn_ok { "The raster has no noise to remove" } else { "OIDN library not found (see the documentation of the render presets)" });
            ui.end_row();

            ui.label("Output");
            ui.horizontal_wrapped(|ui| {
                if ui.button("Choose…").clicked() {
                    let (stem, ext) = if video_only {
                        match self.video {
                            Vid::Mp4 => ("animation", "mp4"),
                            Vid::Gif => ("animation", "gif"),
                            Vid::None => (if multi { "frame" } else { "render" }, self.format.ext()),
                        }
                    } else {
                        (if multi { "frame" } else { "render" }, self.format.ext())
                    };
                    let mut dlg = rfd::FileDialog::new().set_title("Output file").set_file_name(format!("{stem}.{ext}"));
                    dlg = dlg.add_filter(ext.to_uppercase(), &[ext]);
                    if let Some(p) = dlg.save_file() {
                        self.out = Some(p);
                    }
                }
                match &self.out {
                    Some(p) => {
                        ui.label(RichText::new(short_path(p, 38)).small().weak())
                            .on_hover_text(p.display().to_string());
                    }
                    None => {
                        ui.label(RichText::new("not chosen").small().weak());
                    }
                }
            });
            ui.end_row();
        });
        if self.frames != Frames::Current && n > 1 && (self.video == Vid::None || self.keep_frames) {
            ui.label(RichText::new("With several frames the frame number is added to the file name.").small().weak());
        }
    }

    fn run_panel(
        &mut self,
        ui: &mut egui::Ui,
        results: &Arc<Vec<CaseResult>>,
        case_idx: usize,
        view: &View3D,
        n: usize,
        frame: usize,
        cfd_slices: Option<&super::cfd3d::SliceExportCfg>,
    ) -> Action {
        self.run_panel_inner(ui, ExportSrc::Case(results, case_idx), view, n, frame, cfd_slices)
    }

    fn run_panel_inner(
        &mut self,
        ui: &mut egui::Ui,
        src: ExportSrc<'_>,
        view: &View3D,
        n: usize,
        frame: usize,
        cfd_slices: Option<&super::cfd3d::SliceExportCfg>,
    ) -> Action {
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
                    ui.label(RichText::new(format!("~{} remaining", fmt_dur(eta))).small().weak());
                }
            });
            if let Some(f) = &p.last_file {
                ui.label(RichText::new(f.display().to_string()).small().weak());
            }
            let mut stop = !job.cancelling && ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
            let dark = ui.visuals().dark_mode;
            ui.horizontal(|ui| {
                ui.spinner();
                let stop_btn = if !job.cancelling {
                    let err_bg = theme::solid_error_bg(dark);
                    let err_fg = theme::on_solid(err_bg);
                    egui::Button::new(theme::semibold("Stop export").color(err_fg)).fill(err_bg)
                } else {
                    egui::Button::new("Stop export")
                };
                if ui
                    .add_enabled(!job.cancelling, stop_btn)
                    .on_hover_text("Stop the export mid-render (Esc)")
                    .on_disabled_hover_text("The export is already stopping")
                    .clicked()
                {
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
        let can_start = self.out.is_some()
            && (self.cam != Cam::Keys || !self.keys.is_empty())
            && (self.cam != Cam::Follow || !self.follow_body.is_empty());
        let dark = ui.visuals().dark_mode;
        ui.horizontal(|ui| {
            let start_btn = if can_start {
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                egui::Button::new(theme::semibold("Start export").color(ink)).fill(bg)
            } else {
                egui::Button::new("Start export")
            };
            if ui
                .add_enabled(can_start, start_btn)
                .on_disabled_hover_text("Choose the output file first (and add a key or a body for those cameras)")
                .clicked()
            {
                self.start(ui.ctx(), src, view, n, frame, cfd_slices);
            }
            if ui.button("Close").clicked() {
                self.open = false;
            }
        });
        match &self.report {
            Some(Ok(r)) => {
                ui.add_space(4.0);
                let done_lbl = if r.files.is_empty() && r.video.is_some() {
                    format!("Done: video saved in {}", fmt_dur(r.seconds))
                } else {
                    format!("Done: {} in {}", super::viewkit::plural(r.files.len(), "image"), fmt_dur(r.seconds))
                };
                ui.label(RichText::new(done_lbl).strong());
                if let Some(v) = &r.video {
                    ui.label(RichText::new(format!("video {}", short_path(v, 48))).small())
                        .on_hover_text(v.display().to_string());
                }
                if let Some(f) = r.files.last() {
                    ui.label(RichText::new(short_path(f, 52)).small().weak()).on_hover_text(f.display().to_string());
                }
                for w in &r.warnings {
                    ui.label(RichText::new(w).small().color(theme::warn(dark)));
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
                ui.label(RichText::new(format!("The renderer failed: {e}")).color(theme::error(dark)));
                if ui.button("Use screen capture instead").on_hover_text("The capture export of the playback bar: it grabs the viewer window frame by frame at the window resolution").clicked() {
                    self.open = false;
                    action = Action::Fallback;
                }
            }
            None => {}
        }
        action
    }

    fn start(
        &mut self,
        ctx: &egui::Context,
        target: ExportSrc<'_>,
        view: &View3D,
        n: usize,
        frame: usize,
        cfd_slices: Option<&super::cfd3d::SliceExportCfg>,
    ) {
        self.report = None;
        let Some(out) = self.out.clone() else { return };
        let built = match target {
            ExportSrc::Case(results, case_idx) => {
                let name = results.get(case_idx).map(|c| c.case_name.as_str()).unwrap_or("case");
                LazyStillSource::from_results_arc(name, Arc::clone(results), case_idx)
            }
            ExportSrc::Preview(project) => Ok(LazyStillSource::from_still_source(
                StillSource::from_preview("geometry", project).with_materials(project, view.model_dir.as_deref()),
            )),
        };
        let src = match built {
            Ok(mut s) => {
                let meta = s.meta_mut();
                // the material appearances of the viewer (transmission, emission, textures)
                if !view.comp_appearances.is_empty() {
                    meta.appearances = view.comp_appearances.clone();
                }
                if view.model_dir.is_some() {
                    meta.base_dir = view.model_dir.clone();
                }
                if !view.hidden_parts.is_empty() {
                    meta.visuals.retain(|v| !view.is_part_hidden(v));
                }
                if self.export_slices
                    && let Some(cfd) = meta.cfd.clone()
                    && let Some(scfg) = cfd_slices.filter(|c| c.active_count() > 0)
                {
                    meta.extra_surfaces =
                        Some(super::cfd3d::build_export_slice_provider(cfd, scfg.clone(), view.effective_colormap(), false));
                }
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
            Frames::Range => FrameSel::Range {
                first: self.first.min(n - 1),
                last: self.last.min(n - 1).max(self.first.min(n - 1)),
                step: self.step.max(1),
            },
        };
        let mut mag_opts = view.mag3d;
        if !self.export_slices {
            mag_opts.show_slice = false;
        }
        let request = StillRequest {
            frame: Some(cur),
            preset,
            width: self.width,
            height: self.height,
            spp,
            camera: CameraSpec::Custom(view_camera(view)),
            mag3d: MagSetting::Custom(MagDisplay { opts: mag_opts, phase: None }),
            color_mode: Some(self.color_mode),
            exposure_ev: self.exposure_ev,
            spectral: self.spectral || preset == Preset::Pbr,
            phys_cam: self.phys_cam,
            time_budget_ms: (preset != Preset::Raster && self.samples == Samples::Budget)
                .then_some(self.budget_s * 1000.0),
            volume: view.live.volume.clone(),
            env: self.env.clone(),
            ..Default::default()
        };
        let camera_path = match self.cam {
            Cam::Current => CameraPath::Fixed(CameraSpec::Custom(view_camera(view))),
            Cam::Orbit => CameraPath::Orbit { turns: self.turns, elevation_deg: self.elevation },
            Cam::Keys => {
                CameraPath::Keyframes(self.keys.iter().map(|(t, c)| CameraKey { t: *t, cam: c.clone() }).collect())
            }
            Cam::Follow => CameraPath::Follow { body: self.follow_body.clone(), offset: self.follow_offset },
        };
        let multi = !matches!(frames, FrameSel::One(_) | FrameSel::Last);
        let video = match (self.video, multi) {
            (Vid::Mp4, true) => VideoFormat::Mp4 { fps: self.fps, crf: self.crf },
            (Vid::Gif, true) => VideoFormat::Gif { fps: self.fps },
            _ => VideoFormat::None,
        };
        let video_only = video != VideoFormat::None && !self.keep_frames;
        let anim_opts = AnimationOptions { video_only, ..Default::default() };
        let job = ExportJob {
            frames,
            request,
            format: self.format.image(),
            aovs: if !video_only && self.format == Fmt::Exr {
                Aovs {
                    albedo: self.aovs.albedo,
                    normal: self.aovs.normal,
                    depth: self.aovs.depth,
                    value: self.aovs.value,
                }
            } else {
                Aovs::default()
            },
            camera_path,
            out,
            video,
            oidn: self.oidn && self.oidn_ok && preset != Preset::Raster,
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let ctx = ctx.clone();
        let spawned = std::thread::Builder::new().name("render-export".into()).spawn(move || {
            let tx2 = tx.clone();
            let ctx2 = ctx.clone();
            let res =
                run_export_lazy(&src, &job, &anim_opts, None, Some(flag.clone()), &mut |p: &ExportProgress| {
                    let _ = tx2.send(Msg::Progress(ExportProgress {
                        done: p.done,
                        total: p.total,
                        eta_s: p.eta_s,
                        last_file: p.last_file.clone(),
                        stage: p.stage.clone(),
                    }));
                    ctx2.request_repaint();
                    !flag.load(Ordering::Relaxed)
                });
            let _ = tx.send(Msg::Done(res));
            ctx.request_repaint();
        });
        match spawned {
            Ok(_) => {
                self.job = Some(Job {
                    rx,
                    cancel,
                    progress: ExportProgress {
                        done: 0,
                        total: 0,
                        eta_s: None,
                        last_file: None,
                        stage: "starting".into(),
                    },
                    cancelling: false,
                })
            }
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
                        done = Some(Err(
                            "the export stopped unexpectedly (internal error in the render thread); see the log"
                                .to_string(),
                        ));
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
