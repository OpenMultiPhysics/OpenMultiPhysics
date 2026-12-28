//! Screen capture of an animation, the fallback when the renderer fails: drives the animation frame by frame
//! and writes an MP4 (through ffmpeg) or, without ffmpeg, a GIF.

use eframe::egui::{self, ColorImage, Rect};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Fmt {
    Gif,
    Mp4,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// show the next frame
    Set,
    /// wait for the live 3D renderer to converge at full quality before capturing
    Refine,
    /// the frame has been drawn once: ask for the screenshot
    Rendered,
    /// waiting for the screenshot (passes waited)
    Wait(u32),
    /// waiting for room in the bounded frame-writer channel
    Flush,
}

/// What the playback bar does with the shown frame this pass.
pub enum Step {
    Idle,
    /// show this frame (and do not advance)
    Frame(usize),
    /// the export ended: back to this frame and play state
    Done(usize, bool),
}

type Slot = Arc<Mutex<Option<Arc<ColorImage>>>>;

const FRAME_WRITER_QUEUE: usize = 8;

struct FrameJob {
    path: PathBuf,
    size: [usize; 2],
    rgb: Vec<u8>,
}

enum EnqueueError {
    Full(FrameJob),
    Disconnected(String),
}

struct FrameWriter {
    tx: Option<SyncSender<FrameJob>>,
    handle: Option<JoinHandle<Result<(), String>>>,
    cancel: Arc<AtomicBool>,
    err: Arc<Mutex<Option<String>>>,
}

impl FrameWriter {
    fn spawn() -> Result<Self, String> {
        let (tx, rx) = mpsc::sync_channel::<FrameJob>(FRAME_WRITER_QUEUE);
        let cancel = Arc::new(AtomicBool::new(false));
        let err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let cancel_w = cancel.clone();
        let err_w = err.clone();
        let handle = std::thread::Builder::new()
            .name("omp-anim-writer".into())
            .spawn(move || {
                while let Ok(frame) = rx.recv() {
                    if cancel_w.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Err(e) = image::save_buffer(
                        &frame.path,
                        &frame.rgb,
                        frame.size[0] as u32,
                        frame.size[1] as u32,
                        image::ExtendedColorType::Rgb8,
                    ) {
                        let msg = format!("could not write {}: {e}", frame.path.display());
                        if let Ok(mut g) = err_w.lock()
                            && g.is_none()
                        {
                            *g = Some(msg.clone());
                        }
                        return Err(msg);
                    }
                }
                Ok(())
            })
            .map_err(|e| format!("could not start frame writer thread: {e}"))?;
        Ok(Self { tx: Some(tx), handle: Some(handle), cancel, err })
    }

    fn peek_err(&self) -> Option<String> {
        self.err.lock().ok().and_then(|g| g.clone())
    }

    fn try_enqueue(&self, job: FrameJob) -> Result<(), EnqueueError> {
        if let Some(err) = self.peek_err() {
            return Err(EnqueueError::Disconnected(err));
        }
        let Some(tx) = &self.tx else {
            return Err(EnqueueError::Disconnected("frame writer closed".to_string()));
        };
        match tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(j)) => Err(EnqueueError::Full(j)),
            Err(TrySendError::Disconnected(_)) => {
                let msg = self.peek_err().unwrap_or_else(|| "frame writer stopped unexpectedly".to_string());
                Err(EnqueueError::Disconnected(msg))
            }
        }
    }

    fn finish(mut self) -> Result<(), String> {
        self.tx.take();
        let join_res = match self.handle.take() {
            Some(h) => h.join().unwrap_or_else(|_| Err("frame writer thread panicked".to_string())),
            None => Ok(()),
        };
        if let Err(e) = join_res {
            Err(e)
        } else if let Some(e) = self.peek_err() {
            Err(e)
        } else {
            Ok(())
        }
    }

    fn abort(mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for FrameWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            self.cancel.store(true, Ordering::Relaxed);
            let _ = h.join();
        }
    }
}

struct Job {
    fmt: Fmt,
    /// chosen file
    dest: PathBuf,
    /// folder of the frame files
    dir: PathBuf,
    frames: Vec<usize>,
    pos: usize,
    stage: Stage,
    slot: Slot,
    rect: Rect,
    ppp: f32,
    /// pixel size of the frames (the first capture decides; even for video)
    size: Option<[usize; 2]>,
    fps: f32,
    full_quality: bool,
    refine_spp: Option<(u32, u32)>,
    restore: (usize, bool),
    writer: FrameWriter,
    pending_frame: Option<FrameJob>,
    written: usize,
}

#[derive(Default)]
pub struct Status {
    pub busy: bool,
    pub text: String,
}

pub struct State {
    /// frame rate of the written file [frames/s]
    pub fps: f32,
    job: Option<Job>,
    /// the active tab renders a 3D view that supports full-quality per-frame refinement
    pub view_3d: bool,
    /// wait for each frame to finish refining at full render quality before capturing
    pub full_quality: bool,
    /// the playback bar was drawn this pass (the export stops when no bar follows it)
    pub touched: bool,
    /// area below the playback bar of the last pass: what is captured
    pub rect: Rect,
    pub status: Arc<Mutex<Status>>,
    encode_cancel: Option<Arc<AtomicBool>>,
    ffmpeg: Option<Option<PathBuf>>,
    /// the bar of the last pass belongs to a cyclic (phase) animation: one cycle is exported
    pub cyclic: bool,
    /// images per cycle of a cyclic animation
    pub cycle_n: usize,
    /// phase (fraction of a cycle) to go back to when a cyclic export ends
    restore_phase: f64,
}

impl Default for State {
    fn default() -> Self {
        State {
            fps: 20.0,
            job: None,
            view_3d: false,
            full_quality: false,
            touched: false,
            rect: Rect::NOTHING,
            status: Default::default(),
            encode_cancel: None,
            ffmpeg: None,
            cyclic: false,
            cycle_n: 48,
            restore_phase: 0.0,
        }
    }
}

/// `ffmpeg` of the package or the system (shared with [`omp::render::export::ffmpeg_path`]).
fn find_ffmpeg() -> Option<PathBuf> {
    omp::render::export::ffmpeg_path()
}

const NO_FFMPEG: &str = "ffmpeg was not found. Install it (macOS: brew install ffmpeg, Linux: your package manager, Windows: winget install ffmpeg; or, in a build from source, run scripts/fetch_ffmpeg.sh) and restart the program";

fn say(status: &Arc<Mutex<Status>>, busy: bool, text: impl Into<String>) {
    if let Ok(mut s) = status.lock() {
        s.busy = busy;
        s.text = text.into();
    }
}

/// RGB bytes of the part of a screenshot covering `rect` (points); `size` fixes the pixel size
/// (None: the rectangle's, made even).
fn crop(img: &ColorImage, rect: Rect, ppp: f32, size: Option<[usize; 2]>) -> Option<([usize; 2], Vec<u8>)> {
    let [iw, ih] = img.size;
    let x0 = ((rect.min.x * ppp).round().max(0.0)) as usize;
    let y0 = ((rect.min.y * ppp).round().max(0.0)) as usize;
    let [w, h] = match size {
        Some(s) => s,
        None => [
            (((rect.width() * ppp).round().max(0.0)) as usize).min(iw.saturating_sub(x0)) & !1,
            (((rect.height() * ppp).round().max(0.0)) as usize).min(ih.saturating_sub(y0)) & !1,
        ],
    };
    if w < 2 || h < 2 || x0 + w > iw || y0 + h > ih {
        return None;
    }
    let mut out = Vec::with_capacity(w * h * 3);
    for y in y0..y0 + h {
        for c in &img.pixels[y * iw + x0..y * iw + x0 + w] {
            let [r, g, b, _] = c.to_array();
            out.extend_from_slice(&[r, g, b]);
        }
    }
    Some(([w, h], out))
}

impl State {
    pub fn active(&self) -> bool {
        self.job.is_some()
    }

    pub fn full_quality_active(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.full_quality)
    }

    pub fn is_encoding(&self) -> bool {
        self.status.lock().is_ok_and(|s| s.busy)
    }

    /// Stops background GIF/MP4 encoding if running.
    pub fn cancel_encoding(&mut self) {
        if let Some(flag) = &self.encode_cancel {
            flag.store(true, Ordering::Relaxed);
            say(&self.status, true, "stopping export …");
        }
    }

    /// (frames done, frames in total) of the running export.
    pub fn progress(&self) -> Option<(usize, usize)> {
        self.job.as_ref().map(|j| (j.pos, j.frames.len()))
    }

    /// Stops a running export; returns the frame and play state to go back to.
    pub fn cancel(&mut self) -> Option<(usize, bool)> {
        let job = self.job.take()?;
        say(&self.status, false, "export cancelled");
        let (dir, writer, restore) = (job.dir, job.writer, job.restore);
        std::thread::spawn(move || {
            writer.abort();
            // the frame files are not wanted any more
            let _ = std::fs::remove_dir_all(dir);
        });
        Some(restore)
    }

    /// Shows `text` in the status line in the playback bar.
    pub fn status_note(&self, text: &str) {
        say(&self.status, false, text);
    }

    /// Asks for the destination and starts exporting the whole animation (at most about 150 frames of it,
    /// or one cycle); the shown frame and play state are restored at the end.
    pub fn start(&mut self, n: usize, frame: usize, playing: bool) {
        if n == 0 {
            return;
        }
        let step = if self.cyclic { 1 } else { n.div_ceil(150) };
        let frames: Vec<usize> = (0..n).step_by(step).collect();
        let fmt = if self.ffmpeg.get_or_insert_with(find_ffmpeg).is_some() { Fmt::Mp4 } else { Fmt::Gif };
        let (ext, name) = if fmt == Fmt::Gif { ("gif", "animation.gif") } else { ("mp4", "animation.mp4") };
        let Some(dest) = crate::app::viewkit::save_dialog(ext.to_uppercase(), &[ext], name) else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "omp_export_{}_{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_millis()).unwrap_or(0)
        ));
        if let Err(e) = std::fs::create_dir_all(&dir) {
            say(&self.status, false, format!("export: cannot create {}: {e}", dir.display()));
            return;
        }
        let writer = match FrameWriter::spawn() {
            Ok(w) => w,
            Err(e) => {
                say(&self.status, false, format!("export: {e}"));
                return;
            }
        };
        say(&self.status, false, "");
        self.job = Some(Job {
            fmt,
            dest,
            dir,
            frames,
            pos: 0,
            stage: Stage::Set,
            slot: Default::default(),
            rect: self.rect,
            ppp: 1.0,
            size: None,
            fps: self.fps,
            full_quality: self.full_quality && self.view_3d,
            refine_spp: None,
            restore: (frame, playing),
            writer,
            pending_frame: None,
            written: 0,
        });
    }

    /// Called at the start of the playback bar: which frame to show while exporting.
    pub fn pre(&mut self, ctx: &egui::Context, live_state: Option<crate::app::view3d::LiveExportState>) -> Step {
        if self.job.is_some() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            let restore = self.cancel().unwrap_or((0, false));
            return Step::Done(restore.0, restore.1);
        }
        let Some(job) = self.job.as_mut() else { return Step::Idle };
        if let Some(err) = job.writer.peek_err() {
            return self.abort(&format!("export failed: {err}"));
        }
        if !matches!(job.stage, Stage::Flush) {
            ctx.request_repaint();
        }
        job.rect = self.rect;
        let cur = job.frames[job.pos.min(job.frames.len() - 1)];
        match job.stage {
            Stage::Set => {
                job.refine_spp = None;
                job.stage = if job.full_quality { Stage::Refine } else { Stage::Rendered };
                return Step::Frame(cur);
            }
            Stage::Refine => {
                if let Some(ls) = live_state
                    && ls.live_active
                    && !ls.converged
                {
                    job.refine_spp = Some((ls.spp, ls.max_spp));
                    return Step::Frame(cur);
                }
                job.refine_spp = None;
                if let Ok(mut g) = job.slot.lock() {
                    *g = None;
                }
                let slot = job.slot.clone();
                job.ppp = ctx.pixels_per_point();
                ctx.request_screenshot(move |img| {
                    if let Ok(mut g) = slot.lock() {
                        *g = Some(img);
                    }
                });
                job.stage = Stage::Wait(0);
                return Step::Frame(cur);
            }
            Stage::Rendered => {
                if let Ok(mut g) = job.slot.lock() {
                    *g = None;
                }
                let slot = job.slot.clone();
                job.ppp = ctx.pixels_per_point();
                ctx.request_screenshot(move |img| {
                    if let Ok(mut g) = slot.lock() {
                        *g = Some(img);
                    }
                });
                job.stage = Stage::Wait(0);
                return Step::Frame(cur);
            }
            Stage::Wait(k) => {
                let got = job.slot.lock().ok().and_then(|mut g| g.take());
                let Some(img) = got else {
                    if k > 300 {
                        return self.abort("export: no screenshot received (does this window system support them?)");
                    }
                    job.stage = Stage::Wait(k + 1);
                    return Step::Frame(cur);
                };
                let Some((size, rgb)) = crop(&img, job.rect, job.ppp, job.size) else {
                    return self.abort("export: the viewer area changed size or left the window; export stopped");
                };
                job.size = Some(size);
                let path = job.dir.join(format!("frame_{:05}.png", job.written));
                job.written += 1;
                match job.writer.try_enqueue(FrameJob { path, size, rgb }) {
                    Ok(()) => {}
                    Err(EnqueueError::Full(frame_job)) => {
                        job.pending_frame = Some(frame_job);
                        job.stage = Stage::Flush;
                        ctx.request_repaint_after(std::time::Duration::from_millis(4));
                        return Step::Frame(cur);
                    }
                    Err(EnqueueError::Disconnected(msg)) => {
                        return self.abort(&format!("export failed: {msg}"));
                    }
                }
            }
            Stage::Flush => {
                if let Some(frame_job) = job.pending_frame.take() {
                    match job.writer.try_enqueue(frame_job) {
                        Ok(()) => {
                            ctx.request_repaint();
                        }
                        Err(EnqueueError::Full(frame_job)) => {
                            job.pending_frame = Some(frame_job);
                            ctx.request_repaint_after(std::time::Duration::from_millis(4));
                            return Step::Frame(cur);
                        }
                        Err(EnqueueError::Disconnected(msg)) => {
                            return self.abort(&format!("export failed: {msg}"));
                        }
                    }
                }
            }
        }
        job.pos += 1;
        job.refine_spp = None;
        if job.pos < job.frames.len() {
            job.stage = if job.full_quality { Stage::Refine } else { Stage::Rendered };
            return Step::Frame(job.frames[job.pos]);
        }
        let job = self.job.take().unwrap();
        let restore = job.restore;
        self.finish(job);
        Step::Done(restore.0, restore.1)
    }

    fn abort(&mut self, msg: &str) -> Step {
        let restore = self.cancel().unwrap_or((0, false));
        say(&self.status, false, msg);
        Step::Done(restore.0, restore.1)
    }

    /// Encoding of the captured frames on a worker thread.
    fn finish(&mut self, job: Job) {
        let status = self.status.clone();
        let ffmpeg = if job.fmt == Fmt::Mp4 { self.ffmpeg.get_or_insert_with(find_ffmpeg).clone() } else { None };
        let cancel = job.writer.cancel.clone();
        self.encode_cancel = Some(cancel.clone());
        say(&status, true, "encoding the export …");
        let Job { fmt, dest, dir, fps, written: n, writer, .. } = job;
        std::thread::spawn(move || {
            let write_res = writer.finish();
            let was_cancelled = || cancel.load(Ordering::Relaxed);
            let result = if let Err(e) = write_res {
                Err(e)
            } else if was_cancelled() {
                Ok(None)
            } else {
                match fmt {
                    Fmt::Gif => write_gif(&dir, n, fps, &dest, &cancel)
                        .map(|done| done.then(|| format!("saved {} ({n} frames)", dest.display()))),
                    Fmt::Mp4 => match ffmpeg {
                        Some(f) => run_ffmpeg(&f, &dir, n, fps, &dest, &cancel)
                            .map(|done| done.then(|| format!("saved {} ({n} frames)", dest.display()))),
                        None => Err(NO_FFMPEG.to_string()),
                    },
                }
            };
            let cancelled = matches!(result, Ok(None));
            if cancelled {
                let _ = std::fs::remove_file(&dest);
            }
            // keep the frames of a failed video export: they can be encoded by hand
            if result.is_ok() || fmt == Fmt::Gif {
                let _ = std::fs::remove_dir_all(&dir);
            }
            match result {
                Ok(Some(m)) => say(&status, false, m),
                Ok(None) => say(&status, false, "export cancelled"),
                Err(e) => say(
                    &status,
                    false,
                    format!(
                        "export failed: {e}{}",
                        if fmt == Fmt::Mp4 {
                            format!(" (the PNG frames are in {})", dir.display())
                        } else {
                            String::new()
                        }
                    ),
                ),
            }
        });
    }

    /// Cyclic (phase) animations: call before the animation state is used. While an export runs, or
    /// in the pass it ends, returns the phase (fraction of a cycle, 0..1) to show; the caller then
    /// does not advance its own animation while [`active`](Self::active).
    pub fn cycle_pre(
        &mut self,
        ctx: &egui::Context,
        live_state: Option<crate::app::view3d::LiveExportState>,
    ) -> Option<f64> {
        self.touched = true;
        self.cyclic = true;
        self.cycle_n = self.cycle_n.clamp(4, 360);
        let n = self.cycle_n as f64;
        match self.pre(ctx, live_state) {
            Step::Frame(k) => Some(k as f64 / n),
            Step::Done(..) => Some(self.restore_phase),
            Step::Idle => None,
        }
    }

    /// Progress of a running export in the control row of a cyclic animation at phase `frac` (0..1).
    /// Returns the phase to go back to when the export was cancelled.
    pub fn cycle_controls(&mut self, ui: &mut egui::Ui, frac: f64) -> Option<f64> {
        self.cyclic = true;
        if !self.active() {
            self.restore_phase = frac;
        }
        self.controls(ui).map(|_| self.restore_phase)
    }

    /// Marks the area below the control row as the part to capture.
    pub fn set_area(&mut self, ui: &egui::Ui) {
        let mut avail = ui.available_size();
        if ui.clip_rect().right().is_finite() {
            avail.x = avail.x.min((ui.clip_rect().right() - ui.cursor().min.x).max(0.0));
        }
        self.rect = Rect::from_min_size(ui.cursor().min, avail);
    }

    /// Progress, Stop and the result message of an export in the playback bar. Returns the frame and play state to go back to when the export was cancelled.
    pub fn controls(
        &mut self,
        ui: &mut egui::Ui,
    ) -> Option<(usize, bool)> {
        let mut back = None;
        if let Some((k, total)) = self.progress() {
            if ui.button("Stop").on_hover_text("Stop export immediately (Esc)").clicked() {
                back = self.cancel();
            }
            let (bar_w, label) = match self.job.as_ref().and_then(|j| j.refine_spp) {
                Some((spp, max_spp)) => (175.0, format!("export {k}/{total} ({spp}/{max_spp} spp)")),
                None => (110.0, format!("export {k}/{total}")),
            };
            ui.add(egui::ProgressBar::new(k as f32 / total.max(1) as f32).desired_width(bar_w).text(label));
            return back;
        }
        if self.is_encoding() {
            if ui.button("Stop").on_hover_text("Stop video encoding (Esc)").clicked()
                || ui.ctx().input(|i| i.key_pressed(egui::Key::Escape))
            {
                self.cancel_encoding();
            }
            ui.spinner();
            if let Ok(s) = self.status.lock() {
                ui.label(egui::RichText::new(s.text.clone()).small().weak());
            }
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            return back;
        }
        self.encode_cancel = None;
        if let Ok(mut s) = self.status.lock() {
            if s.busy {
                ui.spinner();
                ui.label(egui::RichText::new(s.text.clone()).small().weak());
            } else if !s.text.is_empty() {
                ui.label(egui::RichText::new(s.text.clone()).small().weak());
                if ui.small_button("✕").clicked() {
                    s.text.clear();
                }
            }
        }
        back
    }
}

/// Encodes `frame_00000.png ...` in `dir` as MP4 through [`omp::render::export::encode_video`].
fn run_ffmpeg(ffmpeg: &Path, dir: &Path, n: usize, fps: f32, dest: &Path, cancel: &AtomicBool) -> Result<bool, String> {
    let input = dir.join("frame_%05d.png");
    let video = omp::render::export::VideoFormat::Mp4 { fps: fps as f64, crf: 18 };
    omp::render::export::encode_video(ffmpeg, &input, n, video, None, dest, &mut || !cancel.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------------- GIF

/// Writes the frame files `frame_00000.png ...` of `dir` as an animated GIF ([`omp::render::gif::write_gif`]).
fn write_gif(dir: &Path, n: usize, fps: f32, dest: &Path, cancel: &AtomicBool) -> Result<bool, String> {
    let frames: Vec<std::path::PathBuf> = (0..n).map(|i| dir.join(format!("frame_{i:05}.png"))).collect();
    omp::render::gif::write_gif(&frames, fps, dest, &mut || !cancel.load(Ordering::Relaxed))
}
