//! Real-time interactive physics simulation workspace: live 3D viewport with game-style vehicle
//! HUD, keyboard & slider vehicle / joint / motor / actuator controls, complexity & slowdown
//! banners, and a rolling dynamic live-plot drawer.

use super::icons::{self, ui as ic};
use super::numfield;
use super::theme;
use super::view3d::{DrawOpts, Field, View3D};
use super::viewkit::{self, fmt_unit, fmt2};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};
use egui_plot::LineStyle;
use omp::model::Project;
use omp::realtime::{RealtimeHandle, RtAssessment, RtCmd, RtEvent, RtFrame, RtInit, RtRisk, VehicleTelemetry};
use omp::run::{CaseResult, Snapshot, SnapshotMask};
use omp::stream::rt_tap::RtTap;
use omp::stream::{Format, MultiTransport, StreamConfig, Topics, Transport, endpoint};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Sender, TryRecvError};
use std::time::Duration;

/// Action bubbled up from [`RealtimeView::show`] to the parent app.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RtUiAction {
    None,
    LaunchRequested,
    StopRequested { save: bool },
    SaveResults,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RtLeftTab {
    Controls,
    Channels,
}

/// Interactive drive state for one vehicle.
struct VehicleInputState {
    manual: bool,
    /// 0 = D, 1 = N, 2 = R
    drive_mode: i32,
    throttle: f64,
    steering: f64,
    braking: f64,
    /// Observed peak engine RPM for dynamic HUD redline scaling.
    peak_rpm: f64,
    /// Tracks whether keyboard keys recently drove each axis so mouse-set slider values
    /// are not immediately decayed back to zero when no keys are held.
    kb_throttle: bool,
    kb_brake: bool,
    kb_steer: bool,
    last_sent: (bool, f64, f64, f64),
}

impl Default for VehicleInputState {
    fn default() -> Self {
        Self {
            manual: true,
            drive_mode: 0,
            throttle: 0.0,
            steering: 0.0,
            braking: 0.0,
            peak_rpm: 0.0,
            kb_throttle: false,
            kb_brake: false,
            kb_steer: false,
            last_sent: (false, -1.0, -2.0, -1.0),
        }
    }
}

/// Interactive state for one joint / motor / actuator control.
struct ControlInputState {
    manual: bool,
    value: f64,
    min: f64,
    max: f64,
    show_range: bool,
}

pub struct RealtimeView {
    handle: Option<RealtimeHandle>,
    pub assessment: Option<RtAssessment>,
    pub init: Option<RtInit>,
    /// Initial `t = 0` snapshot kept as the reference pose for rotating glyphs (gears, pulleys,
    /// belts, motors, revolute ticks) and FEA displacement fields.
    reference_snap: Option<Snapshot>,
    /// Accumulated deformable terrain tiles across all received real-time frames (worker frames
    /// carry incremental tile deltas only, so keeping the merged tile map in memory prevents
    /// unchanged tiles from flickering or disappearing).
    live_soil: omp::run::SoilAccum,
    live_soil_tiles: Vec<Vec<omp::run::TerrainTile>>,
    pub frame: Option<RtFrame>,
    pub error: Option<String>,
    pub paused: bool,
    pub speed: f64,
    recording: bool,
    fast_profile: bool,
    last_sent_mask: Option<SnapshotMask>,
    last_sent_watched: Option<Vec<usize>>,
    show_warnings_detail: bool,
    veh_inputs: Vec<VehicleInputState>,
    active_vehicle: usize,
    ctrl_inputs: Vec<ControlInputState>,
    active_control: usize,
    pub view3d: View3D,
    mag3d_overlay: super::mag3d::MagOverlay3d,
    live_mag: Option<omp::mag::viz::MagViz>,
    live_mag_3d: Option<omp::mag::viz::Mag3dViz>,
    selected_channels: Vec<usize>,
    channel_filter: String,
    /// Column-major ring buffers for watched/plotted channels (time axis + per-channel value queues).
    history_time: VecDeque<f64>,
    history_cols: HashMap<usize, VecDeque<f64>>,
    window_s: f64,
    default_window_s: f64,
    split_by_unit: bool,
    show_plots: bool,
    show_hud: bool,
    left_tab: RtLeftTab,
    plot_reset: bool,
    /// When true, the `CaseResult` returned on stop is forwarded straight into `View::Results`.
    /// When false, it is kept in `last_result` so the user can still click "Save Results" after stopping.
    save_on_stop: bool,
    last_result: Option<Box<CaseResult>>,
    /// live streaming of the session (`omp-stream` protocol) while active
    tap: Option<RtTap>,
    stream_open: bool,
    /// endpoint strings, one per line (`ws-listen://127.0.0.1:8765`, `mqtt://broker:1883`, ...)
    stream_endpoints: String,
    stream_prefix: String,
    stream_format: String,
    stream_rate: f64,
    stream_inputs: u64,
    stream_error: Option<String>,
    stream_copied: bool,
}

impl Default for RealtimeView {
    fn default() -> Self {
        Self {
            handle: None,
            assessment: None,
            init: None,
            reference_snap: None,
            live_soil: omp::run::SoilAccum::default(),
            live_soil_tiles: Vec::new(),
            frame: None,
            error: None,
            paused: false,
            speed: 1.0,
            recording: false,
            fast_profile: true,
            last_sent_mask: None,
            last_sent_watched: None,
            show_warnings_detail: false,
            veh_inputs: Vec::new(),
            active_vehicle: 0,
            ctrl_inputs: Vec::new(),
            active_control: 0,
            view3d: View3D { field: Field::None, ..Default::default() },
            mag3d_overlay: super::mag3d::MagOverlay3d::default(),
            live_mag: None,
            live_mag_3d: None,
            selected_channels: Vec::new(),
            channel_filter: String::new(),
            history_time: VecDeque::new(),
            history_cols: HashMap::new(),
            window_s: 10.0,
            default_window_s: 10.0,
            split_by_unit: true,
            show_plots: true,
            show_hud: true,
            left_tab: RtLeftTab::Controls,
            plot_reset: false,
            save_on_stop: false,
            last_result: None,
            tap: None,
            stream_open: false,
            stream_endpoints: "ws-listen://127.0.0.1:8765".into(),
            stream_prefix: "omp".into(),
            stream_format: "json".into(),
            stream_rate: 50.0,
            stream_inputs: 0,
            stream_error: None,
            stream_copied: false,
        }
    }
}

impl RealtimeView {
    pub fn is_running(&self) -> bool {
        self.handle.is_some()
    }

    pub fn has_session(&self) -> bool {
        self.handle.is_some() || self.init.is_some()
    }

    fn clear_history(&mut self) {
        self.history_time.clear();
        self.history_cols.clear();
    }

    /// Starts a new real-time simulation session on a background worker thread.
    pub fn start(&mut self, project: Project, case: usize, assessment: RtAssessment, ctx: &egui::Context) {
        self.abort_worker();
        self.assessment = Some(assessment);
        self.init = None;
        self.reference_snap = None;
        self.live_soil.reset();
        self.live_soil_tiles.clear();
        self.frame = None;
        self.error = None;
        self.paused = false;
        self.speed = 1.0;
        self.recording = false;
        self.fast_profile = true;
        self.last_sent_mask = None;
        self.last_sent_watched = None;
        self.window_s = 10.0;
        self.default_window_s = 10.0;
        self.split_by_unit = true;
        self.show_warnings_detail = false;
        self.save_on_stop = false;
        self.last_result = None;
        self.veh_inputs.clear();
        self.active_vehicle = 0;
        self.ctrl_inputs.clear();
        self.active_control = 0;
        self.selected_channels.clear();
        self.clear_history();
        self.view3d.fitted = false;
        self.view3d.follow = false;
        self.view3d.track = None;
        self.mag3d_overlay.reset();
        self.live_mag = None;
        self.live_mag_3d = None;

        self.view3d.apply_project_materials(&project);
        let wake_ctx = ctx.clone();
        let wake: Box<dyn Fn() + Send> = Box::new(move || wake_ctx.request_repaint());
        self.handle = Some(omp::realtime::spawn_realtime_handle(project, case, wake));
    }

    /// Immediately aborts the worker without packaging results (used on app quit / relaunch).
    fn abort_worker(&mut self) {
        self.save_on_stop = false;
        if let Some(h) = &self.handle {
            let _ = h.cmd.send(RtCmd::Stop { save_to_results: false });
            h.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Signals the worker to stop and optionally package its recorded `CaseResult`.
    /// When `save_to_results` is true, `poll()` immediately forwards the result into `View::Results`;
    /// when `recording` is enabled and `save_to_results` is false, it is cached in `last_result`
    /// so the user can still click "Save Results" after stopping.
    pub fn stop(&mut self, save_to_results: bool) {
        self.save_on_stop = save_to_results;
        let package = save_to_results || self.recording;
        if let Some(h) = &self.handle {
            let _ = h.cmd.send(RtCmd::Stop { save_to_results: package });
        }
    }

    /// Takes the cached `CaseResult` from the most recently stopped live run, if any.
    pub fn take_last_result(&mut self) -> Option<Box<CaseResult>> {
        self.last_result.take()
    }

    /// Stops and waits briefly for the worker thread to exit (used on app quit).
    pub fn shutdown(&mut self) -> bool {
        self.stop_stream();
        self.abort_worker();
        let mut idle = true;
        if let Some(h) = self.handle.take() {
            idle &= super::wait_worker(
                &h.rx,
                |e| matches!(e, RtEvent::Stopped(_) | RtEvent::Error(_)),
                Duration::from_secs(3),
            );
        }
        idle
    }

    /// Syncs `SnapshotMask` and `WatchedChannels` hints to the real-time worker whenever UI
    /// overlays, selected plot channels, or live streaming state change.
    fn sync_worker_hints(&mut self) {
        let (Some(h), Some(init)) = (self.handle.as_ref(), self.init.as_ref()) else {
            return;
        };
        let has_mag = init.mag_static.is_some()
            || init.mag_3d_static.is_some()
            || self.frame.as_ref().is_some_and(|f| f.mag_telemetry.is_some());
        let mask = SnapshotMask {
            fe_stress: self.view3d.field == Field::Stress,
            plastic: self.view3d.field == Field::Plastic,
            contacts: false,
            energy: false,
            flow: false,
            mag: has_mag && (self.mag3d_overlay.enabled || self.view3d.field == Field::MagB || self.show_hud),
        };
        if self.last_sent_mask != Some(mask) {
            let _ = h.cmd.send(RtCmd::SetSnapshotMask(mask));
            self.last_sent_mask = Some(mask);
        }
        let watched: Vec<usize> = if self.tap.is_some() {
            (0..init.channels.len()).collect()
        } else {
            let mut w = self.selected_channels.clone();
            w.sort_unstable();
            w.dedup();
            w
        };
        if self.last_sent_watched.as_ref() != Some(&watched) {
            let _ = h.cmd.send(RtCmd::SetWatchedChannels(watched.clone()));
            self.last_sent_watched = Some(watched);
        }
    }

    fn apply_frame(&mut self, mut frame: Box<RtFrame>, soil_dirty: &mut bool) {
        if let Some(t) = self.tap.as_mut() {
            let ev = RtEvent::Frame(frame);
            t.on_event(&ev);
            let RtEvent::Frame(returned) = ev else { unreachable!() };
            frame = returned;
        }
        self.paused = frame.paused;
        if self.reference_snap.is_none() {
            self.reference_snap = Some(frame.snap.clone());
        }
        if self.history_time.back().is_some_and(|&t| frame.sim_time + 1e-15 < t) {
            self.clear_history();
            self.live_soil.reset();
            self.live_soil_tiles.clear();
            *soil_dirty = false;
        }
        if self.live_soil.apply(&frame.snap.soil) {
            *soil_dirty = true;
        }
        let duplicate = self.history_time.back().is_some_and(|&t| frame.sim_time <= t);
        if !frame.paused && !duplicate {
            let keep_span = (self.window_s * 3.5).max(self.default_window_s * 3.5).max(1e-12);
            let cur_len = self.history_time.len();
            // Prune unselected channel columns and lazily allocate newly selected ones aligned with history_time.
            let sel = &self.selected_channels;
            self.history_cols.retain(|ch, _| sel.contains(ch));
            for &ch_idx in sel {
                self.history_cols.entry(ch_idx).or_insert_with(|| {
                    let mut q = VecDeque::with_capacity(cur_len + 1);
                    q.resize(cur_len, f64::NAN);
                    q
                });
            }
            self.history_time.push_back(frame.sim_time);
            for (&ch_idx, col) in &mut self.history_cols {
                col.push_back(frame.sample.get(ch_idx).copied().unwrap_or(f64::NAN));
            }
            while self.history_time.len() > 4000
                || self.history_time.front().is_some_and(|&t| frame.sim_time - t > keep_span)
            {
                self.history_time.pop_front();
                for col in self.history_cols.values_mut() {
                    col.pop_front();
                }
            }
        }
        // Update live 2D/axi/device and 3D magnetics payloads for live 3D rendering without cloning frame payloads.
        if !frame.mag_2d_frames.is_empty()
            && let Some(mv) = self.live_mag.as_mut()
        {
            for (dom, fr) in mv.domains.iter_mut().zip(frame.mag_2d_frames.drain(..)) {
                dom.frames.clear();
                dom.frames.push(fr);
            }
        }
        if let Some(dev_mv) = frame.mag_devices.take() {
            let mv = self.live_mag.get_or_insert_with(Default::default);
            mv.devices = dev_mv.devices;
        }
        if !frame.mag_3d_frames.is_empty()
            && let Some(m3) = self.live_mag_3d.as_mut()
        {
            for (dom, fr) in m3.domains.iter_mut().zip(frame.mag_3d_frames.drain(..)) {
                dom.frames.clear();
                dom.frames.push(fr);
            }
        }
        // Track observed peak engine RPM per vehicle for dynamic HUD redline scaling
        for (vi, vt) in frame.vehicles.iter().enumerate() {
            if let Some(st) = self.veh_inputs.get_mut(vi)
                && vt.engine_rpm.is_finite()
            {
                st.peak_rpm = st.peak_rpm.max(vt.engine_rpm.max(0.0));
            }
        }
        self.frame = Some(*frame);
    }

    /// Drains pending lifecycle events and takes the latest frame from the worker mailbox.
    /// Returns a saved `CaseResult` if the session stopped with `save_to_results = true`.
    pub fn poll(&mut self, messages: &mut Vec<(bool, String)>) -> Option<Box<CaseResult>> {
        let mut saved = None;
        let mut ended = false;
        let mut got_frame = false;
        let mut soil_dirty = false;
        loop {
            let ev = match self.handle.as_ref() {
                Some(h) => match h.rx.try_recv() {
                    Ok(ev) => ev,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        ended = true;
                        break;
                    }
                },
                None => break,
            };
            match ev {
                RtEvent::Ready(init) => {
                    self.on_ready(*init);
                    soil_dirty = false;
                }
                RtEvent::Frame(frame) => {
                    self.apply_frame(frame, &mut soil_dirty);
                    got_frame = true;
                }
                RtEvent::Log(line) => {
                    messages.push((super::results::log_kind(&line) == 2, format!("[live] {line}")));
                }
                RtEvent::Error(e) => {
                    messages.push((true, format!("real-time error: {e}")));
                    self.error = Some(e);
                    ended = true;
                    break;
                }
                RtEvent::Stopped(res) => {
                    if self.save_on_stop {
                        saved = res;
                        self.last_result = None;
                    } else {
                        self.last_result = res;
                    }
                    self.save_on_stop = false;
                    ended = true;
                    break;
                }
            }
        }
        // Consume at most one latest frame from the mailbox (never drains queued stale frames).
        if let Some(latest) = self.handle.as_ref().and_then(|h| h.take_latest_frame()) {
            self.apply_frame(latest, &mut soil_dirty);
            got_frame = true;
        }
        if soil_dirty {
            self.live_soil_tiles = self.live_soil.snapshot_tiles();
        }
        if got_frame && !self.live_soil_tiles.is_empty() {
            if let Some(f) = self.frame.as_mut() {
                f.snap.soil = self.live_soil_tiles.clone();
            }
        }
        if !ended {
            self.sync_worker_hints();
        }
        if let (Some(t), Some(h)) = (self.tap.as_mut(), self.handle.as_ref()) {
            self.stream_inputs += t.pump(&h.cmd) as u64;
        }
        if ended {
            self.handle = None;
            self.stop_stream();
        }
        saved
    }

    /// Opens the stream endpoints and starts publishing the session (inputs received drive the live controls).
    fn start_stream(&mut self) {
        self.stream_error = None;
        let Some(init) = self.init.as_ref() else {
            self.stream_error = Some("no live session to stream".into());
            return;
        };
        let prefix = if self.stream_prefix.trim().is_empty() {
            "omp".to_string()
        } else {
            self.stream_prefix.trim().to_string()
        };
        let topics = Topics::new(&prefix);
        let mut backends: Vec<Box<dyn Transport>> = Vec::new();
        for spec in self.stream_endpoints.lines().map(str::trim).filter(|s| !s.is_empty()) {
            match endpoint::open(spec, &topics) {
                Ok(t) => backends.push(t),
                Err(e) => {
                    for b in backends.iter_mut() {
                        b.close();
                    }
                    self.stream_error = Some(format!("{spec}: {e}"));
                    return;
                }
            }
        }
        if backends.is_empty() {
            self.stream_error = Some("no endpoint given".into());
            return;
        }
        let cfg = StreamConfig {
            prefix,
            model: "omp-live".into(),
            format: Format::parse(self.stream_format.trim()).unwrap_or(Format::Json),
            rate_hz: self.stream_rate.clamp(0.1, 1000.0),
            ..Default::default()
        };
        self.tap = Some(RtTap::new(Box::new(MultiTransport::new(backends)), &cfg, init));
        self.stream_inputs = 0;
        self.sync_worker_hints();
    }

    fn stop_stream(&mut self) {
        if let Some(mut t) = self.tap.take() {
            t.close();
        }
        self.sync_worker_hints();
    }

    /// Live Streaming & HIL Setup dialog: protocol presets, endpoints, prefix, human-readable format,
    /// copyable URI, rate and live streaming status.
    fn stream_window(&mut self, ctx: &egui::Context) {
        if !self.stream_open {
            return;
        }
        let mut open = true;
        let mut start = false;
        let mut stop = false;
        let streaming = self.tap.is_some();
        let running = self.is_running();
        let fmt_label = |code: &str| -> &'static str {
            match code {
                "bin" => "Binary (compact frames)",
                "cdr" => "CDR (ROS 2 / DDS)",
                _ => "JSON (UTF-8 text)",
            }
        };
        let mut close_clicked = false;
        egui::Window::new("Live Streaming & HIL Setup")
            .id(egui::Id::unique("rt_stream_setup_window"))
            .open(&mut open)
            .resizable(true)
            .default_size([440.0, 340.0])
            .min_size([340.0, 260.0])
            .collapsible(false)
            .show(ctx, |ui| {
                ui.label(RichText::new("Publishes live channels and receives external HIL / controller inputs over the omp-stream protocol.").small().weak());
                ui.add_space(theme::SP_SM);

                if let Some(t) = &self.tap {
                    viewkit::status_banner(
                        ui,
                        viewkit::Severity::Success,
                        &format!("Streaming on {} · {} frames sent · {} inputs received · {} dropped", t.name(), t.frames(), self.stream_inputs, t.dropped()),
                    );
                    ui.add_space(theme::SP_XS);
                } else if let Some(e) = &self.stream_error {
                    viewkit::status_banner(ui, viewkit::Severity::Error, e);
                    ui.add_space(theme::SP_XS);
                } else if !running {
                    viewkit::status_banner(ui, viewkit::Severity::Info, "Start or relaunch the live session to begin streaming.");
                    ui.add_space(theme::SP_XS);
                }

                ui.add_enabled_ui(!streaming, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Protocol Presets:").small().strong());
                        if ui.small_button("WebSocket Server").on_hover_text("Listen for local WebSocket clients on port 8765").clicked() {
                            self.stream_endpoints = "ws-listen://127.0.0.1:8765".into();
                            self.stream_copied = false;
                        }
                        if ui.small_button("MQTT Broker").on_hover_text("Publish/subscribe through a local MQTT broker on port 1883").clicked() {
                            self.stream_endpoints = "mqtt://127.0.0.1:1883".into();
                            self.stream_copied = false;
                        }
                        if ui.small_button("UDP Socket").on_hover_text("Low-latency UDP datagrams to localhost:9000").clicked() {
                            self.stream_endpoints = "udp://127.0.0.1:9000".into();
                            self.stream_copied = false;
                        }
                    });
                    ui.add_space(theme::SP_XS);
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Endpoints (one URI per line)");
                        let copy_ic = if self.stream_copied { ic::COPY_CHECK } else { ic::COPY };
                        let copy_lbl = if self.stream_copied { "Copied URI" } else { "Copy URI" };
                        if ui.add(icons::button(copy_ic, copy_lbl)).on_hover_text("Copy active endpoint URI(s) to clipboard").clicked() {
                            ui.ctx().copy_text(self.stream_endpoints.trim().to_string());
                            self.stream_copied = true;
                        }
                    });
                    if ui
                        .add(
                            egui::TextEdit::multiline(&mut self.stream_endpoints)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .font(egui::TextStyle::Monospace),
                        )
                        .on_hover_text(endpoint::USAGE)
                        .changed()
                    {
                        self.stream_copied = false;
                    }
                    ui.add_space(theme::SP_XS);
                    egui::Grid::new("rt_stream_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                        ui.label("Topic Prefix");
                        ui.add(egui::TextEdit::singleline(&mut self.stream_prefix).desired_width(160.0));
                        ui.end_row();
                        ui.label("Wire Format");
                        egui::ComboBox::from_id_salt("rt_stream_format")
                            .width(190.0)
                            .selected_text(fmt_label(&self.stream_format))
                            .show_ui(ui, |ui| {
                                for f in ["json", "bin", "cdr"] {
                                    ui.selectable_value(&mut self.stream_format, f.to_string(), fmt_label(f));
                                }
                            });
                        ui.end_row();
                        ui.label("Publish Rate");
                        numfield::bounded_drag(ui, &mut self.stream_rate, 0.1, 1000.0, |dv| dv.speed(1.0).suffix(" Hz"));
                        ui.end_row();
                    });
                });

                ui.add_space(theme::SP_SM);
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    if streaming {
                        if ui.add(icons::button(ic::STOP, "Stop Streaming")).clicked() {
                            stop = true;
                        }
                    } else if ui.add_enabled(running, icons::button(ic::PLAY, "Start Streaming")).clicked() {
                        start = true;
                    }
                    if ui.button("Close").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if start {
            self.start_stream();
        }
        if stop {
            self.stop_stream();
        }
        if !open {
            self.stream_open = false;
        }
    }

    fn on_ready(&mut self, init: RtInit) {
        self.veh_inputs = init.vehicles.iter().map(|_| VehicleInputState::default()).collect();
        self.active_vehicle = 0;
        // Put vehicles into manual drive immediately on launch
        let cmd_tx = self.handle.as_ref().map(|h| &h.cmd);
        for (idx, v) in init.vehicles.iter().enumerate() {
            if let Some(st) = self.veh_inputs.get_mut(idx) {
                send_vehicle_cmd(cmd_tx, v.index, st);
            }
        }
        self.ctrl_inputs = init
            .controls
            .iter()
            .map(|c| ControlInputState {
                manual: false,
                value: c.initial,
                min: c.min,
                max: c.max.max(c.min + 1e-6),
                show_range: false,
            })
            .collect();
        self.active_control = 0;
        self.default_window_s = init.default_window_s;
        self.live_mag = init.mag_static.clone();
        self.live_mag_3d = init.mag_3d_static.clone();
        self.mag3d_overlay.reset();
        if init.mag_3d_static.is_some() {
            self.view3d.field = Field::MagB;
        } else {
            self.view3d.field = Field::None;
        }
        if self.init.is_some() {
            let n = init.channels.len();
            self.selected_channels.retain(|&i| i < n);
        } else {
            self.speed = init.default_speed;
            self.window_s = init.default_window_s;
            self.selected_channels = auto_select_channels(&init);
        }
        if let Some(v) = init.vehicles.first() {
            self.view3d.follow = true;
            self.view3d.track = Some(v.comp_id);
        } else {
            self.view3d.follow = false;
            self.view3d.track = None;
        }
        self.view3d.fitted = false;
        self.reference_snap = None;
        self.live_soil.reset();
        self.live_soil_tiles.clear();
        self.last_sent_mask = None;
        self.last_sent_watched = None;
        self.init = Some(init);
        self.sync_worker_hints();
    }

    fn send_cmd(&self, cmd: RtCmd) {
        if let Some(h) = &self.handle {
            let _ = h.cmd.send(cmd);
        }
    }

    /// Renders the real-time interactive workspace.
    pub fn show(&mut self, ui: &mut egui::Ui, modal_open: bool) -> RtUiAction {
        let mut action = RtUiAction::None;

        if !self.is_running() && self.init.is_none() {
            let dark = ui.visuals().dark_mode;
            let accent_bg = theme::solid_accent_bg(dark);
            let accent_ink = theme::on_solid(accent_bg);
            egui::CentralPanel::default().show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.25);
                    ui.heading("Real-Time Interactive Simulation");
                    ui.add_space(8.0);
                    ui.label(RichText::new("Interactively drive vehicles, actuators, circuits, thermal networks, gas loops, refrigeration, magnetics, and PID controllers in real time with live telemetry plots and 3D graphics.").weak());
                    if let Some(err) = &self.error {
                        ui.add_space(10.0);
                        viewkit::status_banner(ui, viewkit::Severity::Error, &format!("Last session error: {err}"));
                    }
                    ui.add_space(14.0);
                    let btn = egui::Button::new((icons::atom_colored(ic::PLAY, 16.0, accent_ink), RichText::new("Launch Real-Time").color(accent_ink).strong()))
                        .fill(accent_bg)
                        .min_size(Vec2::new(170.0, 32.0));
                    if ui.add(btn).clicked() {
                        action = RtUiAction::LaunchRequested;
                    }
                });
            });
            return action;
        }

        // Keyboard driving & shortcuts when no text box or modal has focus.
        // If focus moves to a text box or modal while keyboard keys were held, release
        // those keyboard-driven pedals so brake/throttle/steering never stay stuck.
        if self.is_running() {
            if !modal_open && !ui.ctx().egui_wants_keyboard_input() {
                self.handle_keyboard(ui.ctx());
            } else {
                self.release_kb_held_inputs();
            }
        }

        let has_3d = self.init.as_ref().is_none_or(|i| i.has_3d);

        let ctx = ui.ctx().clone();
        self.stream_window(&ctx);

        // 1. Top Control & Telemetry Bar + Complexity / Slowdown Banner
        egui::Panel::top("rt_toolbar").show(ui, |ui| {
            action = self.top_bar(ui);
            self.warning_banner(ui);
        });

        // 2. Left Interactive Controls & Channels Panel
        egui::Panel::left("rt_controls")
            .default_size(if has_3d { 280.0 } else { 315.0 })
            .min_size(220.0)
            .max_size(440.0)
            .resizable(true)
            .show(ui, |ui| {
                self.left_panel(ui);
            });

        if has_3d {
            // 3. Bottom Dynamic Live Outputs Drawer (resizable / collapsible)
            if self.show_plots {
                egui::Panel::bottom("rt_plots").default_size(220.0).min_size(120.0).resizable(true).show(ui, |ui| {
                    self.live_outputs_panel(ui, false);
                });
            }

            // 4. Center 3D Viewport + Game-Style HUD Overlay
            egui::CentralPanel::default().show(ui, |ui| {
                self.center_viewport(ui);
            });
        } else {
            // Non-mechanical model: replace the empty 3D viewport with a status banner and expanded live telemetry plots.
            egui::CentralPanel::default().show(ui, |ui| {
                self.non_mech_center(ui);
            });
        }

        if self.is_running() {
            self.sync_worker_hints();
        }

        action
    }

    fn release_kb_held_inputs(&mut self) {
        let Some(init) = &self.init else { return };
        let cmd_tx = self.handle.as_ref().map(|h| &h.cmd);
        for (vi, v) in init.vehicles.iter().enumerate() {
            if let Some(st) = self.veh_inputs.get_mut(vi) {
                let mut changed = false;
                if st.kb_throttle {
                    st.throttle = 0.0;
                    st.kb_throttle = false;
                    changed = true;
                }
                if st.kb_brake {
                    st.braking = 0.0;
                    st.kb_brake = false;
                    changed = true;
                }
                if st.kb_steer {
                    st.steering = 0.0;
                    st.kb_steer = false;
                    changed = true;
                }
                if changed {
                    send_vehicle_cmd(cmd_tx, v.index, st);
                }
            }
        }
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context) {
        use egui::Key;
        let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
        let (no_mod, reset_pressed, pause_pressed, release_pressed, up, down, left, right, space) = ctx.input(|i| {
            let nm = !i.modifiers.command && !i.modifiers.ctrl && !i.modifiers.alt;
            (
                nm,
                nm && i.key_pressed(Key::R),
                nm && i.key_pressed(Key::P),
                nm && i.key_pressed(Key::X),
                i.key_down(Key::W) || i.key_down(Key::ArrowUp),
                i.key_down(Key::S) || i.key_down(Key::ArrowDown),
                i.key_down(Key::A) || i.key_down(Key::ArrowLeft),
                i.key_down(Key::D) || i.key_down(Key::ArrowRight),
                i.key_down(Key::Space),
            )
        });

        if reset_pressed {
            self.send_cmd(RtCmd::Reset);
            self.clear_history();
            for st in &mut self.veh_inputs {
                st.throttle = 0.0;
                st.steering = 0.0;
                st.braking = 0.0;
                st.kb_throttle = false;
                st.kb_brake = false;
                st.kb_steer = false;
            }
        }
        if pause_pressed {
            self.paused = !self.paused;
            self.send_cmd(RtCmd::SetPaused(self.paused));
        }

        if !no_mod {
            return;
        }

        if let Some(init) = &self.init {
            if !init.vehicles.is_empty() {
                let vi = self.active_vehicle.min(init.vehicles.len() - 1);
                let vehicle_index = init.vehicles[vi].index;
                if let Some(mut st) = self.veh_inputs.get_mut(vi).map(|s| {
                    // Work on a local copy to avoid borrowing `self` twice across `send_vehicle`
                    (s.manual, s.throttle, s.steering, s.braking, s.kb_throttle, s.kb_brake, s.kb_steer)
                }) {
                    if st.0 {
                        if release_pressed {
                            // X: immediately release both pedals (including slider-set brake/throttle)
                            st.1 = 0.0;
                            st.3 = 0.0;
                            st.4 = false;
                            st.5 = false;
                        } else if space {
                            st.1 = 0.0;
                            st.3 = 1.0;
                            st.4 = false;
                            st.5 = true;
                        } else {
                            if up && !down {
                                // Applying throttle releases any active brake (keyboard or slider)
                                st.3 = 0.0;
                                st.5 = false;
                                st.1 = (st.1 + dt * 2.5).min(1.0);
                                st.4 = true;
                            } else if st.4 {
                                st.1 = (st.1 - dt * 4.5).max(0.0);
                                if st.1 <= 0.0 {
                                    st.4 = false;
                                }
                            }
                            if down {
                                // Applying brake releases any active throttle (keyboard or slider)
                                st.1 = 0.0;
                                st.4 = false;
                                st.3 = (st.3 + dt * 3.0).min(1.0);
                                st.5 = true;
                            } else if st.5 {
                                st.3 = (st.3 - dt * 8.0).max(0.0);
                                if st.3 <= 0.0 {
                                    st.5 = false;
                                }
                            }
                        }

                        // Chrono vehicle steering convention: +1.0 = left, -1.0 = right
                        if left && !right {
                            st.2 = (st.2 + dt * 2.4).min(1.0);
                            st.6 = true;
                        } else if right && !left {
                            st.2 = (st.2 - dt * 2.4).max(-1.0);
                            st.6 = true;
                        } else if st.6 {
                            let step = dt * 3.8;
                            if st.2.abs() <= step {
                                st.2 = 0.0;
                                st.6 = false;
                            } else {
                                st.2 -= st.2.signum() * step;
                            }
                        }

                        let veh_st = &mut self.veh_inputs[vi];
                        veh_st.throttle = st.1;
                        veh_st.steering = st.2;
                        veh_st.braking = st.3;
                        veh_st.kb_throttle = st.4;
                        veh_st.kb_brake = st.5;
                        veh_st.kb_steer = st.6;
                        let cur = (veh_st.manual, veh_st.throttle, veh_st.steering, veh_st.braking);
                        let changed = cur.0 != veh_st.last_sent.0
                            || (cur.1 - veh_st.last_sent.1).abs() > 1e-4
                            || (cur.2 - veh_st.last_sent.2).abs() > 1e-4
                            || (cur.3 - veh_st.last_sent.3).abs() > 1e-4;
                        if changed {
                            veh_st.last_sent = cur;
                            if let Some(h) = &self.handle {
                                let _ = h.cmd.send(RtCmd::SetVehicle {
                                    index: vehicle_index,
                                    manual: cur.0,
                                    throttle: cur.1,
                                    steering: cur.2,
                                    braking: cur.3,
                                });
                            }
                        }
                    }
                }
            } else if !init.controls.is_empty() && (left || right) {
                let ci = self.active_control.min(init.controls.len() - 1);
                let ctrl_id = init.controls[ci].id;
                let dir = if right { 1.0 } else { -1.0 };
                if let Some(cst) = self.ctrl_inputs.get_mut(ci) {
                    let span = (cst.max - cst.min).max(1e-6);
                    cst.value = (cst.value + dir * span * 0.35 * dt).clamp(cst.min, cst.max);
                    cst.manual = true;
                    let val = cst.value;
                    if let Some(h) = &self.handle {
                        let _ = h.cmd.send(RtCmd::SetControl { id: ctrl_id, manual: true, value: val });
                    }
                }
            }
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) -> RtUiAction {
        let mut action = RtUiAction::None;
        let running = self.is_running();
        let dark = ui.visuals().dark_mode;

        let has_3d = self.init.as_ref().is_none_or(|i| i.has_3d);
        let base_speed = self.init.as_ref().map(|i| i.default_speed).unwrap_or(1.0);
        let speed_presets: [f64; 4] = if (base_speed - 1.0).abs() < 1e-9 {
            [0.25, 0.5, 1.0, 2.0]
        } else {
            [0.25 * base_speed, 0.5 * base_speed, base_speed, 2.0 * base_speed]
        };

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;

            if running {
                let (icon, label) = if self.paused { (ic::PLAY, "Resume") } else { (ic::PAUSE, "Pause") };
                if ui.add(icons::button(icon, label)).on_hover_text("Pause / Resume simulation (P)").clicked() {
                    self.paused = !self.paused;
                    self.send_cmd(RtCmd::SetPaused(self.paused));
                }
                if ui.add(icons::button(ic::RELOAD, "Reset")).on_hover_text("Reset simulation to t = 0 (R)").clicked() {
                    self.send_cmd(RtCmd::Reset);
                    self.clear_history();
                    for st in &mut self.veh_inputs {
                        st.throttle = 0.0;
                        st.steering = 0.0;
                        st.braking = 0.0;
                    }
                }
                ui.separator();
                ui.label(RichText::new("Speed").small().weak());
                for sp in speed_presets {
                    let sel = (self.speed - sp).abs() <= sp.abs() * 1e-3;
                    let txt = fmt_speed(sp);
                    let tip = format!("Target simulation pace: {} per real second", fmt_span(sp));
                    if ui.selectable_label(sel, txt).on_hover_text(tip).clicked() {
                        self.speed = sp;
                        self.send_cmd(RtCmd::SetSpeed(sp));
                    }
                }
                ui.separator();
                let err_bg = theme::solid_error_bg(dark);
                let err_ink = theme::on_solid(err_bg);
                if ui
                    .add(egui::Button::new((icons::atom_colored(ic::STOP, 14.0, err_ink), RichText::new("Stop").color(err_ink))).fill(err_bg))
                    .on_hover_text("Stop real-time simulation (you can still save results afterward)")
                    .clicked()
                {
                    action = RtUiAction::StopRequested { save: false };
                }
                let save_tip = if has_3d {
                    "Stop and transfer recorded time-series and 3D animation frames into the Results view"
                } else {
                    "Stop and transfer recorded time-series channels into the Results view"
                };
                let ok_bg = theme::solid_success_bg(dark);
                let ok_ink = theme::on_solid(ok_bg);
                if ui
                    .add(egui::Button::new((icons::atom_colored(ic::SAVE, 14.0, ok_ink), RichText::new("Stop & Save Results").color(ok_ink))).fill(ok_bg))
                    .on_hover_text(save_tip)
                    .clicked()
                {
                    action = RtUiAction::StopRequested { save: true };
                }
            } else {
                let acc_bg = theme::solid_accent_bg(dark);
                let acc_ink = theme::on_solid(acc_bg);
                if ui
                    .add(egui::Button::new((icons::atom_colored(ic::PLAY, 14.0, acc_ink), RichText::new("Relaunch Live").color(acc_ink).strong())).fill(acc_bg))
                    .clicked()
                {
                    action = RtUiAction::LaunchRequested;
                }
                let save_tip = if has_3d {
                    "Transfer the stopped real-time recording (time-series and 3D animation frames) into the Results view"
                } else {
                    "Transfer the stopped real-time recording (time-series channels) into the Results view"
                };
                let ok_bg = theme::solid_success_bg(dark);
                let ok_ink = theme::on_solid(ok_bg);
                if self.last_result.is_some()
                    && ui
                        .add(egui::Button::new((icons::atom_colored(ic::SAVE, 14.0, ok_ink), RichText::new("Save Results").color(ok_ink))).fill(ok_bg))
                        .on_hover_text(save_tip)
                        .clicked()
                {
                    action = RtUiAction::SaveResults;
                }
            }

            if has_3d {
                ui.separator();
                ui.toggle_value(&mut self.show_plots, (icons::atom(ic::CHART), "Live Plots")).on_hover_text("Toggle the rolling live-plots drawer");
            }
            let has_hud = self.init.as_ref().is_some_and(|i| !i.vehicles.is_empty() || i.mag_static.is_some() || i.mag_3d_static.is_some())
                || self.frame.as_ref().is_some_and(|f| f.mag_telemetry.is_some());
            if has_hud {
                let hud_ic = if self.init.as_ref().is_some_and(|i| !i.vehicles.is_empty()) { ic::VEHICLE } else { ic::PHYS_MAGNETIC };
                ui.toggle_value(&mut self.show_hud, (icons::atom(hud_ic), "HUD"))
                    .on_hover_text("Toggle the live telemetry HUD overlay");
            }
            if running {
                if ui
                    .toggle_value(&mut self.recording, (icons::atom(ic::SAVE), "Record"))
                    .on_hover_text("Opt-in recording of time-series and 3D animation frames (<= 20 Hz) for Save Results")
                    .changed()
                {
                    self.send_cmd(RtCmd::SetRecording(self.recording));
                }
                if ui
                    .toggle_value(&mut self.fast_profile, (icons::atom(ic::SLIDERS), "Fast RT"))
                    .on_hover_text("Real-time fast solver profile (caps VI iterations for responsive 60 Hz stepping)")
                    .changed()
                {
                    self.send_cmd(RtCmd::SetFastProfile(self.fast_profile));
                }
                ui.toggle_value(&mut self.stream_open, (icons::atom(ic::LINK), "Stream…"))
                    .on_hover_text("Stream live channels over WebSocket / MQTT / UDP and receive external HIL inputs");
            }

            // Live status chips (flowing naturally in horizontal_wrapped, never right_to_left inside wrapped)
            ui.separator();
            if let Some(fr) = &self.frame {
                let dt_hint = self.init.as_ref().map(|i| i.dt).unwrap_or(1e-3);
                status_chip(ui, &format!("t = {}", fmt_sim_time(fr.sim_time, dt_hint)), ui.visuals().strong_text_color(), dark);
                let ratio = if fr.target_speed > 0.0 { fr.rtf / fr.target_speed } else { 1.0 };
                let rtf_col = if ratio >= 0.9 {
                    theme::success(dark)
                } else if ratio >= 0.6 {
                    theme::warn(dark)
                } else {
                    theme::error(dark)
                };
                status_chip(ui, &format!("RTF: {}", fmt_speed(fr.rtf)), rtf_col, dark);
                status_chip(ui, &format!("step: {} ms", fmt2(fr.step_ms)), ui.visuals().text_color(), dark);
                status_chip(ui, &format!("{:.0} FPS", fr.fps), ui.visuals().text_color(), dark);
            }
            if let Some(init) = &self.init {
                if init.has_3d {
                    status_chip(ui, &format!("{} bodies · {} DOFs", init.body_count, init.dof_count), ui.visuals().weak_text_color(), dark);
                } else {
                    let dom_lbl = if init.domains.is_empty() {
                        "Non-mechanical".to_string()
                    } else {
                        init.domains.join(" · ")
                    };
                    status_chip(ui, &format!("{dom_lbl} · {} ch", init.channels.len()), ui.visuals().weak_text_color(), dark);
                }
            }
            if let Some(t) = &self.tap {
                status_chip(ui, &format!("streaming · {} frames · {} in", t.frames(), self.stream_inputs), theme::success(dark), dark);
            } else if self.stream_error.is_some() {
                status_chip(ui, "stream error", theme::error(dark), dark);
            }
        });

        action
    }

    fn warning_banner(&mut self, ui: &mut egui::Ui) {
        let slow = self.frame.as_ref().is_some_and(|f| f.slow_warning);
        let risk = self.assessment.as_ref().map(|a| &a.risk);
        let has_risk = matches!(risk, Some(RtRisk::Moderate | RtRisk::High | RtRisk::Unsupported));
        if !slow && !has_risk {
            return;
        }
        let dark = ui.visuals().dark_mode;
        let is_high = slow || matches!(risk, Some(RtRisk::High | RtRisk::Unsupported));
        let accent = if is_high { theme::error(dark) } else { theme::warn(dark) };
        let bg = if dark {
            if is_high {
                Color32::from_rgba_unmultiplied(120, 35, 30, 75)
            } else {
                Color32::from_rgba_unmultiplied(120, 85, 25, 75)
            }
        } else if is_high {
            Color32::from_rgba_unmultiplied(240, 195, 190, 140)
        } else {
            Color32::from_rgba_unmultiplied(245, 225, 175, 150)
        };

        egui::Frame::new()
            .fill(bg)
            .stroke(Stroke::new(1.0, accent.gamma_multiply(0.55)))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::WARNING, 15.0, accent);
                    if slow {
                        let (rtf, tgt) = self.frame.as_ref().map(|f| (f.rtf, f.target_speed)).unwrap_or((0.0, 1.0));
                        ui.label(
                            RichText::new(format!(
                                "Running slower than target speed ({} vs {}) — try lowering target speed or simplifying the model.",
                                fmt_speed(rtf),
                                fmt_speed(tgt),
                            ))
                            .color(accent)
                            .strong(),
                        );
                    } else if let Some(a) = &self.assessment {
                        ui.label(RichText::new(&a.summary).color(accent).strong());
                    }
                    if let Some(a) = &self.assessment
                        && !a.warnings.is_empty()
                    {
                        let lbl = if self.show_warnings_detail { "Hide details" } else { "Details" };
                        if ui.small_button(lbl).clicked() {
                            self.show_warnings_detail = !self.show_warnings_detail;
                        }
                    }
                });
                if self.show_warnings_detail
                    && let Some(a) = &self.assessment
                {
                    ui.add_space(3.0);
                    for w in &a.warnings {
                        let wc = match w.level {
                            RtRisk::High | RtRisk::Unsupported => theme::error(dark),
                            RtRisk::Moderate => theme::warn(dark),
                            RtRisk::Low => ui.visuals().text_color(),
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("• {}:", w.title)).color(wc).small().strong());
                            ui.label(RichText::new(&w.detail).small());
                        });
                    }
                }
            });
    }

    fn left_panel(&mut self, ui: &mut egui::Ui) {
        // Split-borrow `self` so `init` metadata (vehicles, controls, channels) is read in place with zero per-frame clones.
        let Self {
            init,
            veh_inputs,
            active_vehicle,
            ctrl_inputs,
            active_control,
            view3d,
            selected_channels,
            channel_filter,
            left_tab,
            handle,
            ..
        } = self;
        let Some(init) = init.as_ref() else {
            ui.vertical_centered(|ui| {
                ui.add_space(20.0);
                ui.spinner();
                ui.label(RichText::new("Assembling real-time model…").weak());
            });
            return;
        };
        let send_rt = |cmd: RtCmd| {
            if let Some(h) = handle.as_ref() {
                let _ = h.cmd.send(cmd);
            }
        };

        let vehicles = &init.vehicles;
        let controls = &init.controls;
        let channels = &init.channels;

        let has_controls = !vehicles.is_empty() || !controls.is_empty();
        if !has_controls {
            *left_tab = RtLeftTab::Channels;
        }
        ui.horizontal_wrapped(|ui| {
            if has_controls {
                let n_ctrl = vehicles.len() + controls.len();
                ui.selectable_value(left_tab, RtLeftTab::Controls, format!("Controls ({n_ctrl})"));
            }
            ui.selectable_value(
                left_tab,
                RtLeftTab::Channels,
                format!("Channels ({}/{})", selected_channels.len(), channels.len()),
            );
        });
        ui.separator();

        let dark = ui.visuals().dark_mode;
        match *left_tab {
            RtLeftTab::Controls => {
                egui::ScrollArea::vertical().id_salt("rt_left_controls_scroll").show(ui, |ui| {
                    // ---- Vehicle Drive Section ----
                    if !vehicles.is_empty() {
                        ui.horizontal(|ui| {
                            icons::show(ui, ic::VEHICLE, 16.0, theme::accent(dark));
                            ui.label(RichText::new("Vehicle Drive").strong());
                        });
                        ui.add_space(4.0);

                        if vehicles.len() > 1 {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Keyboard:").small().weak());
                                for (vi, v) in vehicles.iter().enumerate() {
                                    if ui.selectable_label(*active_vehicle == vi, &v.comp_name).clicked() {
                                        *active_vehicle = vi;
                                    }
                                }
                            });
                            ui.add_space(4.0);
                        }

                        for (vi, v) in vehicles.iter().enumerate() {
                            if let Some(st) = veh_inputs.get_mut(vi) {
                                egui::Frame::group(ui.style()).show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new(&v.comp_name).strong());
                                        if v.is_tracked {
                                            ui.label(RichText::new("(tracked)").small().weak());
                                        }
                                    });

                                    // [Manual Drive | Model Driver]
                                    ui.horizontal_wrapped(|ui| {
                                        if ui.selectable_label(st.manual, "Manual Drive").clicked() && !st.manual {
                                            st.manual = true;
                                            send_rt(RtCmd::SetVehicle {
                                                index: v.index,
                                                manual: true,
                                                throttle: st.throttle,
                                                steering: st.steering,
                                                braking: st.braking,
                                            });
                                        }
                                        if ui.selectable_label(!st.manual, "Model Driver").clicked() && st.manual {
                                            st.manual = false;
                                            send_rt(RtCmd::SetVehicle {
                                                index: v.index,
                                                manual: false,
                                                throttle: st.throttle,
                                                steering: st.steering,
                                                braking: st.braking,
                                            });
                                        }
                                    });

                                    // Drive mode [D] [N] [R] + camera follow
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("Gear:").small().weak());
                                        for (mode, lbl) in [(0, "D"), (1, "N"), (2, "R")] {
                                            if ui
                                                .selectable_label(st.drive_mode == mode, RichText::new(lbl).strong())
                                                .clicked()
                                            {
                                                st.drive_mode = mode;
                                                send_rt(RtCmd::SetVehicleDriveMode { index: v.index, mode });
                                            }
                                        }
                                        ui.separator();
                                        let following = view3d.follow && view3d.track == Some(v.comp_id);
                                        if ui
                                            .selectable_label(
                                                following,
                                                if following { "Follow" } else { "Free Orbit" },
                                            )
                                            .on_hover_text("Toggle camera tracking on this vehicle")
                                            .clicked()
                                        {
                                            if following {
                                                view3d.follow = false;
                                            } else {
                                                view3d.follow = true;
                                                view3d.track = Some(v.comp_id);
                                            }
                                        }
                                    });

                                    ui.add_space(4.0);
                                    ui.add_enabled_ui(st.manual, |ui| {
                                        let mut slider_changed = false;
                                        egui::Grid::new(("rt_veh_sliders", vi))
                                            .num_columns(2)
                                            .spacing([8.0, 4.0])
                                            .show(ui, |ui| {
                                                ui.label(RichText::new("Throttle").small());
                                                if ui
                                                    .add(egui::Slider::new(&mut st.throttle, 0.0..=1.0).max_decimals(2))
                                                    .changed()
                                                {
                                                    st.kb_throttle = false;
                                                    slider_changed = true;
                                                }
                                                ui.end_row();
                                                ui.label(RichText::new("Steering").small());
                                                if ui
                                                    .add(
                                                        egui::Slider::new(&mut st.steering, -1.0..=1.0).max_decimals(2),
                                                    )
                                                    .on_hover_text("+1 = Left, -1 = Right")
                                                    .changed()
                                                {
                                                    st.kb_steer = false;
                                                    slider_changed = true;
                                                }
                                                ui.end_row();
                                                ui.label(RichText::new("Brake").small());
                                                if ui
                                                    .add(egui::Slider::new(&mut st.braking, 0.0..=1.0).max_decimals(2))
                                                    .changed()
                                                {
                                                    st.kb_brake = false;
                                                    slider_changed = true;
                                                }
                                                ui.end_row();
                                            });
                                        ui.horizontal_wrapped(|ui| {
                                            if ui.small_button("Center Steer").clicked() {
                                                st.steering = 0.0;
                                                st.kb_steer = false;
                                                slider_changed = true;
                                            }
                                            if ui
                                                .small_button("Release Pedals")
                                                .on_hover_text("Release throttle and brake (X)")
                                                .clicked()
                                            {
                                                st.throttle = 0.0;
                                                st.braking = 0.0;
                                                st.kb_throttle = false;
                                                st.kb_brake = false;
                                                slider_changed = true;
                                            }
                                        });
                                        if slider_changed {
                                            st.last_sent = (st.manual, st.throttle, st.steering, st.braking);
                                            send_rt(RtCmd::SetVehicle {
                                                index: v.index,
                                                manual: st.manual,
                                                throttle: st.throttle,
                                                steering: st.steering,
                                                braking: st.braking,
                                            });
                                        }
                                    });
                                });
                            }
                            ui.add_space(4.0);
                        }

                        ui.label(
                            RichText::new("WASD / Arrows: Drive · Space: Brake · P: Pause · R: Reset").small().weak(),
                        );
                        if !controls.is_empty() {
                            ui.add_space(8.0);
                            ui.separator();
                        }
                    }

                    // ---- Live Controls Section ----
                    if !controls.is_empty() {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            icons::show(ui, ic::SETTINGS, 15.0, theme::accent(dark));
                            ui.label(RichText::new("Live Controls").strong());
                        });
                        if vehicles.is_empty() {
                            ui.label(
                                RichText::new("Use A/D or Left/Right to nudge the selected control.").small().weak(),
                            );
                        }
                        ui.add_space(4.0);

                        for (ci, c) in controls.iter().enumerate() {
                            let is_switch = c.min == 0.0
                                && c.max == 1.0
                                && (c.label.eq_ignore_ascii_case("enable")
                                    || c.label.to_ascii_lowercase().contains("enable")
                                    || c.label.to_ascii_lowercase().contains("switch"));
                            if let Some(cst) = ctrl_inputs.get_mut(ci) {
                                egui::Frame::group(ui.style()).show(ui, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        if vehicles.is_empty() {
                                            let active = *active_control == ci;
                                            if ui
                                                .selectable_label(
                                                    active,
                                                    RichText::new(format!("{}: {}", c.comp_name, c.label)).strong(),
                                                )
                                                .clicked()
                                            {
                                                *active_control = ci;
                                            }
                                        } else {
                                            ui.label(RichText::new(format!("{}: {}", c.comp_name, c.label)).strong());
                                        }
                                        if is_switch {
                                            let on = cst.value >= 0.5;
                                            let col =
                                                if on { theme::success(dark) } else { ui.visuals().weak_text_color() };
                                            ui.label(
                                                RichText::new(if on { "ON" } else { "OFF" })
                                                    .monospace()
                                                    .small()
                                                    .strong()
                                                    .color(col),
                                            );
                                        } else {
                                            ui.label(RichText::new(fmt_unit(cst.value, &c.unit)).monospace().small());
                                        }
                                    });
                                    if is_switch {
                                        ui.horizontal_wrapped(|ui| {
                                            if ui.selectable_label(cst.manual, "Manual").clicked() && !cst.manual {
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: cst.value });
                                            }
                                            if ui.selectable_label(!cst.manual, "Auto").clicked() && cst.manual {
                                                cst.manual = false;
                                                send_rt(RtCmd::SetControl {
                                                    id: c.id,
                                                    manual: false,
                                                    value: cst.value,
                                                });
                                            }
                                            ui.separator();
                                            let is_on = cst.value >= 0.5;
                                            if ui.selectable_label(!is_on, "OFF").clicked() {
                                                cst.value = 0.0;
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: 0.0 });
                                            }
                                            if ui.selectable_label(is_on, RichText::new("ON").strong()).clicked() {
                                                cst.value = 1.0;
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: 1.0 });
                                            }
                                        });
                                    } else {
                                        ui.horizontal_wrapped(|ui| {
                                            if ui.selectable_label(cst.manual, "Manual").clicked() && !cst.manual {
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: cst.value });
                                            }
                                            if ui.selectable_label(!cst.manual, "Auto").clicked() && cst.manual {
                                                cst.manual = false;
                                                send_rt(RtCmd::SetControl {
                                                    id: c.id,
                                                    manual: false,
                                                    value: cst.value,
                                                });
                                            }
                                            if ui.small_button("0").on_hover_text("Set to zero").clicked() {
                                                cst.value = 0.0_f64.clamp(cst.min, cst.max);
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: cst.value });
                                            }
                                            if cst.min == 0.0
                                                && cst.max == 1.0
                                                && ui
                                                    .small_button("1")
                                                    .on_hover_text("Set to 1 (full / enabled)")
                                                    .clicked()
                                            {
                                                cst.value = 1.0;
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: 1.0 });
                                            }
                                            if ui
                                                .small_button("Reset")
                                                .on_hover_text("Reset to initial value")
                                                .clicked()
                                            {
                                                cst.value = c.initial;
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: cst.value });
                                            }
                                            ui.toggle_value(&mut cst.show_range, "±")
                                                .on_hover_text("Edit slider min / max range");
                                        });
                                        if ui
                                            .add(egui::Slider::new(&mut cst.value, cst.min..=cst.max).max_decimals(3))
                                            .changed()
                                        {
                                            cst.manual = true;
                                            send_rt(RtCmd::SetControl { id: c.id, manual: true, value: cst.value });
                                        }
                                        if cst.show_range {
                                            let step = ((cst.max - cst.min).abs() * 0.01).max(0.01);
                                            if numfield::bounded_range_pair(
                                                ui,
                                                &mut cst.min,
                                                &mut cst.max,
                                                f64::NEG_INFINITY,
                                                f64::INFINITY,
                                                step,
                                            ) {
                                                cst.value = cst.value.clamp(cst.min, cst.max);
                                            }
                                        }
                                    }
                                });
                            }
                            ui.add_space(4.0);
                        }
                    }
                });
            }
            RtLeftTab::Channels => {
                // ---- Output Channels Selector ----
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::CHART, 15.0, theme::accent(dark));
                    ui.label(RichText::new(format!("Output Channels ({})", selected_channels.len())).strong());
                    if !selected_channels.is_empty() && ui.small_button("Clear").clicked() {
                        selected_channels.clear();
                    }
                });
                let flt_pre = channel_filter.trim().to_lowercase();
                let matched_ch = if flt_pre.is_empty() {
                    channels.len()
                } else {
                    channels
                        .iter()
                        .filter(|(c, n, _)| c.to_lowercase().contains(&flt_pre) || n.to_lowercase().contains(&flt_pre))
                        .count()
                };
                let badge = (!flt_pre.is_empty()).then(|| format!("{matched_ch}/{}", channels.len()));
                viewkit::search_box(
                    ui,
                    ui.make_persistent_id("rt_ch_search"),
                    channel_filter,
                    "Filter channels…",
                    badge.as_deref(),
                );
                ui.add_space(4.0);

                let flt = channel_filter.trim().to_lowercase();
                let mut by_comp: BTreeMap<&str, Vec<(usize, &str, &str)>> = BTreeMap::new();
                for (idx, (comp, name, unit)) in channels.iter().enumerate() {
                    if !flt.is_empty() && !comp.to_lowercase().contains(&flt) && !name.to_lowercase().contains(&flt) {
                        continue;
                    }
                    by_comp.entry(comp.as_str()).or_default().push((idx, name.as_str(), unit.as_str()));
                }
                for list in by_comp.values_mut() {
                    list.sort_by(|a, b| a.1.cmp(b.1));
                }
                egui::ScrollArea::vertical().id_salt("rt_left_channels_scroll").show(ui, |ui| {
                    if by_comp.is_empty() {
                        ui.label(RichText::new("No matching channels.").small().weak());
                    }
                    for (comp, list) in by_comp {
                        let any_sel = list.iter().any(|(idx, _, _)| selected_channels.contains(idx));
                        egui::CollapsingHeader::new(RichText::new(comp).strong())
                            .id_salt(("rt_ch_grp", comp))
                            .default_open(any_sel || !flt.is_empty())
                            .show(ui, |ui| {
                                for (idx, name, unit) in list {
                                    let mut checked = selected_channels.contains(&idx);
                                    let lbl =
                                        if unit.is_empty() { name.to_string() } else { format!("{name} [{unit}]") };
                                    if ui.checkbox(&mut checked, lbl).changed() {
                                        if checked {
                                            selected_channels.push(idx);
                                        } else {
                                            selected_channels.retain(|x| *x != idx);
                                        }
                                    }
                                }
                            });
                    }
                });
            }
        }
    }

    /// Central workspace for pure non-mechanical models (electrical, thermal, gas, refrigeration,
    /// magnetics, control): shows a clean domain status banner and full-height live telemetry plots
    /// in place of an empty 3D mechanical viewport.
    fn non_mech_center(&mut self, ui: &mut egui::Ui) {
        let Some(init) = self.init.as_ref() else {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.35);
                    ui.spinner();
                    ui.add_space(8.0);
                    ui.label(RichText::new("Initializing real-time solver…").weak());
                });
            });
            return;
        };

        let dark = ui.visuals().dark_mode;
        let accent = theme::accent(dark);
        let banner_bg = if dark {
            Color32::from_rgba_unmultiplied(32, 46, 64, 140)
        } else {
            Color32::from_rgba_unmultiplied(232, 241, 250, 210)
        };
        let dom_lbl = if init.domains.is_empty() {
            "Non-Mechanical Live Simulation".to_string()
        } else {
            format!("{} Live Simulation", init.domains.join(" + "))
        };
        let n_ctrl = init.controls.len();
        let dt_str = fmt_span(init.dt);
        let speed_str = fmt_span(self.speed);
        let ctrl_str = if n_ctrl == 0 {
            "no live controls".to_string()
        } else if n_ctrl == 1 {
            "1 live control".to_string()
        } else {
            format!("{n_ctrl} live controls")
        };

        egui::Frame::new()
            .fill(banner_bg)
            .stroke(Stroke::new(1.0, accent.gamma_multiply(0.35)))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::CHART, 16.0, accent);
                    ui.label(RichText::new(dom_lbl).strong().color(accent));
                    ui.separator();
                    ui.label(
                        RichText::new(format!("dt = {dt_str} · pace = {speed_str}/s · {ctrl_str}")).monospace().small(),
                    );
                    ui.separator();
                    let tip = if n_ctrl > 0 {
                        "A/D or ←/→: nudge control · P: pause · R: reset"
                    } else {
                        "P: pause · R: reset"
                    };
                    ui.label(RichText::new(tip).small().weak());
                });
            });
        ui.add_space(6.0);
        self.live_outputs_panel(ui, true);
    }

    fn live_outputs_panel(&mut self, ui: &mut egui::Ui, expanded: bool) {
        let Some(init) = &self.init else {
            ui.label(RichText::new("Waiting for simulation data…").weak());
            return;
        };

        let base_w = self.default_window_s.max(1e-12);
        let win_presets = [0.5 * base_w, base_w, 2.0 * base_w, 3.0 * base_w];

        // Count distinct units among selected channels so we know whether splitting is useful.
        let mut unit_groups: Vec<(String, Vec<(usize, usize)>)> = Vec::new();
        for (trace_i, &ch_idx) in self.selected_channels.iter().enumerate() {
            let Some((_, _, unit)) = init.channels.get(ch_idx) else { continue };
            if let Some(grp) = unit_groups.iter_mut().find(|(u, _)| u == unit) {
                grp.1.push((trace_i, ch_idx));
            } else if unit_groups.len() < 3 {
                unit_groups.push((unit.clone(), vec![(trace_i, ch_idx)]));
            } else if let Some(last) = unit_groups.last_mut() {
                if !last.0.contains(unit.as_str()) && !unit.is_empty() {
                    if !last.0.is_empty() {
                        last.0.push_str(" / ");
                    }
                    last.0.push_str(unit);
                }
                last.1.push((trace_i, ch_idx));
            }
        }
        let multi_unit = unit_groups.len() > 1;

        let dark = ui.visuals().dark_mode;
        let interactive_plots = !self.is_running() || self.paused;
        let mut reset_now = std::mem::take(&mut self.plot_reset);

        // Header bar
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Live Outputs").strong());
            ui.separator();
            ui.label(RichText::new("Window:").small().weak());
            for w in win_presets {
                let sel = (self.window_s - w).abs() <= w * 0.05;
                if ui.selectable_label(sel, fmt_span(w)).clicked() {
                    self.window_s = w;
                    reset_now = true;
                }
            }
            if ui.small_button("Clear History").clicked() {
                self.history_time.clear();
                self.history_cols.clear();
            }
            if interactive_plots
                && ui
                    .add(icons::button(ic::RESET, "Reset Zoom"))
                    .on_hover_text("Fit plot bounds to recorded history")
                    .clicked()
            {
                reset_now = true;
            }
            viewkit::legend_checkbox(ui);
            if expanded && multi_unit {
                ui.separator();
                ui.toggle_value(&mut self.split_by_unit, "Split by Unit")
                    .on_hover_text("Plot channels with different physical units on separate stacked axes");
            }
            if !expanded {
                ui.separator();
                if ui
                    .add(egui::Button::new(icons::atom(ic::CLOSE)).frame_when_inactive(false))
                    .on_hover_text("Hide live plots drawer")
                    .clicked()
                {
                    self.show_plots = false;
                }
            }
        });

        // Live Numeric Readouts strip (height-capped ScrollArea so many channels never crush plots to 0 px)
        if !self.selected_channels.is_empty() {
            let latest = self.frame.as_ref().map(|f| f.sample.as_slice());
            egui::ScrollArea::vertical()
                .id_salt(("rt_readout_chips", expanded))
                .max_height(if expanded { 92.0 } else { 56.0 })
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
                        for (trace_i, &ch_idx) in self.selected_channels.iter().enumerate() {
                            let Some((comp, name, unit)) = init.channels.get(ch_idx) else { continue };
                            let col = viewkit::pal_for(trace_i, dark);
                            let val_txt = latest
                                .and_then(|s| s.get(ch_idx).copied())
                                .map(|v| fmt_unit(v, unit))
                                .unwrap_or_else(|| "–".into());
                            egui::Frame::new()
                                .fill(theme::card_fill(dark, false))
                                .stroke(Stroke::new(1.0, col.gamma_multiply(0.45)))
                                .corner_radius(CornerRadius::same(theme::R_SM))
                                .inner_margin(egui::Margin::symmetric(
                                    if expanded { 8 } else { 6 },
                                    if expanded { 4 } else { 2 },
                                ))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                                        ui.painter().circle_filled(dot_r.center(), 3.5, col);
                                        ui.label(RichText::new(format!("{comp}: {name}")).small().weak());
                                        let val_rt = RichText::new(val_txt).monospace().strong();
                                        ui.label(if expanded { val_rt } else { val_rt.small() });
                                    });
                                });
                        }
                    });
                });
            ui.add_space(4.0);
        }

        if let Some(mt) = self.frame.as_ref().and_then(|f| f.mag_telemetry.as_ref())
            && !init.has_3d
        {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Magnetics:").small().strong());
                ui.label(RichText::new(format!("|B|_pk = {}", fmt_unit(mt.peak_b_t, "T"))).monospace().small());
                ui.label(RichText::new(format!("W_m = {}", fmt_unit(mt.stored_energy_j, "J"))).monospace().small());
                let p_loss = mt.core_loss_w + mt.eddy_loss_w + mt.copper_loss_w;
                if p_loss > 1e-9 {
                    ui.label(RichText::new(format!("P_loss = {}", fmt_unit(p_loss, "W"))).monospace().small());
                }
                if mt.max_em_force_or_torque > 1e-9 {
                    ui.label(
                        RichText::new(format!("F/T_em = {}", fmt2(mt.max_em_force_or_torque))).monospace().small(),
                    );
                }
            });
            ui.add_space(2.0);
        }

        if self.selected_channels.is_empty() {
            viewkit::empty_state(
                ui,
                ic::CHART,
                "No Channels Selected",
                "Switch to the Channels tab on the left and check signals to plot them live.",
            );
            return;
        }

        let t_now = self.frame.as_ref().map(|f| f.sim_time).unwrap_or(0.0);
        let t_lo = (t_now - self.window_s).max(0.0);
        let t_hi = t_lo + self.window_s;
        let (t_scale, x_unit) = time_axis_scale(self.window_s);
        let t_margin = 0.05 * self.window_s;
        let plot_w_px = (ui.available_width() * ui.ctx().pixels_per_point()).max(128.0);
        let t_min_filter = (!interactive_plots).then_some(t_lo - t_margin);

        if expanded && self.split_by_unit && multi_unit {
            let n_groups = unit_groups.len();
            let avail_h = ui.available_height();
            let each_h = ((avail_h - (n_groups as f32) * 26.0) / n_groups as f32).max(140.0);
            egui::ScrollArea::vertical().id_salt("rt_split_plots_scroll").show(ui, |ui| {
                for (gi, (unit_lbl, traces)) in unit_groups.iter().enumerate() {
                    let mut plot = viewkit::with_legend(
                        ui,
                        viewkit::plot(("rt_live_plot_grp", gi, unit_lbl.as_str())).height(each_h),
                    )
                    .allow_scroll(interactive_plots)
                    .allow_drag(interactive_plots)
                    .allow_zoom(interactive_plots);
                    if reset_now {
                        plot = plot.reset();
                    }
                    let resp = plot.show(ui, |pu| {
                        if !interactive_plots {
                            pu.set_plot_bounds_x((t_lo * t_scale)..=(t_hi * t_scale));
                        }
                        let mut hv = viewkit::Hover::begin(pu, None);
                        for &(trace_i, ch_idx) in traces {
                            let Some((comp, name, unit)) = init.channels.get(ch_idx) else { continue };
                            let label = if unit.is_empty() {
                                format!("{comp}: {name}")
                            } else {
                                format!("{comp}: {name} [{unit}]")
                            };
                            let pts = self
                                .history_cols
                                .get(&ch_idx)
                                .map(|col| {
                                    decimate_minmax_series(&self.history_time, col, t_min_filter, t_scale, plot_w_px)
                                })
                                .unwrap_or_default();
                            hv.line(pu, label, viewkit::pal_for(trace_i, dark), 1.8, LineStyle::Solid, unit, pts);
                        }
                        hv
                    });
                    resp.inner.paint(ui, &resp.transform, "t", x_unit);
                    let x_ax = (gi + 1 == n_groups).then_some(("time", x_unit));
                    let y_ax = (!unit_lbl.is_empty()).then_some((unit_lbl.as_str(), unit_lbl.as_str()));
                    viewkit::axis_chips(ui, &resp.response, &resp.transform, x_ax, y_ax);
                }
            });
        } else {
            let h = ui.available_height().max(120.0);
            let mut plot = viewkit::with_legend(ui, viewkit::plot("rt_live_plot").height(h))
                .allow_scroll(interactive_plots)
                .allow_drag(interactive_plots)
                .allow_zoom(interactive_plots);
            if reset_now {
                plot = plot.reset();
            }
            let resp = plot.show(ui, |pu| {
                if !interactive_plots {
                    pu.set_plot_bounds_x((t_lo * t_scale)..=(t_hi * t_scale));
                }
                let mut hv = viewkit::Hover::begin(pu, None);
                for (trace_i, &ch_idx) in self.selected_channels.iter().enumerate() {
                    let Some((comp, name, unit)) = init.channels.get(ch_idx) else { continue };
                    let label =
                        if unit.is_empty() { format!("{comp}: {name}") } else { format!("{comp}: {name} [{unit}]") };
                    let pts = self
                        .history_cols
                        .get(&ch_idx)
                        .map(|col| decimate_minmax_series(&self.history_time, col, t_min_filter, t_scale, plot_w_px))
                        .unwrap_or_default();
                    hv.line(pu, label, viewkit::pal_for(trace_i, dark), 1.8, LineStyle::Solid, unit, pts);
                }
                hv
            });
            resp.inner.paint(ui, &resp.transform, "t", x_unit);
            let single_u = unit_groups
                .first()
                .filter(|_| unit_groups.len() == 1 && !unit_groups[0].0.is_empty())
                .map(|(u, _)| (u.as_str(), u.as_str()));
            viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("time", x_unit)), single_u);
        }
    }

    fn center_viewport(&mut self, ui: &mut egui::Ui) {
        let (Some(init), Some(frame)) = (&self.init, &self.frame) else {
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.35);
                    ui.spinner();
                    ui.add_space(8.0);
                    ui.label(RichText::new("Initializing real-time physics engine…").weak());
                });
            });
            return;
        };

        // Compact 3D viewport toolbar
        let has_live_m3d = omp::mag::viz::has_mag3d_frames(&self.live_mag_3d);
        let has_live_mag_ov = super::mag3d::MagOverlay3d::has_data(self.live_mag.as_ref(), self.live_mag_3d.as_ref());
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.view3d.show_ground, "Ground");
            ui.checkbox(&mut self.view3d.show_names, "Labels");
            ui.checkbox(&mut self.view3d.show_axes, "Axes");
            ui.checkbox(&mut self.view3d.show_glyphs, "Glyphs");
            if has_live_m3d || has_live_mag_ov {
                ui.menu_button("Magnetics", |ui| {
                    self.mag3d_overlay.tree_with_3d(
                        ui,
                        self.live_mag.as_ref(),
                        self.live_mag_3d.as_ref(),
                        &mut self.view3d.mag3d,
                    );
                });
            }
            self.view3d.follow_menu(ui, "rt_follow", &init.visuals);
            if ui.small_button("Fit").clicked() {
                self.view3d.fitted = false;
            }
        });

        let vp_rect = ui.available_rect_before_wrap();
        let dark = ui.visuals().dark_mode;
        let ui_time = ui.input(|i| i.time);
        let cmap = self.view3d.cmap;
        let cm = move |t: f32| -> Color32 {
            match cmap {
                Some(c) => {
                    let x = c.eval(t as f64);
                    Color32::from_rgb(x[0], x[1], x[2])
                }
                None => super::view3d::colormap(t),
            }
        };
        let mag_out = if has_live_mag_ov {
            self.mag3d_overlay.frame(
                self.live_mag.as_ref(),
                self.live_mag_3d.as_ref(),
                0,
                &init.visuals,
                &frame.snap,
                &cm,
                dark,
                ui_time,
            )
        } else {
            Default::default()
        };
        let opts = DrawOpts {
            reference: self.reference_snap.as_ref(),
            animating: !self.paused,
            overlay: String::new(),
            hint: if init.vehicles.is_empty() {
                Some("drag: orbit · scroll: zoom · double-click: fit".into())
            } else {
                Some(String::new())
            },
            surfaces: mag_out.surfaces,
            meshes: mag_out.meshes,
            lines3d: mag_out.lines3d,
            polylines: mag_out.polylines,
            dots: mag_out.dots,
            arrows: mag_out.arrows,
            legend: mag_out.legend,
            bounds: mag_out.bounds,
            mag_3d: self.mag3d_overlay.enabled.then_some(self.live_mag_3d.as_ref()).flatten(),
            mag_3d_frame: 0,
            // volume of the traced presets; every new simulation frame is a new scene revision (the accumulation restarts)
            media: mag_out.media,
            ..Default::default()
        };
        let ev = self.view3d.show(ui, &init.visuals, &frame.snap, &opts);
        if (has_live_m3d || has_live_mag_ov)
            && let (Some(p), Some(pos)) = (ev.hover_point, ui.input(|i| i.pointer.hover_pos()))
            && vp_rect.contains(pos)
            && let Some(text) =
                self.mag3d_overlay.readout(self.live_mag.as_ref(), self.live_mag_3d.as_ref(), 0, p, ui_time)
        {
            super::viewkit::tip(&ui.painter().with_clip_rect(vp_rect), vp_rect, pos, &text, dark);
        }
        // Clicking the 3D viewport clears keyboard focus from side-panel widgets so driving keys
        // (WASD / Arrows / Space / X) always go straight to the vehicle.
        if ui.input(|i| i.pointer.primary_pressed())
            && ui.input(|i| i.pointer.interact_pos().is_some_and(|p| vp_rect.contains(p)))
        {
            if let Some(id) = ui.ctx().memory(|m| m.focused()) {
                ui.ctx().memory_mut(|m| m.surrender_focus(id));
            }
        }

        // Game-style vehicle HUD overlay painted over the 3D viewport
        if self.show_hud && !frame.vehicles.is_empty() {
            let vi = self.active_vehicle.min(frame.vehicles.len() - 1);
            let telem = &frame.vehicles[vi];
            let (drive_mode, peak_rpm) =
                self.veh_inputs.get(vi).map(|s| (s.drive_mode, s.peak_rpm)).unwrap_or((0, 0.0));
            paint_vehicle_hud(ui, vp_rect, telem, drive_mode, peak_rpm);
        } else if self.show_hud
            && let Some(mt) = &frame.mag_telemetry
        {
            paint_mag_hud(ui, vp_rect, mt, dark);
        }
    }
}

/// Decimates a monotonically-ordered `(time, value)` ring buffer into at most `2 * plot_width_px`
/// points by preserving the `(min, max)` extrema in each horizontal pixel column (in chronological order).
fn decimate_minmax_series(
    times: &VecDeque<f64>,
    vals: &VecDeque<f64>,
    t_min: Option<f64>,
    t_scale: f64,
    plot_width_px: f32,
) -> Vec<[f64; 2]> {
    let n = times.len().min(vals.len());
    if n == 0 {
        return Vec::new();
    }
    let start = match t_min {
        Some(lo) => {
            // Binary search over monotonically increasing `times` ring buffer.
            let (mut l, mut r) = (0usize, n);
            while l < r {
                let m = l + (r - l) / 2;
                if times[m] < lo {
                    l = m + 1;
                } else {
                    r = m;
                }
            }
            l
        }
        None => 0,
    };
    let vis = n.saturating_sub(start);
    if vis == 0 {
        return Vec::new();
    }
    let max_bins = (plot_width_px.ceil() as usize).clamp(64, 4096);
    if vis <= 2 * max_bins {
        let mut pts = Vec::with_capacity(vis);
        for i in start..n {
            let v = vals[i];
            if v.is_finite() {
                pts.push([times[i] * t_scale, v]);
            }
        }
        return pts;
    }

    let t0 = times[start];
    let t1 = times[n - 1];
    let span = t1 - t0;
    let mut out = Vec::with_capacity(2 * max_bins);
    if !(span.is_finite() && span > 0.0) {
        for i in start..n {
            let v = vals[i];
            if v.is_finite() {
                out.push([times[i] * t_scale, v]);
                if out.len() >= 2 * max_bins {
                    break;
                }
            }
        }
        return out;
    }

    let inv_span = (max_bins as f64) / span;
    let mut cur_bin = usize::MAX;
    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut has_any = false;

    let flush = |out: &mut Vec<[f64; 2]>, has_any: bool, min_idx: usize, min_v: f64, max_idx: usize, max_v: f64| {
        if !has_any {
            return;
        }
        if min_idx == max_idx {
            out.push([times[min_idx] * t_scale, min_v]);
        } else if min_idx < max_idx {
            out.push([times[min_idx] * t_scale, min_v]);
            out.push([times[max_idx] * t_scale, max_v]);
        } else {
            out.push([times[max_idx] * t_scale, max_v]);
            out.push([times[min_idx] * t_scale, min_v]);
        }
    };

    for i in start..n {
        let v = vals[i];
        if !v.is_finite() {
            continue;
        }
        let bin = (((times[i] - t0) * inv_span) as usize).min(max_bins - 1);
        if bin != cur_bin {
            flush(&mut out, has_any, min_idx, min_v, max_idx, max_v);
            cur_bin = bin;
            min_idx = i;
            max_idx = i;
            min_v = v;
            max_v = v;
            has_any = true;
        } else {
            if v < min_v {
                min_v = v;
                min_idx = i;
            }
            if v > max_v {
                max_v = v;
                max_idx = i;
            }
        }
    }
    flush(&mut out, has_any, min_idx, min_v, max_idx, max_v);
    out
}

fn send_vehicle_cmd(cmd: Option<&Sender<RtCmd>>, vehicle_index: usize, st: &mut VehicleInputState) {
    let cur = (st.manual, st.throttle, st.steering, st.braking);
    let changed = cur.0 != st.last_sent.0
        || (cur.1 - st.last_sent.1).abs() > 1e-4
        || (cur.2 - st.last_sent.2).abs() > 1e-4
        || (cur.3 - st.last_sent.3).abs() > 1e-4;
    if changed {
        st.last_sent = cur;
        if let Some(tx) = cmd {
            let _ = tx.send(RtCmd::SetVehicle {
                index: vehicle_index,
                manual: cur.0,
                throttle: cur.1,
                steering: cur.2,
                braking: cur.3,
            });
        }
    }
}

fn status_chip(ui: &mut egui::Ui, text: &str, color: Color32, dark: bool) {
    let fill = if dark { Color32::from_gray(32) } else { Color32::from_gray(236) };
    let stroke = if dark { Color32::from_gray(55) } else { Color32::from_gray(205) };
    egui::Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0, stroke))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).monospace().small().color(color));
        });
}

/// Formats a simulation speed multiplier or RTF compactly across picosecond-to-hour scales.
fn fmt_speed(sp: f64) -> String {
    if !sp.is_finite() || sp <= 0.0 {
        return "0×".into();
    }
    if (sp - 1.0).abs() < 1e-6 {
        "1×".into()
    } else if sp >= 1000.0 {
        if (sp / 1000.0 - (sp / 1000.0).round()).abs() < 1e-3 {
            format!("{}k×", (sp / 1000.0).round() as i64)
        } else {
            format!("{:.1}k×", sp / 1000.0)
        }
    } else if sp >= 10.0 {
        if (sp - sp.round()).abs() < 1e-3 { format!("{}×", sp.round() as i64) } else { format!("{sp:.1}×") }
    } else if sp >= 0.1 {
        if (sp - sp.round()).abs() < 1e-3 {
            format!("{}×", sp.round() as i64)
        } else {
            format!("{}×", format!("{sp:.2}").trim_end_matches('0').trim_end_matches('.'))
        }
    } else {
        format!("{sp:.1e}×")
    }
}

/// Formats a simulated time span (window duration, dt, or speed rate) with engineering time units.
fn fmt_span(secs: f64) -> String {
    let a = secs.abs();
    if a >= 7200.0 {
        fmt_compact_unit(secs / 3600.0, "h")
    } else if a >= 300.0 {
        fmt_compact_unit(secs / 60.0, "min")
    } else if a > 0.0 && a < 1e-9 {
        fmt_compact_unit(secs * 1e12, "ps")
    } else {
        viewkit::fmt_time(secs)
    }
}

fn fmt_compact_unit(v: f64, unit: &str) -> String {
    format!("{} {unit}", fmt2(v))
}

/// Formats the live simulation clock `t` at a resolution appropriate for `dt`.
fn fmt_sim_time(t: f64, dt: f64) -> String {
    if t >= 3600.0 {
        let h = (t / 3600.0).floor() as i64;
        let m = ((t % 3600.0) / 60.0).floor() as i64;
        format!("{h}h {m:02}m")
    } else if dt < 1e-4 && t.abs() < 1.0 {
        viewkit::fmt_time(t)
    } else if dt < 1e-3 {
        format!("{t:.3} s")
    } else {
        format!("{t:.2} s")
    }
}

/// Returns `(scale, x_axis_unit)` for rolling plots covering `window_s` simulated seconds.
fn time_axis_scale(window_s: f64) -> (f64, &'static str) {
    if window_s < 1e-6 {
        (1e9, "ns")
    } else if window_s < 1e-3 {
        (1e6, "µs")
    } else if window_s < 1.0 {
        (1e3, "ms")
    } else if window_s >= 7200.0 {
        (1.0 / 3600.0, "h")
    } else if window_s >= 300.0 {
        (1.0 / 60.0, "min")
    } else {
        (1.0, "s")
    }
}

/// Auto-selects up to 4 informative output channels when a real-time session becomes ready.
fn auto_select_channels(init: &RtInit) -> Vec<usize> {
    let mut picked = Vec::new();
    let is_noisy = |name: &str| {
        let low = name.to_lowercase();
        low.contains("wall time") || low.contains("violation") || low.contains("iterations")
    };
    let mut pick_matching = |needle: &str| {
        if picked.len() >= 4 {
            return;
        }
        if let Some(i) = init
            .channels
            .iter()
            .enumerate()
            .position(|(idx, (_, name, _))| !picked.contains(&idx) && name.to_lowercase() == needle)
        {
            picked.push(i);
        }
    };

    if !init.vehicles.is_empty() {
        for n in [
            "speed",
            "steering input",
            "engine speed",
            "lateral acceleration",
            "longitudinal acceleration",
            "throttle input",
        ] {
            pick_matching(n);
        }
    } else {
        let mut seen_comps: HashSet<&str> = HashSet::new();
        // 1. Prefer primary feedback channels of live-controllable components (e.g. Motor: speed, V1: voltage)
        for ctrl in &init.controls {
            if picked.len() >= 2 {
                break;
            }
            for kw in [
                "speed",
                "speed reference",
                "angle",
                "position",
                "torque",
                "force",
                "output",
                "setpoint",
                "measurement",
                "temperature",
                "pressure",
                "mass flow",
                "voltage",
                "current",
                "flux density",
                "flux",
                "power",
            ] {
                if let Some(idx) = init.channels.iter().enumerate().position(|(i, (comp, name, _))| {
                    !picked.contains(&i) && comp == &ctrl.comp_name && name.to_lowercase() == kw
                }) {
                    picked.push(idx);
                    seen_comps.insert(init.channels[idx].0.as_str());
                    break;
                }
            }
        }
        // 2. Prefer domain-informative channels across distinct components
        let distinct_kws: &[&str] = if init.has_3d {
            &["angular speed", "speed |v|", "speed", "omega", "angle", "torque", "force", "position"]
        } else {
            &[
                "voltage",
                "temperature",
                "pressure",
                "flux density",
                "current",
                "mass flow",
                "flux",
                "power",
                "heat",
                "output",
                "setpoint",
                "speed",
                "cop",
                "soc",
            ]
        };
        for kw in distinct_kws {
            for (idx, (comp, name, _)) in init.channels.iter().enumerate() {
                if picked.len() >= 4 {
                    break;
                }
                if !picked.contains(&idx)
                    && !seen_comps.contains(comp.as_str())
                    && !is_noisy(name)
                    && name.to_lowercase().contains(kw)
                {
                    picked.push(idx);
                    seen_comps.insert(comp.as_str());
                }
            }
        }
        // 3. Fallback across all components for any remaining primary channels
        let fallback_kws: &[&str] = if init.has_3d {
            &["angular speed", "speed", "omega", "velocity", "angle", "position", "torque", "force"]
        } else {
            &["voltage", "current", "temperature", "pressure", "mass flow", "flux", "power", "output", "speed"]
        };
        for kw in fallback_kws {
            for (idx, (_, name, _)) in init.channels.iter().enumerate() {
                if picked.len() >= 4 {
                    break;
                }
                if !picked.contains(&idx) && !is_noisy(name) && name.to_lowercase().contains(kw) {
                    picked.push(idx);
                }
            }
        }
    }

    for (idx, (_, name, _)) in init.channels.iter().enumerate() {
        if picked.len() >= 4 {
            break;
        }
        if !picked.contains(&idx) && !is_noisy(name) {
            picked.push(idx);
        }
    }
    picked
}

/// Paints a translucent game-style vehicle telemetry HUD onto the 3D viewport.
fn paint_vehicle_hud(ui: &egui::Ui, rect: Rect, t: &VehicleTelemetry, drive_mode: i32, peak_rpm: f64) {
    if rect.width() < 240.0 || rect.height() < 150.0 {
        return;
    }
    let dark = ui.visuals().dark_mode;
    let painter = ui.painter_at(rect);
    let bg = theme::scrim_fill(dark);
    let border = theme::popover_stroke(dark);
    let tc = ui.visuals().text_color();
    let weak = ui.visuals().weak_text_color();
    let bar_bg = if dark {
        Color32::from_rgba_unmultiplied(255, 255, 255, 28)
    } else {
        Color32::from_rgba_unmultiplied(0, 0, 0, 22)
    };

    let pad = 12.0;
    let compact = rect.width() < 420.0;

    // ---- Bottom-left: Speed, Gear, RPM bar, G-forces ----
    let card_w = (224.0_f32).min(rect.width() - 2.0 * pad);
    let card_h = 108.0;
    let bl = Rect::from_min_size(Pos2::new(rect.left() + pad, rect.bottom() - card_h - pad), Vec2::new(card_w, card_h));
    painter.rect_filled(bl, CornerRadius::same(theme::R_MD), bg);
    painter.rect_stroke(bl, CornerRadius::same(theme::R_MD), Stroke::new(1.0, border), StrokeKind::Inside);

    // Gear badge (placed first so speed + "km/h" never collide with it)
    let gear_str = match drive_mode {
        1 => "N".to_string(),
        2 => "R".to_string(),
        _ if t.gear < 0 => "R".to_string(),
        _ if t.gear == 0 => "D".to_string(),
        _ => format!("D{}", t.gear),
    };
    let gear_rect = Rect::from_min_size(Pos2::new(bl.right() - 46.0, bl.top() + 10.0), Vec2::new(34.0, 30.0));
    let gear_col = if drive_mode == 2 || t.gear < 0 {
        theme::warn(dark)
    } else if drive_mode == 1 {
        weak
    } else {
        theme::accent(dark)
    };
    painter.rect_filled(gear_rect, CornerRadius::same(theme::R_SM), gear_col.gamma_multiply(0.22));
    painter.rect_stroke(gear_rect, CornerRadius::same(theme::R_SM), Stroke::new(1.2, gear_col), StrokeKind::Inside);
    painter.text(gear_rect.center(), Align2::CENTER_CENTER, gear_str, FontId::monospace(15.0), gear_col);

    // Speed readout measured dynamically so >= 1000 km/h never collides with "km/h" or gear badge
    let kmh = t.speed_mps.abs() * 3.6;
    let spd_txt = if kmh >= 1000.0 { format!("{kmh:.0}") } else { format!("{kmh:.1}") };
    let spd_font = if kmh >= 1000.0 { FontId::monospace(21.0) } else { FontId::monospace(24.0) };
    let g_spd = painter.layout_no_wrap(spd_txt, spd_font, tc);
    let spd_pos = Pos2::new(bl.left() + 12.0, bl.top() + 9.0);
    let kmh_x = (spd_pos.x + g_spd.size().x + 5.0).min(gear_rect.left() - 36.0);
    painter.galley(spd_pos, g_spd, tc);
    painter.text(
        Pos2::new(kmh_x, bl.top() + 18.0),
        Align2::LEFT_TOP,
        "km/h",
        FontId::proportional(theme::FONT_MIN),
        weak,
    );
    painter.text(
        Pos2::new(bl.left() + 12.0, bl.top() + 38.0),
        Align2::LEFT_TOP,
        format!("{} m/s", fmt2(t.speed_mps)),
        FontId::monospace(theme::FONT_MIN),
        weak,
    );

    // Dynamic RPM redline derived from observed peak engine speed (adapts to diesel, petrol, or EV)
    let cur_rpm = t.engine_rpm.max(0.0);
    let max_obs = peak_rpm.max(cur_rpm);
    let rpm_redline = if max_obs > 100.0 { ((max_obs * 1.15) / 1000.0).ceil() * 1000.0 } else { 6000.0 }.max(3000.0);
    let rpm_frac = (cur_rpm / rpm_redline).clamp(0.0, 1.0) as f32;
    let rpm_bar = Rect::from_min_size(Pos2::new(bl.left() + 12.0, bl.top() + 56.0), Vec2::new(card_w - 24.0, 10.0));
    painter.rect_filled(rpm_bar, CornerRadius::same(3), bar_bg);
    let rpm_col = if rpm_frac > 0.85 {
        theme::error(dark)
    } else if rpm_frac > 0.65 {
        theme::warn(dark)
    } else {
        theme::accent(dark)
    };
    painter.rect_filled(
        Rect::from_min_size(rpm_bar.min, Vec2::new(rpm_bar.width() * rpm_frac, rpm_bar.height())),
        CornerRadius::same(3),
        rpm_col,
    );
    painter.text(
        Pos2::new(bl.left() + 12.0, bl.top() + 70.0),
        Align2::LEFT_TOP,
        format!("{cur_rpm:.0} rpm"),
        FontId::monospace(theme::FONT_MIN),
        tc,
    );
    painter.text(
        Pos2::new(bl.right() - 12.0, bl.top() + 70.0),
        Align2::RIGHT_TOP,
        format!("{}g / {}g", fmt2(t.a_long / 9.81), fmt2(t.a_lat / 9.81)),
        FontId::monospace(theme::FONT_MIN),
        weak,
    );
    painter.text(
        Pos2::new(bl.left() + 12.0, bl.top() + 87.0),
        Align2::LEFT_TOP,
        format!("{} N·m", fmt2(t.engine_torque)),
        FontId::monospace(theme::FONT_MIN),
        weak,
    );

    // ---- Pedals (Throttle / Brake) & Steering bar ----
    // Stack above the speed card when viewport is narrower than 420 px so the two cards never overlap.
    let br_w = 186.0;
    let br_h = 88.0;
    let br_opt = if compact {
        let stacked_top = bl.top() - br_h - 8.0;
        (stacked_top >= rect.top() + pad)
            .then(|| Rect::from_min_size(Pos2::new(bl.left(), stacked_top), Vec2::new(card_w, br_h)))
    } else {
        Some(Rect::from_min_size(
            Pos2::new(rect.right() - br_w - pad, rect.bottom() - br_h - pad),
            Vec2::new(br_w, br_h),
        ))
    };

    if let Some(br) = br_opt {
        painter.rect_filled(br, CornerRadius::same(theme::R_MD), bg);
        painter.rect_stroke(br, CornerRadius::same(theme::R_MD), Stroke::new(1.0, border), StrokeKind::Inside);

        let bar_h = 46.0;
        let bar_y = br.top() + 10.0;
        // Throttle vertical bar
        let thr_r = Rect::from_min_size(Pos2::new(br.left() + 16.0, bar_y), Vec2::new(16.0, bar_h));
        let thr_f = t.throttle.clamp(0.0, 1.0) as f32;
        painter.rect_filled(thr_r, CornerRadius::same(3), bar_bg);
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(thr_r.left(), thr_r.bottom() - bar_h * thr_f), thr_r.max),
            CornerRadius::same(3),
            theme::success(dark),
        );
        painter.text(
            Pos2::new(thr_r.center().x, thr_r.bottom() + 4.0),
            Align2::CENTER_TOP,
            "THR",
            FontId::monospace(theme::FONT_MIN),
            weak,
        );

        // Brake vertical bar
        let brk_r = Rect::from_min_size(Pos2::new(br.left() + 46.0, bar_y), Vec2::new(16.0, bar_h));
        let brk_f = t.braking.clamp(0.0, 1.0) as f32;
        painter.rect_filled(brk_r, CornerRadius::same(3), bar_bg);
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(brk_r.left(), brk_r.bottom() - bar_h * brk_f), brk_r.max),
            CornerRadius::same(3),
            theme::error(dark),
        );
        painter.text(
            Pos2::new(brk_r.center().x, brk_r.bottom() + 4.0),
            Align2::CENTER_TOP,
            "BRK",
            FontId::monospace(theme::FONT_MIN),
            weak,
        );

        // Steering horizontal bar (+1 = left, -1 = right)
        let st_left = br.left() + 76.0;
        let st_w = (br.right() - 12.0 - st_left).max(60.0);
        let st_r = Rect::from_min_size(Pos2::new(st_left, bar_y + 18.0), Vec2::new(st_w, 10.0));
        painter.rect_filled(st_r, CornerRadius::same(3), bar_bg);
        let mid_x = st_r.center().x;
        let st_val = t.steering.clamp(-1.0, 1.0) as f32;
        let ind_x = mid_x - st_val * (st_r.width() * 0.5);
        let fill_r =
            Rect::from_min_max(Pos2::new(mid_x.min(ind_x), st_r.top()), Pos2::new(mid_x.max(ind_x), st_r.bottom()));
        painter.rect_filled(fill_r, CornerRadius::same(2), theme::accent(dark));
        painter.line_segment(
            [Pos2::new(mid_x, st_r.top() - 2.0), Pos2::new(mid_x, st_r.bottom() + 2.0)],
            Stroke::new(1.2, weak),
        );
        painter.text(
            Pos2::new(st_r.left(), st_r.top() - 3.0),
            Align2::LEFT_BOTTOM,
            "L",
            FontId::monospace(theme::FONT_MIN),
            weak,
        );
        painter.text(
            Pos2::new(st_r.right(), st_r.top() - 3.0),
            Align2::RIGHT_BOTTOM,
            "R",
            FontId::monospace(theme::FONT_MIN),
            weak,
        );
        painter.text(
            Pos2::new(mid_x, st_r.bottom() + 5.0),
            Align2::CENTER_TOP,
            format!("STEER {:+.2}", t.steering),
            FontId::monospace(theme::FONT_MIN),
            weak,
        );

        // ---- Bottom-center: compact keybind legend pill ----
        if !compact && rect.width() >= 660.0 {
            let legend = "WASD / Arrows: Drive  •  Space: Brake  •  X: Release  •  P: Pause  •  R: Reset";
            let g = painter.layout_no_wrap(legend.to_string(), FontId::proportional(theme::FONT_MIN), weak);
            let pill = Rect::from_center_size(
                Pos2::new(rect.center().x, rect.bottom() - pad - 12.0),
                g.size() + Vec2::new(18.0, 8.0),
            );
            if pill.left() > bl.right() + 8.0 && pill.right() < br.left() - 8.0 {
                painter.rect_filled(pill, CornerRadius::same(10), bg);
                painter.rect_stroke(pill, CornerRadius::same(10), Stroke::new(1.0, border), StrokeKind::Inside);
                painter.galley(pill.center() - g.size() * 0.5, g, weak);
            }
        }
    }
}

fn paint_mag_hud(ui: &egui::Ui, rect: Rect, mt: &omp::realtime::RtMagTelemetry, dark: bool) {
    if rect.width() < 260.0 || rect.height() < 160.0 {
        return;
    }
    let painter = ui.painter().with_clip_rect(rect);
    let bg = theme::scrim_fill(dark);
    let border = theme::popover_stroke(dark);
    let text = ui.visuals().text_color();
    let weak = ui.visuals().weak_text_color();
    let accent = theme::accent(dark);

    let p_loss = mt.core_loss_w + mt.eddy_loss_w + mt.copper_loss_w;
    let mut lines: Vec<(&str, String)> =
        vec![("Peak |B|", fmt_unit(mt.peak_b_t, "T")), ("Energy W_m", fmt_unit(mt.stored_energy_j, "J"))];
    if p_loss > 1e-9 {
        lines.push(("Losses", fmt_unit(p_loss, "W")));
    }
    if mt.max_em_force_or_torque > 1e-9 {
        lines.push(("EM Force/Torque", fmt2(mt.max_em_force_or_torque)));
    }
    let pad = 12.0;
    let w = 196.0;
    let h = 26.0 + lines.len() as f32 * 17.0 + 6.0;
    let box_r = Rect::from_min_size(Pos2::new(rect.left() + pad, rect.bottom() - pad - h), Vec2::new(w, h));
    painter.rect_filled(box_r, CornerRadius::same(theme::R_MD), bg);
    painter.rect_stroke(box_r, CornerRadius::same(theme::R_MD), Stroke::new(1.0, border), StrokeKind::Inside);
    painter.text(
        Pos2::new(box_r.left() + 10.0, box_r.top() + 7.0),
        Align2::LEFT_TOP,
        "MAGNETICS LIVE",
        FontId::proportional(theme::FONT_MIN),
        accent,
    );
    for (i, (k, v)) in lines.iter().enumerate() {
        let y = box_r.top() + 25.0 + i as f32 * 17.0;
        painter.text(
            Pos2::new(box_r.left() + 10.0, y),
            Align2::LEFT_TOP,
            *k,
            FontId::proportional(theme::FONT_MIN),
            weak,
        );
        painter.text(Pos2::new(box_r.right() - 10.0, y), Align2::RIGHT_TOP, v, FontId::monospace(11.5), text);
    }
}
