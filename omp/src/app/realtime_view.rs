//! Real-time interactive physics simulation workspace: live 3D viewport with game-style vehicle
//! HUD, keyboard & slider vehicle / joint / motor / actuator controls, complexity & slowdown
//! banners, and a rolling dynamic live-plot drawer.

use super::detach;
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
use std::time::{Duration, Instant};

/// Action bubbled up from [`RealtimeView::show`] to the parent app.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RtUiAction {
    None,
    LaunchRequested,
    StopRequested { save: bool },
    SaveResults,
    SwitchToTransient,
    BackToModel,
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
    pending_pause: Option<(bool, Instant)>,
    pub speed: f64,
    pub recording: bool,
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
    /// Observed peak absolute value per channel index for stable fixed-decimal readout formatting.
    channel_peak: Vec<f64>,
    window_s: f64,
    default_window_s: f64,
    split_by_unit: bool,
    show_controls: bool,
    show_plots: bool,
    show_hud: bool,
    gamepad_enabled: bool,
    show_sensors: bool,
    show_forces: bool,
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
    /// Smoothed / rate-limited HUD readouts so RTF and FPS stay calm and readable during playback.
    hud_rtf: f64,
    hud_fps: f64,
    hud_updated_at: Option<Instant>,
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
            pending_pause: None,
            speed: 1.0,
            recording: true,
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
            channel_peak: Vec::new(),
            window_s: 10.0,
            default_window_s: 10.0,
            split_by_unit: true,
            show_controls: true,
            show_plots: true,
            show_hud: true,
            gamepad_enabled: false,
            show_sensors: false,
            show_forces: false,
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
            hud_rtf: 0.0,
            hud_fps: 0.0,
            hud_updated_at: None,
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

    pub fn has_magnetic_overlay(&self) -> bool {
        self.live_mag.is_some() || self.live_mag_3d.is_some()
    }

    /// Whether a ribbon Live toggle is on, by the key passed to `apply_live_toggle`.
    pub fn option_on(&self, key: &str) -> bool {
        match key {
            "controls" => self.show_controls,
            "gamepad" => false,
            "driver" => self.veh_inputs.get(self.active_vehicle).is_some_and(|st| !st.manual),
            "plots" => self.show_plots,
            "chase" => self.view3d.follow,
            "sensors" => self.show_sensors,
            "forces" => self.show_forces,
            _ => false,
        }
    }

    fn clear_history(&mut self) {
        self.history_time.clear();
        self.history_cols.clear();
        self.channel_peak.clear();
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
        self.pending_pause = None;
        self.speed = 1.0;
        self.recording = true;
        self.fast_profile = true;
        self.last_sent_mask = None;
        self.last_sent_watched = None;
        self.window_s = 10.0;
        self.default_window_s = 10.0;
        self.split_by_unit = true;
        self.show_controls = true;
        self.gamepad_enabled = false;
        self.show_sensors = false;
        self.show_forces = false;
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
        self.pending_pause = None;
        if let Some(h) = &self.handle {
            let _ = h.cmd.send(RtCmd::Stop { save_to_results: false });
            h.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Toggles pause state immediately in the UI, guards against stale in-flight worker frames,
    /// and dispatches `RtCmd::SetPaused` to the worker.
    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        self.pending_pause = Some((self.paused, Instant::now()));
        self.send_cmd(RtCmd::SetPaused(self.paused));
    }

    /// Resets the live simulation to `t = 0`, clears rolling plot history, and resets vehicle and control inputs.
    pub fn trigger_reset(&mut self) {
        self.send_cmd(RtCmd::Reset);
        self.clear_history();
        for st in &mut self.veh_inputs {
            st.drive_mode = 0;
            st.throttle = 0.0;
            st.steering = 0.0;
            st.braking = 0.0;
            st.kb_throttle = false;
            st.kb_brake = false;
            st.kb_steer = false;
        }
        let controls = self.init.as_ref().map(|i| i.controls.as_slice()).unwrap_or(&[]);
        for (cst, c) in self.ctrl_inputs.iter_mut().zip(controls.iter()) {
            cst.manual = false;
            cst.value = c.initial;
        }
    }

    /// Toggles live frame and channel recording for post-run transfer into Results.
    pub fn toggle_recording(&mut self) {
        self.recording = !self.recording;
        self.send_cmd(RtCmd::SetRecording(self.recording));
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
            contacts: self.show_forces,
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
        if let Some((want, at)) = self.pending_pause {
            if frame.paused == want || at.elapsed() > Duration::from_millis(600) {
                self.pending_pause = None;
                self.paused = frame.paused;
            }
        } else {
            self.paused = frame.paused;
        }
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
        // Track observed peak absolute value per channel for stable live readout formatting.
        if self.channel_peak.len() < frame.sample.len() {
            self.channel_peak.resize(frame.sample.len(), 0.0);
        }
        for (i, &v) in frame.sample.iter().enumerate() {
            if v.is_finite() {
                self.channel_peak[i] = self.channel_peak[i].max(v.abs());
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
            self.pending_pause = None;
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

    /// Live streaming and HIL setup dialog: protocol presets, endpoints, prefix, human-readable format,
    /// copyable URI, rate, and live streaming status.
    fn stream_window(&mut self, ctx: &egui::Context) {
        if !self.stream_open {
            return;
        }
        let mut open = true;
        let mut start = false;
        let mut stop = false;
        let streaming = self.tap.is_some();
        let running = self.is_running();
        let dark = ctx.global_style().visuals.dark_mode;
        let fmt_label = |code: &str| -> &'static str {
            match code {
                "bin" => "Binary (compact frames)",
                "cdr" => "CDR (ROS 2 / DDS)",
                _ => "JSON (UTF-8 text)",
            }
        };
        let mut close_clicked = false;
        detach::styled_window(ctx, "rt_stream_setup", "Live streaming and HIL setup", [460.0, 420.0], &mut open, |ui| {
            ui.spacing_mut().interact_size.y = theme::ctl_h();
            ui.label(
                RichText::new("Publish live channels and receive external HIL or controller inputs over the omp-stream protocol.")
                    .size(theme::FONT_MIN)
                    .color(theme::ink_muted(dark)),
            );
            ui.add_space(theme::SP_SM);

            if let Some(t) = &self.tap {
                viewkit::status_banner(
                    ui,
                    viewkit::Severity::Success,
                    &format!(
                        "Streaming on {} · {} frames sent · {} inputs received · {} dropped",
                        t.name(),
                        t.frames(),
                        self.stream_inputs,
                        t.dropped()
                    ),
                );
                ui.add_space(theme::SP_XS);
            } else if let Some(e) = &self.stream_error {
                viewkit::status_banner(ui, viewkit::Severity::Error, e);
                ui.add_space(theme::SP_XS);
            } else if !running {
                viewkit::status_banner(
                    ui,
                    viewkit::Severity::Info,
                    "Start or relaunch the live session to begin streaming.",
                );
                ui.add_space(theme::SP_XS);
            }

            ui.add_enabled_ui(!streaming, |ui| {
                viewkit::section_header(ui, "Endpoints", None);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Presets:").size(theme::FONT_MIN).color(theme::ink_muted(dark)));
                    if ui
                        .small_button("WebSocket server")
                        .on_hover_text("Listen for local WebSocket clients on TCP 8765")
                        .clicked()
                    {
                        self.stream_endpoints = "ws-listen://127.0.0.1:8765".into();
                        self.stream_copied = false;
                    }
                    if ui
                        .small_button("MQTT broker")
                        .on_hover_text("Publish and subscribe through a local MQTT broker on TCP 1883")
                        .clicked()
                    {
                        self.stream_endpoints = "mqtt://127.0.0.1:1883".into();
                        self.stream_copied = false;
                    }
                    if ui
                        .small_button("UDP socket")
                        .on_hover_text("Low-latency UDP datagrams to localhost:9000")
                        .clicked()
                    {
                        self.stream_endpoints = "udp://127.0.0.1:9000".into();
                        self.stream_copied = false;
                    }
                });
                ui.add_space(theme::SP_XS);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Endpoint URIs (one per line)").color(theme::ink_secondary(dark)));
                    let copy_ic = if self.stream_copied { ic::COPY_CHECK } else { ic::COPY };
                    let copy_lbl = if self.stream_copied { "Copied URI" } else { "Copy URI" };
                    if ui
                        .add(icons::button(copy_ic, copy_lbl))
                        .on_hover_text("Copy active endpoint URIs to clipboard")
                        .clicked()
                    {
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
                ui.add_space(theme::SP_SM);
                viewkit::section_header(ui, "Protocol settings", None);
                egui::Grid::new("rt_stream_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                    ui.label(RichText::new("Topic prefix").color(theme::ink_secondary(dark)));
                    ui.add(egui::TextEdit::singleline(&mut self.stream_prefix).desired_width(170.0));
                    ui.end_row();
                    ui.label(RichText::new("Wire format").color(theme::ink_secondary(dark)));
                    egui::ComboBox::from_id_salt("rt_stream_format")
                        .width(196.0)
                        .selected_text(fmt_label(&self.stream_format))
                        .show_ui(ui, |ui| {
                            for f in ["json", "bin", "cdr"] {
                                ui.selectable_value(&mut self.stream_format, f.to_string(), fmt_label(f));
                            }
                        });
                    ui.end_row();
                    ui.label(RichText::new("Publish rate").color(theme::ink_secondary(dark)));
                    numfield::bounded_drag(ui, &mut self.stream_rate, 0.1, 1000.0, |dv| dv.speed(1.0).suffix(" Hz"));
                    ui.end_row();
                });
            });

            ui.add_space(theme::SP_MD);
            let sep = ui.available_rect_before_wrap();
            ui.painter().hline(sep.x_range(), sep.top(), Stroke::new(1.0, theme::border_subtle(dark)));
            ui.add_space(theme::SP_SM);
            ui.horizontal(|ui| {
                if streaming {
                    let bg = theme::solid_error_bg(dark);
                    let ink = theme::on_solid(bg);
                    if ui
                        .add(
                            egui::Button::new((
                                icons::atom_colored(ic::STOP, 14.0, ink),
                                theme::semibold("Stop streaming").color(ink),
                            ))
                            .fill(bg)
                            .corner_radius(theme::r_sm()),
                        )
                        .clicked()
                    {
                        stop = true;
                    }
                } else {
                    let bg = theme::solid_accent_bg(dark);
                    let ink = theme::on_solid(bg);
                    if ui
                        .add_enabled(
                            running,
                            egui::Button::new((
                                icons::atom_colored(ic::PLAY, 14.0, ink),
                                theme::semibold("Start streaming").color(ink),
                            ))
                            .fill(bg)
                            .corner_radius(theme::r_sm()),
                        )
                        .on_disabled_hover_text("Start a live session first")
                        .clicked()
                    {
                        start = true;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Close").clicked() {
                        close_clicked = true;
                    }
                });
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
        // Sync initial recording preference with the worker immediately.
        self.send_cmd(RtCmd::SetRecording(self.recording));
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
            self.left_tab = if init.vehicles.is_empty() && init.controls.is_empty() {
                RtLeftTab::Channels
            } else {
                RtLeftTab::Controls
            };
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

    fn apply_live_toggle(&mut self, opt: &str) {
        match opt {
            "controls" => {
                self.show_controls = !self.show_controls;
            }
            "gamepad" => {
                // Gamepad input is not yet wired to a hardware backend; keep disabled.
                self.gamepad_enabled = false;
            }
            "driver" => {
                if let Some(init) = &self.init
                    && !init.vehicles.is_empty()
                {
                    let vi = self.active_vehicle.min(init.vehicles.len() - 1);
                    let v_idx = init.vehicles[vi].index;
                    let cmd_tx = self.handle.as_ref().map(|h| &h.cmd);
                    if let Some(st) = self.veh_inputs.get_mut(vi) {
                        st.manual = !st.manual;
                        send_vehicle_cmd(cmd_tx, v_idx, st);
                    }
                }
            }
            "plots" => {
                self.show_plots = !self.show_plots;
            }
            "chase" => {
                self.view3d.follow = !self.view3d.follow;
                if self.view3d.follow
                    && self.view3d.track.is_none()
                    && let Some(init) = &self.init
                    && !init.vehicles.is_empty()
                {
                    let vi = self.active_vehicle.min(init.vehicles.len() - 1);
                    self.view3d.track = Some(init.vehicles[vi].comp_id);
                }
            }
            "sensors" => {
                self.show_sensors = !self.show_sensors;
                if self.live_mag.is_some() || self.live_mag_3d.is_some() {
                    self.mag3d_overlay.enabled = self.show_sensors;
                }
            }
            "forces" => {
                self.show_forces = !self.show_forces;
            }
            _ => {}
        }
    }

    /// Renders the real-time interactive workspace.
    pub fn show(&mut self, ui: &mut egui::Ui, modal_open: bool, is_static: bool, model_empty: bool) -> RtUiAction {
        let mut action = RtUiAction::None;

        if let Some(opt) = ui.ctx().data_mut(|m| m.remove_temp::<String>(egui::Id::unique("omp_live_toggle"))) {
            self.apply_live_toggle(&opt);
        }

        if !self.is_running() && self.init.is_none() {
            let dark = ui.visuals().dark_mode;
            let ctx = ui.ctx().clone();
            self.stream_window(&ctx);
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(16)))
                .show(ui, |ui| {
                    let avail = ui.available_size();
                    let card_w = 480.0_f32.min(avail.x.max(260.0));
                    let top_sp = ((avail.y - 300.0) * 0.40).max(24.0);
                    ui.add_space(top_sp);
                    ui.horizontal(|ui| {
                        let side_sp = ((ui.available_width() - card_w) * 0.5).max(0.0);
                        ui.add_space(side_sp);
                        ui.allocate_ui_with_layout(
                            Vec2::new(card_w, 0.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                viewkit::card(ui, "", None, |ui| {
                                    if model_empty {
                                        if viewkit::empty_state_cta(
                                            ui,
                                            ic::PLAY,
                                            "Add components before launching Live",
                                            "This model has no components yet. Return to the Model map to add physics components, then launch a live simulation.",
                                            Some("Back to Model"),
                                        ) {
                                            action = RtUiAction::BackToModel;
                                        }
                                    } else if is_static {
                                        if viewkit::empty_state_cta(
                                            ui,
                                            ic::PLAY,
                                            "Live requires a Transient study",
                                            "The active study is Static. Live interactive simulation steps forward in time; switch the study kind to Transient to launch.",
                                            Some("Switch to Transient"),
                                        ) {
                                            action = RtUiAction::SwitchToTransient;
                                        }
                                    } else if viewkit::empty_state_cta(
                                        ui,
                                        ic::PLAY,
                                        "Live interactive simulation",
                                        "Drive vehicles, adjust actuators, and inspect real-time 3D physics and telemetry plots.",
                                        Some("Launch live simulation"),
                                    ) {
                                        action = RtUiAction::LaunchRequested;
                                    }
                                    ui.add_space(theme::SP_SM);
                                    ui.horizontal(|ui| {
                                        let stream_btn = egui::Button::selectable(
                                            self.stream_open || self.tap.is_some(),
                                            (
                                                icons::atom_sized(ic::LINK, 14.0),
                                                RichText::new("Stream… (HIL)").size(theme::body_size() - 0.5),
                                            ),
                                        )
                                        .corner_radius(theme::r_sm());
                                        if ui
                                            .add(stream_btn)
                                            .on_hover_text("Configure WebSocket, MQTT, or UDP telemetry and external HIL inputs before launching")
                                            .clicked()
                                        {
                                            self.stream_open = !self.stream_open;
                                        }
                                    });
                                    if let Some(err) = &self.error {
                                        ui.add_space(theme::SP_MD);
                                        viewkit::status_banner(
                                            ui,
                                            viewkit::Severity::Error,
                                            &format!("Last session error: {err}"),
                                        );
                                    }
                                    ui.add_space(theme::SP_SM);
                                });
                            },
                        );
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

        let dark = ui.visuals().dark_mode;
        let has_3d = self.init.as_ref().is_none_or(|i| i.has_3d);
        let pad = theme::pad().round() as i8;

        let ctx = ui.ctx().clone();
        self.stream_window(&ctx);

        // 1. Top Live telemetry & pace strip + Complexity / Slowdown banner
        egui::Panel::top("rt_toolbar")
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(theme::panel_alt_fill(dark)))
            .show(ui, |ui| {
                let full = ui.max_rect();
                egui::Frame::new().inner_margin(egui::Margin::symmetric(10, 5)).show(ui, |ui| {
                    action = self.top_bar(ui);
                    self.warning_banner(ui);
                });
                ui.painter().hline(full.x_range(), full.bottom() - 0.5, Stroke::new(1.0, theme::border_subtle(dark)));
            });

        // 2. Left Interactive Controls & Channels Drawer
        if self.show_controls {
            egui::Panel::left("rt_controls")
                .default_size(if has_3d { 284.0 } else { 316.0 })
                .min_size(224.0)
                .max_size(440.0)
                .resizable(true)
                .show_separator_line(false)
                .frame(egui::Frame::new().fill(theme::panel_fill(dark)))
                .show(ui, |ui| {
                    let full = ui.max_rect();
                    egui::Frame::new().inner_margin(egui::Margin::same(pad)).show(ui, |ui| {
                        self.left_panel(ui);
                    });
                    ui.painter().vline(
                        full.right() - 0.5,
                        full.y_range(),
                        Stroke::new(1.0, theme::border_default(dark)),
                    );
                });
        }

        if has_3d {
            // 3. Bottom Dynamic Live Plots Drawer (resizable / collapsible)
            if self.show_plots {
                egui::Panel::bottom("rt_plots")
                    .default_size(228.0)
                    .min_size(136.0)
                    .resizable(true)
                    .show_separator_line(false)
                    .frame(egui::Frame::new().fill(theme::panel_fill(dark)))
                    .show(ui, |ui| {
                        let full = ui.max_rect();
                        ui.painter().hline(
                            full.x_range(),
                            full.top() + 0.5,
                            Stroke::new(1.0, theme::border_default(dark)),
                        );
                        egui::Frame::new().inner_margin(egui::Margin::same(pad)).show(ui, |ui| {
                            self.live_outputs_panel(ui, false);
                        });
                    });
            }

            // 4. Center 3D Viewport + HUD Overlays
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::ZERO))
                .show(ui, |ui| {
                    self.center_viewport(ui);
                });
        } else {
            // Non-mechanical model: status banner and expanded live telemetry plots.
            egui::CentralPanel::default()
                .frame(egui::Frame::new().fill(theme::page_fill(dark)).inner_margin(egui::Margin::same(pad)))
                .show(ui, |ui| {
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

        let has_vehicles = self.init.as_ref().is_some_and(|i| !i.vehicles.is_empty());
        let space_pause = !has_vehicles
            && no_mod
            && !egui::Popup::is_any_open(ctx)
            && ctx.memory(|m| m.focused().is_none())
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Space));

        if reset_pressed {
            self.trigger_reset();
        }
        if pause_pressed || space_pause {
            self.toggle_pause();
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
        let ctl_h = theme::ctl_h();
        let has_3d = self.init.as_ref().is_none_or(|i| i.has_3d);
        let base_speed = self.init.as_ref().map(|i| i.default_speed).unwrap_or(1.0);
        let speed_presets: [f64; 4] = if (base_speed - 1.0).abs() < 1e-9 {
            [0.25, 0.5, 1.0, 2.0]
        } else {
            [0.25 * base_speed, 0.5 * base_speed, base_speed, 2.0 * base_speed]
        };

        let mut toggle_pause_clicked = false;
        let mut toggle_rec_clicked = false;
        let mut set_speed_cmd: Option<f64> = None;
        let mut set_fast_cmd: Option<bool> = None;

        ui.spacing_mut().interact_size.y = ctl_h;
        ui.spacing_mut().item_spacing.x = 6.0;

        let wide = ui.available_width() >= 860.0;
        let rec_on = self.recording;
        let last_frame_count = self.last_result.as_ref().map(|r| r.sample_count()).unwrap_or(0);
        let draw_left = |ui: &mut egui::Ui,
                         speed: &mut f64,
                         fast_profile: &mut bool,
                         stream_open: &mut bool,
                         tap_active: bool,
                         has_last_result: bool,
                         action: &mut RtUiAction,
                         set_speed_cmd: &mut Option<f64>,
                         set_fast_cmd: &mut Option<bool>,
                         toggle_rec_clicked: &mut bool| {
            if running {
                ui.label(RichText::new("Pace").size(theme::FONT_MIN).color(theme::ink_muted(dark)));
                for sp in speed_presets {
                    let sel = (*speed - sp).abs() <= sp.abs() * 1e-3;
                    let txt = fmt_speed(sp);
                    let tip = format!("Target simulation pace: {} per real second", fmt_span(sp));
                    let btn = egui::Button::selectable(sel, RichText::new(txt).monospace().size(theme::FONT_MIN))
                        .corner_radius(theme::r_sm())
                        .min_size(Vec2::new(36.0, ctl_h));
                    if ui.add(btn).on_hover_text(tip).clicked() {
                        *speed = sp;
                        *set_speed_cmd = Some(sp);
                    }
                }

                ui.separator();

                let fast_btn = egui::Button::selectable(
                    *fast_profile,
                    (icons::atom_sized(ic::SLIDERS, 14.0), RichText::new("Fast RT").size(theme::body_size() - 0.5)),
                )
                .corner_radius(theme::r_sm())
                .min_size(Vec2::new(0.0, ctl_h));
                if ui
                    .add(fast_btn)
                    .on_hover_text("Real-time fast solver profile (caps VI iterations for responsive 60 Hz stepping)")
                    .clicked()
                {
                    *fast_profile = !*fast_profile;
                    *set_fast_cmd = Some(*fast_profile);
                }

                let stream_btn = egui::Button::selectable(
                    *stream_open || tap_active,
                    (icons::atom_sized(ic::LINK, 14.0), RichText::new("Stream…").size(theme::body_size() - 0.5)),
                )
                .corner_radius(theme::r_sm())
                .min_size(Vec2::new(0.0, ctl_h));
                if ui
                    .add(stream_btn)
                    .on_hover_text("Stream live channels over WebSocket, MQTT, or UDP and receive external HIL inputs")
                    .clicked()
                {
                    *stream_open = !*stream_open;
                }

                ui.separator();

                let rec_col = if rec_on { theme::error(dark) } else { theme::ink_muted(dark) };
                let rec_lbl = if rec_on { "● REC" } else { "○ Rec off" };
                let rec_btn = egui::Button::selectable(
                    rec_on,
                    RichText::new(rec_lbl).monospace().size(theme::FONT_MIN).color(rec_col),
                )
                .corner_radius(theme::r_sm())
                .min_size(Vec2::new(0.0, ctl_h));
                if ui
                    .add(rec_btn)
                    .on_hover_text(if rec_on {
                        "Recording live channels and frames for Results (click to stop recording)"
                    } else {
                        "Recording is off — Stop will not buffer results unless you choose 'Stop & save results' (click to record)"
                    })
                    .clicked()
                {
                    *toggle_rec_clicked = true;
                }

                let err_bg = theme::solid_error_bg(dark);
                let err_ink = theme::on_solid(err_bg);
                let stop_tip = if rec_on {
                    "Stop real-time simulation (recorded results stay available to save afterward)"
                } else {
                    "Stop real-time simulation (recording is off; use 'Stop & save results' to keep the final snapshot)"
                };
                if ui
                    .add(
                        egui::Button::new((
                            icons::atom_colored(ic::STOP, 14.0, err_ink),
                            theme::semibold("Stop").size(theme::body_size() - 0.5).color(err_ink),
                        ))
                        .fill(err_bg)
                        .corner_radius(theme::r_sm())
                        .min_size(Vec2::new(0.0, ctl_h)),
                    )
                    .on_hover_text(stop_tip)
                    .clicked()
                {
                    *action = RtUiAction::StopRequested { save: false };
                }

                let save_tip = if !rec_on {
                    "Stop and save a single-frame final snapshot (enable REC to capture full time history)"
                } else if has_3d {
                    "Stop and transfer recorded time series and 3D animation frames into Results"
                } else {
                    "Stop and transfer recorded time-series channels into Results"
                };
                let ok_bg = theme::solid_success_bg(dark);
                let ok_ink = theme::on_solid(ok_bg);
                if ui
                    .add(
                        egui::Button::new((
                            icons::atom_colored(ic::SAVE, 14.0, ok_ink),
                            theme::semibold("Stop & save results").size(theme::body_size() - 0.5).color(ok_ink),
                        ))
                        .fill(ok_bg)
                        .corner_radius(theme::r_sm())
                        .min_size(Vec2::new(0.0, ctl_h)),
                    )
                    .on_hover_text(save_tip)
                    .clicked()
                {
                    *action = RtUiAction::StopRequested { save: true };
                }
            } else {
                let acc_bg = theme::solid_accent_bg(dark);
                let acc_ink = theme::on_solid(acc_bg);
                if ui
                    .add(
                        egui::Button::new((
                            icons::atom_colored(ic::PLAY, 14.0, acc_ink),
                            theme::semibold("Relaunch live").size(theme::body_size() - 0.5).color(acc_ink),
                        ))
                        .fill(acc_bg)
                        .corner_radius(theme::r_sm())
                        .min_size(Vec2::new(0.0, ctl_h)),
                    )
                    .clicked()
                {
                    *action = RtUiAction::LaunchRequested;
                }
                let save_tip = if last_frame_count <= 1 {
                    "Warning: only 1 snapshot was captured (recording was off or stopped immediately). Time-history plots will show a single point."
                } else if has_3d {
                    "Transfer the stopped live recording (time series and 3D frames) into Results"
                } else {
                    "Transfer the stopped live recording (time-series channels) into Results"
                };
                let save_lbl = if last_frame_count <= 1 { "Save snapshot (1 frame)" } else { "Save results" };
                let ok_bg = if last_frame_count <= 1 {
                    theme::warn(dark)
                } else {
                    theme::solid_success_bg(dark)
                };
                let ok_ink = theme::on_solid(ok_bg);
                if has_last_result
                    && ui
                        .add(
                            egui::Button::new((
                                icons::atom_colored(ic::SAVE, 14.0, ok_ink),
                                theme::semibold(save_lbl).size(theme::body_size() - 0.5).color(ok_ink),
                            ))
                            .fill(ok_bg)
                            .corner_radius(theme::r_sm())
                            .min_size(Vec2::new(0.0, ctl_h)),
                        )
                        .on_hover_text(save_tip)
                        .clicked()
                {
                    *action = RtUiAction::SaveResults;
                }
            }
        };

        let dt_hint = self.init.as_ref().map(|i| i.dt).unwrap_or(1e-3);
        if let Some(fr) = &self.frame {
            let now = Instant::now();
            let due = self.hud_updated_at.is_none_or(|t0| now.duration_since(t0) >= Duration::from_millis(200));
            if due || self.paused {
                self.hud_rtf = fr.rtf;
                self.hud_fps = fr.fps;
                self.hud_updated_at = Some(now);
            }
        }
        let disp_rtf = self.hud_rtf;
        let disp_fps = self.hud_fps;
        let meta_tip = match (&self.frame, &self.init) {
            (Some(fr), Some(init)) if init.has_3d => format!(
                "Step wall time: {:.1} ms · {} bodies · {} DOFs",
                fr.step_ms,
                init.body_count,
                init.dof_count
            ),
            (Some(fr), Some(init)) => {
                let dom_lbl = if init.domains.is_empty() { "Non-mechanical".to_string() } else { init.domains.join(" · ") };
                format!("Step wall time: {:.1} ms · {dom_lbl} · {} channels", fr.step_ms, init.channels.len())
            }
            _ => String::new(),
        };

        let draw_telemetry = |ui: &mut egui::Ui,
                              paused: bool,
                              frame: Option<&RtFrame>,
                              tap: Option<&RtTap>,
                              stream_inputs: u64,
                              has_stream_err: bool,
                              toggle_pause_clicked: &mut bool,
                              rtl: bool| {
            // Helper to render badges in logical order (or reversed when inside right_to_left).
            enum Pill {
                Paused,
                Time(String),
                Rtf(String, Color32),
                Fps(String),
                Dt(String, String),
                Stream(String, Color32),
            }
            let mut pills = Vec::new();
            if paused {
                pills.push(Pill::Paused);
            }
            if let Some(fr) = frame {
                pills.push(Pill::Time(format!("t = {}", fmt_sim_time(fr.sim_time, dt_hint))));
                let ratio = if fr.target_speed > 0.0 { disp_rtf / fr.target_speed } else { 1.0 };
                let rtf_col = if paused {
                    theme::ink_muted(dark)
                } else if ratio >= 0.9 {
                    theme::success(dark)
                } else if ratio >= 0.6 {
                    theme::warn(dark)
                } else {
                    theme::error(dark)
                };
                pills.push(Pill::Rtf(format!("RTF {}", fmt_rtf_fixed(disp_rtf)), rtf_col));
                pills.push(Pill::Fps(format!("{:3.0} FPS", disp_fps.clamp(0.0, 999.0))));
                pills.push(Pill::Dt(format!("dt {}", fmt_span(dt_hint)), meta_tip.clone()));
            }
            if let Some(t) = tap {
                pills.push(Pill::Stream(
                    format!("Stream · {} tx · {} rx", t.frames(), stream_inputs),
                    theme::success(dark),
                ));
            } else if has_stream_err {
                pills.push(Pill::Stream("Stream error".into(), theme::error(dark)));
            }
            if rtl {
                pills.reverse();
            }
            for pill in pills {
                match pill {
                    Pill::Paused => {
                        let warn = theme::warn(dark);
                        let resp = ui
                            .add(
                                egui::Button::new((
                                    icons::atom_colored(ic::PAUSE, 12.0, warn),
                                    theme::semibold("Paused").size(theme::FONT_MIN).color(warn),
                                ))
                                .fill(theme::warn_bg(dark))
                                .stroke(Stroke::new(1.0, warn.gamma_multiply(0.7)))
                                .corner_radius(theme::r_sm())
                                .min_size(Vec2::new(0.0, ctl_h - 2.0)),
                            )
                            .on_hover_text("Simulation paused — click or press P to resume");
                        if resp.clicked() {
                            *toggle_pause_clicked = true;
                        }
                    }
                    Pill::Time(txt) => status_chip(ui, &txt, theme::ink_primary(dark), dark, None, 108.0),
                    Pill::Rtf(txt, col) => status_chip(ui, &txt, col, dark, None, 86.0),
                    Pill::Fps(txt) => status_chip(ui, &txt, theme::ink_secondary(dark), dark, None, 60.0),
                    Pill::Dt(txt, tip) => {
                        let tip_ref = (!tip.is_empty()).then_some(tip.as_str());
                        status_chip(ui, &txt, theme::ink_muted(dark), dark, tip_ref, 0.0);
                    }
                    Pill::Stream(txt, col) => status_chip(ui, &txt, col, dark, None, 0.0),
                }
            }
        };

        let tap_active = self.tap.is_some();
        let has_last_result = self.last_result.is_some();
        let has_stream_err = self.stream_error.is_some();
        if wide {
            ui.horizontal(|ui| {
                draw_left(
                    ui,
                    &mut self.speed,
                    &mut self.fast_profile,
                    &mut self.stream_open,
                    tap_active,
                    has_last_result,
                    &mut action,
                    &mut set_speed_cmd,
                    &mut set_fast_cmd,
                    &mut toggle_rec_clicked,
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    draw_telemetry(
                        ui,
                        self.paused,
                        self.frame.as_ref(),
                        self.tap.as_ref(),
                        self.stream_inputs,
                        has_stream_err,
                        &mut toggle_pause_clicked,
                        true,
                    );
                });
            });
        } else {
            ui.horizontal_wrapped(|ui| {
                draw_left(
                    ui,
                    &mut self.speed,
                    &mut self.fast_profile,
                    &mut self.stream_open,
                    tap_active,
                    has_last_result,
                    &mut action,
                    &mut set_speed_cmd,
                    &mut set_fast_cmd,
                    &mut toggle_rec_clicked,
                );
                ui.separator();
                draw_telemetry(
                    ui,
                    self.paused,
                    self.frame.as_ref(),
                    self.tap.as_ref(),
                    self.stream_inputs,
                    has_stream_err,
                    &mut toggle_pause_clicked,
                    false,
                );
            });
        }

        if toggle_rec_clicked {
            self.toggle_recording();
        }
        if let Some(sp) = set_speed_cmd {
            self.send_cmd(RtCmd::SetSpeed(sp));
        }
        if let Some(fp) = set_fast_cmd {
            self.send_cmd(RtCmd::SetFastProfile(fp));
        }
        if toggle_pause_clicked && running {
            self.toggle_pause();
        }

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
        let bg = if is_high { theme::error_bg(dark) } else { theme::warn_bg(dark) };

        ui.add_space(4.0);
        egui::Frame::new()
            .fill(bg)
            .stroke(Stroke::new(1.0, accent.gamma_multiply(0.55)))
            .corner_radius(CornerRadius::same(theme::r_md()))
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::WARNING, 15.0, accent);
                    if slow {
                        let (rtf, tgt) = self.frame.as_ref().map(|f| (f.rtf, f.target_speed)).unwrap_or((0.0, 1.0));
                        ui.label(
                            theme::semibold(format!(
                                "Running slower than target pace ({} vs {}) — try lowering target pace or simplifying the model.",
                                fmt_speed(rtf),
                                fmt_speed(tgt),
                            ))
                            .color(accent),
                        );
                    } else if let Some(a) = &self.assessment {
                        ui.label(theme::semibold(&a.summary).color(accent));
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
                            RtRisk::Low => theme::ink_primary(dark),
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.label(theme::semibold(format!("· {}:", w.title)).color(wc).size(theme::FONT_MIN));
                            ui.label(RichText::new(&w.detail).size(theme::FONT_MIN).color(theme::ink_secondary(dark)));
                        });
                    }
                }
            });
    }

    fn left_panel(&mut self, ui: &mut egui::Ui) {
        // Split-borrow `self` so `init` metadata (vehicles, controls, channels) is read in place with zero per-frame clones.
        let Self {
            init,
            frame,
            veh_inputs,
            active_vehicle,
            ctrl_inputs,
            active_control,
            view3d,
            mag3d_overlay,
            live_mag,
            live_mag_3d,
            selected_channels,
            channel_filter,
            left_tab,
            handle,
            show_hud,
            show_sensors,
            show_forces,
            ..
        } = self;
        let dark = ui.visuals().dark_mode;
        let Some(init) = init.as_ref() else {
            ui.vertical_centered(|ui| {
                ui.add_space(20.0);
                ui.spinner();
                ui.add_space(theme::SP_XS);
                ui.label(RichText::new("Assembling live model…").color(theme::ink_muted(dark)));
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
        let has_3d = init.has_3d;
        let has_hud = !vehicles.is_empty()
            || init.mag_static.is_some()
            || init.mag_3d_static.is_some()
            || frame.as_ref().is_some_and(|f| f.mag_telemetry.is_some());
        let has_controls = !vehicles.is_empty() || !controls.is_empty();
        let show_controls_tab = has_controls || has_3d || has_hud;
        if !show_controls_tab {
            *left_tab = RtLeftTab::Channels;
        }

        let ctl_h = theme::ctl_h();
        ui.spacing_mut().interact_size.y = ctl_h;

        // Segmented tab switcher (Controls | Channels)
        let n_ctrl = vehicles.len() + controls.len();
        let ctrl_lbl = if n_ctrl > 0 { format!("Controls ({n_ctrl})") } else { "Display".into() };
        let ch_lbl = format!("Channels ({}/{})", selected_channels.len(), channels.len());
        let mut tabs = vec![(RtLeftTab::Channels, ch_lbl.as_str())];
        if show_controls_tab {
            tabs.insert(0, (RtLeftTab::Controls, ctrl_lbl.as_str()));
        }
        viewkit::segmented(ui, left_tab, &tabs);
        ui.add_space(theme::SP_SM);

        match *left_tab {
            RtLeftTab::Controls => {
                egui::ScrollArea::vertical().id_salt("rt_left_controls_scroll").show(ui, |ui| {
                    let slider_w = (ui.available_width() - 128.0).clamp(72.0, 180.0);
                    ui.spacing_mut().slider_width = slider_w;

                    // ---- Vehicles Section ----
                    if !vehicles.is_empty() {
                        viewkit::section_header(ui, "Vehicles", Some(&vehicles.len().to_string()));

                        if vehicles.len() > 1 {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Keyboard target:")
                                        .size(theme::FONT_MIN)
                                        .color(theme::ink_muted(dark)),
                                );
                                for (vi, v) in vehicles.iter().enumerate() {
                                    if ui.selectable_label(*active_vehicle == vi, &v.comp_name).clicked() {
                                        *active_vehicle = vi;
                                    }
                                }
                            });
                            ui.add_space(theme::SP_XS);
                        }

                        for (vi, v) in vehicles.iter().enumerate() {
                            if let Some(st) = veh_inputs.get_mut(vi) {
                                viewkit::card(
                                    ui,
                                    &v.comp_name,
                                    v.is_tracked.then_some("Tracked"),
                                    |ui| {
                                        // [Manual drive | Driver model]
                                        ui.horizontal_wrapped(|ui| {
                                            let mut manual = st.manual;
                                            if viewkit::segmented(
                                                ui,
                                                &mut manual,
                                                &[(true, "Manual drive"), (false, "Driver model")],
                                            ) {
                                                st.manual = manual;
                                                send_rt(RtCmd::SetVehicle {
                                                    index: v.index,
                                                    manual,
                                                    throttle: st.throttle,
                                                    steering: st.steering,
                                                    braking: st.braking,
                                                });
                                            }
                                        });

                                        // Gear [D] [N] [R] + camera follow
                                        ui.horizontal_wrapped(|ui| {
                                            ui.label(
                                                RichText::new("Gear:")
                                                    .size(theme::FONT_MIN)
                                                    .color(theme::ink_muted(dark)),
                                            );
                                            let mut mode = st.drive_mode;
                                            if viewkit::segmented(ui, &mut mode, &[(0, "D"), (1, "N"), (2, "R")]) {
                                                st.drive_mode = mode;
                                                send_rt(RtCmd::SetVehicleDriveMode { index: v.index, mode });
                                            }
                                            ui.separator();
                                            let following = view3d.follow && view3d.track == Some(v.comp_id);
                                            let mut follow = following;
                                            let tip = "Chase camera on this vehicle";
                                            if viewkit::toggle_chip(ui, &mut follow, "Follow", tip).clicked() {
                                                view3d.follow = !following;
                                                if !following {
                                                    view3d.track = Some(v.comp_id);
                                                }
                                            }
                                        });

                                        ui.add_space(theme::SP_XS);
                                        ui.add_enabled_ui(st.manual, |ui| {
                                            let mut slider_changed = false;
                                            egui::Grid::new(("rt_veh_sliders", vi))
                                                .num_columns(2)
                                                .spacing([8.0, 4.0])
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        RichText::new("Throttle")
                                                            .size(theme::FONT_MIN)
                                                            .color(theme::ink_secondary(dark)),
                                                    );
                                                    if ui
                                                        .add(
                                                            egui::Slider::new(&mut st.throttle, 0.0..=1.0)
                                                                .max_decimals(2),
                                                        )
                                                        .changed()
                                                    {
                                                        st.kb_throttle = false;
                                                        slider_changed = true;
                                                    }
                                                    ui.end_row();
                                                    ui.label(
                                                        RichText::new("Steering")
                                                            .size(theme::FONT_MIN)
                                                            .color(theme::ink_secondary(dark)),
                                                    );
                                                    if ui
                                                        .add(
                                                            egui::Slider::new(&mut st.steering, -1.0..=1.0)
                                                                .max_decimals(2),
                                                        )
                                                        .on_hover_text("+1 = left, -1 = right")
                                                        .changed()
                                                    {
                                                        st.kb_steer = false;
                                                        slider_changed = true;
                                                    }
                                                    ui.end_row();
                                                    ui.label(
                                                        RichText::new("Brake")
                                                            .size(theme::FONT_MIN)
                                                            .color(theme::ink_secondary(dark)),
                                                    );
                                                    if ui
                                                        .add(
                                                            egui::Slider::new(&mut st.braking, 0.0..=1.0)
                                                                .max_decimals(2),
                                                        )
                                                        .changed()
                                                    {
                                                        st.kb_brake = false;
                                                        slider_changed = true;
                                                    }
                                                    ui.end_row();
                                                });
                                            ui.add_space(theme::SP_XS);
                                            ui.horizontal_wrapped(|ui| {
                                                if ui.small_button("Center steer").clicked() {
                                                    st.steering = 0.0;
                                                    st.kb_steer = false;
                                                    slider_changed = true;
                                                }
                                                if ui
                                                    .small_button("Release pedals")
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
                                    },
                                );
                            }
                            ui.add_space(theme::SP_XS);
                        }

                        ui.label(
                            RichText::new("WASD / Arrows: drive · Space: brake · X: release · P: pause · R: reset")
                                .size(theme::FONT_MIN)
                                .color(theme::ink_muted(dark)),
                        );
                        ui.add_space(theme::SP_SM);
                    }

                    // ---- Actuators and Controls Section ----
                    if !controls.is_empty() {
                        viewkit::section_header(ui, "Actuators and controls", Some(&controls.len().to_string()));
                        if vehicles.is_empty() {
                            ui.label(
                                RichText::new(
                                    "A/D or Left/Right: nudge selected control · Space / P: pause · R: reset",
                                )
                                .size(theme::FONT_MIN)
                                .color(theme::ink_muted(dark)),
                            );
                            ui.add_space(theme::SP_XS);
                        }

                        for (ci, c) in controls.iter().enumerate() {
                            let is_switch = c.min == 0.0
                                && c.max == 1.0
                                && (c.label.eq_ignore_ascii_case("enable")
                                    || c.label.to_ascii_lowercase().contains("enable")
                                    || c.label.to_ascii_lowercase().contains("switch"));
                            if let Some(cst) = ctrl_inputs.get_mut(ci) {
                                viewkit::card(ui, "", None, |ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        if vehicles.is_empty() {
                                            let active = *active_control == ci;
                                            if ui
                                                .selectable_label(
                                                    active,
                                                    theme::semibold(format!("{}: {}", c.comp_name, c.label)),
                                                )
                                                .clicked()
                                            {
                                                *active_control = ci;
                                            }
                                        } else {
                                            ui.label(theme::semibold(format!("{}: {}", c.comp_name, c.label)));
                                        }
                                        if is_switch {
                                            let on = cst.value >= 0.5;
                                            let col = if on { theme::success(dark) } else { theme::ink_muted(dark) };
                                            ui.label(
                                                RichText::new(if on { "On" } else { "Off" })
                                                    .monospace()
                                                    .size(theme::FONT_MIN)
                                                    .strong()
                                                    .color(col),
                                            );
                                        } else {
                                            ui.label(
                                                RichText::new(fmt_unit(cst.value, &c.unit))
                                                    .monospace()
                                                    .size(theme::FONT_MIN)
                                                    .color(theme::ink_primary(dark)),
                                            );
                                        }
                                    });
                                    ui.add_space(theme::SP_XS);
                                    if is_switch {
                                        ui.horizontal_wrapped(|ui| {
                                            let mut manual = cst.manual;
                                            if viewkit::segmented(ui, &mut manual, &[(true, "Manual"), (false, "Auto")]) {
                                                cst.manual = manual;
                                                send_rt(RtCmd::SetControl { id: c.id, manual, value: cst.value });
                                            }
                                            ui.separator();
                                            let is_on = cst.value >= 0.5;
                                            let mut on = is_on;
                                            if viewkit::segmented(ui, &mut on, &[(false, "Off"), (true, "On")]) {
                                                cst.value = if on { 1.0 } else { 0.0 };
                                                cst.manual = true;
                                                send_rt(RtCmd::SetControl { id: c.id, manual: true, value: cst.value });
                                            }
                                        });
                                    } else {
                                        ui.horizontal_wrapped(|ui| {
                                            let mut manual = cst.manual;
                                            if viewkit::segmented(ui, &mut manual, &[(true, "Manual"), (false, "Auto")]) {
                                                cst.manual = manual;
                                                send_rt(RtCmd::SetControl { id: c.id, manual, value: cst.value });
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
                                                .on_hover_text("Edit slider minimum and maximum range");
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
                                                let clamped = cst.value.clamp(cst.min, cst.max);
                                                if (clamped - cst.value).abs() > 0.0 {
                                                    cst.value = clamped;
                                                    send_rt(RtCmd::SetControl {
                                                        id: c.id,
                                                        manual: cst.manual,
                                                        value: cst.value,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                });
                            }
                            ui.add_space(theme::SP_XS);
                        }
                        ui.add_space(theme::SP_SM);
                    }

                    // ---- Display Toggles Section ----
                    if has_3d || has_hud {
                        viewkit::section_header(ui, "Display", None);
                        viewkit::card(ui, "", None, |ui| {
                            if has_3d {
                                egui::Grid::new("rt_display_grid").num_columns(2).spacing([10.0, 4.0]).show(ui, |ui| {
                                    let has_mag = live_mag.is_some() || live_mag_3d.is_some();
                                    let mag_resp = ui
                                        .add_enabled(has_mag, egui::Checkbox::new(show_sensors, "Magnetic field"))
                                        .on_disabled_hover_text("Available when the live model includes magnetic field data");
                                    if has_mag && mag_resp.changed() {
                                        mag3d_overlay.enabled = *show_sensors;
                                    }
                                    ui.checkbox(show_forces, "Contact forces");
                                    ui.end_row();
                                });
                            }
                            if has_hud {
                                ui.checkbox(show_hud, "Telemetry HUD overlay");
                            }
                        });
                    }
                });
            }
            RtLeftTab::Channels => {
                // ---- Output Channels Selector ----
                let count_badge = format!("{}/{}", selected_channels.len(), channels.len());
                viewkit::section_header(ui, "Output channels", Some(&count_badge));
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
                ui.horizontal(|ui| {
                    let clear_w = if selected_channels.is_empty() { 0.0 } else { 48.0 };
                    ui.scope(|ui| {
                        ui.set_width((ui.available_width() - clear_w).max(80.0));
                        viewkit::search_box(
                            ui,
                            ui.make_persistent_id("rt_ch_search"),
                            channel_filter,
                            "Filter channels…",
                            badge.as_deref(),
                        );
                    });
                    if !selected_channels.is_empty() && ui.small_button("Clear").clicked() {
                        selected_channels.clear();
                    }
                });
                ui.add_space(theme::SP_XS);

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
                        ui.label(
                            RichText::new("No matching channels.").size(theme::FONT_MIN).color(theme::ink_muted(dark)),
                        );
                    }
                    for (comp, list) in by_comp {
                        let any_sel = list.iter().any(|(idx, _, _)| selected_channels.contains(idx));
                        egui::CollapsingHeader::new(theme::semibold(comp).color(theme::ink_primary(dark)))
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
        let banner_bg = theme::info_bg(dark);
        let dom_lbl = if init.domains.is_empty() {
            "Non-mechanical live simulation".to_string()
        } else {
            format!("{} live simulation", init.domains.join(" + "))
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
            .stroke(Stroke::new(1.0, theme::sel_line(dark)))
            .corner_radius(CornerRadius::same(theme::r_md()))
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::CHART, 16.0, accent);
                    ui.label(theme::semibold(dom_lbl).color(accent));
                    ui.separator();
                    ui.label(
                        RichText::new(format!("dt = {dt_str} · pace = {speed_str}/s · {ctrl_str}"))
                            .monospace()
                            .size(theme::FONT_MIN)
                            .color(theme::ink_primary(dark)),
                    );
                    ui.separator();
                    let tip = if n_ctrl > 0 {
                        "A/D or Left/Right: nudge control · Space / P: pause · R: reset"
                    } else {
                        "Space / P: pause · R: reset"
                    };
                    ui.label(RichText::new(tip).size(theme::FONT_MIN).color(theme::ink_muted(dark)));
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
        ui.spacing_mut().interact_size.y = theme::ctl_h();

        // Header bar
        ui.horizontal_wrapped(|ui| {
            ui.label(theme::semibold("Live outputs").color(theme::ink_primary(dark)));
            ui.separator();
            ui.label(RichText::new("Window:").size(theme::FONT_MIN).color(theme::ink_muted(dark)));
            let labels = win_presets.map(fmt_span);
            let options: Vec<(usize, &str)> = labels.iter().map(String::as_str).enumerate().collect();
            let near = |w: &f64| (self.window_s - w).abs() <= w * 0.05;
            let mut preset = win_presets.iter().position(near).unwrap_or(usize::MAX);
            if viewkit::segmented(ui, &mut preset, &options) {
                self.window_s = win_presets[preset];
                reset_now = true;
            }
            if ui.small_button("Clear history").clicked() {
                self.history_time.clear();
                self.history_cols.clear();
            }
            if interactive_plots {
                if viewkit::fit_button(ui).clicked() {
                    reset_now = true;
                }
            } else {
                ui.label(
                    RichText::new("Pause (P) to zoom/pan")
                        .size(theme::FONT_MIN)
                        .color(theme::ink_muted(dark)),
                );
            }
            viewkit::legend_checkbox(ui);
            if expanded && multi_unit {
                ui.separator();
                viewkit::toggle_chip(
                    ui,
                    &mut self.split_by_unit,
                    "Split by unit",
                    "Plot channels with different physical units on separate stacked axes",
                );
            }
            if !expanded {
                ui.separator();
                if ui
                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 13.0)).frame_when_inactive(false))
                    .on_hover_text("Hide live plots drawer")
                    .clicked()
                {
                    self.show_plots = false;
                }
            }
        });

        // Live numeric readouts strip (height-capped ScrollArea so many channels never crush plots to 0 px)
        if !self.selected_channels.is_empty() {
            let latest = self.frame.as_ref().map(|f| f.sample.as_slice());
            egui::ScrollArea::vertical()
                .id_salt(("rt_readout_chips", expanded))
                .max_height(if expanded { 92.0 } else { 54.0 })
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                        for (trace_i, &ch_idx) in self.selected_channels.iter().enumerate() {
                            let Some((comp, name, unit)) = init.channels.get(ch_idx) else { continue };
                            let col = theme::series_line(trace_i, dark);
                            let peak = self.channel_peak.get(ch_idx).copied().unwrap_or(0.0);
                            let val_txt = latest
                                .and_then(|s| s.get(ch_idx).copied())
                                .map(|v| {
                                    viewkit::LiveNumFormat::for_scale(peak.max(1e-2), true)
                                        .fmt_with_unit(v, unit)
                                })
                                .unwrap_or_else(|| "–".into());
                            egui::Frame::new()
                                .fill(theme::panel_alt_fill(dark))
                                .stroke(Stroke::new(1.0, theme::border_default(dark)))
                                .corner_radius(CornerRadius::same(theme::r_sm()))
                                .inner_margin(egui::Margin::symmetric(
                                    if expanded { 8 } else { 6 },
                                    if expanded { 3 } else { 2 },
                                ))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                                        ui.painter().circle_filled(dot_r.center(), 3.5, col);
                                        ui.label(
                                            RichText::new(format!("{comp}: {name}"))
                                                .size(theme::FONT_MIN)
                                                .color(theme::ink_muted(dark)),
                                        );
                                        let val_rt = RichText::new(val_txt)
                                            .monospace()
                                            .strong()
                                            .color(theme::ink_primary(dark));
                                        ui.label(if expanded { val_rt } else { val_rt.size(theme::FONT_MIN) });
                                    });
                                });
                        }
                    });
                });
            ui.add_space(theme::SP_XS);
        }

        if let Some(mt) = self.frame.as_ref().and_then(|f| f.mag_telemetry.as_ref())
            && !init.has_3d
        {
            ui.horizontal_wrapped(|ui| {
                ui.label(theme::semibold("Magnetics:").size(theme::FONT_MIN).color(theme::ink_secondary(dark)));
                ui.label(
                    RichText::new(format!("|B|_pk = {} T", viewkit::fmt_live(mt.peak_b_t, 1.0)))
                        .monospace()
                        .size(theme::FONT_MIN)
                        .color(theme::ink_primary(dark)),
                );
                ui.label(
                    RichText::new(format!("W_m = {} J", viewkit::fmt_live(mt.stored_energy_j, 1.0)))
                        .monospace()
                        .size(theme::FONT_MIN)
                        .color(theme::ink_primary(dark)),
                );
                let p_loss = mt.core_loss_w + mt.eddy_loss_w + mt.copper_loss_w;
                if p_loss > 1e-9 {
                    ui.label(
                        RichText::new(format!("P_loss = {} W", viewkit::fmt_live(p_loss, 1.0)))
                            .monospace()
                            .size(theme::FONT_MIN)
                            .color(theme::ink_primary(dark)),
                    );
                }
                if mt.max_em_force_or_torque > 1e-9 {
                    ui.label(
                        RichText::new(format!(
                            "F/T_em = {} N / N·m",
                            viewkit::fmt_live(mt.max_em_force_or_torque, 1.0)
                        ))
                        .monospace()
                        .size(theme::FONT_MIN)
                        .color(theme::ink_primary(dark)),
                    );
                }
            });
            ui.add_space(2.0);
        }

        if self.selected_channels.is_empty() {
            viewkit::empty_state(
                ui,
                ic::CHART,
                "No channels selected",
                "Check signals in the selector on the left to plot them live.",
            );
            return;
        }

        let t_now = self.frame.as_ref().map(|f| f.sim_time).unwrap_or(0.0);
        let t_lo = (t_now - self.window_s).max(0.0);
        let t_hi = t_lo + self.window_s;
        let (t_scale, x_unit) = time_axis_scale(self.window_s);
        // the traces are drawn in the units that the axis chips show
        let ctx = ui.ctx().clone();
        let xs = viewkit::UnitSel::get(&ctx, x_unit);
        let t_margin = 0.05 * self.window_s;
        let plot_w_px = (ui.available_width() * ui.ctx().pixels_per_point()).max(128.0);
        let t_min_filter = (!interactive_plots).then_some(t_lo - t_margin);

        if expanded && self.split_by_unit && multi_unit {
            let n_groups = unit_groups.len();
            let avail_h = ui.available_height();
            let each_h = ((avail_h - (n_groups as f32) * 56.0) / n_groups as f32).max(130.0);
            egui::ScrollArea::vertical().id_salt("rt_split_plots_scroll").show(ui, |ui| {
                for (gi, (unit_lbl, traces)) in unit_groups.iter().enumerate() {
                    let shown = viewkit::UnitSel::get(&ctx, unit_lbl).shown;
                    let card_title = if unit_lbl.is_empty() {
                        format!("Signals ({})", traces.len())
                    } else {
                        format!("Signals ({shown})")
                    };
                    let unit_opt = (!unit_lbl.is_empty()).then_some(shown.as_str());
                    viewkit::chart_card(ui, &card_title, unit_opt, |_| {}, |ui| {
                        let mut plot = viewkit::with_legend(
                            ui,
                            viewkit::plot(("rt_live_plot_grp", gi, unit_lbl.as_str())).height(each_h),
                        )
                        .allow_scroll(false)
                        .allow_drag(interactive_plots)
                        .allow_boxed_zoom(interactive_plots)
                        .allow_zoom(false);
                        if reset_now {
                            plot = plot.reset();
                        }
                        let resp = plot.show(ui, |pu| {
                            if !interactive_plots {
                                pu.set_plot_bounds_x(xs.v(t_lo * t_scale)..=xs.v(t_hi * t_scale));
                            }
                            let mut hv = viewkit::Hover::begin(pu, None);
                            for &(trace_i, ch_idx) in traces {
                                let Some((comp, name, unit)) = init.channels.get(ch_idx) else { continue };
                                let ys = viewkit::UnitSel::get(&ctx, unit);
                                let label = if unit.is_empty() {
                                    format!("{comp}: {name}")
                                } else {
                                    format!("{comp}: {name} [{}]", ys.shown)
                                };
                                let pts: Vec<[f64; 2]> = self
                                    .history_cols
                                    .get(&ch_idx)
                                    .map(|col| {
                                        decimate_minmax_series(&self.history_time, col, t_min_filter, t_scale, plot_w_px)
                                            .into_iter()
                                            .map(|[x, y]| [xs.v(x), ys.v(y)])
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                hv.line(
                                    pu,
                                    label,
                                    theme::series_line(trace_i, dark),
                                    1.8,
                                    LineStyle::Solid,
                                    &ys.shown,
                                    pts,
                                );
                            }
                            hv
                        });
                        resp.inner.paint(ui, &resp.transform, "t", &xs.shown);
                        let x_ax = (gi + 1 == n_groups).then_some(("time", x_unit));
                        let y_ax = (!unit_lbl.is_empty()).then_some(("", unit_lbl.as_str()));
                        viewkit::axis_chips(ui, &resp.response, &resp.transform, x_ax, y_ax);
                    });
                    ui.add_space(theme::SP_XS);
                }
            });
        } else {
            let single_u = unit_groups
                .first()
                .filter(|_| unit_groups.len() == 1 && !unit_groups[0].0.is_empty())
                .map(|(u, _)| u.as_str());
            let card_title = if expanded { "Telemetry time series" } else { "Rolling trace" };
            let shown_u = single_u.map(|u| viewkit::UnitSel::get(&ctx, u).shown);
            let span_txt = format!("window {}", fmt_span(self.window_s));
            viewkit::chart_card(
                ui,
                card_title,
                shown_u.as_deref(),
                |ui| {
                    ui.label(RichText::new(span_txt).monospace().size(theme::FONT_MIN).color(theme::ink_muted(dark)));
                },
                |ui| {
                    let h = (ui.available_height() - 8.0).max(96.0);
                    let mut plot = viewkit::with_legend(ui, viewkit::plot("rt_live_plot").height(h))
                        .allow_scroll(false)
                        .allow_drag(interactive_plots)
                        .allow_boxed_zoom(interactive_plots)
                        .allow_zoom(false);
                    if reset_now {
                        plot = plot.reset();
                    }
                    let resp = plot.show(ui, |pu| {
                        if !interactive_plots {
                            pu.set_plot_bounds_x(xs.v(t_lo * t_scale)..=xs.v(t_hi * t_scale));
                        }
                        let mut hv = viewkit::Hover::begin(pu, None);
                        for (trace_i, &ch_idx) in self.selected_channels.iter().enumerate() {
                            let Some((comp, name, unit)) = init.channels.get(ch_idx) else { continue };
                            let ys = viewkit::UnitSel::get(&ctx, unit);
                            let label = if unit.is_empty() {
                                format!("{comp}: {name}")
                            } else {
                                format!("{comp}: {name} [{}]", ys.shown)
                            };
                            let pts: Vec<[f64; 2]> = self
                                .history_cols
                                .get(&ch_idx)
                                .map(|col| {
                                    decimate_minmax_series(&self.history_time, col, t_min_filter, t_scale, plot_w_px)
                                        .into_iter()
                                        .map(|[x, y]| [xs.v(x), ys.v(y)])
                                        .collect()
                                })
                                .unwrap_or_default();
                            hv.line(pu, label, theme::series_line(trace_i, dark), 1.8, LineStyle::Solid, &ys.shown, pts);
                        }
                        hv
                    });
                    resp.inner.paint(ui, &resp.transform, "t", &xs.shown);
                    let y_ax = single_u.map(|u| ("", u));
                    viewkit::axis_chips(ui, &resp.response, &resp.transform, Some(("time", x_unit)), y_ax);
                },
            );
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

        // Compact 3D viewport camera & overlay strip
        let dark = ui.visuals().dark_mode;
        let has_live_m3d = omp::mag::viz::has_mag3d_frames(&self.live_mag_3d);
        let has_live_mag_ov = super::mag3d::MagOverlay3d::has_data(self.live_mag.as_ref(), self.live_mag_3d.as_ref());
        let bar_resp = egui::Frame::new()
            .fill(theme::panel_alt_fill(dark))
            .inner_margin(egui::Margin::symmetric(8, 3))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.spacing_mut().interact_size.y = theme::ctl_h();
                ui.horizontal_wrapped(|ui| {
                    viewkit::toggle_chip(ui, &mut self.view3d.show_ground, "Ground", "Show the ground");
                    viewkit::toggle_chip(ui, &mut self.view3d.show_names, "Labels", "Show component names");
                    viewkit::toggle_chip(ui, &mut self.view3d.show_axes, "Axes", "Show the coordinate axes");
                    viewkit::toggle_chip(ui, &mut self.view3d.show_glyphs, "Glyphs", "Show joint and load symbols");
                    if has_live_m3d || has_live_mag_ov {
                        ui.menu_button("Magnetics", |ui| {
                            ui.set_max_width(300.0);
                            egui::ScrollArea::vertical().max_height(480.0).show(ui, |ui| {
                                let (mag, mag_3d) = (self.live_mag.as_ref(), self.live_mag_3d.as_ref());
                                self.mag3d_overlay.field_card_ui(
                                    ui,
                                    mag,
                                    mag_3d,
                                    &mut self.view3d.mag3d,
                                    "rt_card_magnetics",
                                    false,
                                );
                                ui.add_space(theme::SP_SM);
                                self.mag3d_overlay.filters_cards_ui(ui, mag, mag_3d, &mut self.view3d.mag3d, theme::SP_SM);
                                self.mag3d_overlay.section_card_ui(ui, mag, mag_3d, &mut self.view3d.mag3d, false);
                            });
                        });
                    }
                    if viewkit::fit_button(ui).clicked() {
                        self.view3d.fitted = false;
                    }
                });
            })
            .response;
        ui.painter().hline(
            bar_resp.rect.x_range(),
            bar_resp.rect.bottom() - 0.5,
            Stroke::new(1.0, theme::border_subtle(dark)),
        );

        let vp_rect = ui.available_rect_before_wrap();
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
        let mut arrows = mag_out.arrows;
        if self.show_forces && !frame.snap.contacts.is_empty() {
            let cmax = frame
                .snap
                .contacts
                .iter()
                .map(|c| (c[3] as f64).hypot(c[4] as f64).hypot(c[5] as f64))
                .filter(|x| x.is_finite())
                .fold(0.0_f64, f64::max);
            if cmax > 1e-9 {
                let scale = (self.view3d.dist * 0.14).clamp(0.15, 2.5) / cmax;
                let cc = theme::warn(dark);
                for c in &frame.snap.contacts {
                    let v = [c[3] as f64, c[4] as f64, c[5] as f64];
                    let m = v[0].hypot(v[1]).hypot(v[2]);
                    if m > 1e-6 * cmax {
                        arrows.push((
                            [c[0] as f64, c[1] as f64, c[2] as f64],
                            [v[0] * scale, v[1] * scale, v[2] * scale],
                            cc,
                            false,
                        ));
                    }
                }
            }
        }
        let opts = DrawOpts {
            reference: self.reference_snap.as_ref(),
            animating: !self.paused,
            overlay: String::new(),
            hint: if init.vehicles.is_empty() {
                Some(viewkit::nav_hint(viewkit::NavMode::Results).into())
            } else {
                Some(String::new())
            },
            surfaces: mag_out.surfaces,
            meshes: mag_out.meshes,
            lines3d: mag_out.lines3d,
            polylines: mag_out.polylines,
            dots: mag_out.dots,
            arrows,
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

        // Floating HUD pills for active Live ribbon toggles (driver model, chase, magnetic field, forces)
        let mut mode_pills: Vec<(String, Color32)> = Vec::new();
        if !frame.vehicles.is_empty() {
            let vi = self.active_vehicle.min(frame.vehicles.len() - 1);
            if self.veh_inputs.get(vi).is_some_and(|s| !s.manual) {
                mode_pills.push(("Driver model".into(), theme::success(dark)));
            }
        }
        if self.view3d.follow {
            mode_pills.push(("Chase camera".into(), theme::accent(dark)));
        }
        if self.show_sensors && (self.live_mag.is_some() || self.live_mag_3d.is_some()) {
            mode_pills.push(("Magnetic field".into(), theme::accent(dark)));
        }
        if self.show_forces {
            let n_c = frame.snap.contacts.len();
            let lbl = if n_c > 0 { format!("Forces ({n_c})") } else { "Forces".into() };
            mode_pills.push((lbl, theme::warn(dark)));
        }
        if !mode_pills.is_empty() {
            paint_live_mode_pills(ui, vp_rect, &mode_pills, dark);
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
    let t0 = times[start] * t_scale;
    let t1 = times[n - 1] * t_scale;
    let (x_lo, x_hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let mut out = Vec::with_capacity((2 * max_bins).min(vis));
    super::viewkit::bucket_minmax_emit(
        start..n,
        x_lo,
        x_hi,
        max_bins,
        |i| {
            let v = vals[i];
            v.is_finite().then_some([times[i] * t_scale, v])
        },
        &mut out,
    );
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

fn status_chip(ui: &mut egui::Ui, text: &str, color: Color32, dark: bool, tip: Option<&str>, min_w: f32) {
    let resp = egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(CornerRadius::same(theme::r_sm()))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            if min_w > 0.0 {
                ui.set_min_width((min_w - 12.0).max(0.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(text).monospace().size(theme::FONT_MIN).color(color));
                });
            } else {
                ui.label(RichText::new(text).monospace().size(theme::FONT_MIN).color(color));
            }
        })
        .response;
    if let Some(t) = tip {
        resp.on_hover_text(t);
    }
}

/// Fixed-width RTF readout (`"0.98×"`, `"12.4×"`) so live telemetry pills never jump horizontally.
fn fmt_rtf_fixed(sp: f64) -> String {
    if !sp.is_finite() || sp <= 0.0 {
        return "0.00×".into();
    }
    if sp >= 1000.0 {
        format!("{:.1}k×", sp / 1000.0)
    } else if sp >= 100.0 {
        format!("{sp:4.0}×")
    } else if sp >= 10.0 {
        format!("{sp:4.1}×")
    } else if sp >= 0.01 {
        format!("{sp:4.2}×")
    } else {
        format!("{sp:.1e}×")
    }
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

/// Formats the live simulation clock `t` at a fixed resolution appropriate for `dt` (no unit or decimal jitter).
fn fmt_sim_time(t: f64, dt: f64) -> String {
    if !t.is_finite() {
        return "– s".into();
    }
    if t >= 3600.0 {
        let h = (t / 3600.0).floor() as i64;
        let m = ((t % 3600.0) / 60.0).floor() as i64;
        format!("{h}h {m:02}m")
    } else if dt < 1e-6 && t.abs() < 1e-3 {
        format!("{:6.2} µs", t * 1e6)
    } else if dt < 1e-4 && t.abs() < 1.0 {
        format!("{:6.2} ms", t * 1e3)
    } else if dt < 1e-3 {
        format!("{t:6.3} s")
    } else {
        format!("{t:6.2} s")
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

/// Paints a floating Live HUD card with `theme::panel_fill(dark).gamma_multiply(0.92)`,
/// `theme::border_default`, `theme::r_md()` corners, and `theme::shadow_card`.
fn paint_hud_pill(painter: &egui::Painter, rect: Rect, radius: CornerRadius, dark: bool) {
    painter.add(egui::Shape::Rect(theme::shadow_card(dark).as_shape(rect, radius)));
    painter.rect_filled(rect, radius, theme::panel_fill(dark).gamma_multiply(0.92));
    painter.rect_stroke(rect, radius, Stroke::new(1.0, theme::border_default(dark)), StrokeKind::Inside);
}

/// Paints compact top-right floating pills for active Live ribbon overlays and input modes.
fn paint_live_mode_pills(ui: &egui::Ui, rect: Rect, pills: &[(String, Color32)], dark: bool) {
    if rect.width() < 220.0 || rect.height() < 100.0 {
        return;
    }
    let painter = ui.painter_at(rect);
    let font = theme::font_medium(theme::FONT_MIN);
    let radius = CornerRadius::same(theme::r_md());
    let mut right_x = rect.right() - 12.0;
    let top_y = rect.top() + 10.0;
    for (label, dot_col) in pills.iter().rev() {
        let g = painter.layout_no_wrap(label.clone(), font.clone(), theme::ink_primary(dark));
        let pw = g.size().x + 24.0;
        let ph = g.size().y + 10.0;
        if right_x - pw < rect.left() + 12.0 {
            break;
        }
        let pill = Rect::from_min_size(Pos2::new(right_x - pw, top_y), Vec2::new(pw, ph));
        paint_hud_pill(&painter, pill, radius, dark);
        painter.circle_filled(Pos2::new(pill.left() + 10.0, pill.center().y), 3.5, *dot_col);
        painter.galley(Pos2::new(pill.left() + 18.0, pill.center().y - 0.5 * g.size().y), g, theme::ink_primary(dark));
        right_x = pill.left() - 6.0;
    }
}

/// Paints a floating vehicle telemetry HUD onto the 3D viewport.
fn paint_vehicle_hud(ui: &egui::Ui, rect: Rect, t: &VehicleTelemetry, drive_mode: i32, peak_rpm: f64) {
    if rect.width() < 240.0 || rect.height() < 150.0 {
        return;
    }
    let dark = ui.visuals().dark_mode;
    let painter = ui.painter_at(rect);
    let tc = theme::ink_primary(dark);
    let weak = theme::ink_muted(dark);
    let bar_bg = theme::well_fill(dark);
    let pill_r = CornerRadius::same(theme::r_md());

    let pad = 12.0;
    let compact = rect.width() < 420.0;

    // ---- Bottom-left: Speed, Gear, RPM bar, G-forces ----
    let card_w = (224.0_f32).min(rect.width() - 2.0 * pad);
    let card_h = 108.0;
    let bl = Rect::from_min_size(Pos2::new(rect.left() + pad, rect.bottom() - card_h - pad), Vec2::new(card_w, card_h));
    paint_hud_pill(&painter, bl, pill_r, dark);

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
    let r_sm = CornerRadius::same(theme::r_sm());
    painter.rect_filled(gear_rect, r_sm, gear_col.gamma_multiply(0.22));
    painter.rect_stroke(gear_rect, r_sm, Stroke::new(1.2, gear_col), StrokeKind::Inside);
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
        viewkit::LiveNumFormat::for_scale(100.0, true).fmt_with_unit(t.speed_mps, "m/s"),
        FontId::monospace(theme::FONT_MIN),
        weak,
    );

    // Dynamic RPM redline derived from observed peak engine speed (adapts to diesel, petrol, or EV)
    let cur_rpm = t.engine_rpm.max(0.0);
    let max_obs = peak_rpm.max(cur_rpm);
    let rpm_redline = if max_obs > 100.0 { ((max_obs * 1.15) / 1000.0).ceil() * 1000.0 } else { 6000.0 }.max(3000.0);
    let rpm_frac = (cur_rpm / rpm_redline).clamp(0.0, 1.0) as f32;
    let rpm_bar = Rect::from_min_size(Pos2::new(bl.left() + 12.0, bl.top() + 56.0), Vec2::new(card_w - 24.0, 10.0));
    painter.rect_filled(rpm_bar, r_sm, bar_bg);
    let rpm_col = if rpm_frac > 0.85 {
        theme::error(dark)
    } else if rpm_frac > 0.65 {
        theme::warn(dark)
    } else {
        theme::accent(dark)
    };
    painter.rect_filled(
        Rect::from_min_size(rpm_bar.min, Vec2::new(rpm_bar.width() * rpm_frac, rpm_bar.height())),
        r_sm,
        rpm_col,
    );
    painter.text(
        Pos2::new(bl.left() + 12.0, bl.top() + 70.0),
        Align2::LEFT_TOP,
        format!("{cur_rpm:.0} rpm"),
        FontId::monospace(theme::FONT_MIN),
        tc,
    );
    let g_fmt = viewkit::LiveNumFormat::for_scale(10.0, true);
    painter.text(
        Pos2::new(bl.right() - 12.0, bl.top() + 70.0),
        Align2::RIGHT_TOP,
        format!("{}g / {}g", g_fmt.fmt(t.a_long / 9.81), g_fmt.fmt(t.a_lat / 9.81)),
        FontId::monospace(theme::FONT_MIN),
        weak,
    );
    painter.text(
        Pos2::new(bl.left() + 12.0, bl.top() + 87.0),
        Align2::LEFT_TOP,
        viewkit::LiveNumFormat::for_scale(1000.0, true).fmt_with_unit(t.engine_torque, "N·m"),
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
        paint_hud_pill(&painter, br, pill_r, dark);

        let bar_h = 46.0;
        let bar_y = br.top() + 10.0;
        // Throttle vertical bar
        let thr_r = Rect::from_min_size(Pos2::new(br.left() + 16.0, bar_y), Vec2::new(16.0, bar_h));
        let thr_f = t.throttle.clamp(0.0, 1.0) as f32;
        painter.rect_filled(thr_r, r_sm, bar_bg);
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(thr_r.left(), thr_r.bottom() - bar_h * thr_f), thr_r.max),
            r_sm,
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
        painter.rect_filled(brk_r, r_sm, bar_bg);
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(brk_r.left(), brk_r.bottom() - bar_h * brk_f), brk_r.max),
            r_sm,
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
        painter.rect_filled(st_r, r_sm, bar_bg);
        let mid_x = st_r.center().x;
        let st_val = t.steering.clamp(-1.0, 1.0) as f32;
        let ind_x = mid_x - st_val * (st_r.width() * 0.5);
        let fill_r =
            Rect::from_min_max(Pos2::new(mid_x.min(ind_x), st_r.top()), Pos2::new(mid_x.max(ind_x), st_r.bottom()));
        painter.rect_filled(fill_r, r_sm, theme::accent(dark));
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
            let legend = "WASD / Arrows: drive  ·  Space: brake  ·  X: release  ·  P: pause  ·  R: reset";
            let g = painter.layout_no_wrap(legend.to_string(), FontId::proportional(theme::FONT_MIN), weak);
            let pill = Rect::from_center_size(
                Pos2::new(rect.center().x, rect.bottom() - pad - 12.0),
                g.size() + Vec2::new(18.0, 8.0),
            );
            if pill.left() > bl.right() + 8.0 && pill.right() < br.left() - 8.0 {
                paint_hud_pill(&painter, pill, pill_r, dark);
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
    let text = theme::ink_primary(dark);
    let weak = theme::ink_muted(dark);
    let accent = theme::accent(dark);

    let p_loss = mt.core_loss_w + mt.eddy_loss_w + mt.copper_loss_w;
    let mut lines: Vec<(&str, String)> = vec![
        ("Peak |B|", format!("{} T", viewkit::fmt_live(mt.peak_b_t, 1.0))),
        ("Energy W_m", format!("{} J", viewkit::fmt_live(mt.stored_energy_j, 1.0))),
    ];
    if p_loss > 1e-9 {
        lines.push(("Losses", format!("{} W", viewkit::fmt_live(p_loss, 1.0))));
    }
    if mt.max_em_force_or_torque > 1e-9 {
        lines.push(("EM force/torque", format!("{} N / N·m", viewkit::fmt_live(mt.max_em_force_or_torque, 1.0))));
    }
    let pad = 12.0;
    let w = 196.0;
    let h = 26.0 + lines.len() as f32 * 17.0 + 6.0;
    let box_r = Rect::from_min_size(Pos2::new(rect.left() + pad, rect.bottom() - pad - h), Vec2::new(w, h));
    paint_hud_pill(&painter, box_r, CornerRadius::same(theme::r_md()), dark);
    painter.text(
        Pos2::new(box_r.left() + 10.0, box_r.top() + 7.0),
        Align2::LEFT_TOP,
        "Magnetics live",
        theme::font_semibold(theme::FONT_MIN),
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
