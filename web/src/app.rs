//! The web UI: example gallery, model open / upload, app-style parameter panel, run with progress
//! and cancellation, multi-unit linked time-series plots, curves, interactive model map, result
//! tables and downloads. All data comes from omp-server (see `api` / `net`).

use crate::api::{self, CaseResult, Curve, CurveInfo, Example, Issue, ModelMap, Param, RunState, Series, Study, Values};
use crate::net;
use crate::theme;
use eframe::egui::{self, Align, Align2, CornerRadius, CursorIcon, FontId, Key, Layout, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use egui_plot::{GridInput, GridMark, HoverPosition, Legend, Line, Plot, PlotPoints};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::{Receiver, Sender, channel};

/// Result of one server call, tagged with what asked for it.
enum Msg {
    Examples(Result<Value, String>),
    Session { name: String, reply: Result<Value, String> },
    Params(Result<Value, String>),
    Patched(Result<Value, String>),
    Started(Result<Value, String>),
    Cancelled(Result<Value, String>),
    Status(Result<Value, String>),
    Results(Result<Value, String>),
    Series { case: usize, channels: Vec<usize>, reply: Result<Value, String> },
    Download { name: String, mime: &'static str, reply: net::Reply },
    Upload(Option<(String, Vec<u8>)>),
    Check(Result<Value, String>),
    StudySet(Result<Value, String>),
    Curve { case: usize, k: usize, reply: Result<Value, String> },
    Map(Result<Value, String>),
}

#[derive(PartialEq, Clone, Copy)]
enum Page {
    Gallery,
    Model,
}

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Plot,
    Table,
    Data,
    Curves,
    Map,
}

#[derive(PartialEq, Clone, Copy)]
enum ConnState {
    Connecting,
    Connected,
    AuthRequired,
    Disconnected,
}

const MAX_AUTO_POLL_ERRORS: u32 = 5;

struct Run {
    id: String,
    label: String,
    progress: Option<f32>,
    running: bool,
    cancelling: bool,
    poll_in_flight: bool,
    poll_paused: bool,
    poll_errors: u32,
    poll_error_msg: String,
    next_poll: f64,
    log: Vec<String>,
}

/// Refused out-of-range typed value kept in egui temporary memory until edited or reverted.
#[derive(Clone, Copy, Default)]
struct RefusedNum {
    base: f64,
    bad: f64,
}

pub struct App {
    base: String,
    token: String,
    show_token: bool,
    conn: ConnState,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    ctx: egui::Context,
    page: Page,
    tab: Tab,
    user_chose_tab: bool,
    status: String,
    error: String,
    now: f64,

    show_left_panel: bool,
    show_right_panel: bool,

    examples: Vec<Example>,
    examples_loaded: bool,
    ex_filter: String,
    ex_topic: String,
    opening_example: Option<String>,

    session: Option<String>,
    model_name: String,
    params: Vec<Param>,
    case_names: Vec<String>,
    run: Option<Run>,
    study: Option<Study>,
    study_server: Option<Study>,
    /// Model check issues of the open session (`None` until checked).
    issues: Option<Vec<Issue>>,
    map: Option<ModelMap>,
    map_pan: Vec2,
    map_zoom: f32,
    map_fitted: bool,

    curve_list: Vec<(usize, Vec<CurveInfo>)>,
    /// Loaded curves by (case, index).
    curves: BTreeMap<(usize, usize), Curve>,
    curve_loading: BTreeSet<(usize, usize)>,
    curve_sel: Option<usize>,
    reset_curve_plot: bool,

    results: Vec<CaseResult>,
    case_sel: usize,
    /// Loaded series of the selected case by channel index.
    series: BTreeMap<usize, Series>,
    series_loading: BTreeSet<usize>,
    selected: BTreeSet<usize>,
    ch_filter: String,
    table_filter: String,
    reset_series_plots: bool,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install(&cc.egui_ctx);
        let (tx, rx) = channel();
        let mut app = Self {
            base: net::default_base(),
            token: String::new(),
            show_token: false,
            conn: ConnState::Connecting,
            tx,
            rx,
            ctx: cc.egui_ctx.clone(),
            page: Page::Gallery,
            tab: Tab::Map,
            user_chose_tab: false,
            status: String::new(),
            error: String::new(),
            now: 0.0,
            show_left_panel: true,
            show_right_panel: true,
            examples: Vec::new(),
            examples_loaded: false,
            ex_filter: String::new(),
            ex_topic: String::new(),
            opening_example: None,
            session: None,
            model_name: String::new(),
            params: Vec::new(),
            case_names: Vec::new(),
            run: None,
            study: None,
            study_server: None,
            issues: None,
            map: None,
            map_pan: Vec2::ZERO,
            map_zoom: 1.0,
            map_fitted: false,
            curve_list: Vec::new(),
            curves: BTreeMap::new(),
            curve_loading: BTreeSet::new(),
            curve_sel: None,
            reset_curve_plot: false,
            results: Vec::new(),
            case_sel: 0,
            series: BTreeMap::new(),
            series_loading: BTreeSet::new(),
            selected: BTreeSet::new(),
            ch_filter: String::new(),
            table_filter: String::new(),
            reset_series_plots: false,
        };
        app.load_examples();
        app
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}{}", self.base.trim_end_matches('/'), api::API, path)
    }

    /// Callback that wraps a reply into a message and wakes the UI.
    /// Boxed (not `impl`) so the callback does not borrow `self`.
    fn sink<T: 'static>(&self, wrap: impl FnOnce(T) -> Msg + Send + 'static) -> Box<dyn FnOnce(T) + Send> {
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        Box::new(move |r| {
            let _ = tx.send(wrap(r));
            ctx.request_repaint();
        })
    }

    fn json_sink(&self, wrap: impl FnOnce(Result<Value, String>) -> Msg + Send + 'static) -> Box<dyn FnOnce(net::Reply) + Send> {
        self.sink(move |r: net::Reply| wrap(r.and_then(|b| api::parse_json(&b))))
    }

    fn update_conn_from_err(&mut self, err: &str) {
        if err.contains("HTTP 401") || err.contains("HTTP 403") {
            self.conn = ConnState::AuthRequired;
        } else if !err.starts_with("HTTP ") {
            self.conn = ConnState::Disconnected;
        }
    }

    // ------------------------------------------------------------ requests

    fn reconnect(&mut self) {
        net::set_token(&self.token);
        self.load_examples();
        if self.session.is_some() {
            self.load_params();
            self.load_check();
        }
    }

    fn load_examples(&mut self) {
        self.error.clear();
        self.conn = ConnState::Connecting;
        self.examples_loaded = false;
        net::get(self.url("/examples"), self.json_sink(Msg::Examples));
    }

    fn open_example(&mut self, ex: &Example) {
        if self.opening_example.is_some() {
            return;
        }
        self.error.clear();
        self.opening_example = Some(ex.id.clone());
        self.status = format!("Opening {} ...", ex.name);
        let body = serde_json::json!({ "example": ex.id }).to_string();
        let name = ex.name.clone();
        net::post(self.url("/sessions"), body, self.json_sink(move |reply| Msg::Session { name, reply }));
    }

    fn upload(&mut self) {
        net::pick_file(&["json", "omp"], self.sink(Msg::Upload));
    }

    fn open_uploaded(&mut self, name: String, data: Vec<u8>) {
        self.error.clear();
        match serde_json::from_slice::<Value>(&data) {
            Ok(model) => {
                self.opening_example = Some("__upload__".into());
                self.status = format!("Uploading {name} ...");
                let body = serde_json::json!({ "model": model }).to_string();
                net::post(self.url("/sessions"), body, self.json_sink(move |reply| Msg::Session { name, reply }));
            }
            Err(e) => self.error = format!("{name}: not valid JSON ({e})"),
        }
    }

    fn load_params(&mut self) {
        if let Some(sid) = &self.session {
            net::get(self.url(&format!("/sessions/{}/params", net::encode(sid))), self.json_sink(Msg::Params));
        }
    }

    fn load_check(&mut self) {
        if let Some(sid) = &self.session {
            self.error.clear();
            net::get(self.url(&format!("/sessions/{}/check", net::encode(sid))), self.json_sink(Msg::Check));
        }
    }

    fn load_map(&mut self) {
        if let Some(sid) = &self.session {
            net::get(self.url(&format!("/sessions/{}/map", net::encode(sid))), self.json_sink(Msg::Map));
        }
    }

    /// Loads curve `k` of the selected case unless it is already loaded or in flight.
    fn load_curve(&mut self, k: usize) {
        let Some(r) = &self.run else { return };
        let case = self.case_index();
        if self.curves.contains_key(&(case, k)) || self.curve_loading.contains(&(case, k)) {
            return;
        }
        self.curve_loading.insert((case, k));
        let url = self.url(&format!("/runs/{}/cases/{case}/curves/{k}?max_points=4000", net::encode(&r.id)));
        net::get(url, self.json_sink(move |reply| Msg::Curve { case, k, reply }));
    }

    /// Sends the edited study (if time-stepping & modified), then the edited parameters, then starts the run.
    fn start_run(&mut self) {
        let Some(sid) = self.session.clone() else { return };
        self.error.clear();
        self.status = "Starting run ...".into();
        let study_body = self
            .study
            .as_ref()
            .filter(|s| s.is_time_stepping() && self.study_server.as_ref() != Some(*s))
            .map(api::study_body);
        match study_body {
            Some(body) => net::put(self.url(&format!("/sessions/{}/study", net::encode(&sid))), body, self.json_sink(Msg::StudySet)),
            None => self.send_params_then_run(),
        }
    }

    fn cancel_run(&mut self) {
        let Some(r) = &mut self.run else { return };
        if !r.running || r.cancelling {
            return;
        }
        r.cancelling = true;
        r.label = "cancelling".into();
        let id = r.id.clone();
        self.error.clear();
        self.status = "Cancelling run ...".into();
        let url = self.url(&format!("/runs/{}", net::encode(&id)));
        net::delete(url, self.json_sink(Msg::Cancelled));
    }

    fn retry_status(&mut self) {
        if let Some(r) = &mut self.run {
            r.poll_errors = 0;
            r.poll_paused = false;
            r.poll_error_msg.clear();
            r.next_poll = 0.0;
        }
        self.error.clear();
        self.poll_run();
    }

    fn send_params_then_run(&mut self) {
        let Some(sid) = self.session.clone() else { return };
        if self.params.iter().any(Param::dirty) {
            let body = api::patch_body(&self.params);
            net::patch(self.url(&format!("/sessions/{}/params", net::encode(&sid))), body, self.json_sink(Msg::Patched));
        } else {
            self.post_run(&sid);
        }
    }

    fn post_run(&mut self, sid: &str) {
        net::post(self.url(&format!("/sessions/{}/runs", net::encode(sid))), "{}".into(), self.json_sink(Msg::Started));
    }

    fn poll_run(&mut self) {
        let Some(id) = self.run.as_mut().map(|r| {
            r.poll_in_flight = true;
            r.id.clone()
        }) else {
            return;
        };
        let url = self.url(&format!("/runs/{}", net::encode(&id)));
        net::get(url, self.json_sink(Msg::Status));
    }

    fn load_results(&mut self) {
        if let Some(r) = &self.run {
            net::get(self.url(&format!("/runs/{}/results", net::encode(&r.id))), self.json_sink(Msg::Results));
        }
    }

    /// Time series of channels (by index) of the selected case; the server decimates long series.
    fn load_series(&mut self, channels: &[usize]) {
        let (Some(r), false) = (&self.run, channels.is_empty()) else { return };
        let case = self.case_index();
        let pending: Vec<usize> = channels
            .iter()
            .copied()
            .filter(|ch| !self.series.contains_key(ch) && !self.series_loading.contains(ch))
            .collect();
        if pending.is_empty() {
            return;
        }
        for &ch in &pending {
            self.series_loading.insert(ch);
        }
        let list: Vec<String> = pending.iter().map(usize::to_string).collect();
        let url = self.url(&format!("/runs/{}/cases/{case}/series?channels={}&max_points=4000", net::encode(&r.id), list.join(",")));
        net::get(url, self.json_sink(move |reply| Msg::Series { case, channels: pending, reply }));
    }

    /// Downloads a server-side export (`path` is relative to the run) and hands it to the browser / disk.
    fn download(&mut self, path: &str, name: &str, mime: &'static str) {
        let Some(r) = &self.run else { return };
        self.error.clear();
        self.status = format!("Downloading {name} ...");
        let url = self.url(&format!("/runs/{}/{path}", net::encode(&r.id)));
        let name = name.to_owned();
        net::get(url, self.sink(move |reply| Msg::Download { name, mime, reply }));
    }

    fn case_index(&self) -> usize {
        self.results.get(self.case_sel).map(|c| c.index).unwrap_or(0)
    }

    fn select_case(&mut self, i: usize) {
        self.case_sel = i;
        self.series.clear();
        self.series_loading.clear();
        self.curve_sel = self
            .curve_list
            .iter()
            .find(|(c, _)| Some(*c) == self.results.get(i).map(|r| r.index))
            .and_then(|(_, l)| l.first().map(|c| c.index));
        if let Some(k) = self.curve_sel {
            self.load_curve(k);
        }
        let first: Vec<usize> = self
            .results
            .get(i)
            .filter(|c| c.samples > 0)
            .map(|c| c.channels.iter().take(3).map(|ch| ch.index).collect())
            .unwrap_or_default();
        self.selected = first.iter().copied().collect();
        self.load_series(&first);
    }

    fn tab_has_data(&self, tab: Tab) -> bool {
        let case = self.results.get(self.case_sel).or_else(|| self.results.first());
        match tab {
            Tab::Map => true,
            Tab::Plot | Tab::Data => case.is_some_and(|c| !c.channels.is_empty() && c.samples > 0),
            Tab::Curves => self.curve_list.iter().any(|(_, l)| !l.is_empty()),
            Tab::Table => case.is_some_and(|c| !c.channels.is_empty() || !c.metrics.is_empty()),
        }
    }

    fn best_results_tab(&self) -> Tab {
        if self.tab_has_data(Tab::Plot) {
            Tab::Plot
        } else if self.tab_has_data(Tab::Curves) {
            Tab::Curves
        } else if self.tab_has_data(Tab::Table) {
            Tab::Table
        } else {
            Tab::Map
        }
    }

    // ------------------------------------------------------------ messages

    fn pump(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Examples(r) => match r {
                    Ok(v) => {
                        self.conn = ConnState::Connected;
                        self.examples = api::examples(&v);
                        self.examples_loaded = true;
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.error = format!("Example list: {e}");
                    }
                },
                Msg::Upload(Some((name, data))) => self.open_uploaded(name, data),
                Msg::Upload(None) => {}
                Msg::Session { name, reply } => {
                    self.opening_example = None;
                    match reply {
                        Ok(v) => {
                            self.conn = ConnState::Connected;
                            match api::session(&v) {
                                Some((id, n)) => {
                                    self.session = Some(id);
                                    self.model_name = if n.is_empty() { name } else { n };
                                    self.params.clear();
                                    self.study = api::study(&v);
                                    self.study_server = self.study.clone();
                                    self.issues = None;
                                    self.map = None;
                                    self.map_fitted = false;
                                    self.curve_list.clear();
                                    self.curves.clear();
                                    self.curve_loading.clear();
                                    self.curve_sel = None;
                                    self.run = None;
                                    self.results.clear();
                                    self.series.clear();
                                    self.series_loading.clear();
                                    self.selected.clear();
                                    self.tab = Tab::Map;
                                    self.user_chose_tab = false;
                                    self.page = Page::Model;
                                    self.status = format!("Opened {}", self.model_name);
                                    self.load_params();
                                    self.load_check();
                                    self.load_map();
                                }
                                None => self.error = "Server answered without a session id.".into(),
                            }
                        }
                        Err(e) => {
                            self.update_conn_from_err(&e);
                            self.status.clear();
                            self.error = format!("Open model: {e}");
                        }
                    }
                }
                Msg::Params(r) => match r {
                    Ok(v) => {
                        self.conn = ConnState::Connected;
                        let p = api::params(&v);
                        self.params = p.params;
                        self.case_names = p.cases;
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.error = format!("Parameters: {e}");
                    }
                },
                Msg::Patched(reply) => match reply {
                    Ok(_) => {
                        self.conn = ConnState::Connected;
                        for p in &mut self.params {
                            p.server = p.value.clone();
                        }
                        if let Some(sid) = self.session.clone() {
                            self.post_run(&sid);
                        }
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.status.clear();
                        self.error = format!("Set parameters: {e}");
                    }
                },
                Msg::Check(r) => match r {
                    Ok(v) => {
                        self.conn = ConnState::Connected;
                        self.issues = Some(api::check(&v));
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.error = format!("Model check: {e}");
                    }
                },
                Msg::Map(r) => match r {
                    Ok(v) => {
                        self.conn = ConnState::Connected;
                        self.map = Some(api::model_map(&v));
                        self.map_fitted = false;
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.error = format!("Model map: {e}");
                    }
                },
                Msg::StudySet(reply) => match reply {
                    Ok(_) => {
                        self.conn = ConnState::Connected;
                        self.study_server = self.study.clone();
                        self.send_params_then_run();
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.status.clear();
                        self.error = format!("Set study: {e}");
                    }
                },
                Msg::Curve { case, k, reply } => {
                    self.curve_loading.remove(&(case, k));
                    match reply {
                        Ok(v) => {
                            self.conn = ConnState::Connected;
                            self.curves.insert((case, k), api::curve(&v));
                        }
                        Err(e) => {
                            self.update_conn_from_err(&e);
                            self.error = format!("Curve: {e}");
                        }
                    }
                }
                Msg::Started(r) => match r.map(|v| api::run_id(&v)) {
                    Ok(Some(id)) => {
                        self.conn = ConnState::Connected;
                        self.run = Some(Run {
                            id,
                            label: "queued".into(),
                            progress: None,
                            running: true,
                            cancelling: false,
                            poll_in_flight: false,
                            poll_paused: false,
                            poll_errors: 0,
                            poll_error_msg: String::new(),
                            next_poll: 0.0,
                            log: Vec::new(),
                        });
                        self.results.clear();
                        self.curve_list.clear();
                        self.curves.clear();
                        self.curve_loading.clear();
                        self.series.clear();
                        self.series_loading.clear();
                        self.selected.clear();
                        self.status = "Run queued".into();
                    }
                    Ok(None) => {
                        self.status.clear();
                        self.error = "Server answered without a run id.".into();
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.status.clear();
                        self.error = format!("Run: {e}");
                    }
                },
                Msg::Cancelled(reply) => match reply {
                    Ok(_) => {
                        self.conn = ConnState::Connected;
                        if let Some(run) = &mut self.run {
                            run.label = "cancelling".into();
                            run.next_poll = 0.0;
                        }
                        self.status = "Cancellation requested".into();
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        if let Some(run) = &mut self.run {
                            run.cancelling = false;
                        }
                        self.error = format!("Cancel run: {e}");
                    }
                },
                Msg::Status(r) => {
                    let mut load = false;
                    let mut poll_err_text: Option<String> = None;
                    if let Some(run) = &mut self.run {
                        run.poll_in_flight = false;
                        match r {
                            Ok(v) => {
                                self.conn = ConnState::Connected;
                                run.poll_errors = 0;
                                run.poll_paused = false;
                                run.poll_error_msg.clear();
                                let s = api::run_status(&v);
                                run.progress = s.progress;
                                run.log = s.log_tail;
                                match s.state {
                                    RunState::Running => {
                                        run.label = s.label;
                                        self.status = format!("Run {}", run.label);
                                    }
                                    RunState::Done => {
                                        run.label = s.label;
                                        run.running = false;
                                        run.cancelling = false;
                                        run.progress = Some(1.0);
                                        load = true;
                                    }
                                    RunState::Failed => {
                                        // A failed run keeps results of cases that finished.
                                        load = s.label == "failed";
                                        run.label = s.label;
                                        run.running = false;
                                        run.cancelling = false;
                                        if run.label == "cancelled" {
                                            self.status = "Run cancelled".into();
                                        } else {
                                            self.error = if s.error.is_empty() {
                                                format!("Run {}", run.label)
                                            } else {
                                                format!("Run {}: {}", run.label, s.error)
                                            };
                                            self.status.clear();
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                run.poll_errors += 1;
                                run.poll_error_msg = e.clone();
                                if run.poll_errors >= MAX_AUTO_POLL_ERRORS {
                                    run.poll_paused = true;
                                    poll_err_text = Some(format!(
                                        "Run status unreachable after {} attempts: {e}. Use Retry status to check again.",
                                        run.poll_errors
                                    ));
                                } else {
                                    let backoff = 1.5 * (run.poll_errors as f64);
                                    run.next_poll = self.now + backoff;
                                    poll_err_text = Some(format!(
                                        "Run status check failed (retry {}/{}): {e}",
                                        run.poll_errors, MAX_AUTO_POLL_ERRORS
                                    ));
                                }
                            }
                        }
                    }
                    if let Some(err) = poll_err_text {
                        self.update_conn_from_err(&err);
                        self.error = err;
                    }
                    if load {
                        self.status = "Finished, loading results ...".into();
                        self.load_results();
                    }
                }
                Msg::Results(r) => match r {
                    Ok(v) => {
                        self.conn = ConnState::Connected;
                        self.results = api::results(&v);
                        self.curve_list = api::curve_infos(&v);
                        self.curves.clear();
                        self.curve_loading.clear();
                        self.status = format!("Loaded {} case(s)", self.results.len());
                        self.select_case(0);
                        // Respect the user's tab choice if it has data (or Map); otherwise pick the best populated tab.
                        if !self.user_chose_tab || !self.tab_has_data(self.tab) {
                            self.tab = self.best_results_tab();
                        }
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.error = format!("Results: {e}");
                    }
                },
                Msg::Series { case, channels, reply } => {
                    if case == self.case_index() {
                        for ch in channels {
                            self.series_loading.remove(&ch);
                        }
                    }
                    match reply {
                        Ok(v) => {
                            self.conn = ConnState::Connected;
                            if case == self.case_index() {
                                self.series.extend(api::series(&v));
                            }
                        }
                        Err(e) => {
                            self.update_conn_from_err(&e);
                            self.error = format!("Series: {e}");
                        }
                    }
                }
                Msg::Download { name, mime, reply } => match reply {
                    Ok(b) => {
                        self.conn = ConnState::Connected;
                        let r = net::save_bytes(&name, mime, &b);
                        self.report(r);
                    }
                    Err(e) => {
                        self.update_conn_from_err(&e);
                        self.status.clear();
                        self.error = format!("Download {name}: {e}");
                    }
                },
            }
        }
    }

    fn drive_polling(&mut self, now: f64) {
        let due = matches!(
            &self.run,
            Some(r) if r.running && !r.poll_paused && !r.poll_in_flight && now >= r.next_poll
        );
        if due {
            if let Some(r) = &mut self.run {
                r.next_poll = now + 0.5;
            }
            self.poll_run();
        }
        if matches!(&self.run, Some(r) if r.running && !r.poll_paused) {
            self.ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let run_pressed = ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::Enter));
        if run_pressed
            && self.page == Page::Model
            && self.session.is_some()
            && !matches!(&self.run, Some(r) if r.running)
        {
            self.start_run();
        }

        if !egui::Popup::is_any_open(ctx) && ctx.input(|i| i.key_pressed(Key::Escape)) {
            if !self.error.is_empty() {
                self.error.clear();
            } else if self.page == Page::Gallery {
                if !self.ex_filter.is_empty() {
                    self.ex_filter.clear();
                } else if !self.ex_topic.is_empty() {
                    self.ex_topic.clear();
                }
            } else if self.page == Page::Model {
                if self.tab == Tab::Table && !self.table_filter.is_empty() {
                    self.table_filter.clear();
                } else if !self.ch_filter.is_empty() {
                    self.ch_filter.clear();
                }
            }
        }
    }

    fn toggle_channel(&mut self, index: usize, on: bool) {
        if on {
            self.selected.insert(index);
            if !self.series.contains_key(&index) {
                self.load_series(&[index]);
            }
        } else {
            self.selected.remove(&index);
        }
    }

    fn report(&mut self, r: Result<String, String>) {
        match r {
            Ok(m) => self.status = m,
            Err(e) => {
                self.status.clear();
                self.error = e;
            }
        }
    }

    // ------------------------------------------------------------ UI

    fn conn_pill(&self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let (dot_col, label, tip) = match self.conn {
            ConnState::Connected => (
                theme::success(dark),
                "Connected",
                format!("Connected to {}", self.base),
            ),
            ConnState::Connecting => (
                theme::info(dark),
                "Connecting",
                format!("Contacting {} ...", self.base),
            ),
            ConnState::AuthRequired => (
                theme::warn(dark),
                "Auth required",
                "Server rejected credentials (HTTP 401/403). Enter the --token value and press Enter.".to_owned(),
            ),
            ConnState::Disconnected => (
                theme::error(dark),
                "Disconnected",
                format!("Could not reach {}. Check the server URL and press Reload.", self.base),
            ),
        };
        let resp = egui::Frame::new()
            .fill(theme::card_fill(dark, false))
            .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(egui::Margin::symmetric(8, 2))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().circle_filled(dot_rect.center(), 4.0, dot_col);
                    ui.label(RichText::new(label).color(dot_col).size(11.5));
                });
            })
            .response;
        resp.on_hover_text(tip);
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let mut do_reconnect = false;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
            ui.label(RichText::new("OpenMultiPhysics").strong().size(15.0));
            ui.separator();
            ui.selectable_value(&mut self.page, Page::Gallery, "Examples");
            ui.add_enabled_ui(self.session.is_some(), |ui| {
                ui.selectable_value(&mut self.page, Page::Model, "Model");
            });
            if ui.button("Open file...").on_hover_text("Upload a model JSON / .omp file").clicked() {
                self.upload();
            }

            if self.page == Page::Model {
                ui.separator();
                let left_lbl = if self.show_left_panel { "Hide Params" } else { "Show Params" };
                if ui.selectable_label(self.show_left_panel, left_lbl).on_hover_text("Toggle parameters panel").clicked() {
                    self.show_left_panel = !self.show_left_panel;
                }
                if !self.results.is_empty() {
                    let right_lbl = if self.show_right_panel { "Hide Channels" } else { "Show Channels" };
                    if ui.selectable_label(self.show_right_panel, right_lbl).on_hover_text("Toggle channels panel").clicked() {
                        self.show_right_panel = !self.show_right_panel;
                    }
                }
            }

            ui.separator();
            self.conn_pill(ui);

            ui.label("Server");
            let url_resp = ui.add(
                egui::TextEdit::singleline(&mut self.base)
                    .desired_width(175.0)
                    .hint_text("http://127.0.0.1:8080"),
            );
            if url_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                do_reconnect = true;
            }

            let tok_resp = ui.add(
                egui::TextEdit::singleline(&mut self.token)
                    .password(!self.show_token)
                    .desired_width(90.0)
                    .hint_text("token"),
            );
            if tok_resp.changed() {
                net::set_token(&self.token);
            }
            if tok_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                do_reconnect = true;
            }
            if ui
                .small_button(if self.show_token { "Hide" } else { "Show" })
                .on_hover_text("Show or hide bearer token")
                .clicked()
            {
                self.show_token = !self.show_token;
            }
            if ui
                .button("Reload")
                .on_hover_text("Reconnect and reload examples and session state")
                .clicked()
            {
                do_reconnect = true;
            }

            theme::picker(ui);
        });
        if do_reconnect {
            self.reconnect();
        }

        if !self.error.is_empty() {
            ui.add_space(4.0);
            let err_col = theme::error(dark);
            egui::Frame::new()
                .fill(theme::card_fill(dark, false))
                .stroke(Stroke::new(1.0, err_col))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("Dismiss").on_hover_text("Dismiss error (Esc)").clicked() {
                                self.error.clear();
                            }
                            ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                                ui.add(egui::Label::new(RichText::new(&self.error).color(err_col)).wrap());
                            });
                        });
                    });
                });
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        ui.horizontal_wrapped(|ui| {
            if self.opening_example.is_some()
                || matches!(&self.run, Some(r) if r.running && !r.poll_paused)
                || !self.series_loading.is_empty()
                || !self.curve_loading.is_empty()
            {
                ui.spinner();
            }
            if !self.status.is_empty() {
                ui.label(RichText::new(&self.status).color(theme::info(dark)).size(11.5));
                if ui.small_button("\u{00d7}").on_hover_text("Clear status").clicked() {
                    self.status.clear();
                }
            } else if let Some(sid) = &self.session {
                ui.weak(format!("Session {sid} · Ctrl/Cmd+Enter to run · Esc to dismiss/clear"));
            } else {
                ui.weak("Select an example or open a model file to begin.");
            }
        });
    }

    fn gallery(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let topics: Vec<String> = self
            .examples
            .iter()
            .map(|e| e.topic.clone())
            .filter(|c| !c.is_empty())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        if self.opening_example.is_some() {
            egui::Frame::new()
                .fill(theme::card_fill(dark, false))
                .stroke(Stroke::new(1.0, theme::accent(dark)))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new(if self.status.is_empty() { "Opening model ..." } else { self.status.as_str() }).strong());
                    });
                });
            ui.add_space(4.0);
        }

        let q = self.ex_filter.to_lowercase();
        let hits: Vec<Example> = self
            .examples
            .iter()
            .filter(|e| {
                (self.ex_topic.is_empty() || e.topic == self.ex_topic)
                    && (q.is_empty()
                        || e.name.to_lowercase().contains(&q)
                        || e.info.to_lowercase().contains(&q)
                        || e.topic.to_lowercase().contains(&q))
            })
            .cloned()
            .collect();

        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.ex_filter)
                    .hint_text("Search examples ...")
                    .desired_width(240.0),
            );
            if !self.ex_filter.is_empty() || !self.ex_topic.is_empty() {
                if ui.button("Clear filters").on_hover_text("Clear search and topic filter (Esc)").clicked() {
                    self.ex_filter.clear();
                    self.ex_topic.clear();
                }
            }
            if self.examples_loaded {
                ui.weak(format!("Showing {} of {} examples", hits.len(), self.examples.len()));
            }
        });

        if !topics.is_empty() {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
                ui.selectable_value(&mut self.ex_topic, String::new(), "All topics");
                for c in &topics {
                    ui.selectable_value(&mut self.ex_topic, c.clone(), c.as_str());
                }
            });
        }
        ui.separator();

        if !self.examples_loaded {
            ui.horizontal(|ui| {
                if self.error.is_empty() {
                    ui.spinner();
                    ui.label("Loading examples ...");
                } else {
                    ui.label("Could not load examples. Check the server URL (and token) and press Reload.");
                }
            });
            return;
        }

        let opening_id = self.opening_example.clone();
        let busy = opening_id.is_some();
        let mut open: Option<Example> = None;

        egui::ScrollArea::vertical()
            .id_salt("gallery_scroll")
            .auto_shrink([false; 2])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(10.0, 10.0);
                    let card_size = Vec2::new(264.0, 114.0);
                    for e in &hits {
                        let is_opening = opening_id.as_deref() == Some(e.id.as_str());
                        let (rect, resp) = ui.allocate_exact_size(
                            card_size,
                            if busy { Sense::hover() } else { Sense::click() },
                        );
                        let hovered = !busy && resp.hovered();
                        let fill = theme::card_fill(dark, hovered || is_opening);
                        let stroke_col = if is_opening || hovered {
                            theme::accent(dark)
                        } else {
                            theme::card_stroke(dark)
                        };
                        ui.painter().rect(
                            rect,
                            CornerRadius::same(6),
                            fill,
                            Stroke::new(if hovered || is_opening { 1.5 } else { 1.0 }, stroke_col),
                            StrokeKind::Inside,
                        );

                        let inner = rect.shrink2(Vec2::new(10.0, 8.0));
                        let mut child = ui.new_child(
                            egui::UiBuilder::new()
                                .max_rect(inner)
                                .layout(Layout::top_down(Align::LEFT)),
                        );
                        child.set_clip_rect(inner.intersect(ui.clip_rect()));
                        child.add(egui::Label::new(RichText::new(&e.name).strong()).truncate().selectable(false));
                        if !e.topic.is_empty() {
                            child.add(egui::Label::new(RichText::new(&e.topic).weak().size(11.5)).truncate().selectable(false));
                        }
                        if !e.info.is_empty() {
                            child.add_space(2.0);
                            child.add(egui::Label::new(RichText::new(&e.info).size(11.5)).wrap().selectable(false));
                        }
                        child.with_layout(Layout::bottom_up(Align::RIGHT), |ui| {
                            if is_opening {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Label::new(RichText::new("Opening ...").color(theme::accent(dark)).strong().size(11.5))
                                            .selectable(false),
                                    );
                                    ui.spinner();
                                });
                            } else {
                                let action_col = if busy {
                                    ui.visuals().weak_text_color()
                                } else {
                                    theme::accent(dark)
                                };
                                ui.add(
                                    egui::Label::new(RichText::new("Open \u{2192}").color(action_col).size(11.5))
                                        .selectable(false),
                                );
                            }
                        });

                        let resp = if !busy {
                            resp.on_hover_cursor(CursorIcon::PointingHand)
                                .on_hover_text(format!("Open {}", e.name))
                        } else {
                            resp
                        };
                        if !busy && resp.clicked() {
                            open = Some(e.clone());
                        }
                    }
                });
                if hits.is_empty() {
                    ui.add_space(12.0);
                    ui.weak("No example matches the active filter.");
                }
            });

        if let Some(e) = open {
            self.open_example(&e);
        }
    }

    fn param_panel(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("\u{00ab}").on_hover_text("Collapse parameters panel").clicked() {
                    self.show_left_panel = false;
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let title = if self.model_name.is_empty() { "Model" } else { self.model_name.as_str() };
                    ui.add(egui::Label::new(RichText::new(title).strong().size(15.0)).truncate()).on_hover_text(title);
                });
            });
        });
        ui.add_space(4.0);

        let running = matches!(&self.run, Some(r) if r.running);
        let cancelling = matches!(&self.run, Some(r) if r.cancelling);
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(!running && self.session.is_some(), egui::Button::new("Run"))
                .on_hover_text("Run study (Ctrl/Cmd+Enter)")
                .clicked()
            {
                self.start_run();
            }
            if running {
                if ui
                    .add_enabled(!cancelling, egui::Button::new(RichText::new("Cancel").color(theme::error(dark))))
                    .on_hover_text("Cancel the active simulation run")
                    .clicked()
                {
                    self.cancel_run();
                }
            }
            if ui
                .add_enabled(
                    self.params.iter().any(Param::dirty) || self.study != self.study_server,
                    egui::Button::new("Reset"),
                )
                .on_hover_text("Revert edited parameters and study settings")
                .clicked()
            {
                for p in &mut self.params {
                    p.value = p.server.clone();
                }
                self.study = self.study_server.clone();
            }
            if ui
                .add_enabled(self.session.is_some(), egui::Button::new("Check"))
                .on_hover_text("Check the model for errors and warnings")
                .clicked()
            {
                self.load_check();
            }
        });

        self.check_list(ui);
        self.study_editor(ui);

        let mut retry_clicked = false;
        if let Some(r) = &self.run {
            ui.add_space(4.0);
            let bar = match r.progress {
                Some(p) => egui::ProgressBar::new(p).show_percentage(),
                None => egui::ProgressBar::new(0.0).animate(r.running && !r.poll_paused),
            };
            let bar_text = if r.poll_paused {
                format!("{} (polling paused)", r.label)
            } else {
                r.label.clone()
            };
            ui.add(bar.text(bar_text));
            if r.running && (r.poll_errors > 0 || r.poll_paused) {
                ui.horizontal_wrapped(|ui| {
                    let msg = if r.poll_paused {
                        "Status polling paused after errors.".to_owned()
                    } else {
                        format!("Poll error ({}/{})", r.poll_errors, MAX_AUTO_POLL_ERRORS)
                    };
                    let lbl = ui.colored_label(theme::warn(dark), msg);
                    if !r.poll_error_msg.is_empty() {
                        lbl.on_hover_text(&r.poll_error_msg);
                    }
                    if ui.small_button("Retry status").on_hover_text("Poll run status now").clicked() {
                        retry_clicked = true;
                    }
                });
            }
            if !r.log.is_empty() {
                egui::CollapsingHeader::new("Solver Log").id_salt("run_log").show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("run_log_scroll")
                        .max_height(150.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for l in &r.log {
                                ui.label(RichText::new(l).font(FontId::monospace(11.5)));
                            }
                        });
                });
            }
        }
        if retry_clicked {
            self.retry_status();
        }

        ui.separator();
        ui.label(RichText::new("Parameters").strong());
        if self.params.is_empty() {
            ui.weak("This model exposes no parameters.");
            return;
        }
        let case_names = self.case_names.clone();
        let multi_case = case_names.len() > 1;
        egui::ScrollArea::vertical()
            .id_salt("params_scroll")
            .auto_shrink([false; 2])
            .show(ui, |ui| {
                for p in &mut self.params {
                    let label_rt = if p.dirty() {
                        RichText::new(format!("{} *", p.name)).color(theme::warn(dark)).strong()
                    } else {
                        RichText::new(&p.name)
                    };
                    let r = ui.label(label_rt);
                    if !p.description.is_empty() {
                        r.on_hover_text(&p.description);
                    }
                    let unit = if p.unit.is_empty() { String::new() } else { format!(" {}", p.unit) };
                    match &mut p.value {
                        Values::Num(vals) => {
                            if multi_case {
                                egui::Grid::new(("param_cases", &p.name))
                                    .num_columns(2)
                                    .spacing(Vec2::new(8.0, 3.0))
                                    .show(ui, |ui| {
                                        for (i, x) in vals.iter_mut().enumerate() {
                                            let cname = case_names
                                                .get(i)
                                                .map(String::as_str)
                                                .unwrap_or("Case");
                                            ui.label(RichText::new(cname).weak().size(11.5));
                                            sci_drag(ui, x, 1e-9, f64::NEG_INFINITY, f64::INFINITY, false, &unit);
                                            ui.end_row();
                                        }
                                    });
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    for x in vals.iter_mut() {
                                        sci_drag(ui, x, 1e-9, f64::NEG_INFINITY, f64::INFINITY, false, &unit);
                                    }
                                });
                            }
                        }
                        Values::Choice(vals, options) => {
                            if multi_case {
                                egui::Grid::new(("param_choice_cases", &p.name))
                                    .num_columns(2)
                                    .spacing(Vec2::new(8.0, 3.0))
                                    .show(ui, |ui| {
                                        for (i, v) in vals.iter_mut().enumerate() {
                                            let cname = case_names
                                                .get(i)
                                                .map(String::as_str)
                                                .unwrap_or("Case");
                                            ui.label(RichText::new(cname).weak().size(11.5));
                                            egui::ComboBox::from_id_salt((&p.name, i))
                                                .selected_text(v.clone())
                                                .show_ui(ui, |ui| {
                                                    for o in options.iter() {
                                                        ui.selectable_value(v, o.clone(), o.as_str());
                                                    }
                                                });
                                            ui.end_row();
                                        }
                                    });
                            } else {
                                ui.horizontal_wrapped(|ui| {
                                    for (i, v) in vals.iter_mut().enumerate() {
                                        egui::ComboBox::from_id_salt((&p.name, i))
                                            .selected_text(v.clone())
                                            .show_ui(ui, |ui| {
                                                for o in options.iter() {
                                                    ui.selectable_value(v, o.clone(), o.as_str());
                                                }
                                            });
                                    }
                                });
                            }
                        }
                    }
                    ui.add_space(4.0);
                }
            });
    }

    fn check_list(&self, ui: &mut egui::Ui) {
        let Some(issues) = &self.issues else { return };
        let errors = issues.iter().filter(|i| i.error).count();
        let head = if issues.is_empty() {
            "Model check: no issues".to_owned()
        } else {
            format!("Model check: {errors} error(s), {} warning(s)", issues.len() - errors)
        };
        let colour = if errors > 0 {
            ui.visuals().error_fg_color
        } else if issues.is_empty() {
            theme::success(ui.visuals().dark_mode)
        } else {
            ui.visuals().warn_fg_color
        };
        egui::CollapsingHeader::new(RichText::new(head).color(colour))
            .id_salt("check")
            .default_open(!issues.is_empty())
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("check_issues_scroll")
                    .max_height(140.0)
                    .show(ui, |ui| {
                        for i in issues {
                            let col = if i.error { ui.visuals().error_fg_color } else { ui.visuals().warn_fg_color };
                            ui.add(egui::Label::new(RichText::new(i.text.as_str()).color(col)).wrap());
                        }
                    });
            });
    }

    /// Study settings editor; time-stepping fields are gated to transient studies.
    fn study_editor(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let dirty = self.study != self.study_server;
        let Some(s) = &mut self.study else { return };
        let kind_label = s.display_kind().to_owned();
        let title = if dirty {
            RichText::new(format!("Study: {kind_label} *")).color(theme::warn(dark))
        } else {
            RichText::new(format!("Study: {kind_label}"))
        };
        egui::CollapsingHeader::new(title).id_salt("study").show(ui, |ui| {
            if !s.is_time_stepping() {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "{kind_label} study — time-stepping parameters (end time, step) do not apply."
                        ))
                        .weak(),
                    )
                    .wrap(),
                );
                return;
            }
            egui::Grid::new("study_grid").num_columns(2).spacing(Vec2::new(10.0, 4.0)).show(ui, |ui| {
                ui.label("End time");
                sci_drag(ui, &mut s.t_end, 1e-9, 1e-12, f64::INFINITY, false, " s")
                    .on_hover_text("Simulation duration (> 0 s)");
                ui.end_row();

                ui.label("Step");
                sci_drag(ui, &mut s.dt, 1e-12, 1e-15, f64::INFINITY, false, " s")
                    .on_hover_text("Solver time step (> 0 s)");
                ui.end_row();

                ui.label("Output step");
                sci_drag(ui, &mut s.out_dt, 1e-12, 1e-15, f64::INFINITY, true, " s")
                    .on_hover_text("Output sampling interval (>= 0 s; 0 records every step)");
                ui.end_row();
            });
        });
    }

    fn channel_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.small_button("\u{00bb}").on_hover_text("Collapse channels panel").clicked() {
                    self.show_right_panel = false;
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.label(RichText::new("Channels").strong().size(15.0));
                });
            });
        });
        ui.add_space(4.0);
        ui.add(
            egui::TextEdit::singleline(&mut self.ch_filter)
                .hint_text("Filter channels ...")
                .desired_width(f32::INFINITY),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Clear selection").clicked() {
                self.selected.clear();
            }
            if !self.ch_filter.is_empty() && ui.small_button("Clear filter").clicked() {
                self.ch_filter.clear();
            }
            ui.weak(format!("{} selected", self.selected.len()));
        });
        ui.separator();
        let q = self.ch_filter.to_lowercase();
        let rows: Vec<(usize, String, bool)> = self
            .results
            .get(self.case_sel)
            .map(|c| {
                c.channels
                    .iter()
                    .map(|ch| (ch.index, ch.label_unit(), self.selected.contains(&ch.index)))
                    .filter(|(_, l, _)| q.is_empty() || l.to_lowercase().contains(&q))
                    .collect()
            })
            .unwrap_or_default();
        let mut toggles = Vec::new();
        egui::ScrollArea::vertical()
            .id_salt("channels_scroll")
            .auto_shrink([false; 2])
            .show(ui, |ui| {
                for (i, label, on) in &rows {
                    let mut v = *on;
                    if ui.checkbox(&mut v, label.as_str()).changed() {
                        toggles.push((*i, v));
                    }
                }
                if rows.is_empty() {
                    ui.weak("No channels match.");
                }
            });
        for (i, v) in toggles {
            self.toggle_channel(i, v);
        }
    }

    fn results(&mut self, ui: &mut egui::Ui) {
        let has = !self.results.is_empty();
        let mut pick: Option<usize> = None;
        let tab_before = self.tab;

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
            ui.selectable_value(&mut self.tab, Tab::Map, "Map");
            ui.add_enabled_ui(has, |ui| {
                ui.selectable_value(&mut self.tab, Tab::Plot, "Plot");
                ui.selectable_value(&mut self.tab, Tab::Table, "Table");
                ui.selectable_value(&mut self.tab, Tab::Data, "Data");
                ui.selectable_value(&mut self.tab, Tab::Curves, "Curves");
            });

            if self.results.len() > 1 {
                ui.separator();
                ui.label("Case");
                egui::ComboBox::from_id_salt("case_sel")
                    .selected_text(self.results[self.case_sel].name.as_str())
                    .show_ui(ui, |ui| {
                        for (i, c) in self.results.iter().enumerate() {
                            if ui.selectable_label(i == self.case_sel, c.name.as_str()).clicked() {
                                pick = Some(i);
                            }
                        }
                    });
            }

            if has {
                ui.separator();
                ui.weak("Download:");
                let case = self.case_index();
                if ui.button("CSV").on_hover_text("Results of this case (full resolution)").clicked() {
                    self.download(&format!("export?format=csv&case={case}"), "results.csv", "text/csv");
                }
                if ui.button("JSON").on_hover_text("Results of this case (full resolution)").clicked() {
                    self.download(&format!("export?format=json&case={case}"), "results.json", "application/json");
                }
                if ui.button(".ompr").on_hover_text("Model with results, opens in the desktop app").clicked() {
                    self.download("ompr", "results.ompr", "application/octet-stream");
                }
            }
        });

        if self.tab != tab_before {
            self.user_chose_tab = true;
        }
        if let Some(i) = pick {
            self.select_case(i);
        }
        if let Some(c) = self.results.get(self.case_sel)
            && !c.error.is_empty()
        {
            ui.add(egui::Label::new(RichText::new(format!("{}: {}", c.name, c.error)).color(ui.visuals().error_fg_color)).wrap());
        }
        ui.separator();
        if !has && self.tab != Tab::Map {
            ui.add_space(20.0);
            ui.vertical_centered(|ui| {
                if matches!(&self.run, Some(r) if r.running) {
                    ui.spinner();
                    ui.weak("Running simulation ...");
                } else {
                    ui.weak("Set parameters and press Run.");
                }
            });
            return;
        }
        match self.tab {
            Tab::Plot => self.plot(ui),
            Tab::Table => self.table(ui),
            Tab::Data => self.data(ui),
            Tab::Curves => self.curves_tab(ui),
            Tab::Map => self.map_tab(ui),
        }
    }

    /// Curves over an arbitrary axis (spectra, sweeps, characteristics) of the selected case.
    fn curves_tab(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let case = self.case_index();
        let list: Vec<CurveInfo> = self
            .curve_list
            .iter()
            .find(|(c, _)| *c == case)
            .map(|(_, l)| l.clone())
            .unwrap_or_default();
        if list.is_empty() {
            ui.weak("This case has no curves.");
            return;
        }
        let mut pick = None;
        ui.horizontal_wrapped(|ui| {
            ui.label("Curve");
            let text = list
                .iter()
                .find(|c| Some(c.index) == self.curve_sel)
                .map(CurveInfo::label)
                .unwrap_or_default();
            egui::ComboBox::from_id_salt("curve_sel")
                .selected_text(text)
                .width(300.0)
                .show_ui(ui, |ui| {
                    for c in &list {
                        if ui.selectable_label(Some(c.index) == self.curve_sel, c.label()).clicked() {
                            pick = Some(c.index);
                        }
                    }
                });
            if ui.button("Reset zoom").on_hover_text("Reset plot axes to fit all points").clicked() {
                self.reset_curve_plot = true;
            }
        });
        if let Some(k) = pick {
            self.curve_sel = Some(k);
            self.load_curve(k);
        }
        let Some(k) = self.curve_sel else { return };
        let Some(c) = self.curves.get(&(case, k)) else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak("Loading curve ...");
            });
            return;
        };

        let log_x = c.log_x;
        let log_y = c.log_y;
        let xl = if c.x_unit.is_empty() { c.x_name.clone() } else { format!("{} [{}]", c.x_name, c.x_unit) };
        let yl = if c.unit.is_empty() { c.name.clone() } else { format!("{} [{}]", c.name, c.unit) };
        let pts: Vec<[f64; 2]> = c
            .pts
            .iter()
            .filter(|p| (!log_x || p[0] > 0.0) && (!log_y || p[1] > 0.0))
            .map(|p| [if log_x { p[0].log10() } else { p[0] }, if log_y { p[1].log10() } else { p[1] }])
            .collect();
        let omitted = c.pts.len().saturating_sub(pts.len());
        if omitted > 0 {
            ui.weak(format!(
                "{omitted} non-positive point(s) (\u{2264} 0) omitted on logarithmic scale."
            ));
        }
        if pts.is_empty() {
            ui.weak("No plottable points in this curve.");
            return;
        }

        let name = c.name.clone();
        let line_col = theme::series_line(0, dark);
        let mut plot = Plot::new(("curve_plot", case, k, log_x, log_y))
            .legend(Legend::default())
            .allow_scroll(false)
            .allow_axis_zoom_drag(false)
            .x_axis_label(if log_x { format!("{xl} (log)") } else { xl })
            .y_axis_label(if log_y { format!("{yl} (log)") } else { yl })
            .label_formatter(move |pos: &HoverPosition<'_>| {
                let (label, pt) = match pos {
                    HoverPosition::NearDataPoint { plot_name, position, .. } => (*plot_name, *position),
                    HoverPosition::Elsewhere { position } => ("", *position),
                };
                let xv = if log_x { 10f64.powf(pt.x) } else { pt.x };
                let yv = if log_y { 10f64.powf(pt.y) } else { pt.y };
                let coords = format!("x = {}\ny = {}", theme::fmt2(xv), theme::fmt2(yv));
                Some(if label.is_empty() { coords } else { format!("{label}\n{coords}") })
            });

        if log_x {
            plot = plot
                .x_grid_spacer(log_marks)
                .x_axis_formatter(|m, _| theme::log_tick(m.value));
        } else {
            plot = plot.x_axis_formatter(|m, _| theme::fmt_tick(m.value, m.step_size));
        }
        if log_y {
            plot = plot
                .y_grid_spacer(log_marks)
                .y_axis_formatter(|m, _| theme::log_tick(m.value));
        } else {
            plot = plot.y_axis_formatter(|m, _| theme::fmt_tick(m.value, m.step_size));
        }
        if self.reset_curve_plot {
            plot = plot.reset();
            self.reset_curve_plot = false;
        }

        plot.show(ui, move |pu| {
            pu.line(Line::new(name, PlotPoints::from(pts)).color(line_col).width(1.8));
        });
    }

    /// Model map: interactive pan/zoom view of component boxes, wires, and notes.
    fn map_tab(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let Some(m) = self.map.clone() else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak("Loading the model map ...");
            });
            return;
        };
        if m.comps.is_empty() && m.notes.is_empty() {
            ui.weak("The model has no components.");
            return;
        }

        ui.horizontal_wrapped(|ui| {
            if ui.button("Fit").on_hover_text("Fit entire model map in view (or double-click canvas)").clicked() {
                self.map_fitted = false;
            }
            ui.weak(format!("{:.0}%", self.map_zoom * 100.0));
            ui.weak("· Drag to pan, scroll to zoom, double-click to fit");
        });
        ui.add_space(4.0);

        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = resp.rect;

        // Compute bounding box including components, wire control points, and notes.
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for c in &m.comps {
            for k in 0..2 {
                lo[k] = lo[k].min(c.pos[k] - c.size[k] * 0.5);
                hi[k] = hi[k].max(c.pos[k] + c.size[k] * 0.5);
            }
        }
        for w in &m.wires {
            for p in w {
                for k in 0..2 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        for (p, text) in &m.notes {
            let est_w = (text.chars().count() as f32 * 7.0).clamp(40.0, 240.0);
            lo[0] = lo[0].min(p[0]);
            hi[0] = hi[0].max(p[0] + est_w);
            lo[1] = lo[1].min(p[1]);
            hi[1] = hi[1].max(p[1] + 22.0);
        }
        if !lo[0].is_finite() || !hi[0].is_finite() {
            lo = [0.0, 0.0];
            hi = [100.0, 100.0];
        }

        if !self.map_fitted && rect.width() > 20.0 && rect.height() > 20.0 {
            let span = Vec2::new((hi[0] - lo[0]).max(10.0), (hi[1] - lo[1]).max(10.0));
            let inner = (rect.size() - Vec2::splat(32.0)).max(Vec2::splat(40.0));
            self.map_zoom = (inner.x / span.x).min(inner.y / span.y).clamp(0.1, 6.0);
            let mid = Vec2::new((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5);
            self.map_pan = rect.size() * 0.5 - mid * self.map_zoom;
            self.map_fitted = true;
        }
        if resp.dragged() {
            self.map_pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if (zd - 1.0).abs() > 1e-4 { zd } else { (scroll.y * 0.003).exp() };
            if (z - 1.0).abs() > 1e-4
                && let Some(p) = resp.hover_pos()
            {
                let before = (p - rect.min - self.map_pan) / self.map_zoom;
                self.map_zoom = (self.map_zoom * z).clamp(0.05, 20.0);
                self.map_pan = p - rect.min - before * self.map_zoom;
            }
        }
        if resp.double_clicked() {
            self.map_fitted = false;
        }

        let to = |p: [f32; 2]| rect.min + self.map_pan + Vec2::new(p[0], p[1]) * self.map_zoom;
        let v = ui.visuals().clone();
        let canvas_painter = painter.with_clip_rect(rect);

        // Subtle background surface for the map canvas.
        canvas_painter.rect(
            rect,
            CornerRadius::same(4),
            v.extreme_bg_color,
            Stroke::new(1.0, theme::card_stroke(dark)),
            StrokeKind::Inside,
        );

        let wire_col = v.widgets.noninteractive.fg_stroke.color.gamma_multiply(0.55);
        for w in &m.wires {
            let line: Vec<Pos2> = w.iter().map(|p| to(*p)).collect();
            canvas_painter.add(egui::Shape::line(line, Stroke::new(1.5, wire_col)));
        }

        // Enforce >= 11 pt font floor everywhere on the map.
        let font = FontId::proportional((11.5 * self.map_zoom).clamp(11.0, 16.0));
        let hover_pos = resp.hover_pos();
        let mut hovered_tip: Option<String> = None;

        for c in &m.comps {
            let r = Rect::from_center_size(to(c.pos), Vec2::new(c.size[0], c.size[1]) * self.map_zoom);
            if !r.intersects(rect) {
                continue;
            }
            let hovered = hover_pos.is_some_and(|p| r.contains(p));
            if hovered {
                hovered_tip = Some(format!("{} ({})", c.name, c.kind));
            }
            let fill = theme::card_fill(dark, hovered);
            let border = if hovered { theme::accent(dark) } else { theme::card_stroke(dark) };
            canvas_painter.rect(
                r,
                CornerRadius::same(4),
                fill,
                Stroke::new(if hovered { 1.5 } else { 1.0 }, border),
                StrokeKind::Inside,
            );
            let clip = r.shrink(3.0).intersect(rect);
            if clip.is_positive() {
                canvas_painter.with_clip_rect(clip).text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    &c.name,
                    font.clone(),
                    v.text_color(),
                );
            }
        }
        for (p, text) in &m.notes {
            canvas_painter.text(to(*p), Align2::LEFT_TOP, text, font.clone(), v.weak_text_color());
        }
        if let Some(tip) = hovered_tip {
            resp.on_hover_text(tip);
        }
    }

    /// (label_unit, unit, series) of the selected channels that are loaded, in channel order.
    fn loaded(&self) -> Vec<(String, String, &Series)> {
        let Some(c) = self.results.get(self.case_sel) else { return Vec::new() };
        c.channels
            .iter()
            .filter(|ch| self.selected.contains(&ch.index))
            .filter_map(|ch| self.series.get(&ch.index).map(|s| (ch.label_unit(), ch.unit.clone(), s)))
            .collect()
    }

    fn plot(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        if self.selected.is_empty() {
            ui.weak("Select channels on the right.");
            return;
        }
        let loaded = self.loaded();
        if loaded.is_empty() {
            if !self.series_loading.is_empty() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.weak("Loading series ...");
                });
            } else {
                ui.weak("Selected channels have no time-series samples.");
            }
            return;
        }

        // Group selected channels by physical unit so Volts, Amperes, Kelvin, etc. never share a Y axis.
        let mut by_unit: BTreeMap<String, Vec<(usize, String, Vec<[f64; 2]>)>> = BTreeMap::new();
        for (ci, (label, unit, s)) in loaded.into_iter().enumerate() {
            let pts: Vec<[f64; 2]> = s
                .x
                .iter()
                .zip(&s.y)
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .map(|(x, y)| [*x, *y])
                .collect();
            by_unit.entry(unit).or_default().push((ci, label, pts));
        }

        let unit_count = by_unit.len();
        ui.horizontal_wrapped(|ui| {
            if ui.button("Reset zoom").on_hover_text("Reset all plots to fit data").clicked() {
                self.reset_series_plots = true;
            }
            if !self.series_loading.is_empty() {
                ui.spinner();
                ui.weak("Loading series ...");
            }
            ui.weak(format!(
                "{unit_count} unit group(s) · linked time axis · drag to pan, Ctrl+scroll or right-drag to zoom"
            ));
        });
        ui.add_space(4.0);

        let reset = self.reset_series_plots;
        self.reset_series_plots = false;

        let avail_h = ui.available_height().max(220.0);
        let plot_h = ((avail_h - 10.0 * (unit_count as f32)) / unit_count.max(1) as f32).max(200.0);
        let axis_id = egui::Id::unique(("series_x_axis", self.case_sel));
        let cursor_id = egui::Id::unique(("series_x_cursor", self.case_sel));

        egui::ScrollArea::vertical()
            .id_salt("series_plots_scroll")
            .auto_shrink([false; 2])
            .show(ui, |ui| {
                for (unit, lines) in by_unit {
                    let y_label = if unit.is_empty() { "dimensionless".to_owned() } else { unit.clone() };
                    let mut plot = Plot::new(("series_plot", self.case_sel, &unit))
                        .legend(Legend::default())
                        .allow_scroll(false)
                        .allow_axis_zoom_drag(false)
                        .height(plot_h)
                        .link_axis(axis_id, [true, false])
                        .link_cursor(cursor_id, [true, false])
                        .x_axis_label("time [s]")
                        .y_axis_label(y_label)
                        .x_axis_formatter(|m, _| theme::fmt_tick(m.value, m.step_size))
                        .y_axis_formatter(|m, _| theme::fmt_tick(m.value, m.step_size));
                    if reset {
                        plot = plot.reset();
                    }
                    plot.show(ui, move |pu| {
                        for (ci, name, pts) in lines {
                            pu.line(
                                Line::new(name, PlotPoints::from(pts))
                                    .color(theme::series_line(ci, dark))
                                    .width(1.8),
                            );
                        }
                    });
                    ui.add_space(6.0);
                }
            });
    }

    fn table(&mut self, ui: &mut egui::Ui) {
        let Some(case) = self.results.get(self.case_sel).cloned() else { return };
        let q = self.table_filter.to_lowercase();
        let channels: Vec<_> = case
            .channels
            .iter()
            .filter(|c| {
                q.is_empty()
                    || c.label().to_lowercase().contains(&q)
                    || c.unit.to_lowercase().contains(&q)
            })
            .collect();
        let metrics: Vec<_> = case
            .metrics
            .iter()
            .filter(|m| {
                let name = if m.component.is_empty() {
                    m.name.clone()
                } else {
                    format!("{} | {}", m.component, m.name)
                };
                q.is_empty() || name.to_lowercase().contains(&q) || m.unit.to_lowercase().contains(&q)
            })
            .collect();

        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.table_filter)
                    .hint_text("Filter channels & metrics ...")
                    .desired_width(220.0),
            );
            if !self.table_filter.is_empty() && ui.small_button("Clear").clicked() {
                self.table_filter.clear();
            }
            ui.weak(format!(
                "{} / {} channels",
                channels.len(),
                case.channels.len()
            ));
            if !case.metrics.is_empty() {
                ui.weak(format!("· {} / {} metrics", metrics.len(), case.metrics.len()));
            }
        });
        ui.add_space(4.0);

        let w_chk = 36.0;
        let w_unit = 76.0;
        let w_num = 100.0;
        let avail = ui.available_width();
        let w_name = (avail - w_chk - w_unit - 3.0 * w_num - 36.0).max(200.0);
        let row_h = ui.text_style_height(&egui::TextStyle::Body) + 6.0;
        let total_w = w_chk + w_name + w_unit + 3.0 * w_num + 24.0;
        let fmt = |v: Option<f64>| v.map(theme::fmt2).unwrap_or_else(|| "\u{2014}".into());
        let mut toggles = Vec::new();
        let stripe = ui.visuals().faint_bg_color;

        egui::ScrollArea::horizontal()
            .id_salt("table_hscroll")
            .auto_shrink([false; 2])
            .show(ui, |ui| {
                ui.set_min_width(total_w);
                // Sticky column header row above the vertical scroll area.
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.allocate_ui_with_layout(Vec2::new(w_chk, row_h), Layout::centered_and_justified(egui::Direction::LeftToRight), |ui| {
                        ui.label(RichText::new("Plot").strong())
                            .on_hover_text("Include this channel on the Plot and Data tabs");
                    });
                    ui.allocate_ui_with_layout(Vec2::new(w_name, row_h), Layout::left_to_right(Align::Center), |ui| {
                        ui.label(RichText::new("Channel").strong());
                    });
                    ui.allocate_ui_with_layout(Vec2::new(w_unit, row_h), Layout::left_to_right(Align::Center), |ui| {
                        ui.label(RichText::new("Unit").strong());
                    });
                    for h in ["Final", "Min", "Max"] {
                        ui.allocate_ui_with_layout(Vec2::new(w_num, row_h), Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(h).strong());
                        });
                    }
                });
                ui.separator();

                egui::ScrollArea::vertical()
                    .id_salt("table_rows_scroll")
                    .auto_shrink([false; 2])
                    .show(ui, |ui| {
                        ui.set_min_width(total_w);
                        for (idx, c) in channels.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                let row_rect = Rect::from_min_size(ui.cursor().min, Vec2::new(total_w, row_h));
                                if idx % 2 == 1 {
                                    ui.painter().rect_filled(row_rect, 0.0, stripe);
                                }
                                ui.allocate_ui_with_layout(
                                    Vec2::new(w_chk, row_h),
                                    Layout::centered_and_justified(egui::Direction::LeftToRight),
                                    |ui| {
                                        let mut on = self.selected.contains(&c.index);
                                        if ui.checkbox(&mut on, "").changed() {
                                            toggles.push((c.index, on));
                                        }
                                    },
                                );
                                let lbl = c.label();
                                ui.allocate_ui_with_layout(Vec2::new(w_name, row_h), Layout::left_to_right(Align::Center), |ui| {
                                    ui.add(egui::Label::new(&lbl).truncate()).on_hover_text(&lbl);
                                });
                                ui.allocate_ui_with_layout(Vec2::new(w_unit, row_h), Layout::left_to_right(Align::Center), |ui| {
                                    ui.add(egui::Label::new(c.unit.as_str()).truncate());
                                });
                                for v in [c.last, c.min, c.max] {
                                    ui.allocate_ui_with_layout(Vec2::new(w_num, row_h), Layout::right_to_left(Align::Center), |ui| {
                                        ui.monospace(fmt(v));
                                    });
                                }
                            });
                        }
                        if channels.is_empty() && metrics.is_empty() {
                            ui.add_space(6.0);
                            ui.weak("No channels or metrics match the filter.");
                        }

                        if !metrics.is_empty() {
                            ui.add_space(12.0);
                            ui.label(RichText::new("Metrics").strong());
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                ui.allocate_ui_with_layout(Vec2::new(w_chk + w_name + 4.0, row_h), Layout::left_to_right(Align::Center), |ui| {
                                    ui.label(RichText::new("Metric").strong());
                                });
                                ui.allocate_ui_with_layout(Vec2::new(w_num, row_h), Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(RichText::new("Value").strong());
                                });
                                ui.allocate_ui_with_layout(Vec2::new(w_unit, row_h), Layout::left_to_right(Align::Center), |ui| {
                                    ui.label(RichText::new("Unit").strong());
                                });
                            });
                            ui.separator();
                            for (idx, m) in metrics.iter().enumerate() {
                                let name = if m.component.is_empty() {
                                    m.name.clone()
                                } else {
                                    format!("{} | {}", m.component, m.name)
                                };
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    let row_rect = Rect::from_min_size(ui.cursor().min, Vec2::new(total_w, row_h));
                                    if idx % 2 == 1 {
                                        ui.painter().rect_filled(row_rect, 0.0, stripe);
                                    }
                                    ui.allocate_ui_with_layout(Vec2::new(w_chk + w_name + 4.0, row_h), Layout::left_to_right(Align::Center), |ui| {
                                        ui.add(egui::Label::new(&name).truncate()).on_hover_text(&name);
                                    });
                                    ui.allocate_ui_with_layout(Vec2::new(w_num, row_h), Layout::right_to_left(Align::Center), |ui| {
                                        ui.monospace(fmt(m.value));
                                    });
                                    ui.allocate_ui_with_layout(Vec2::new(w_unit, row_h), Layout::left_to_right(Align::Center), |ui| {
                                        ui.add(egui::Label::new(m.unit.as_str()).truncate());
                                    });
                                });
                            }
                        }
                    });
            });

        for (i, v) in toggles {
            self.toggle_channel(i, v);
        }
    }

    fn data(&self, ui: &mut egui::Ui) {
        if self.selected.is_empty() {
            ui.weak("Select channels on the right.");
            return;
        }
        let cols = self.loaded();
        if cols.is_empty() {
            if !self.series_loading.is_empty() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.weak("Loading series ...");
                });
            } else {
                ui.weak("Selected channels have no time-series samples.");
            }
            return;
        }

        let max_rows = cols.iter().map(|(_, _, s)| s.x.len().max(s.y.len())).max().unwrap_or(0);
        let min_rows = cols.iter().map(|(_, _, s)| s.x.len().min(s.y.len())).min().unwrap_or(0);
        let time_vec = cols.iter().max_by_key(|(_, _, s)| s.x.len()).map(|(_, _, s)| &s.x);
        if min_rows != max_rows {
            ui.weak(format!(
                "Selected channels have differing sample counts ({min_rows}\u{2013}{max_rows}); missing samples shown as \"\u{2014}\"."
            ));
            ui.add_space(4.0);
        }

        let dark = ui.visuals().dark_mode;
        let w_time = 110.0;
        let col_widths: Vec<f32> = cols
            .iter()
            .map(|(n, _, _)| (n.chars().count() as f32 * 7.2 + 20.0).clamp(120.0, 220.0))
            .collect();
        let total_w = w_time + col_widths.iter().sum::<f32>() + (cols.len() as f32 + 1.0) * 8.0;
        let row_h = ui.text_style_height(&egui::TextStyle::Monospace) + 5.0;
        let stripe = ui.visuals().faint_bg_color;

        egui::ScrollArea::horizontal()
            .id_salt("data_hscroll")
            .auto_shrink([false; 2])
            .show(ui, |ui| {
                ui.set_min_width(total_w);
                // Sticky column headers rendered outside the virtualized vertical scroll area.
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.allocate_ui_with_layout(Vec2::new(w_time, row_h), Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new("time [s]").strong());
                    });
                    for (ci, ((name, _, _), &w)) in cols.iter().zip(&col_widths).enumerate() {
                        ui.allocate_ui_with_layout(Vec2::new(w, row_h), Layout::right_to_left(Align::Center), |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(name.as_str()).strong().color(theme::series_text(ci, dark)),
                                )
                                .truncate(),
                            )
                            .on_hover_text(name.as_str());
                        });
                    }
                });
                ui.separator();

                egui::ScrollArea::vertical()
                    .id_salt("data_rows_scroll")
                    .auto_shrink([false; 2])
                    .show_rows(ui, row_h, max_rows, |ui, range| {
                        ui.set_min_width(total_w);
                        for i in range {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                let row_rect = Rect::from_min_size(ui.cursor().min, Vec2::new(total_w, row_h));
                                if i % 2 == 1 {
                                    ui.painter().rect_filled(row_rect, 0.0, stripe);
                                }
                                let t_txt = time_vec
                                    .and_then(|tv| tv.get(i).copied())
                                    .map(theme::fmt2)
                                    .unwrap_or_else(|| "\u{2014}".into());
                                ui.allocate_ui_with_layout(Vec2::new(w_time, row_h), Layout::right_to_left(Align::Center), |ui| {
                                    ui.monospace(t_txt);
                                });
                                for ((_, _, s), &w) in cols.iter().zip(&col_widths) {
                                    let val_txt = s
                                        .y
                                        .get(i)
                                        .copied()
                                        .map(theme::fmt2)
                                        .unwrap_or_else(|| "\u{2014}".into());
                                    ui.allocate_ui_with_layout(Vec2::new(w, row_h), Layout::right_to_left(Align::Center), |ui| {
                                        ui.monospace(val_txt);
                                    });
                                }
                            });
                        }
                    });
            });
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = ui.ctx().input(|i| i.time);
        self.now = now;
        self.pump();
        self.drive_polling(now);
        self.handle_shortcuts(ui.ctx());

        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status_bar")
            .resizable(false)
            .show(ui, |ui| self.status_bar(ui));

        match self.page {
            Page::Gallery => {
                egui::CentralPanel::default().show(ui, |ui| self.gallery(ui));
            }
            Page::Model => {
                if self.show_left_panel {
                    egui::Panel::left("params")
                        .default_size(300.0)
                        .min_size(200.0)
                        .resizable(true)
                        .show(ui, |ui| self.param_panel(ui));
                }
                if !self.results.is_empty() && self.show_right_panel {
                    egui::Panel::right("channels")
                        .default_size(240.0)
                        .min_size(170.0)
                        .resizable(true)
                        .show(ui, |ui| self.channel_panel(ui));
                }
                egui::CentralPanel::default().show(ui, |ui| self.results(ui));
            }
        }
    }
}

// ------------------------------------------------------------------ bounded numeric input & plot helpers

fn accept_num(x: f64, lo: f64, hi: f64, zero_ok: bool) -> bool {
    x.is_finite() && ((zero_ok && x == 0.0) || (x >= lo && x <= hi))
}

fn clamp_drag(x: f64, lo: f64, hi: f64, zero_ok: bool) -> f64 {
    if zero_ok && x >= 0.0 && x < lo {
        if x < 0.5 * lo { 0.0 } else { lo }
    } else if zero_ok && x < 0.0 {
        0.0
    } else {
        x.clamp(lo, hi)
    }
}

fn allowed_range_text(lo: f64, hi: f64, zero_ok: bool) -> String {
    let base = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => format!("{} to {}", theme::fmt_sci(lo), theme::fmt_sci(hi)),
        (true, false) => format!(">= {}", theme::fmt_sci(lo)),
        (false, true) => format!("<= {}", theme::fmt_sci(hi)),
        (false, false) => "any finite number".into(),
    };
    if zero_ok { format!("0 or {base}") } else { base }
}

/// Bounded scientific-notation numeric DragValue with lost-focus validation,
/// adaptive drag speed `(v.abs() * 0.01).max(min_step)`, and red invalid-outline feedback.
fn sci_drag(
    ui: &mut egui::Ui,
    v: &mut f64,
    min_step: f64,
    lo: f64,
    hi: f64,
    zero_ok: bool,
    suffix: &str,
) -> egui::Response {
    let id = ui.next_auto_id();
    let before = *v;
    let refused = ui.data(|d| d.get_temp::<RefusedNum>(id)).filter(|p| p.base == before);
    let mut bad = refused.map(|p| p.bad);
    let mut d = bad.unwrap_or(before);
    let speed = (d.abs() * 0.01).max(min_step);

    let mut dv = egui::DragValue::new(&mut d)
        .speed(speed)
        .update_while_editing(false)
        .custom_formatter(|n, _| theme::fmt_sci(n))
        .custom_parser(theme::parse_sci);
    if !suffix.is_empty() {
        dv = dv.suffix(suffix);
    }
    let mut r = ui.add(dv);
    if r.changed() {
        let mut x = d;
        if r.dragged() {
            x = clamp_drag(x, lo, hi, zero_ok);
        }
        if accept_num(x, lo, hi, zero_ok) {
            *v = x;
            ui.data_mut(|m| m.remove_temp::<RefusedNum>(id));
            bad = None;
        } else {
            ui.data_mut(|m| m.insert_temp(id, RefusedNum { base: before, bad: x }));
            bad = Some(x);
            r.flags.remove(egui::response::Flags::CHANGED);
        }
    }

    let stored_invalid = bad.is_none() && !accept_num(before, lo, hi, zero_ok);
    if bad.is_some() || stored_invalid {
        let val = bad.unwrap_or(before);
        let msg = format!(
            "Invalid value {}: allowed is {}.{}",
            theme::fmt_sci(val),
            allowed_range_text(lo, hi, zero_ok),
            if bad.is_some() { " The previous valid value is still used." } else { "" }
        );
        let col = theme::error(ui.visuals().dark_mode);
        ui.painter().rect_stroke(r.rect.expand(1.0), 3.0, Stroke::new(1.5, col), StrokeKind::Outside);
        r = r.on_hover_text(msg);
        r.flags.remove(egui::response::Flags::ENABLED);
    }
    r
}

/// Logarithmic grid spacer producing major decade ticks (and minor sub-decade ticks when zoomed in).
fn log_marks(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !lo.is_finite() || !hi.is_finite() || hi - lo > 60.0 {
        return Vec::new();
    }
    let mut v = Vec::new();
    for d in lo.floor() as i64..=hi.ceil() as i64 {
        v.push(GridMark { value: d as f64, step_size: 1.0 });
        if hi - lo < 3.5 {
            for k in 2..10 {
                v.push(GridMark { value: d as f64 + (k as f64).log10(), step_size: 0.1 });
            }
        }
    }
    v
}
