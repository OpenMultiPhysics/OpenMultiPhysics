//! The web UI: example gallery, model open / upload, app-style parameter panel, run with progress,
//! time-series plots, result table and downloads. All data comes from omp-server (see `api` / `net`).

use crate::api::{self, CaseResult, Curve, CurveInfo, Example, Issue, ModelMap, Param, RunState, Series, Study, Values};
use crate::net;
use eframe::egui::{self, Color32, RichText};
use egui_plot::{Legend, Line, Plot, PlotPoints};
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
    Status(Result<Value, String>),
    Results(Result<Value, String>),
    Series { case: usize, reply: Result<Value, String> },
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

struct Run {
    id: String,
    label: String,
    progress: Option<f32>,
    running: bool,
    poll_in_flight: bool,
    next_poll: f64,
    log: Vec<String>,
}

pub struct App {
    base: String,
    token: String,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    ctx: egui::Context,
    page: Page,
    tab: Tab,
    status: String,
    error: String,

    examples: Vec<Example>,
    examples_loaded: bool,
    ex_filter: String,
    ex_topic: String,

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

    curve_list: Vec<(usize, Vec<CurveInfo>)>,
    /// Loaded curves by (case, index).
    curves: BTreeMap<(usize, usize), Curve>,
    curve_sel: Option<usize>,
    results: Vec<CaseResult>,
    case_sel: usize,
    /// Loaded series of the selected case by channel index.
    series: BTreeMap<usize, Series>,
    selected: BTreeSet<usize>,
    ch_filter: String,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = channel();
        let mut app = Self {
            base: net::default_base(),
            token: String::new(),
            tx,
            rx,
            ctx: cc.egui_ctx.clone(),
            page: Page::Gallery,
            tab: Tab::Plot,
            status: String::new(),
            error: String::new(),
            examples: Vec::new(),
            examples_loaded: false,
            ex_filter: String::new(),
            ex_topic: String::new(),
            session: None,
            model_name: String::new(),
            params: Vec::new(),
            case_names: Vec::new(),
            run: None,
            study: None,
            study_server: None,
            issues: None,
            map: None,
            curve_list: Vec::new(),
            curves: BTreeMap::new(),
            curve_sel: None,
            results: Vec::new(),
            case_sel: 0,
            series: BTreeMap::new(),
            selected: BTreeSet::new(),
            ch_filter: String::new(),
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

    // ------------------------------------------------------------ requests

    fn load_examples(&mut self) {
        self.examples_loaded = false;
        net::get(self.url("/examples"), self.json_sink(Msg::Examples));
    }

    fn open_example(&mut self, ex: &Example) {
        self.status = format!("opening {} ...", ex.name);
        let body = serde_json::json!({ "example": ex.id }).to_string();
        let name = ex.name.clone();
        net::post(self.url("/sessions"), body, self.json_sink(move |reply| Msg::Session { name, reply }));
    }

    fn upload(&mut self) {
        net::pick_file(&["json", "omp"], self.sink(Msg::Upload));
    }

    fn open_uploaded(&mut self, name: String, data: Vec<u8>) {
        match serde_json::from_slice::<Value>(&data) {
            Ok(model) => {
                self.status = format!("uploading {name} ...");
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
            net::get(self.url(&format!("/sessions/{}/check", net::encode(sid))), self.json_sink(Msg::Check));
        }
    }

    fn load_map(&mut self) {
        if let Some(sid) = &self.session {
            net::get(self.url(&format!("/sessions/{}/map", net::encode(sid))), self.json_sink(Msg::Map));
        }
    }

    /// Loads curve `k` of the selected case unless it is loaded already.
    fn load_curve(&mut self, k: usize) {
        let Some(r) = &self.run else { return };
        let case = self.case_index();
        if self.curves.contains_key(&(case, k)) {
            return;
        }
        let url = self.url(&format!("/runs/{}/cases/{case}/curves/{k}?max_points=4000", net::encode(&r.id)));
        net::get(url, self.json_sink(move |reply| Msg::Curve { case, k, reply }));
    }

    /// Sends the edited study (if any), then the edited parameters, then starts the run.
    fn start_run(&mut self) {
        let Some(sid) = self.session.clone() else { return };
        self.error.clear();
        self.status = "starting run ...".into();
        let study_body = self.study.as_ref().filter(|s| self.study_server.as_ref() != Some(*s)).map(api::study_body);
        match study_body {
            Some(body) => net::put(self.url(&format!("/sessions/{}/study", net::encode(&sid))), body, self.json_sink(Msg::StudySet)),
            None => self.send_params_then_run(),
        }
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
        let case = self.results.get(self.case_sel).map(|c| c.index).unwrap_or(0);
        let list: Vec<String> = channels.iter().map(usize::to_string).collect();
        let url = self.url(&format!("/runs/{}/cases/{case}/series?channels={}&max_points=4000", net::encode(&r.id), list.join(",")));
        net::get(url, self.json_sink(move |reply| Msg::Series { case, reply }));
    }

    /// Downloads a server-side export (`path` is relative to the run) and hands it to the browser / disk.
    fn download(&mut self, path: &str, name: &str, mime: &'static str) {
        let Some(r) = &self.run else { return };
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
        self.curve_sel = self.curve_list.iter().find(|(c, _)| Some(*c) == self.results.get(i).map(|r| r.index)).and_then(|(_, l)| l.first().map(|c| c.index));
        if let Some(k) = self.curve_sel {
            self.load_curve(k);
        }
        let first: Vec<usize> = self.results.get(i).map(|c| c.channels.iter().take(3).map(|ch| ch.index).collect()).unwrap_or_default();
        self.selected = first.iter().copied().collect();
        self.load_series(&first);
    }

    // ------------------------------------------------------------ messages

    fn pump(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Examples(r) => match r {
                    Ok(v) => {
                        self.examples = api::examples(&v);
                        self.examples_loaded = true;
                    }
                    Err(e) => self.error = format!("example list: {e}"),
                },
                Msg::Upload(Some((name, data))) => self.open_uploaded(name, data),
                Msg::Upload(None) => {}
                Msg::Session { name, reply } => match reply {
                    Ok(v) => match api::session(&v) {
                        Some((id, n)) => {
                            self.session = Some(id);
                            self.model_name = if n.is_empty() { name } else { n };
                            self.params.clear();
                            self.study = api::study(&v);
                            self.study_server = self.study.clone();
                            self.issues = None;
                            self.map = None;
                            self.curve_list.clear();
                            self.curves.clear();
                            self.run = None;
                            self.results.clear();
                            self.series.clear();
                            self.selected.clear();
                            self.page = Page::Model;
                            self.status = format!("opened {}", self.model_name);
                            self.load_params();
                            self.load_check();
                            self.load_map();
                        }
                        None => self.error = "server answered without a session id".into(),
                    },
                    Err(e) => self.error = format!("open model: {e}"),
                },
                Msg::Params(r) => match r {
                    Ok(v) => {
                        let p = api::params(&v);
                        self.params = p.params;
                        self.case_names = p.cases;
                    }
                    Err(e) => self.error = format!("parameters: {e}"),
                },
                Msg::Patched(reply) => match reply {
                    Ok(_) => {
                        for p in &mut self.params {
                            p.server = p.value.clone();
                        }
                        if let Some(sid) = self.session.clone() {
                            self.post_run(&sid);
                        }
                    }
                    Err(e) => {
                        self.status.clear();
                        self.error = format!("set parameters: {e}");
                    }
                },
                Msg::Check(r) => match r {
                    Ok(v) => self.issues = Some(api::check(&v)),
                    Err(e) => self.error = format!("model check: {e}"),
                },
                Msg::Map(r) => match r {
                    Ok(v) => self.map = Some(api::model_map(&v)),
                    Err(e) => self.error = format!("model map: {e}"),
                },
                Msg::StudySet(reply) => match reply {
                    Ok(_) => {
                        self.study_server = self.study.clone();
                        self.send_params_then_run();
                    }
                    Err(e) => {
                        self.status.clear();
                        self.error = format!("set study: {e}");
                    }
                },
                Msg::Curve { case, k, reply } => match reply {
                    Ok(v) => {
                        self.curves.insert((case, k), api::curve(&v));
                    }
                    Err(e) => self.error = format!("curve: {e}"),
                },
                Msg::Started(r) => match r.map(|v| api::run_id(&v)) {
                    Ok(Some(id)) => {
                        self.run = Some(Run { id, label: "queued".into(), progress: None, running: true, poll_in_flight: false, next_poll: 0.0, log: Vec::new() });
                        self.results.clear();
                        self.curve_list.clear();
                        self.curves.clear();
                        self.series.clear();
                        self.selected.clear();
                        self.status = "running".into();
                    }
                    Ok(None) => self.error = "server answered without a run id".into(),
                    Err(e) => {
                        self.status.clear();
                        self.error = format!("run: {e}");
                    }
                },
                Msg::Status(r) => {
                    let mut load = false;
                    if let Some(run) = &mut self.run {
                        run.poll_in_flight = false;
                        match r {
                            Ok(v) => {
                                let s = api::run_status(&v);
                                run.progress = s.progress;
                                run.log = s.log_tail;
                                match s.state {
                                    RunState::Running => run.label = s.label,
                                    RunState::Done => {
                                        run.label = s.label;
                                        run.running = false;
                                        run.progress = Some(1.0);
                                        load = true;
                                    }
                                    RunState::Failed => {
                                        // a failed run keeps the results of the cases that finished
                                        load = s.label == "failed";
                                        run.label = s.label;
                                        run.running = false;
                                        self.error = if s.error.is_empty() { format!("run {}", run.label) } else { format!("run {}: {}", run.label, s.error) };
                                        self.status.clear();
                                    }
                                }
                            }
                            Err(e) => {
                                run.running = false;
                                self.error = format!("run status: {e}");
                            }
                        }
                    }
                    if load {
                        self.status = "finished, loading results".into();
                        self.load_results();
                    }
                }
                Msg::Results(r) => match r {
                    Ok(v) => {
                        self.results = api::results(&v);
                        self.curve_list = api::curve_infos(&v);
                        self.curves.clear();
                        self.status = format!("{} case(s)", self.results.len());
                        self.tab = Tab::Plot;
                        self.select_case(0);
                    }
                    Err(e) => self.error = format!("results: {e}"),
                },
                Msg::Series { case, reply } => match reply {
                    Ok(v) => {
                        // ignore answers of a case that is no longer shown
                        if case == self.case_index() {
                            self.series.extend(api::series(&v));
                        }
                    }
                    Err(e) => self.error = format!("series: {e}"),
                },
                Msg::Download { name, mime, reply } => match reply {
                    Ok(b) => {
                        let r = net::save_bytes(&name, mime, &b);
                        self.report(r);
                    }
                    Err(e) => self.error = format!("download: {e}"),
                },
            }
        }
    }

    fn drive_polling(&mut self, now: f64) {
        let due = matches!(&self.run, Some(r) if r.running && !r.poll_in_flight && now >= r.next_poll);
        if due {
            if let Some(r) = &mut self.run {
                r.next_poll = now + 0.5;
            }
            self.poll_run();
        }
        if matches!(&self.run, Some(r) if r.running) {
            self.ctx.request_repaint_after(std::time::Duration::from_millis(250));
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
            Err(e) => self.error = e,
        }
    }

    // ------------------------------------------------------------ UI

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("OpenMultiPhysics");
            ui.separator();
            ui.selectable_value(&mut self.page, Page::Gallery, "Examples");
            ui.add_enabled_ui(self.session.is_some(), |ui| ui.selectable_value(&mut self.page, Page::Model, "Model"));
            ui.separator();
            if ui.button("Open file...").on_hover_text("Upload a model JSON file").clicked() {
                self.upload();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Reload").on_hover_text("Reload the example list").clicked() {
                    self.load_examples();
                }
                let t = ui.add(egui::TextEdit::singleline(&mut self.token).password(true).desired_width(90.0).hint_text("token"));
                if t.changed() {
                    net::set_token(&self.token);
                }
                ui.add(egui::TextEdit::singleline(&mut self.base).desired_width(190.0).hint_text("server URL"));
                ui.label("Server");
            });
        });
        if !self.error.is_empty() {
            ui.horizontal(|ui| {
                ui.colored_label(ui.visuals().error_fg_color, &self.error);
                if ui.small_button("x").clicked() {
                    self.error.clear();
                }
            });
        }
    }

    fn gallery(&mut self, ui: &mut egui::Ui) {
        let topics: Vec<String> = self.examples.iter().map(|e| e.topic.clone()).filter(|c| !c.is_empty()).collect::<BTreeSet<_>>().into_iter().collect();
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.ex_filter).hint_text("search examples").desired_width(240.0));
            egui::ComboBox::from_id_salt("ex_topic").selected_text(if self.ex_topic.is_empty() { "All topics" } else { self.ex_topic.as_str() }).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.ex_topic, String::new(), "All topics");
                for c in &topics {
                    ui.selectable_value(&mut self.ex_topic, c.clone(), c.as_str());
                }
            });
        });
        ui.separator();
        if !self.examples_loaded {
            ui.label(if self.error.is_empty() { "Loading examples ..." } else { "Could not load examples. Check the server URL (and token) and press Reload." });
            return;
        }
        let q = self.ex_filter.to_lowercase();
        let hits: Vec<Example> = self
            .examples
            .iter()
            .filter(|e| (self.ex_topic.is_empty() || e.topic == self.ex_topic) && (q.is_empty() || e.name.to_lowercase().contains(&q) || e.info.to_lowercase().contains(&q) || e.topic.to_lowercase().contains(&q)))
            .cloned()
            .collect();
        let mut open: Option<Example> = None;
        egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for e in &hits {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_width(260.0);
                        ui.set_min_height(90.0);
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&e.name).strong());
                            if !e.topic.is_empty() {
                                ui.weak(&e.topic);
                            }
                            if !e.info.is_empty() {
                                ui.label(&e.info);
                            }
                            if ui.button("Open").clicked() {
                                open = Some(e.clone());
                            }
                        });
                    });
                }
            });
            if hits.is_empty() {
                ui.label("No example matches.");
            }
        });
        if let Some(e) = open {
            self.open_example(&e);
        }
    }

    fn param_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading(if self.model_name.is_empty() { "Model" } else { self.model_name.as_str() });
        ui.add_space(4.0);
        let running = matches!(&self.run, Some(r) if r.running);
        ui.horizontal(|ui| {
            if ui.add_enabled(!running && self.session.is_some(), egui::Button::new("Run")).clicked() {
                self.start_run();
            }
            if ui.add_enabled(self.params.iter().any(Param::dirty) || self.study != self.study_server, egui::Button::new("Reset")).clicked() {
                for p in &mut self.params {
                    p.value = p.server.clone();
                }
                self.study = self.study_server.clone();
            }
            if ui.add_enabled(self.session.is_some(), egui::Button::new("Check")).on_hover_text("Check the model for errors and warnings").clicked() {
                self.load_check();
            }
        });
        self.check_list(ui);
        self.study_editor(ui);
        if let Some(r) = &self.run {
            let bar = match r.progress {
                Some(p) => egui::ProgressBar::new(p).show_percentage(),
                None => egui::ProgressBar::new(0.0).animate(r.running),
            };
            ui.add(bar.text(r.label.clone()));
            if !r.log.is_empty() {
                ui.collapsing("Log", |ui| {
                    for l in &r.log {
                        ui.small(l);
                    }
                });
            }
        } else if !self.status.is_empty() {
            ui.weak(&self.status);
        }
        ui.separator();
        ui.label(RichText::new("Parameters").strong());
        if self.params.is_empty() {
            ui.weak("This model exposes no parameters.");
        }
        let case_names = self.case_names.clone();
        egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            for p in &mut self.params {
                let r = ui.label(if p.dirty() { RichText::new(format!("{} *", p.name)).color(Color32::from_rgb(220, 150, 40)) } else { RichText::new(&p.name) });
                if !p.description.is_empty() {
                    r.on_hover_text(&p.description);
                }
                let unit = if p.unit.is_empty() { String::new() } else { format!(" {}", p.unit) };
                ui.horizontal_wrapped(|ui| match &mut p.value {
                    Values::Num(vals) => {
                        for (i, x) in vals.iter_mut().enumerate() {
                            let speed = 0.01 * x.abs().max(1.0);
                            let r = ui.add(egui::DragValue::new(x).speed(speed).suffix(unit.clone()));
                            if case_names.len() > 1 {
                                r.on_hover_text(case_names.get(i).map(String::as_str).unwrap_or(""));
                            }
                        }
                    }
                    Values::Choice(vals, options) => {
                        for (i, v) in vals.iter_mut().enumerate() {
                            egui::ComboBox::from_id_salt((&p.name, i)).selected_text(v.clone()).show_ui(ui, |ui| {
                                for o in options.iter() {
                                    ui.selectable_value(v, o.clone(), o.as_str());
                                }
                            });
                        }
                    }
                });
                ui.add_space(2.0);
            }
        });
    }

    fn check_list(&self, ui: &mut egui::Ui) {
        let Some(issues) = &self.issues else { return };
        let errors = issues.iter().filter(|i| i.error).count();
        let head = if issues.is_empty() { "Model check: no issues".to_owned() } else { format!("Model check: {errors} error(s), {} warning(s)", issues.len() - errors) };
        let colour = if errors > 0 { ui.visuals().error_fg_color } else if issues.is_empty() { ui.visuals().text_color() } else { ui.visuals().warn_fg_color };
        egui::CollapsingHeader::new(RichText::new(head).color(colour)).id_salt("check").default_open(!issues.is_empty()).show(ui, |ui| {
            egui::ScrollArea::vertical().max_height(140.0).show(ui, |ui| {
                for i in issues {
                    ui.colored_label(if i.error { ui.visuals().error_fg_color } else { ui.visuals().warn_fg_color }, i.text.as_str());
                }
            });
        });
    }

    /// Time settings of the study; sent with `PUT /study` before the next run.
    fn study_editor(&mut self, ui: &mut egui::Ui) {
        let dirty = self.study != self.study_server;
        let Some(s) = &mut self.study else { return };
        let title = format!("Study: {}{}", s.kind, if dirty { " *" } else { "" });
        egui::CollapsingHeader::new(title).id_salt("study").show(ui, |ui| {
            egui::Grid::new("study_grid").num_columns(2).show(ui, |ui| {
                for (label, v) in [("End time", &mut s.t_end), ("Step", &mut s.dt), ("Output step", &mut s.out_dt)] {
                    ui.label(label);
                    let speed = 0.001 * v.abs().max(1.0);
                    ui.add(egui::DragValue::new(v).speed(speed).suffix(" s"));
                    ui.end_row();
                }
            });
        });
    }

    fn channel_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Channels");
        ui.add(egui::TextEdit::singleline(&mut self.ch_filter).hint_text("filter").desired_width(f32::INFINITY));
        if ui.small_button("Clear selection").clicked() {
            self.selected.clear();
        }
        ui.separator();
        let q = self.ch_filter.to_lowercase();
        let rows: Vec<(usize, String, bool)> = self
            .results
            .get(self.case_sel)
            .map(|c| c.channels.iter().map(|ch| (ch.index, ch.label_unit(), self.selected.contains(&ch.index))).filter(|(_, l, _)| q.is_empty() || l.to_lowercase().contains(&q)).collect())
            .unwrap_or_default();
        let mut toggles = Vec::new();
        egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            for (i, label, on) in &rows {
                let mut v = *on;
                if ui.checkbox(&mut v, label.as_str()).changed() {
                    toggles.push((*i, v));
                }
            }
        });
        for (i, v) in toggles {
            self.toggle_channel(i, v);
        }
    }

    fn results(&mut self, ui: &mut egui::Ui) {
        let has = !self.results.is_empty();
        let mut pick: Option<usize> = None;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.tab, Tab::Map, "Map");
            ui.add_enabled_ui(has, |ui| {
                ui.selectable_value(&mut self.tab, Tab::Plot, "Plot");
                ui.selectable_value(&mut self.tab, Tab::Table, "Table");
                ui.selectable_value(&mut self.tab, Tab::Data, "Data");
                ui.selectable_value(&mut self.tab, Tab::Curves, "Curves");
            });
            if self.results.len() > 1 {
                ui.separator();
                egui::ComboBox::from_id_salt("case_sel").selected_text(self.results[self.case_sel].name.as_str()).show_ui(ui, |ui| {
                    for (i, c) in self.results.iter().enumerate() {
                        if ui.selectable_label(i == self.case_sel, c.name.as_str()).clicked() {
                            pick = Some(i);
                        }
                    }
                });
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !has {
                    return;
                }
                let case = self.case_index();
                if ui.button(".ompr").on_hover_text("Model with results, opens in the desktop app").clicked() {
                    self.download("ompr", "results.ompr", "application/octet-stream");
                }
                if ui.button("JSON").on_hover_text("Results of this case (full resolution)").clicked() {
                    self.download(&format!("export?format=json&case={case}"), "results.json", "application/json");
                }
                if ui.button("CSV").on_hover_text("Results of this case (full resolution)").clicked() {
                    self.download(&format!("export?format=csv&case={case}"), "results.csv", "text/csv");
                }
                ui.label("Download");
            });
        });
        if let Some(i) = pick {
            self.select_case(i);
        }
        if let Some(c) = self.results.get(self.case_sel)
            && !c.error.is_empty()
        {
            ui.colored_label(ui.visuals().error_fg_color, format!("{}: {}", c.name, c.error));
        }
        ui.separator();
        if !has && self.tab != Tab::Map {
            ui.add_space(20.0);
            ui.vertical_centered(|ui| {
                ui.weak(if matches!(&self.run, Some(r) if r.running) { "Running ..." } else { "Set parameters and press Run." });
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
        let case = self.case_index();
        let list: Vec<CurveInfo> = self.curve_list.iter().find(|(c, _)| *c == case).map(|(_, l)| l.clone()).unwrap_or_default();
        if list.is_empty() {
            ui.weak("This case has no curves.");
            return;
        }
        let mut pick = None;
        ui.horizontal(|ui| {
            ui.label("Curve");
            let text = list.iter().find(|c| Some(c.index) == self.curve_sel).map(CurveInfo::label).unwrap_or_default();
            egui::ComboBox::from_id_salt("curve_sel").selected_text(text).width(320.0).show_ui(ui, |ui| {
                for c in &list {
                    if ui.selectable_label(Some(c.index) == self.curve_sel, c.label()).clicked() {
                        pick = Some(c.index);
                    }
                }
            });
        });
        if let Some(k) = pick {
            self.curve_sel = Some(k);
            self.load_curve(k);
        }
        let Some(k) = self.curve_sel else { return };
        let Some(c) = self.curves.get(&(case, k)) else {
            ui.weak("Loading ...");
            return;
        };
        let xl = if c.x_unit.is_empty() { c.x_name.clone() } else { format!("{} [{}]", c.x_name, c.x_unit) };
        let yl = if c.unit.is_empty() { c.name.clone() } else { format!("{} [{}]", c.name, c.unit) };
        // log axes are drawn as log10 of the (positive) data
        let pts: Vec<[f64; 2]> = c.pts.iter().filter(|p| (!c.log_x || p[0] > 0.0) && (!c.log_y || p[1] > 0.0)).map(|p| [if c.log_x { p[0].log10() } else { p[0] }, if c.log_y { p[1].log10() } else { p[1] }]).collect();
        let (xl, yl) = (if c.log_x { format!("log10 {xl}") } else { xl }, if c.log_y { format!("log10 {yl}") } else { yl });
        let name = c.name.clone();
        Plot::new("curve_plot").legend(Legend::default()).x_axis_label(xl).y_axis_label(yl).show(ui, move |pu| {
            pu.line(Line::new(name, PlotPoints::from(pts)));
        });
    }

    /// Model map: component boxes at their canvas positions with the connection wires.
    fn map_tab(&mut self, ui: &mut egui::Ui) {
        let Some(m) = &self.map else {
            ui.weak("Loading the model map ...");
            return;
        };
        if m.comps.is_empty() {
            ui.weak("The model has no components.");
            return;
        }
        let (resp, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for c in &m.comps {
            for k in 0..2 {
                lo[k] = lo[k].min(c.pos[k] - c.size[k] / 2.0);
                hi[k] = hi[k].max(c.pos[k] + c.size[k] / 2.0);
            }
        }
        let rect = resp.rect.shrink(12.0);
        let scale = (rect.width() / (hi[0] - lo[0]).max(1.0)).min(rect.height() / (hi[1] - lo[1]).max(1.0)).max(0.01);
        let origin = rect.center() - egui::vec2((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0) * scale;
        let to = |p: [f32; 2]| origin + egui::vec2(p[0], p[1]) * scale;
        let v = ui.visuals().clone();
        for w in &m.wires {
            let line: Vec<egui::Pos2> = w.iter().map(|p| to(*p)).collect();
            painter.add(egui::Shape::line(line, egui::Stroke::new(1.5, v.widgets.noninteractive.fg_stroke.color.gamma_multiply(0.6))));
        }
        let font = egui::FontId::proportional((11.0 * scale).clamp(7.0, 14.0));
        for c in &m.comps {
            let r = egui::Rect::from_center_size(to(c.pos), egui::vec2(c.size[0], c.size[1]) * scale);
            painter.rect(r, 4.0, v.extreme_bg_color, egui::Stroke::new(1.0, v.widgets.active.bg_stroke.color), egui::StrokeKind::Inside);
            painter.text(r.center(), egui::Align2::CENTER_CENTER, &c.name, font.clone(), v.text_color());
            ui.interact(r, egui::Id::new(("map_box", c.id)), egui::Sense::hover()).on_hover_text(format!("{} ({})", c.name, c.kind));
        }
        for (p, text) in &m.notes {
            painter.text(to(*p), egui::Align2::LEFT_TOP, text, font.clone(), v.weak_text_color());
        }
    }

    /// (label, series) of the selected channels that are loaded, in channel order.
    fn loaded(&self) -> Vec<(String, &Series)> {
        let Some(c) = self.results.get(self.case_sel) else { return Vec::new() };
        c.channels.iter().filter(|ch| self.selected.contains(&ch.index)).filter_map(|ch| self.series.get(&ch.index).map(|s| (ch.label_unit(), s))).collect()
    }

    fn plot(&self, ui: &mut egui::Ui) {
        let lines: Vec<(String, Vec<[f64; 2]>)> = self.loaded().into_iter().map(|(n, s)| (n, s.x.iter().zip(&s.y).filter(|(_, y)| y.is_finite()).map(|(x, y)| [*x, *y]).collect())).collect();
        if lines.is_empty() {
            ui.weak("Select channels on the right.");
            return;
        }
        Plot::new("series_plot").legend(Legend::default()).x_axis_label("time [s]").show(ui, move |pu| {
            for (name, pts) in lines {
                pu.line(Line::new(name, PlotPoints::from(pts)));
            }
        });
    }

    fn table(&mut self, ui: &mut egui::Ui) {
        let fmt = |v: Option<f64>| v.map(|x| format!("{x:.6}")).unwrap_or_else(|| "-".into());
        let mut toggles = Vec::new();
        if let Some(case) = self.results.get(self.case_sel) {
            egui::ScrollArea::both().auto_shrink([false; 2]).show(ui, |ui| {
                egui::Grid::new("ch_table").striped(true).num_columns(6).show(ui, |ui| {
                    for h in ["", "Channel", "Unit", "Final", "Min", "Max"] {
                        ui.label(RichText::new(h).strong());
                    }
                    ui.end_row();
                    for c in &case.channels {
                        let mut on = self.selected.contains(&c.index);
                        if ui.checkbox(&mut on, "").changed() {
                            toggles.push((c.index, on));
                        }
                        ui.label(c.label());
                        ui.label(c.unit.as_str());
                        ui.monospace(fmt(c.last));
                        ui.monospace(fmt(c.min));
                        ui.monospace(fmt(c.max));
                        ui.end_row();
                    }
                });
                if !case.metrics.is_empty() {
                    ui.add_space(8.0);
                    ui.label(RichText::new("Metrics").strong());
                    egui::Grid::new("metric_table").striped(true).num_columns(3).show(ui, |ui| {
                        for m in &case.metrics {
                            ui.label(if m.component.is_empty() { m.name.clone() } else { format!("{} | {}", m.component, m.name) });
                            ui.monospace(fmt(m.value));
                            ui.label(m.unit.as_str());
                            ui.end_row();
                        }
                    });
                }
            });
        }
        for (i, v) in toggles {
            self.toggle_channel(i, v);
        }
    }

    fn data(&self, ui: &mut egui::Ui) {
        let cols = self.loaded();
        let Some((_, first)) = cols.first() else {
            ui.weak("Select channels on the right.");
            return;
        };
        let rows = first.x.len();
        let h = ui.text_style_height(&egui::TextStyle::Monospace) + 2.0;
        egui::ScrollArea::both().auto_shrink([false; 2]).show_rows(ui, h, rows, |ui, range| {
            egui::Grid::new("data_grid").striped(true).show(ui, |ui| {
                if range.start == 0 {
                    ui.label(RichText::new("time [s]").strong());
                    for (n, _) in &cols {
                        ui.label(RichText::new(n.as_str()).strong());
                    }
                    ui.end_row();
                }
                for i in range {
                    ui.monospace(format!("{:.6}", first.x[i]));
                    for (_, s) in &cols {
                        ui.monospace(s.y.get(i).map(|y| format!("{y:.6}")).unwrap_or_default());
                    }
                    ui.end_row();
                }
            });
        });
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.pump();
        let now = ui.ctx().input(|i| i.time);
        self.drive_polling(now);

        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        match self.page {
            Page::Gallery => {
                egui::CentralPanel::default().show(ui, |ui| self.gallery(ui));
            }
            Page::Model => {
                egui::Panel::left("params").default_size(300.0).resizable(true).show(ui, |ui| self.param_panel(ui));
                if !self.results.is_empty() {
                    egui::Panel::right("channels").default_size(240.0).resizable(true).show(ui, |ui| self.channel_panel(ui));
                }
                egui::CentralPanel::default().show(ui, |ui| self.results(ui));
            }
        }
    }
}
