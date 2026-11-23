//! The assistant window: chat with a language model that edits the open model through the tool
//! layer, provider settings, and the MCP setup instructions. Tool edits arrive as jobs that the
//! app runs on the UI thread (`OmpApp::run_mcp_jobs`), so they go through the normal change /
//! undo path.

use eframe::egui::{self, Color32, RichText};
use omp::mcp::acp;
use omp::mcp::bridge::{Bridge, UiAccess, UiJob, ui_channel};
use omp::mcp::config::{ANTHROPIC_MODELS, AcpAgent, DEFAULT_MCP_PORT, Provider, Settings};
use omp::mcp::llm::{self, Event, Turn};
use omp::mcp::setup::{self, Item};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Chat,
    Settings,
    Setup,
}

const EXAMPLES: &[&str] = &[
    "Load the slider-crank example, run it and tell me the maximum piston velocity.",
    "Build a 2 kg mass on a spring (5000 N/m) and damper (20 N·s/m) released from 0.1 m, run 2 s and report the oscillation frequency.",
    "Check my model for errors and explain how to fix each one.",
    "Find the first five natural frequencies of a 1 m steel cantilever beam.",
];

pub struct Assistant {
    pub open: bool,
    tab: Tab,
    settings: Settings,
    saved: String,
    history: Vec<Turn>,
    input: String,
    busy: bool,
    status: String,
    rx: Option<Receiver<Event>>,
    cancel: Arc<AtomicBool>,
    access: Arc<UiAccess>,
    jobs: Receiver<UiJob>,
    /// the ACP agent process of this conversation
    agent: acp::Slot,
    bridge: Option<Bridge>,
    bridge_err: Option<String>,
    exe: String,
    stick: bool,
    copied: Option<String>,
    settings_msg: Option<String>,
    show_key: bool,
}

impl Assistant {
    pub fn new(ctx: &egui::Context) -> Self {
        let c = ctx.clone();
        let (access, jobs) = ui_channel(move || c.request_repaint());
        let settings = Settings::load();
        let mut a = Assistant {
            open: std::env::var("OMP_ASSISTANT").is_ok(),
            tab: match std::env::var("OMP_ASSISTANT").as_deref() {
                Ok("settings") => Tab::Settings,
                Ok("setup") => Tab::Setup,
                _ => Tab::Chat,
            },
            saved: serde_json::to_string(&settings).unwrap_or_default(),
            settings,
            history: vec![],
            input: String::new(),
            busy: false,
            status: String::new(),
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            access,
            jobs,
            agent: acp::new_slot(),
            bridge: None,
            bridge_err: None,
            exe: setup::mcp_exe(),
            stick: true,
            copied: None,
            settings_msg: None,
            show_key: false,
        };
        a.sync_bridge();
        a
    }

    /// Edits from the assistant and MCP clients waiting for the UI thread.
    pub fn take_jobs(&self) -> Vec<UiJob> {
        self.jobs.try_iter().collect()
    }

    /// Starts or stops the MCP endpoint as the settings say.
    fn sync_bridge(&mut self) {
        let want = self.settings.mcp_server;
        if let Some(b) = &self.bridge
            && (!want || b.port < self.settings.mcp_port || b.port >= self.settings.mcp_port.saturating_add(16))
        {
            self.bridge = None;
        }
        if want && self.bridge.is_none() {
            match Bridge::start(self.access.clone(), self.settings.mcp_port) {
                Ok(b) => {
                    self.bridge = Some(b);
                    self.bridge_err = None;
                }
                Err(e) => self.bridge_err = Some(e),
            }
        } else if !want {
            self.bridge_err = None;
        }
    }

    /// Removes the discovery files (the app is quitting).
    pub fn shutdown(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        acp::close(&self.agent);
        self.bridge = None;
    }

    fn send(&mut self, ctx: &egui::Context) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.busy {
            return;
        }
        self.input.clear();
        self.history.push(Turn::User(text));
        self.busy = true;
        self.stick = true;
        self.status = "starting…".into();
        self.cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        self.rx = Some(rx);
        let (settings, history, access, cancel, agent) = (self.settings.clone(), self.history.clone(), self.access.clone(), self.cancel.clone(), self.agent.clone());
        let c = ctx.clone();
        let spawned = std::thread::Builder::new().stack_size(16 << 20).spawn(move || llm::run_agent(settings, history, access, cancel, tx, move || c.request_repaint(), agent));
        if let Err(e) = spawned {
            self.finish(Some(format!("cannot start the assistant thread: {e}")));
        }
    }

    fn stop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if self.busy {
            self.history.push(Turn::Note("stopped".into()));
        }
        self.rx = None;
        self.busy = false;
    }

    fn finish(&mut self, err: Option<String>) {
        self.busy = false;
        self.rx = None;
        if let Some(e) = err {
            self.history.push(Turn::Note(format!("error: {e}")));
        }
    }

    fn poll(&mut self) {
        let Some(rx) = &self.rx else { return };
        let mut done: Option<Option<String>> = None;
        loop {
            match rx.try_recv() {
                Ok(Event::Turn(t)) => {
                    self.history.push(t);
                    self.stick = true;
                }
                Ok(Event::Status(s)) => self.status = s,
                Ok(Event::Done) => done = Some(None),
                Ok(Event::Failed(e)) => done = Some(Some(e)),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    done.get_or_insert(None);
                    break;
                }
            }
        }
        if let Some(e) = done {
            self.finish(e);
        }
    }

    fn save_settings(&mut self) {
        let now = serde_json::to_string(&self.settings).unwrap_or_default();
        if now != self.saved {
            self.settings_msg = self.settings.save().err();
            self.saved = now;
        }
    }

    pub fn show(&mut self, ctx: &egui::Context) {
        self.poll();
        if self.busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
        if !self.open {
            return;
        }
        let mut open = true;
        egui::Window::new("🤖 Assistant").open(&mut open).default_size([540.0, 680.0]).min_size([360.0, 320.0]).resizable(true).show(ctx, |ui| {
            ui.horizontal(|ui| {
                for (t, n) in [(Tab::Chat, "💬 Chat"), (Tab::Settings, "⚙ Settings"), (Tab::Setup, "📋 Setup (MCP)")] {
                    ui.selectable_value(&mut self.tab, t, RichText::new(n).size(14.0));
                }
            });
            ui.separator();
            match self.tab {
                Tab::Chat => self.chat(ui, ctx),
                Tab::Settings => self.settings_tab(ui),
                Tab::Setup => self.setup_tab(ui, ctx),
            }
        });
        self.open = open;
    }

    fn model_label(&self) -> String {
        let (p, c) = match self.settings.provider {
            Provider::Anthropic => ("Anthropic", &self.settings.anthropic),
            Provider::OpenAi => ("OpenAI-compatible", &self.settings.openai),
            Provider::Acp => return format!("{} · signed-in account (ACP)", self.settings.acp.agent.label()),
        };
        format!("{p} · {}", c.model)
    }

    fn chat(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let ready = self.settings.ready();
        ui.horizontal(|ui| {
            ui.label(RichText::new(self.model_label()).weak().small());
            if let Some(b) = &self.bridge {
                ui.label(RichText::new(format!("· MCP on :{}", b.port)).weak().small()).on_hover_text("MCP clients (Claude Desktop / Code, Cursor) can edit this model; see the Setup tab");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add_enabled(!self.history.is_empty(), egui::Button::new("🗑 Clear")).on_hover_text("start a new conversation").clicked() {
                    self.stop();
                    self.history.clear();
                    acp::close(&self.agent);
                }
            });
        });
        if !ready {
            ui.horizontal_wrapped(|ui| {
                let msg = if self.settings.provider == Provider::Acp { format!("Cannot find the agent program ({}).", self.settings.acp.command_line()) } else { format!("No API key ({}).", self.settings.key_source()) };
                ui.colored_label(Color32::from_rgb(235, 170, 70), msg);
                if ui.link("Open Settings").clicked() {
                    self.tab = Tab::Settings;
                }
            });
        }
        if self.settings.provider == Provider::Acp && self.bridge.is_none() {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(Color32::from_rgb(235, 170, 70), "The agent reaches this model through the MCP endpoint, which is off: it would edit an in-memory model instead.");
                if ui.link("Turn it on").clicked() {
                    self.settings.mcp_server = true;
                    self.sync_bridge();
                    self.save_settings();
                }
            });
        }
        // the conversation takes the space above the input box
        let input_h = 92.0;
        let h = (ui.available_height() - input_h).max(80.0);
        // results of tool calls by id
        let results: HashMap<&str, (&str, bool)> = self.history.iter().filter_map(|t| if let Turn::Tool { id, content, is_error, .. } = t { Some((id.as_str(), (content.as_str(), *is_error))) } else { None }).collect();
        let mut pick: Option<String> = None;
        egui::ScrollArea::vertical().id_salt("chat").max_height(h).min_scrolled_height(h).auto_shrink([false, false]).stick_to_bottom(self.stick).show(ui, |ui| {
            if self.history.is_empty() {
                ui.add_space(8.0);
                ui.label(RichText::new("Ask for a model, a change or an analysis. The assistant edits the model open in this window; every change can be undone (Ctrl/Cmd+Z).").weak());
                ui.add_space(6.0);
                for e in EXAMPLES {
                    if ui.add(egui::Button::new(RichText::new(*e).small()).wrap().min_size(egui::vec2(ui.available_width(), 0.0))).clicked() {
                        pick = Some(e.to_string());
                    }
                }
            }
            for (i, t) in self.history.iter().enumerate() {
                match t {
                    Turn::User(s) => {
                        egui::Frame::new().fill(ui.visuals().faint_bg_color.gamma_multiply(2.0)).corner_radius(6.0).inner_margin(8.0).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(RichText::new("You").small().weak());
                            ui.add(egui::Label::new(s.as_str()).selectable(true));
                        });
                    }
                    Turn::Assistant { text, calls } => {
                        if !text.is_empty() {
                            ui.label(RichText::new("Assistant").small().weak());
                            ui.add(egui::Label::new(text.as_str()).selectable(true));
                        }
                        for c in calls {
                            tool_step(ui, i, c, results.get(c.id.as_str()).copied(), self.busy);
                        }
                    }
                    Turn::Tool { .. } => {}
                    Turn::Note(n) => {
                        let err = n.starts_with("error");
                        ui.colored_label(if err { Color32::from_rgb(235, 100, 80) } else { Color32::GRAY }, n);
                    }
                }
                ui.add_space(4.0);
            }
            if self.busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(&self.status).weak());
                });
            }
        });
        if let Some(p) = pick {
            self.input = p;
        }
        ui.separator();
        let mut send = false;
        ui.horizontal(|ui| {
            let id = egui::Id::unique("assistant_input");
            // Enter sends: take it before the text field turns it into a new line
            if ui.memory(|m| m.has_focus(id)) && !self.busy && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) {
                send = true;
            }
            let te = egui::TextEdit::multiline(&mut self.input).id(id).desired_rows(3).desired_width(ui.available_width() - 70.0).hint_text("Message (Enter sends, Shift+Enter for a new line)");
            ui.add_enabled(!self.busy, te);
            ui.vertical(|ui| {
                if self.busy {
                    if ui.button("■ Stop").on_hover_text("stop the assistant (a running study is cancelled)").clicked() {
                        self.stop();
                    }
                } else if ui.add_enabled(!self.input.trim().is_empty(), egui::Button::new("Send ➤")).clicked() {
                    send = true;
                }
            });
        });
        if send {
            self.send(ctx);
        }
    }

    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().id_salt("settings").show(ui, |ui| {
            ui.label(RichText::new("Language model").strong());
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.settings.provider, Provider::Anthropic, "Anthropic (Claude)");
                ui.selectable_value(&mut self.settings.provider, Provider::OpenAi, "OpenAI-compatible");
                ui.selectable_value(&mut self.settings.provider, Provider::Acp, "Signed-in agent (ACP)");
            });
            let provider = self.settings.provider;
            if provider == Provider::Acp {
                self.acp_settings(ui);
            } else {
            egui::Grid::new("llm_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label("Model");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.active_mut().model).desired_width(240.0));
                    if provider == Provider::Anthropic {
                        egui::ComboBox::from_id_salt("model_pick").selected_text("choose").show_ui(ui, |ui| {
                            for m in ANTHROPIC_MODELS {
                                if ui.selectable_label(self.settings.anthropic.model == *m, *m).clicked() {
                                    self.settings.anthropic.model = m.to_string();
                                }
                            }
                        });
                    }
                });
                ui.end_row();
                ui.label("Base URL");
                ui.add(egui::TextEdit::singleline(&mut self.settings.active_mut().base_url).desired_width(340.0));
                ui.end_row();
                ui.label("API key");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.active_mut().api_key).password(!self.show_key).desired_width(280.0).hint_text("empty: use the environment variable"));
                    ui.checkbox(&mut self.show_key, "show");
                });
                ui.end_row();
            });
            if provider == Provider::OpenAi {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Presets:");
                    for (n, url, model) in [("OpenAI", "https://api.openai.com/v1", "gpt-4.1"), ("Ollama (local)", "http://localhost:11434/v1", "llama3.1"), ("LM Studio (local)", "http://localhost:1234/v1", ""), ("OpenRouter", "https://openrouter.ai/api/v1", "")] {
                        if ui.small_button(n).clicked() {
                            self.settings.openai.base_url = url.into();
                            if !model.is_empty() {
                                self.settings.openai.model = model.into();
                            }
                        }
                    }
                });
                ui.label(RichText::new("Any server with the OpenAI chat-completions API and tool calling works. The model must support tool calls; for Ollama pull one that does (e.g. llama3.1, qwen2.5, mistral-nemo).").small().weak());
            } else {
                ui.label(RichText::new("Default model claude-sonnet-5-5; also claude-opus-5-5 (strongest) and claude-haiku-5-5 (fastest, cheapest).").small().weak());
            }
            ui.label(RichText::new(format!("Key in use: {}", self.settings.key_source())).small());
            ui.label(RichText::new(format!("The key is stored in {} (readable by your user only), never in model files. Environment variables {} are used when the field is empty.", Settings::path().display(), self.settings.key_env_vars().join(" / "))).small().weak());
            }
            ui.add_space(6.0);
            if provider != Provider::Acp {
                ui.horizontal(|ui| {
                    ui.label("Most tool round trips per message");
                    ui.add(egui::DragValue::new(&mut self.settings.max_steps).range(1..=100));
                    ui.label("Reply token limit");
                    ui.add(egui::DragValue::new(&mut self.settings.max_tokens).range(512..=64000).speed(64));
                });
            }
            ui.separator();
            ui.label(RichText::new("MCP server for other assistants").strong());
            let was = (self.settings.mcp_server, self.settings.mcp_port);
            ui.checkbox(&mut self.settings.mcp_server, "Let MCP clients connect (Claude Desktop, Claude Code, Cursor, …)");
            ui.horizontal(|ui| {
                ui.label("Preferred port");
                ui.add_enabled(self.settings.mcp_server, egui::DragValue::new(&mut self.settings.mcp_port).range(1024..=65520));
                if ui.small_button("default").clicked() {
                    self.settings.mcp_port = DEFAULT_MCP_PORT;
                }
            });
            if was != (self.settings.mcp_server, self.settings.mcp_port) {
                self.sync_bridge();
            }
            match (&self.bridge, &self.bridge_err) {
                (Some(b), _) => {
                    ui.colored_label(Color32::from_rgb(120, 200, 120), format!("Listening on 127.0.0.1:{} (this computer only, token protected)", b.port));
                }
                (None, Some(e)) => {
                    ui.colored_label(Color32::from_rgb(235, 100, 80), format!("Cannot listen: {e}"));
                }
                _ => {
                    ui.label(RichText::new("Off: MCP clients work on an in-memory model only.").weak());
                }
            }
            ui.label(RichText::new("See the Setup tab for how to add omp-mcp to your assistant.").small().weak());
            if let Some(m) = &self.settings_msg {
                ui.colored_label(Color32::from_rgb(235, 100, 80), format!("could not save settings: {m}"));
            }
        });
        self.save_settings();
    }

    /// Settings of the ACP provider: which agent, how it starts, and how it signs in.
    fn acp_settings(&mut self, ui: &mut egui::Ui) {
        let cfg = &mut self.settings.acp;
        ui.horizontal(|ui| {
            ui.label("Agent");
            for a in AcpAgent::ALL {
                ui.selectable_value(&mut cfg.agent, a, a.label());
            }
        });
        egui::Grid::new("acp_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Command");
            ui.add(egui::TextEdit::singleline(&mut cfg.command).desired_width(380.0).hint_text(cfg.agent.default_command()));
            ui.end_row();
        });
        let keys = cfg.agent.key_env_vars().join(" / ");
        let label = if keys.is_empty() { "Use the signed-in account".to_string() } else { format!("Use the signed-in account (hide {keys} from the agent)") };
        ui.checkbox(&mut cfg.account_only, label).on_hover_text("Agents prefer an API key in the environment over their login; hiding it makes the account's plan run the requests");
        match cfg.exe() {
            Some(p) => {
                ui.colored_label(Color32::from_rgb(120, 200, 120), format!("Found {}", p.display()));
            }
            None => {
                ui.colored_label(Color32::from_rgb(235, 100, 80), "Program not found. Install it (the default commands need Node.js for npx), or enter the full path above.");
            }
        }
        ui.label(RichText::new(format!("The agent runs as an Agent Client Protocol server and signs in with its own account, no API key needed: {} once, then chat here. It edits the open model through omp-mcp (needs the MCP endpoint below); other tools it asks for are refused. The default commands are the usual ACP launchers and can be changed.", cfg.agent.login_hint())).small().weak());
    }

    fn setup_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        egui::ScrollArea::vertical().id_salt("setup").show(ui, |ui| {
            ui.label(RichText::new(format!("MCP server program: {}", self.exe)).small().monospace());
            for (si, sec) in setup::sections(&self.exe).into_iter().enumerate() {
                egui::CollapsingHeader::new(RichText::new(&sec.title).strong()).id_salt(("setup_sec", si)).default_open(si < 3).show(ui, |ui| {
                    for (ii, it) in sec.items.iter().enumerate() {
                        match it {
                            Item::Text(t) => {
                                ui.add(egui::Label::new(t.as_str()).selectable(true));
                            }
                            Item::Code(label, text) => {
                                egui::Frame::group(ui.style()).show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        if !label.is_empty() {
                                            ui.label(RichText::new(label).small().weak());
                                        }
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            let key = format!("{si}.{ii}");
                                            let done = self.copied.as_deref() == Some(key.as_str());
                                            if ui.small_button(if done { "✔ copied" } else { "📋 Copy" }).clicked() {
                                                ctx.copy_text(text.clone());
                                                self.copied = Some(key);
                                            }
                                        });
                                    });
                                    ui.add(egui::Label::new(RichText::new(text).monospace().small()).selectable(true));
                                });
                            }
                        }
                        ui.add_space(4.0);
                    }
                });
            }
        });
    }
}

/// One tool call of the assistant: a collapsed line with the outcome, details on demand.
fn tool_step(ui: &mut egui::Ui, turn: usize, c: &llm::ToolCall, result: Option<(&str, bool)>, busy: bool) {
    let (mark, col) = match result {
        Some((_, false)) => ("✔", Color32::from_rgb(120, 200, 120)),
        Some((_, true)) => ("✖", Color32::from_rgb(235, 100, 80)),
        None if busy => ("⏳", Color32::GRAY),
        None => ("•", Color32::GRAY),
    };
    let brief = brief_args(&c.args);
    let title = RichText::new(format!("{mark} {} {}", c.name, brief)).small().color(col);
    egui::CollapsingHeader::new(title).id_salt(("tool_step", turn, &c.id)).default_open(false).show(ui, |ui| {
        let args = serde_json::to_string_pretty(&c.args).unwrap_or_default();
        ui.add(egui::Label::new(RichText::new(clip(&args, 1500)).monospace().small()).selectable(true));
        if let Some((r, _)) = result {
            ui.separator();
            egui::ScrollArea::vertical().id_salt(("tool_res", turn, &c.id)).max_height(220.0).show(ui, |ui| {
                ui.add(egui::Label::new(RichText::new(clip(r, 6000)).monospace().small()).selectable(true));
            });
        }
    });
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}

fn brief_args(a: &serde_json::Value) -> String {
    let Some(o) = a.as_object() else { return String::new() };
    let s = o.iter().map(|(k, v)| format!("{k}={}", match v { serde_json::Value::String(s) => s.clone(), other => other.to_string() })).collect::<Vec<_>>().join(", ");
    clip(&s.replace('\n', " "), 70)
}
