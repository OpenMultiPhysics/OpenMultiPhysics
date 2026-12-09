//! The assistant window: chat with a language model that edits the open model through the tool
//! layer, provider settings, and the setup instructions (Info tab). Tool edits arrive as jobs that the
//! app runs on the UI thread (`OmpApp::run_mcp_jobs`), so they go through the normal change /
//! undo path.

use super::icons::{self, ui as ic};
use eframe::egui::{self, Color32, RichText};
use omp::mcp::acp;
use omp::mcp::attach::{self, Attachment, File, Image};
use omp::mcp::bridge::{Bridge, UiAccess, UiJob, ui_channel};
use omp::mcp::config::{self, ANTHROPIC_MODELS, AcpAgent, AcpCfg, AcpOption, CLAUDE_THINKING_MEDIUM, DEFAULT_MCP_PORT, OPENAI_EFFORTS, Provider, Settings};
use omp::mcp::llm::{self, Event, Turn};
use omp::mcp::setup::{self, Item};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Chat,
    DesignLog,
    Settings,
    /// setup instructions: ACP, API keys, MCP clients
    Info,
}

/// Thinking budgets offered for the Claude Code agent.
const THINKING_BUDGETS: &[(Option<u32>, &str)] = &[(None, "default"), (Some(0), "off"), (Some(4_000), "low"), (Some(CLAUDE_THINKING_MEDIUM), "medium"), (Some(32_000), "high")];

/// Narrowest message box beside which the Send / Attach labels are kept on one line.
const MIN_INPUT_W: f32 = 220.0;

const EXAMPLES: &[&str] = &[
    "Load the slider-crank example, run it and tell me the maximum piston velocity.",
    "Build a 2 kg mass on a spring (5000 N/m) and damper (20 N·s/m) released from 0.1 m, run 2 s and report the oscillation frequency.",
    "Check my model for errors and explain how to fix each one.",
    "Find the first five natural frequencies of a 1 m steel cantilever beam.",
];

/// State of one chat tab: its conversation, draft message, attachments, worker channel and ACP
/// agent process.
struct ChatSession {
    id: u64,
    title: String,
    history: Vec<Turn>,
    input: String,
    busy: bool,
    status: String,
    rx: Option<Receiver<Event>>,
    cancel: Arc<AtomicBool>,
    /// the ACP agent process of this conversation
    agent: acp::Slot,
    stick: bool,
    /// images and files attached to the message being written (pasted, dropped or picked)
    pending: Vec<Attachment>,
    /// thumbnails of the attached images, by the address of their bytes (the entry holds the
    /// bytes, so that no other image can get the address while the entry exists)
    thumbs: HashMap<usize, (Arc<Vec<u8>>, egui::TextureHandle)>,
    /// why the last attachment was refused
    attach_msg: Option<String>,
    /// what the running agent process was started for: provider, ACP agent, command line
    agent_key: (Provider, AcpAgent, String),
}

impl ChatSession {
    fn new(id: u64, agent_key: (Provider, AcpAgent, String)) -> Self {
        ChatSession {
            id,
            title: format!("Chat {id}"),
            history: vec![],
            input: String::new(),
            busy: false,
            status: String::new(),
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            agent: acp::new_slot(),
            stick: true,
            pending: vec![],
            thumbs: HashMap::new(),
            attach_msg: None,
            agent_key,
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

    fn shutdown(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        acp::close(&self.agent);
        self.rx = None;
        self.busy = false;
    }

    fn poll(&mut self, settings: &mut Settings, listed: &mut HashSet<String>) {
        let Some(rx) = &self.rx else { return };
        let mut done: Option<Option<String>> = None;
        loop {
            match rx.try_recv() {
                Ok(Event::Turn(t)) => {
                    self.history.push(t);
                    self.stick = true;
                }
                Ok(Event::Status(s)) => self.status = s,
                Ok(Event::Options(a, o)) => {
                    if a == settings.acp.agent {
                        listed.insert(options_key(&settings.acp));
                    }
                    settings.acp.offered.insert(a.label().into(), o);
                }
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

    /// Applies a change of mode or agent to the next message: the agent process of the old
    /// setup is ended (not while a message is running), and a note marks the switch.
    fn sync_agent(&mut self, key: &(Provider, AcpAgent, String), model_label: &str) {
        if self.busy || *key == self.agent_key {
            return;
        }
        let switched = key.0 != self.agent_key.0 || (key.0 == Provider::Acp && key.1 != self.agent_key.1);
        self.agent_key = key.clone();
        acp::close(&self.agent);
        if switched && !self.history.is_empty() {
            self.history.push(Turn::Note(format!("switched to {model_label}")));
            self.stick = true;
        }
    }

    /// Images pasted (Ctrl/Cmd+V with an image on the clipboard) and files dropped on the window.
    fn take_attachments(&mut self, ui: &egui::Ui) {
        let (pasted, dropped) = ui.input(|i| (i.events.iter().filter_map(|e| if let egui::Event::PasteImage(im) = e { Some(im.clone()) } else { None }).collect::<Vec<_>>(), i.raw.dropped_files.clone()));
        for im in pasted {
            let rgba: Vec<u8> = im.pixels.iter().flat_map(|p| p.to_srgba_unmultiplied()).collect();
            self.add_attachment(Image::from_rgba(im.size[0], im.size[1], rgba).map(Attachment::Image));
        }
        for f in dropped {
            let r = Attachment::from_path(f.path());
            self.add_attachment(r);
        }
    }

    fn add_attachment(&mut self, r: Result<Attachment, String>) {
        match r {
            Ok(_) if self.pending.len() >= attach::MAX_PER_MESSAGE => self.attach_msg = Some(format!("At most {} attachments per message.", attach::MAX_PER_MESSAGE)),
            Ok(a) if self.pending.iter().map(|p| p.size()).sum::<u64>() + a.size() > attach::MAX_TOTAL_BYTES => {
                self.attach_msg = Some(format!("{} would take the attachments of this message over {} in total; remove one first.", a.name(), attach::fmt_size(attach::MAX_TOTAL_BYTES)))
            }
            Ok(im) => {
                self.pending.push(im);
                self.attach_msg = None;
            }
            Err(e) => self.attach_msg = Some(e),
        }
    }

    fn tooltip(&self) -> String {
        let first = self.history.iter().find_map(|t| if let Turn::User { text, .. } = t { Some(clip(text, 80)) } else { None });
        match (first, self.busy) {
            (Some(f), true) => format!("{f} ({})", self.status),
            (Some(f), false) => f,
            (None, true) => format!("{} ({})", self.title, self.status),
            (None, false) => self.title.clone(),
        }
    }
}

pub struct Assistant {
    pub open: bool,
    view: View,
    settings: Settings,
    saved: String,
    chats: Vec<ChatSession>,
    active_chat: usize,
    next_chat_id: u64,
    access: Arc<UiAccess>,
    jobs: Receiver<UiJob>,
    bridge: Option<Bridge>,
    bridge_err: Option<String>,
    exe: String,
    copied: Option<String>,
    settings_msg: Option<String>,
    show_key: bool,
    /// the agent setups ([`options_key`]) that listed their options since the app started
    listed: HashSet<String>,
    /// chat tab currently being renamed inline: `(chat_id, draft_title)`
    renaming: Option<(u64, String)>,
    /// focus the rename field on the next frame
    rename_focus: bool,
    /// horizontal scroll state of the chat tab strip (for left/right scroll arrows)
    tabs_scroll: f32,
    tabs_max_scroll: f32,
    tabs_scroll_to: Option<f32>,
}

impl Assistant {
    pub fn new(ctx: &egui::Context) -> Self {
        omp::mcp::acp::reap_orphans();
        let c = ctx.clone();
        let (access, jobs) = ui_channel(move || c.request_repaint());
        let settings = Settings::load();
        let first = ChatSession::new(1, agent_key(&settings));
        let mut a = Assistant {
            open: std::env::var("OMP_ASSISTANT").is_ok(),
            view: match std::env::var("OMP_ASSISTANT").as_deref() {
                Ok("settings") => View::Settings,
                Ok("setup" | "info") => View::Info,
                _ => View::Chat,
            },
            saved: serde_json::to_string(&settings).unwrap_or_default(),
            settings,
            chats: vec![first],
            active_chat: 0,
            next_chat_id: 2,
            access,
            jobs,
            bridge: None,
            bridge_err: None,
            exe: setup::mcp_exe(),
            copied: None,
            settings_msg: None,
            show_key: false,
            listed: HashSet::new(),
            renaming: None,
            rename_focus: false,
            tabs_scroll: 0.0,
            tabs_max_scroll: 0.0,
            tabs_scroll_to: None,
        };
        a.sync_bridge();
        a
    }

    /// Opens a new chat tab and switches to it.
    fn new_chat(&mut self) {
        let id = self.next_chat_id;
        self.next_chat_id += 1;
        let key = agent_key(&self.settings);
        self.chats.push(ChatSession::new(id, key));
        self.active_chat = self.chats.len() - 1;
        self.view = View::Chat;
        self.tabs_scroll_to = Some(self.tabs_max_scroll + 400.0);
    }

    /// Closes chat tab `idx`, ending any running work or ACP process it owns.
    fn close_chat(&mut self, idx: usize) {
        if self.chats.len() <= 1 || idx >= self.chats.len() {
            return;
        }
        let mut removed = self.chats.remove(idx);
        if self.renaming.as_ref().is_some_and(|(id, _)| *id == removed.id) {
            self.renaming = None;
        }
        removed.shutdown();
        if self.active_chat >= self.chats.len() {
            self.active_chat = self.chats.len() - 1;
        } else if idx < self.active_chat {
            self.active_chat -= 1;
        }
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
        for c in &mut self.chats {
            c.shutdown();
        }
        omp::mcp::acp::end_all();
        self.bridge = None;
    }

    fn send(&mut self, ctx: &egui::Context) {
        let idx = self.active_chat;
        let chat = &mut self.chats[idx];
        let text = chat.input.trim().to_string();
        if (text.is_empty() && chat.pending.is_empty()) || chat.busy {
            return;
        }
        chat.input.clear();
        let attachments = std::mem::take(&mut chat.pending);
        chat.attach_msg = None;
        let text = if text.is_empty() { "See the attached file(s).".to_string() } else { text };
        chat.history.push(Turn::User { text, attachments });
        chat.stick = true;
        let (history, access) = (chat.history.clone(), self.access.clone());
        self.spawn(idx, ctx, move |settings, cancel, tx, wake, agent| llm::run_agent(settings, history, access, cancel, tx, wake, agent));
    }

    /// Starts the ACP agent to list the models and thinking levels it offers.
    fn load_options(&mut self, ctx: &egui::Context) {
        let idx = self.active_chat;
        if !self.chats[idx].busy {
            self.spawn(idx, ctx, |settings, cancel, tx, wake, agent| acp::connect(&settings, &agent, &cancel, &tx, &wake));
        }
    }

    /// Runs `work` on a worker thread that reports to chat tab `idx`.
    fn spawn(&mut self, idx: usize, ctx: &egui::Context, work: impl FnOnce(Settings, Arc<AtomicBool>, Sender<Event>, Box<dyn Fn()>, acp::Slot) + Send + 'static) {
        // a change of agent settings not yet applied would end the process started here
        self.sync_agent();
        let settings = self.settings.clone();
        let chat = &mut self.chats[idx];
        chat.busy = true;
        chat.status = "starting…".into();
        chat.cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        chat.rx = Some(rx);
        let (cancel, agent) = (chat.cancel.clone(), chat.agent.clone());
        let c = ctx.clone();
        let spawned = std::thread::Builder::new().stack_size(16 << 20).spawn(move || work(settings, cancel, tx, Box::new(move || c.request_repaint()), agent));
        if let Err(e) = spawned {
            chat.finish(Some(format!("cannot start the assistant thread: {e}")));
        }
    }

    fn poll(&mut self) {
        for c in &mut self.chats {
            c.poll(&mut self.settings, &mut self.listed);
        }
    }

    /// Applies a change of mode or agent to every idle chat tab.
    fn sync_agent(&mut self) {
        let key = agent_key(&self.settings);
        let label = self.model_label();
        for c in &mut self.chats {
            c.sync_agent(&key, &label);
        }
    }

    fn save_settings(&mut self) {
        let now = serde_json::to_string(&self.settings).unwrap_or_default();
        if now != self.saved {
            self.settings_msg = self.settings.save().err();
            self.saved = now;
        }
    }

    pub fn show(&mut self, ctx: &egui::Context, design_log: &[omp::opt::DesignLogEntry]) {
        self.poll();
        if self.chats.iter().any(|c| c.busy) {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
        if !self.open {
            return;
        }
        let mut open = true;
        // a native OS window (an egui window when viewports are embedded); repaints go through the
        // window's own context
        super::detach::native_window(ctx, "assistant", "Assistant", [540.0, 680.0], &mut open, |ui| {
            let ctx = ui.ctx().clone();
            let ctx = &ctx;
            self.top_bar(ui, design_log.len());
            ui.separator();
            match self.view {
                View::Chat => self.chat(ui, ctx),
                View::DesignLog => self.design_log_tab(ui, design_log),
                View::Settings => self.settings_tab(ui),
                View::Info => self.info_tab(ui, ctx),
            }
        });
        self.open = open;
        // mode / agent changes made on any tab take effect with the next message and are saved
        self.sync_agent();
        self.save_settings();
    }

    /// Top bar: chat tabs (scrollable with left/right arrows when overflowing) and `+` on the left;
    /// Design Log, Settings and Info buttons in the upper right.
    fn top_bar(&mut self, ui: &mut egui::Ui, log_count: usize) {
        let mut close_idx: Option<usize> = None;
        let mut add_chat = false;
        let mut start_rename: Option<(u64, String)> = None;
        let mut commit_rename: Option<(u64, String)> = None;
        let mut cancel_rename = false;
        let can_close = self.chats.len() > 1;
        let overflow = self.tabs_max_scroll > 1.0;
        const SCROLL_STEP: f32 = 120.0;

        ui.horizontal(|ui| {
            let right_w = if log_count > 0 { 184.0 } else { 158.0 };
            let plus_w = 28.0;
            let arrows_w = if overflow { 52.0 } else { 0.0 };
            let tabs_w = (ui.available_width() - right_w - plus_w - arrows_w).max(60.0);

            if overflow {
                let can_left = self.tabs_scroll > 0.5;
                if ui
                    .add_enabled(can_left, egui::Button::new(icons::atom_sized(ic::CHEVRON_LEFT, 13.0)).frame_when_inactive(false))
                    .on_hover_text("Scroll tabs left")
                    .clicked()
                {
                    self.tabs_scroll_to = Some((self.tabs_scroll - SCROLL_STEP).max(0.0));
                }
            }

            let mut sa = egui::ScrollArea::horizontal()
                .id_salt("assistant_tabs")
                .max_width(tabs_w)
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden);
            if let Some(target) = self.tabs_scroll_to.take() {
                sa = sa.horizontal_scroll_offset(target);
            }
            let out = sa.show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for (idx, chat) in self.chats.iter().enumerate() {
                        let selected = self.view == View::Chat && self.active_chat == idx;
                        let icon = if chat.busy { ic::BUSY } else { ic::CHAT };
                        if let Some((rid, buf)) = &mut self.renaming
                            && *rid == chat.id
                        {
                            let id = egui::Id::unique(("assistant_tab_rename", chat.id));
                            let resp = ui.add(egui::TextEdit::singleline(buf).id(id).desired_width(96.0).clip_text(true));
                            if self.rename_focus {
                                resp.request_focus();
                                self.rename_focus = false;
                            }
                            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                cancel_rename = true;
                            } else if resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                commit_rename = Some((chat.id, buf.clone()));
                            }
                        } else {
                            let btn = egui::Button::new((icons::atom(icon), RichText::new(&chat.title).size(13.5))).selected(selected).frame_when_inactive(selected);
                            let tip = format!("{}\nDouble-click or right-click to rename", chat.tooltip());
                            let resp = ui.add(btn).on_hover_text(tip);
                            if resp.double_clicked() {
                                self.active_chat = idx;
                                self.view = View::Chat;
                                start_rename = Some((chat.id, chat.title.clone()));
                            } else if resp.clicked() {
                                self.active_chat = idx;
                                self.view = View::Chat;
                            }
                            resp.context_menu(|ui| {
                                if ui.button("Rename").clicked() {
                                    self.active_chat = idx;
                                    self.view = View::Chat;
                                    start_rename = Some((chat.id, chat.title.clone()));
                                    ui.close();
                                }
                                if can_close && ui.button("Close").clicked() {
                                    close_idx = Some(idx);
                                    ui.close();
                                }
                            });
                        }
                        if can_close
                            && ui
                                .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 11.0)).frame(false))
                                .on_hover_text(format!("Close {}", chat.title))
                                .clicked()
                        {
                            close_idx = Some(idx);
                        }
                    }
                });
            });
            self.tabs_scroll = out.state.clamped_offset().x;
            self.tabs_max_scroll = (out.content_size.x - out.inner_rect.width()).max(0.0);

            if overflow {
                let can_right = self.tabs_scroll < self.tabs_max_scroll - 0.5;
                if ui
                    .add_enabled(can_right, egui::Button::new(icons::atom_sized(ic::CHEVRON_RIGHT, 13.0)).frame_when_inactive(false))
                    .on_hover_text("Scroll tabs right")
                    .clicked()
                {
                    self.tabs_scroll_to = Some((self.tabs_scroll + SCROLL_STEP).min(self.tabs_max_scroll));
                }
            }

            if ui.add(egui::Button::new(icons::atom(ic::PLUS)).frame_when_inactive(false)).on_hover_text("New chat tab").clicked() {
                add_chat = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let info_on = self.view == View::Info;
                if ui.add(egui::Button::new(icons::atom(ic::INFO)).selected(info_on).frame_when_inactive(info_on)).on_hover_text("Info & setup instructions").clicked() {
                    self.view = if info_on { View::Chat } else { View::Info };
                }
                let settings_on = self.view == View::Settings;
                if ui.add(egui::Button::new(icons::atom(ic::SETTINGS)).selected(settings_on).frame_when_inactive(settings_on)).on_hover_text("Settings").clicked() {
                    self.view = if settings_on { View::Chat } else { View::Settings };
                }
                let log_on = self.view == View::DesignLog;
                let log_label = if log_count > 0 { format!("Design Log ({log_count})") } else { "Design Log".to_string() };
                if ui
                    .add(egui::Button::new((icons::atom_sized(ic::BOOK, 13.0), RichText::new(log_label).size(12.5))).selected(log_on).frame_when_inactive(log_on))
                    .on_hover_text("Engineering Design Log (immutable traceability of DOE, optimization, surrogates, MC, verification & apply)")
                    .clicked()
                {
                    self.view = if log_on { View::Chat } else { View::DesignLog };
                }
            });
        });

        if cancel_rename {
            self.renaming = None;
        } else if let Some((id, name)) = commit_rename {
            let trimmed = name.trim();
            if !trimmed.is_empty()
                && let Some(c) = self.chats.iter_mut().find(|c| c.id == id)
            {
                c.title = trimmed.to_string();
            }
            self.renaming = None;
        }
        if let Some(r) = start_rename {
            self.renaming = Some(r);
            self.rename_focus = true;
        }
        if let Some(idx) = close_idx {
            self.close_chat(idx);
        }
        if add_chat {
            self.new_chat();
        }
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
        let idx = self.active_chat;
        self.chats[idx].take_attachments(ui);
        self.mode_bar(ui, ctx);
        let model_label = self.model_label();
        ui.horizontal(|ui| {
            ui.label(RichText::new(model_label).weak().small());
            if let Some(b) = &self.bridge {
                ui.label(RichText::new(format!("· MCP on :{}", b.port)).weak().small()).on_hover_text("MCP clients (Claude Desktop / Code, Antigravity, Cursor) can edit this model; see Info (ⓘ)");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let chat = &mut self.chats[idx];
                if ui.add_enabled(!chat.history.is_empty(), icons::button(ic::TRASH, "Clear")).on_hover_text("Clear this conversation").clicked() {
                    chat.stop();
                    chat.history.clear();
                    chat.thumbs.clear();
                    acp::close(&chat.agent);
                }
            });
        });
        if !ready {
            ui.horizontal_wrapped(|ui| {
                let msg = if self.settings.provider == Provider::Acp { self.acp_missing_message() } else { format!("No API key ({}).", self.settings.key_source()) };
                ui.colored_label(Color32::from_rgb(235, 170, 70), msg);
                if ui.link("Setup help (Info)").clicked() {
                    self.view = View::Info;
                }
                if ui.link("Open Settings").clicked() {
                    self.view = View::Settings;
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
        let chat = &mut self.chats[idx];
        let chat_id = chat.id;
        // the conversation takes the space above the input box
        let input_h = 92.0 + if chat.pending.is_empty() { 0.0 } else { 88.0 } + if chat.attach_msg.is_some() { 18.0 } else { 0.0 };
        let h = (ui.available_height() - input_h).max(80.0);
        // results of tool calls by id
        let results: HashMap<&str, (&str, bool)> = chat.history.iter().filter_map(|t| if let Turn::Tool { id, content, is_error, .. } = t { Some((id.as_str(), (content.as_str(), *is_error))) } else { None }).collect();
        let mut pick: Option<String> = None;
        egui::ScrollArea::vertical().id_salt(("chat", chat_id)).max_height(h).min_scrolled_height(h).auto_shrink([false, false]).stick_to_bottom(chat.stick).show(ui, |ui| {
            if chat.history.is_empty() {
                ui.add_space(8.0);
                ui.label(RichText::new("Ask for a model, a change or an analysis. The assistant edits the model open in this window; every change can be undone (Ctrl/Cmd+Z).").weak());
                ui.add_space(6.0);
                for e in EXAMPLES {
                    if ui.add(egui::Button::new(RichText::new(*e).small()).wrap().min_size(egui::vec2(ui.available_width(), 0.0))).clicked() {
                        pick = Some(e.to_string());
                    }
                }
            }
            for (i, t) in chat.history.iter().enumerate() {
                match t {
                    Turn::User { text, attachments } => {
                        egui::Frame::new().fill(ui.visuals().faint_bg_color.gamma_multiply(2.0)).corner_radius(6.0).inner_margin(8.0).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(RichText::new("You").small().weak());
                            if !attachments.is_empty() {
                                ui.horizontal_wrapped(|ui| {
                                    for a in attachments {
                                        match a {
                                            Attachment::Image(im) => {
                                                if let Some(t) = thumb(&mut chat.thumbs, ctx, im) {
                                                    ui.add(egui::Image::new((t.id(), fit(t.size_vec2(), 96.0)))).on_hover_text(format!("{} × {} px", im.width, im.height));
                                                }
                                            }
                                            Attachment::File(f) => file_chip(ui, f),
                                        }
                                    }
                                });
                            }
                            ui.add(egui::Label::new(text.as_str()).selectable(true));
                        });
                    }
                    Turn::Assistant { text, calls, .. } => {
                        if !text.is_empty() {
                            ui.label(RichText::new("Assistant").small().weak());
                            ui.add(egui::Label::new(text.as_str()).selectable(true));
                        }
                        for c in calls {
                            tool_step(ui, chat_id, i, c, results.get(c.id.as_str()).copied(), chat.busy);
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
            if chat.busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(&chat.status).weak());
                });
            }
        });
        if let Some(p) = pick {
            chat.input = p;
        }
        ui.separator();
        let mut send = false;
        if !chat.pending.is_empty() {
            let mut remove: Option<usize> = None;
            ui.horizontal_wrapped(|ui| {
                for (i, a) in chat.pending.iter().enumerate() {
                    ui.vertical(|ui| {
                        match a {
                            Attachment::Image(im) => {
                                if let Some(t) = thumb(&mut chat.thumbs, ctx, im) {
                                    ui.add(egui::Image::new((t.id(), fit(t.size_vec2(), 56.0)))).on_hover_text(format!("{} × {} px", im.width, im.height));
                                }
                            }
                            Attachment::File(f) => file_chip(ui, f),
                        }
                        if ui.add(icons::button(ic::CLOSE, "Remove").small()).on_hover_text("Do not send this attachment").clicked() {
                            remove = Some(i);
                        }
                    });
                }
            });
            if let Some(i) = remove {
                let a = chat.pending.remove(i);
                chat.thumbs.remove(&a.key());
            }
        }
        if let Some(m) = &chat.attach_msg {
            ui.colored_label(Color32::from_rgb(235, 170, 70), RichText::new(m).small());
        }
        ui.horizontal(|ui| {
            let id = egui::Id::unique(("assistant_input", chat_id));
            // Enter sends: take it before the text field turns it into a new line
            if ui.memory(|m| m.has_focus(id)) && !chat.busy && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) {
                send = true;
            }
            // button labels stay on one line while the message box keeps a usable width beside them;
            // in a narrower window they wrap in a narrow column instead
            let text_w = ["Send", "Stop", "Attach"].into_iter().map(|t| egui::WidgetText::from(t).into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Button).size().x).fold(0.0, f32::max);
            let sp = ui.spacing();
            let full_w = (text_w + icons::SIZE + sp.icon_spacing + 2.0 * sp.button_padding.x).ceil() + 2.0;
            let one_line = ui.available_width() - full_w - sp.item_spacing.x >= MIN_INPUT_W;
            let field_w = ui.available_width() - if one_line { full_w + sp.item_spacing.x } else { 70.0 };
            let te = egui::TextEdit::multiline(&mut chat.input).id(id).desired_rows(3).desired_width(field_w).hint_text("Message (Enter sends, Shift+Enter for a new line; paste an image or drop a file to attach it)");
            ui.add_enabled(!chat.busy, te);
            ui.vertical(|ui| {
                if one_line {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                }
                if chat.busy {
                    if ui.add(icons::button(ic::STOP, "Stop")).on_hover_text("Stop the assistant (a running study is cancelled)").clicked() {
                        chat.stop();
                    }
                } else if ui.add_enabled(!chat.input.trim().is_empty() || !chat.pending.is_empty(), egui::Button::new(("Send", icons::atom(ic::SEND)))).clicked() {
                    send = true;
                }
                let room = chat.pending.len() < attach::MAX_PER_MESSAGE;
                if ui.add_enabled(room, icons::button(ic::IMPORT, "Attach")).on_hover_text(format!("Attach an image or a file (PDF, text, data, an OpenMultiPhysics model; up to {} each). You can also paste an image with Ctrl/Cmd+V or drop files on this window.", attach::fmt_size(attach::MAX_FILE_BYTES))).clicked()
                    && let Some(path) = rfd::FileDialog::new().pick_file()
                {
                    let r = Attachment::from_path(&path);
                    chat.add_attachment(r);
                }
            });
        });
        if send {
            self.send(ctx);
        }
    }

    /// Whether the active ACP command starts with Node.js / npm / npx.
    fn acp_needs_node(&self) -> bool {
        matches!(self.settings.acp.argv().first().map(|p| p.rsplit(['/', '\\']).next().unwrap_or(p).to_ascii_lowercase()), Some(p) if p.starts_with("npx") || p.starts_with("node") || p.starts_with("npm"))
    }

    /// Why the ACP agent cannot start (its program is missing).
    fn acp_missing_message(&self) -> String {
        let cmd = self.settings.acp.command_line();
        if self.acp_needs_node() {
            format!("Node.js (npx) was not found, which `{cmd}` needs.")
        } else {
            format!("Cannot find the agent program ({cmd}).")
        }
    }

    /// The mode dropdown of the Chat tab: a signed-in ACP agent, or an API key,
    /// with the agent or the provider, the model and its thinking level next to it, and the other
    /// model settings below. A change applies to the next message.
    fn mode_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut load = false;
        let busy = self.chats[self.active_chat].busy;
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal_wrapped(|ui| {
                let acp = self.settings.provider == Provider::Acp;
                egui::ComboBox::from_id_salt("assistant_mode").width(170.0).selected_text(self.settings.provider.mode_label()).show_ui(ui, |ui| {
                    if ui.selectable_label(acp, Provider::Acp.mode_label()).on_hover_text("A coding agent (Claude Code, Codex, Antigravity, …) runs on the account you are signed in with, no API key").clicked() {
                        self.settings.set_acp_mode(true);
                    }
                    if ui.selectable_label(!acp, Provider::OpenAi.mode_label()).on_hover_text("Call an Anthropic or OpenAI-compatible API with your key (or a local server)").clicked() {
                        self.settings.set_acp_mode(false);
                    }
                });
                if acp {
                    egui::ComboBox::from_id_salt("assistant_agent").selected_text(self.settings.acp.agent.label()).show_ui(ui, |ui| {
                        for a in AcpAgent::ALL {
                            ui.selectable_value(&mut self.settings.acp.agent, a, a.label());
                        }
                    });
                    load = self.acp_options(ui);
                } else {
                    egui::ComboBox::from_id_salt("assistant_api").selected_text(self.settings.provider.label()).show_ui(ui, |ui| {
                        for p in [Provider::Anthropic, Provider::OpenAi] {
                            if ui.selectable_label(self.settings.provider == p, p.label()).clicked() {
                                self.settings.set_api_provider(p);
                            }
                        }
                    });
                    if self.settings.provider == Provider::Anthropic {
                        egui::ComboBox::from_id_salt("assistant_model").selected_text(self.settings.anthropic.model.clone()).show_ui(ui, |ui| {
                            for m in ANTHROPIC_MODELS {
                                ui.selectable_value(&mut self.settings.anthropic.model, m.to_string(), *m);
                            }
                        });
                    } else {
                        ui.add(egui::TextEdit::singleline(&mut self.settings.openai.model).desired_width(130.0).hint_text("model"));
                    }
                    self.effort_box(ui);
                }
            });
            if self.settings.provider != Provider::Acp {
                egui::CollapsingHeader::new(RichText::new("Model settings").small()).id_salt("assistant_model_settings").show(ui, |ui| self.model_limits(ui));
            }
        });
        if load {
            self.load_options(ctx);
        }
    }

    /// The thinking (reasoning) effort of an API model.
    fn effort_box(&mut self, ui: &mut egui::Ui) {
        let levels = match self.settings.provider {
            Provider::Anthropic => config::anthropic_efforts(&self.settings.anthropic.model),
            _ => OPENAI_EFFORTS,
        };
        if levels.is_empty() {
            return;
        }
        let selected = format!("Thinking: {}", self.settings.effort().unwrap_or("default"));
        let effort = &mut self.settings.active_mut().effort;
        egui::ComboBox::from_id_salt("assistant_effort")
            .selected_text(selected)
            .show_ui(ui, |ui| {
                ui.selectable_value(effort, String::new(), "default");
                for l in levels {
                    ui.selectable_value(effort, l.to_string(), *l);
                }
            })
            .response
            .on_hover_text("How much the model thinks before it answers: higher levels are slower, use more tokens and may need a larger reply token limit. Not every OpenAI-compatible model accepts it");
    }

    /// The model and thinking selectors of the ACP agent. Returns whether the agent is to be
    /// started to list them.
    fn acp_options(&mut self, ui: &mut egui::Ui) -> bool {
        // the list is missing, or left from an earlier run of the app or another agent command
        let stale = !self.listed.contains(&options_key(&self.settings.acp));
        let cfg = &mut self.settings.acp;
        let agent = cfg.agent.label();
        let offered: Vec<AcpOption> = cfg.offered.get(agent).cloned().unwrap_or_default();
        for o in &offered {
            let picked = cfg.wanted(o).unwrap_or_else(|| o.current.clone());
            let shown = o.values.iter().find(|v| v.0 == picked).map_or(picked.as_str(), |v| v.1.as_str());
            egui::ComboBox::from_id_salt(("assistant_acp", &o.id)).selected_text(format!("{}: {shown}", o.name)).show_ui(ui, |ui| {
                for (value, name) in &o.values {
                    if ui.selectable_label(picked == *value, name.as_str()).clicked() {
                        cfg.chosen.entry(agent.into()).or_default().insert(o.id.clone(), value.clone());
                    }
                }
            });
        }
        // Claude Code takes a thinking budget at start-up when it offers no thinking level
        if cfg.agent == AcpAgent::Claude && !offered.iter().any(|o| o.category == "thought_level") {
            let shown = THINKING_BUDGETS.iter().find(|b| b.0 == cfg.thinking_tokens).map_or("custom", |b| b.1);
            egui::ComboBox::from_id_salt("assistant_thinking")
                .selected_text(format!("Thinking: {shown}"))
                .show_ui(ui, |ui| {
                    for (v, name) in THINKING_BUDGETS {
                        ui.selectable_value(&mut cfg.thinking_tokens, *v, *name);
                    }
                })
                .response
                .on_hover_text("Thinking token budget of the agent (some models only distinguish off and on). A change restarts the agent");
        }
        let label = if offered.is_empty() { "Load models" } else { "Refresh" };
        let (button, tip) = if stale {
            // colored while there is something to load or refresh
            (egui::Button::new(RichText::new(label).color(Color32::BLACK)).fill(Color32::from_rgb(235, 170, 70)), "Start the agent to get the models and options it offers now")
        } else {
            (egui::Button::new(label), "Start the agent and list the models and options it offers")
        };
        ui.add_enabled(cfg.exe().is_some(), button).on_hover_text(tip).clicked()
    }

    /// Limits and sampling of the API modes (Chat and Settings tabs).
    fn model_limits(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Reply token limit");
            super::numfield::bounded_drag(ui, &mut self.settings.max_tokens, (512) as f64, (64000) as f64, |dv| dv.speed(64)).on_hover_text("Most tokens of one reply, thinking included");
            ui.label("Most tool round trips per message");
            super::numfield::bounded_drag(ui, &mut self.settings.max_steps, (1) as f64, (100) as f64, |dv| dv);
        });
        if self.settings.provider == Provider::OpenAi {
            ui.horizontal(|ui| {
                let t = &mut self.settings.openai.temperature;
                let mut set = t.is_some();
                if ui.checkbox(&mut set, "Temperature").on_hover_text("Off: the server's default. Some reasoning models accept no other").changed() {
                    *t = set.then_some(1.0);
                }
                if let Some(v) = t {
                    ui.add(egui::Slider::new(v, 0.0..=2.0));
                }
            });
        }
    }

    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().id_salt("settings").show(ui, |ui| {
            ui.label(RichText::new("Language model").strong());
            ui.horizontal_wrapped(|ui| {
                // the same choice as the mode dropdown of the Chat tab
                for p in [Provider::Acp, Provider::Anthropic, Provider::OpenAi] {
                    if ui.selectable_label(self.settings.provider == p, p.label()).clicked() {
                        if p == Provider::Acp { self.settings.set_acp_mode(true) } else { self.settings.set_api_provider(p) }
                    }
                }
            });
            ui.label(RichText::new("Setup steps for each way (Node.js, sign-in, API keys) are on the Info tab.").small().weak());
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
                ui.label(RichText::new("Default model claude-sonnet-5-5; also claude-opus-5-5, claude-haiku-5-5 (fastest, cheapest) and claude-fable-5-2 (most capable). The thinking level is picked on the Chat tab.").small().weak());
            }
            ui.label(RichText::new(format!("Key in use: {}", self.settings.key_source())).small());
            ui.label(RichText::new(format!("The key is stored in {} (readable by your user only), never in model files. Environment variables {} are used when the field is empty.", Settings::path().display(), self.settings.key_env_vars().join(" / "))).small().weak());
            }
            ui.add_space(6.0);
            if provider != Provider::Acp {
                self.model_limits(ui);
            }
            ui.separator();
            ui.label(RichText::new("MCP server for other assistants").strong());
            let was = (self.settings.mcp_server, self.settings.mcp_port);
            ui.checkbox(&mut self.settings.mcp_server, "Let MCP clients connect (Claude Desktop, Claude Code, Antigravity, Cursor, …)");
            ui.horizontal(|ui| {
                ui.label("Preferred port");
                ui.add_enabled_ui(self.settings.mcp_server, |ui| {
                    super::numfield::bounded_drag(ui, &mut self.settings.mcp_port, 1024.0, 65520.0, |dv| dv);
                });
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
            ui.label(RichText::new("See the Info tab for how to add omp-mcp to your assistant.").small().weak());
            if let Some(m) = &self.settings_msg {
                ui.colored_label(Color32::from_rgb(235, 100, 80), format!("could not save settings: {m}"));
            }
        });
        self.save_settings();
    }

    /// Settings of the ACP provider: which agent, how it starts, and how it signs in.
    fn acp_settings(&mut self, ui: &mut egui::Ui) {
        let needs_node = self.acp_needs_node();
        let cfg = &mut self.settings.acp;
        ui.horizontal_wrapped(|ui| {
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
                let msg = if needs_node {
                    "Program not found. The default commands need Node.js (npx): see the Info tab, or enter the full path of the program above."
                } else {
                    "Program not found. Install the agent CLI (see the Info tab), or enter the full path of the program above."
                };
                ui.colored_label(Color32::from_rgb(235, 100, 80), msg);
            }
        }
        ui.label(RichText::new(format!("The agent runs as an Agent Client Protocol server and signs in with its own account, no API key needed: {} once, then chat here. It edits the open model through omp-mcp (needs the MCP endpoint below); other tools it asks for are refused. The default commands are the usual ACP launchers and can be changed. Setup steps: Info tab.", cfg.agent.login_hint())).small().weak());
    }

    /// A status line for the Info tab: green when found, red when not.
    fn status_row(ui: &mut egui::Ui, what: &str, found: Option<String>, missing: &str) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(what).strong());
            match found {
                Some(p) => ui.colored_label(Color32::from_rgb(120, 200, 120), format!("found: {p}")),
                None => ui.colored_label(Color32::from_rgb(235, 100, 80), missing),
            };
        });
    }

    /// Immutable Engineering Design Log timeline (DOE, Optimization, Surrogate, Verify, MC, Apply).
    fn design_log_tab(&mut self, ui: &mut egui::Ui, log: &[omp::opt::DesignLogEntry]) {
        let dark = ui.visuals().dark_mode;
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Engineering Design Log ({})", log.len())).strong());
            ui.label(RichText::new("Immutable audit trail · true physics vs surrogate predictions").small().weak());
        });
        ui.add_space(4.0);
        if log.is_empty() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("No design-space stages recorded yet.").weak());
                ui.label(RichText::new("Run DOE, Optimization, Surrogate training, Verification, Monte Carlo UQ, or Apply Design to record entries here.").small().weak());
            });
            return;
        }
        egui::ScrollArea::vertical().id_salt("assistant_design_log").auto_shrink([false; 2]).show(ui, |ui| {
            egui::Grid::new("assistant_design_log_grid")
                .striped(true)
                .num_columns(4)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Time").small().strong());
                    ui.label(RichText::new("Stage").small().strong());
                    ui.label(RichText::new("Status").small().strong());
                    ui.label(RichText::new("Summary").small().strong());
                    ui.end_row();
                    for entry in log.iter().rev() {
                        ui.label(RichText::new(&entry.timestamp).monospace().small().weak());
                        let stage_bg = if dark { Color32::from_gray(56) } else { Color32::from_rgb(228, 234, 244) };
                        egui::Frame::new()
                            .fill(stage_bg)
                            .corner_radius(4.0)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(RichText::new(&entry.stage).small().strong());
                            });
                        let (badge_txt, badge_fg, badge_bg) = if entry.verified {
                            if dark {
                                ("✓ Verified", Color32::from_rgb(130, 220, 145), Color32::from_rgb(28, 62, 36))
                            } else {
                                ("✓ Verified", Color32::from_rgb(22, 118, 46), Color32::from_rgb(218, 244, 224))
                            }
                        } else if entry.stage.eq_ignore_ascii_case("Surrogate") || entry.stage.eq_ignore_ascii_case("Screen") {
                            if dark {
                                ("~ Surrogate", Color32::from_rgb(245, 195, 95), Color32::from_rgb(72, 52, 22))
                            } else {
                                ("~ Surrogate", Color32::from_rgb(156, 94, 12), Color32::from_rgb(252, 236, 206))
                            }
                        } else if dark {
                            ("○ Setup", Color32::from_rgb(180, 195, 220), Color32::from_rgb(44, 50, 64))
                        } else {
                            ("○ Setup", Color32::from_rgb(70, 82, 104), Color32::from_rgb(232, 236, 244))
                        };
                        egui::Frame::new()
                            .fill(badge_bg)
                            .corner_radius(4.0)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(RichText::new(badge_txt).small().strong().color(badge_fg));
                            });
                        ui.add(egui::Label::new(RichText::new(&entry.summary).small()).wrap().selectable(true));
                        ui.end_row();
                    }
                });
        });
    }

    fn info_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        egui::ScrollArea::vertical().id_salt("info").show(ui, |ui| {
            ui.label(RichText::new("What this computer has").strong());
            Self::status_row(ui, "Node.js (npx):", config::find_exe("npx").map(|p| p.display().to_string()), "not found: install Node.js (LTS) from nodejs.org and restart the app");
            let cmd = self.settings.acp.command_line();
            Self::status_row(ui, "ACP agent program:", self.settings.acp.exe().map(|p| p.display().to_string()), &format!("not found ({cmd}); see the setup sections below"));
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("MCP endpoint:").strong());
                match &self.bridge {
                    Some(b) => ui.colored_label(Color32::from_rgb(120, 200, 120), format!("listening on 127.0.0.1:{}", b.port)),
                    None => ui.colored_label(Color32::from_rgb(235, 170, 70), "off (Settings tab)"),
                };
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("MCP server program:").strong());
                ui.label(RichText::new(&self.exe).small().monospace());
            });
            ui.label(RichText::new("Settings (provider, command, keys, MCP port) are on the Settings tab; this page only explains how to set things up.").small().weak());
            ui.add_space(4.0);
            let mut group = "";
            for (si, sec) in setup::sections(&self.exe).into_iter().enumerate() {
                if sec.group != group {
                    group = sec.group;
                    ui.add_space(6.0);
                    ui.separator();
                    ui.heading(group);
                    ui.add_space(2.0);
                }
                egui::CollapsingHeader::new(RichText::new(&sec.title).strong()).id_salt(("info_sec", si)).default_open(si < 2).show(ui, |ui| {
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
                                            if ui.add(egui::Button::new(if done { (icons::atom_sized(ic::CHECK, 13.0), "copied") } else { (icons::atom_sized(ic::COPY, 13.0), "Copy") }).small()).clicked() {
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

/// What the agent process depends on (it is restarted when this changes).
fn agent_key(s: &Settings) -> (Provider, AcpAgent, String) {
    (s.provider, s.acp.agent, s.acp.process_key())
}

/// What the options an agent offers depend on.
fn options_key(c: &AcpCfg) -> String {
    format!("{:?}|{}|{}", c.agent, c.command_line(), c.account_only)
}

/// One tool call of the assistant: a collapsed line with the outcome, details on demand.
fn tool_step(ui: &mut egui::Ui, chat_id: u64, turn: usize, c: &llm::ToolCall, result: Option<(&str, bool)>, busy: bool) {
    let (mark, col, msize) = match result {
        Some((_, false)) => (ic::CHECK, Color32::from_rgb(120, 200, 120), 13.0),
        Some((_, true)) => (ic::ERROR, Color32::from_rgb(235, 100, 80), 13.0),
        None if busy => (ic::BUSY, Color32::GRAY, 13.0),
        None => (ic::DOT, Color32::GRAY, 9.0),
    };
    let brief = brief_args(&c.args);
    let id = ui.make_persistent_id(("tool_step", chat_id, turn, &c.id));
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
    let head = (
        icons::atom_colored(if open { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT }, 12.0, col),
        icons::atom_colored(mark, msize, col),
        RichText::new(format!("{} {}", c.name, brief)).small().color(col),
    );
    if ui.add(egui::Button::new(head).frame_when_inactive(false)).clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    if open {
        ui.indent(id, |ui| {
            let args = serde_json::to_string_pretty(&c.args).unwrap_or_default();
            ui.add(egui::Label::new(RichText::new(clip(&args, 1500)).monospace().small()).selectable(true));
            if let Some((r, _)) = result {
                ui.separator();
                egui::ScrollArea::vertical().id_salt(("tool_res", chat_id, turn, &c.id)).max_height(220.0).show(ui, |ui| {
                    ui.add(egui::Label::new(RichText::new(clip(r, 6000)).monospace().small()).selectable(true));
                });
            }
        });
    }
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}

fn brief_args(a: &serde_json::Value) -> String {
    let Some(o) = a.as_object() else { return String::new() };
    let s = o.iter().map(|(k, v)| format!("{k}={}", match v { serde_json::Value::String(s) => s.clone(), other => other.to_string() })).collect::<Vec<_>>().join(", ");
    clip(&s.replace('\n', " "), 70)
}

/// A non-image attachment: file icon, name and size.
fn file_chip(ui: &mut egui::Ui, f: &File) {
    egui::Frame::new().fill(ui.visuals().faint_bg_color.gamma_multiply(2.0)).corner_radius(6.0).inner_margin(6.0).show(ui, |ui| {
        let short: String = if f.name.chars().count() > 26 { format!("{}…", f.name.chars().take(25).collect::<String>()) } else { f.name.clone() };
        icons::label(ui, ic::BOOK, format!("{short} · {}", attach::fmt_size(f.data.len() as u64))).on_hover_text(format!("{} ({})", f.name, f.mime));
    });
}

/// The thumbnail texture of an attached image (made once).
fn thumb(thumbs: &mut HashMap<usize, (Arc<Vec<u8>>, egui::TextureHandle)>, ctx: &egui::Context, im: &Image) -> Option<egui::TextureHandle> {
    let key = Arc::as_ptr(&im.data) as usize;
    if let Some((_, t)) = thumbs.get(&key) {
        return Some(t.clone());
    }
    let (w, h, rgba) = im.thumbnail(192)?;
    let t = ctx.load_texture("assistant_attachment", egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba), egui::TextureOptions::LINEAR);
    thumbs.insert(key, (im.data.clone(), t.clone()));
    Some(t)
}

/// `size` scaled down to a height of at most `max_h`.
fn fit(size: egui::Vec2, max_h: f32) -> egui::Vec2 {
    size * (max_h / size.y.max(1.0)).min(1.0)
}
