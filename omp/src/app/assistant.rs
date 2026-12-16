//! The assistant window: chat with a language model that edits the open model through the tool
//! layer, searchable Agent Traces, Engineering Design Log, provider settings, and the setup
//! instructions (Info tab). Tool edits arrive as jobs that the app runs on the UI thread
//! (`OmpApp::run_mcp_jobs`), so they go through the normal change / undo path.

use super::icons::{self, ui as ic};
use super::{markdown, theme, viewkit};
use eframe::egui::{self, Color32, RichText, Stroke};
use omp::mcp::acp;
use omp::mcp::attach::{self, Attachment, File, Image};
use omp::mcp::bridge::{Bridge, UiAccess, UiJob, ui_channel};
use omp::mcp::config::{
    self, ANTHROPIC_MODELS, AcpAgent, AcpCfg, AcpOption, CLAUDE_THINKING_MEDIUM, DEFAULT_MCP_PORT, OPENAI_EFFORTS,
    Provider, Settings,
};
use omp::mcp::llm::{self, Event, Turn};
use omp::mcp::setup::{self, Item};
use omp::mcp::trace::{
    self, AgentTrace, CorrectionSource, ModelLinkRole, ModelSnapshot, PlanStatus, PlanStep, TraceHit, TraceQuery,
    TraceStatus, TraceStepKind, TraceSummary,
};
use std::collections::{HashMap, HashSet};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Lightweight borrow of the currently active model tab passed from `OmpApp::update`.
pub struct ActiveModelCtx<'a> {
    pub doc_id: u64,
    pub geom_rev: u64,
    pub project: &'a omp::model::Project,
    pub path: Option<&'a Path>,
    pub design_log: &'a [omp::opt::DesignLogEntry],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Chat,
    Traces,
    DesignLog,
    Settings,
    /// setup instructions: ACP, API keys, MCP clients
    Info,
}

/// Thinking budgets offered for the Claude Code agent.
const THINKING_BUDGETS: &[(Option<u32>, &str)] = &[
    (None, "default"),
    (Some(0), "off"),
    (Some(4_000), "low"),
    (Some(CLAUDE_THINKING_MEDIUM), "medium"),
    (Some(32_000), "high"),
];

/// Narrowest message box beside which the Send / Attach labels are kept on one line.
const MIN_INPUT_W: f32 = 220.0;

const EXAMPLES: &[&str] = &[
    "Load the slider-crank example, run it and tell me the maximum piston velocity.",
    "Build a 2 kg mass on a spring (5000 N/m) and damper (20 N·s/m) released from 0.1 m, run 2 s and report the oscillation frequency.",
    "Check my model for errors and explain how to fix each one.",
    "Find the first five natural frequencies of a 1 m steel cantilever beam.",
];

/// State of one chat tab: its conversation, draft message, attachments, worker channel, ACP
/// agent process, and linked durable Agent Trace state.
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
    /// last observed vertical scroll offset (to detect user upward scroll and unlock `stick`)
    last_scroll_y: f32,
    /// whether the transcript is currently near the bottom
    at_bottom: bool,
    /// request an explicit scroll to the bottom on the next frame
    jump_bottom: bool,
    /// two-step confirmation flag for Clear
    confirm_clear: bool,
    /// images and files attached to the message being written (pasted, dropped or picked)
    pending: Vec<Attachment>,
    /// thumbnails of the attached images, by the address of their bytes (the entry holds the
    /// bytes, so that no other image can get the address while the entry exists)
    thumbs: HashMap<usize, (Arc<Vec<u8>>, egui::TextureHandle)>,
    /// why the last attachment was refused
    attach_msg: Option<String>,
    /// what the running agent process was started for: provider, ACP agent, command line
    agent_key: (Provider, AcpAgent, String),
    /// durable agent trace ID backing this chat conversation
    trace_id: Option<String>,
    /// live execution plan reported by the agent (`trace_plan`)
    plan: Vec<PlanStep>,
    /// whether the live plan card is expanded
    plan_open: bool,
    /// document ID of the open model when the last assistant turn ended
    last_agent_doc_id: Option<u64>,
    /// canonical model snapshot at the end of the last assistant turn
    last_agent_snap: Option<ModelSnapshot>,
    /// snapshot and project captured immediately before the current prompt turn (for turn diff + Revert turn)
    turn_start_doc_id: Option<u64>,
    turn_start_snap: Option<ModelSnapshot>,
    turn_start_project: Option<omp::model::Project>,
    /// summary of model changes applied by the most recent assistant turn: (diff lines, pre-turn project, doc_id)
    last_turn_changes: Option<(Vec<String>, omp::model::Project, u64)>,
    /// cached manual engineer edits detected since `last_agent_snap`
    pending_diff: Vec<String>,
    /// SHA-256 of the model state corresponding to `pending_diff`
    pending_diff_sha: Option<String>,
    /// SHA-256 for which the manual-edit banner was dismissed (still auto-logged on next send)
    dismissed_diff_sha: Option<String>,
    /// inline quick note form for logging detected manual edits
    inline_note_open: bool,
    inline_note_text: String,
    /// whether the currently running worker is a prompt turn (as opposed to ACP option discovery)
    is_prompt_turn: bool,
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
            last_scroll_y: 0.0,
            at_bottom: true,
            jump_bottom: false,
            confirm_clear: false,
            pending: vec![],
            thumbs: HashMap::new(),
            attach_msg: None,
            agent_key,
            trace_id: None,
            plan: vec![],
            plan_open: true,
            last_agent_doc_id: None,
            last_agent_snap: None,
            turn_start_doc_id: None,
            turn_start_snap: None,
            turn_start_project: None,
            last_turn_changes: None,
            pending_diff: vec![],
            pending_diff_sha: None,
            dismissed_diff_sha: None,
            inline_note_open: false,
            inline_note_text: String::new(),
            is_prompt_turn: false,
        }
    }

    fn stop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if self.busy {
            self.history.push(Turn::Note("stopped".into()));
        }
        self.rx = None;
        self.busy = false;
        self.is_prompt_turn = false;
    }

    fn finish(&mut self, err: Option<String>) {
        self.busy = false;
        self.rx = None;
        self.is_prompt_turn = false;
        if let Some(e) = err {
            self.history.push(Turn::Note(format!("error: {e}")));
        }
    }

    fn shutdown(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        acp::close(&self.agent);
        self.rx = None;
        self.busy = false;
        self.is_prompt_turn = false;
    }

    fn clear_pending_diff(&mut self) {
        self.pending_diff.clear();
        self.pending_diff_sha = None;
        self.dismissed_diff_sha = None;
        self.inline_note_open = false;
        self.inline_note_text.clear();
    }

    fn clear_trace_tracking(&mut self) {
        self.trace_id = None;
        self.plan.clear();
        self.plan_open = true;
        self.last_agent_doc_id = None;
        self.last_agent_snap = None;
        self.turn_start_doc_id = None;
        self.turn_start_snap = None;
        self.turn_start_project = None;
        self.last_turn_changes = None;
        self.confirm_clear = false;
        self.clear_pending_diff();
    }

    /// Polls worker events. Returns `true` when a prompt turn just finished or failed.
    fn poll(&mut self, settings: &mut Settings, listed: &mut HashSet<String>) -> bool {
        let Some(rx) = &self.rx else { return false };
        let mut done: Option<Option<String>> = None;
        loop {
            match rx.try_recv() {
                Ok(Event::Turn(t)) => {
                    self.history.push(t);
                    if self.at_bottom {
                        self.stick = true;
                    }
                }
                Ok(Event::Status(s)) => self.status = s,
                Ok(Event::Options(a, o)) => {
                    if a == settings.acp.agent {
                        listed.insert(options_key(&settings.acp));
                    }
                    settings.acp.offered.insert(a.label().into(), o);
                }
                Ok(Event::Plan(steps)) => {
                    self.plan = steps;
                    self.plan_open = true;
                    if self.at_bottom {
                        self.stick = true;
                    }
                }
                Ok(Event::Trace(id)) => {
                    self.trace_id = Some(id);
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
            let was_prompt = self.is_prompt_turn;
            self.finish(e);
            return was_prompt;
        }
        false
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
        let (pasted, dropped) = ui.input(|i| {
            (
                i.events
                    .iter()
                    .filter_map(|e| if let egui::Event::PasteImage(im) = e { Some(im.clone()) } else { None })
                    .collect::<Vec<_>>(),
                i.raw.dropped_files.clone(),
            )
        });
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
            Ok(_) if self.pending.len() >= attach::MAX_PER_MESSAGE => {
                self.attach_msg = Some(format!("At most {} attachments per message.", attach::MAX_PER_MESSAGE))
            }
            Ok(a) if self.pending.iter().map(|p| p.size()).sum::<u64>() + a.size() > attach::MAX_TOTAL_BYTES => {
                self.attach_msg = Some(format!(
                    "{} would take the attachments of this message over {} in total; remove one first.",
                    a.name(),
                    attach::fmt_size(attach::MAX_TOTAL_BYTES)
                ))
            }
            Ok(im) => {
                self.pending.push(im);
                self.attach_msg = None;
            }
            Err(e) => self.attach_msg = Some(e),
        }
    }

    fn tooltip(&self) -> String {
        let first =
            self.history.iter().find_map(|t| if let Turn::User { text, .. } = t { Some(clip(text, 80)) } else { None });
        match (first, self.busy) {
            (Some(f), true) => format!("{f} ({})", self.status),
            (Some(f), false) => f,
            (None, true) => format!("{} ({})", self.title, self.status),
            (None, false) => self.title.clone(),
        }
    }
}

/// Inline editing / confirmation UI state inside the Traces detail panel (separated from cached
/// trace data so borrows stay clean without cloning).
struct TraceDetailEdit {
    tag_draft: String,
    delete_confirm_id: Option<String>,
    resolving_problem: Option<(usize, String)>,
    corr_form_open: bool,
    corr_summary: String,
    corr_rationale: String,
    corr_include_diff: bool,
    status_msg: Option<(bool, String)>,
}

impl Default for TraceDetailEdit {
    fn default() -> Self {
        TraceDetailEdit {
            tag_draft: String::new(),
            delete_confirm_id: None,
            resolving_problem: None,
            corr_form_open: false,
            corr_summary: String::new(),
            corr_rationale: String::new(),
            corr_include_diff: true,
            status_msg: None,
        }
    }
}

/// Cached disk index, search filters, and detail view state for the Traces tab.
/// Disk reads are strictly gated on [`trace::trace_revision`] or filter changes.
struct TraceBrowser {
    count_rev: u64,
    total_count: usize,
    search_rev: u64,
    last_filter_key: String,
    hits: Vec<TraceHit>,
    selected_id: Option<String>,
    loaded: Option<(String, u64, Option<AgentTrace>)>,
    chat_badge: Option<(String, u64, Option<TraceSummary>)>,
    search: String,
    filter_this_model: bool,
    filter_problems: bool,
    filter_corrections: bool,
    filter_runs: bool,
    filter_pinned: bool,
    edit: TraceDetailEdit,
}

impl Default for TraceBrowser {
    fn default() -> Self {
        TraceBrowser {
            count_rev: 0,
            total_count: 0,
            search_rev: 0,
            last_filter_key: String::new(),
            hits: vec![],
            selected_id: None,
            loaded: None,
            chat_badge: None,
            search: String::new(),
            filter_this_model: false,
            filter_problems: false,
            filter_corrections: false,
            filter_runs: false,
            filter_pinned: false,
            edit: TraceDetailEdit::default(),
        }
    }
}

impl TraceBrowser {
    /// Refreshes total trace file count only when [`trace::trace_revision`] changes (zero file reads).
    fn sync_count(&mut self) {
        let rev = trace::trace_revision();
        if self.count_rev == rev {
            return;
        }
        let dir = trace::traces_dir();
        let count = std::fs::read_dir(&dir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| {
                        let p = e.path();
                        p.extension().and_then(|x| x.to_str()) == Some("json")
                            && !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'))
                    })
                    .count()
            })
            .unwrap_or(0);
        self.total_count = count;
        self.count_rev = rev;
    }

    /// Returns a cached [`TraceSummary`] for a chat tab's active trace, caching negative lookups
    /// too so a missing/deleted trace does not hit disk on every frame.
    fn badge_for(&mut self, tid: &str) -> Option<TraceSummary> {
        let rev = trace::trace_revision();
        if let Some((id, r, summary)) = &self.chat_badge
            && id == tid
            && *r == rev
        {
            return summary.clone();
        }
        let summary = trace::load_trace(&trace::traces_dir(), tid).ok().map(|t| t.summary());
        self.chat_badge = Some((tid.to_string(), rev, summary.clone()));
        summary
    }

    /// Reloads search hits from disk only when `trace_revision()` or query/filters changed.
    fn ensure_search(&mut self, active_snap: Option<&ModelSnapshot>) {
        let rev = trace::trace_revision();
        let use_model = self.filter_this_model && active_snap.is_some();
        let model_key = if use_model {
            active_snap
                .map(|s| format!("{}|{}|{}", s.model_name, s.model_path.as_deref().unwrap_or(""), s.sha256))
                .unwrap_or_default()
        } else {
            String::new()
        };
        let key = format!(
            "{}|{}|{}|{}|{}|{}|{}",
            self.search.trim(),
            use_model,
            self.filter_problems,
            self.filter_corrections,
            self.filter_runs,
            self.filter_pinned,
            model_key
        );
        if self.search_rev == rev && self.last_filter_key == key {
            return;
        }
        let mut q = TraceQuery {
            query: self.search.trim().to_string(),
            model_name: None,
            model_path: None,
            model_sha256: None,
            tag: None,
            only_with_problems: self.filter_problems,
            only_with_corrections: self.filter_corrections,
            only_with_runs: self.filter_runs,
            only_pinned: self.filter_pinned,
            limit: 200,
        };
        if use_model && let Some(s) = active_snap {
            if !s.model_name.trim().is_empty() {
                q.model_name = Some(s.model_name.clone());
            }
            q.model_path = s.model_path.clone();
            if !s.sha256.is_empty() {
                q.model_sha256 = Some(s.sha256.clone());
            }
        }
        self.hits = trace::search_traces(&trace::traces_dir(), &q);
        self.search_rev = rev;
        self.last_filter_key = key;
    }

    /// Ensures `self.loaded` holds the currently selected trace (or cached miss) at the latest revision.
    fn ensure_loaded(&mut self) {
        let Some(sel) = self.selected_id.clone() else {
            self.loaded = None;
            return;
        };
        let rev = trace::trace_revision();
        if let Some((id, r, _)) = &self.loaded
            && *id == sel
            && *r == rev
        {
            return;
        }
        let prev_missing_same = matches!(&self.loaded, Some((id, _, None)) if *id == sel);
        match trace::load_trace(&trace::traces_dir(), &sel) {
            Ok(t) => self.loaded = Some((sel, rev, Some(t))),
            Err(e) => {
                self.loaded = Some((sel, rev, None));
                if !prev_missing_same {
                    self.edit.status_msg = Some((false, e));
                }
            }
        }
    }

    fn loaded_trace(&self) -> Option<&AgentTrace> {
        self.loaded.as_ref().and_then(|(_, _, t)| t.as_ref())
    }

    fn select(&mut self, id: Option<String>) {
        if self.selected_id != id {
            self.selected_id = id;
            self.edit.delete_confirm_id = None;
            self.edit.resolving_problem = None;
            self.edit.corr_form_open = false;
            self.edit.corr_summary.clear();
            self.edit.corr_rationale.clear();
            self.edit.tag_draft.clear();
        }
    }

    fn invalidate(&mut self) {
        self.count_rev = 0;
        self.search_rev = 0;
        self.loaded = None;
        self.chat_badge = None;
    }
}

/// Cache key for [`ModelSnapshot`] so hashing only runs when the active document actually changed.
type SnapCache = (u64, u64, Option<PathBuf>, String, usize, usize, ModelSnapshot);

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
    /// Agent Traces browser and detail inspector state
    traces: TraceBrowser,
    /// cached canonical snapshot of the active document (avoid per-frame SHA-256)
    cached_snap: Option<SnapCache>,
    /// throttles periodic manual-edit detection while the assistant window is open
    last_diff_check: Instant,
    /// safety gate: ask for explicit user approval before executing mutating model edits
    ask_before_edits: bool,
    /// allow remaining mutating edits for the current turn without prompting again
    allow_turn_edits: bool,
    /// mutating jobs awaiting user approval when `ask_before_edits` is on
    pending_approval: Mutex<Vec<UiJob>>,
    /// approved / synthetic (e.g. Revert turn) jobs ready to be drained by `take_jobs`
    approved_jobs: Mutex<Vec<UiJob>>,
    /// background connection-test channel and latest result in Settings
    test_conn_rx: Option<Receiver<Result<String, String>>>,
    test_conn_res: Option<(bool, String)>,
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
                Ok("traces") => View::Traces,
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
            traces: TraceBrowser::default(),
            cached_snap: None,
            last_diff_check: Instant::now().checked_sub(Duration::from_secs(2)).unwrap_or_else(Instant::now),
            ask_before_edits: false,
            allow_turn_edits: false,
            pending_approval: Mutex::new(Vec::new()),
            approved_jobs: Mutex::new(Vec::new()),
            test_conn_rx: None,
            test_conn_res: None,
        };
        a.sync_bridge();
        a
    }

    /// Computes or returns a cached [`ModelSnapshot`] for the currently active model.
    fn snapshot_for(&mut self, active: Option<&ActiveModelCtx<'_>>) -> Option<ModelSnapshot> {
        let doc = active?;
        let path_buf = doc.path.map(Path::to_path_buf);
        let n_comp = doc.project.components.len();
        let n_conn = doc.project.connections.len();
        if let Some((id, rev, p, name, nc, ncn, snap)) = &self.cached_snap
            && *id == doc.doc_id
            && *rev == doc.geom_rev
            && *p == path_buf
            && *name == doc.project.name
            && *nc == n_comp
            && *ncn == n_conn
        {
            return Some(snap.clone());
        }
        let snap = ModelSnapshot::from_project(doc.project, doc.path);
        self.cached_snap =
            Some((doc.doc_id, doc.geom_rev, path_buf, doc.project.name.clone(), n_comp, n_conn, snap.clone()));
        Some(snap)
    }

    /// Periodically detects manual engineer edits to the open model since the last assistant turn
    /// (at most once every 500 ms while the window is open and the active chat is idle).
    fn check_manual_edits(&mut self, active: Option<&ActiveModelCtx<'_>>) {
        if self.last_diff_check.elapsed() < Duration::from_millis(500) {
            return;
        }
        let idx = self.active_chat;
        let should_check = {
            let chat = &self.chats[idx];
            !chat.busy && chat.trace_id.is_some() && chat.last_agent_snap.is_some()
        };
        if !should_check {
            return;
        }
        self.last_diff_check = Instant::now();
        let active_doc_id = active.map(|d| d.doc_id);
        let same_doc = self.chats[idx].last_agent_doc_id == active_doc_id && active_doc_id.is_some();
        if !same_doc {
            self.chats[idx].pending_diff.clear();
            self.chats[idx].pending_diff_sha = None;
            return;
        }
        let Some(cur) = self.snapshot_for(active) else {
            return;
        };
        let chat = &mut self.chats[idx];
        let Some(before) = chat.last_agent_snap.as_ref() else {
            return;
        };
        if cur.sha256 == before.sha256 {
            chat.pending_diff.clear();
            chat.pending_diff_sha = None;
            return;
        }
        if chat.dismissed_diff_sha.as_deref() == Some(cur.sha256.as_str()) {
            chat.pending_diff.clear();
            chat.pending_diff_sha = Some(cur.sha256);
            return;
        }
        if chat.pending_diff_sha.as_deref() != Some(cur.sha256.as_str()) {
            chat.pending_diff = trace::diff_snapshots(before, &cur);
            chat.pending_diff_sha = Some(cur.sha256);
        }
    }

    /// Switches to the Traces tab and selects trace `id`.
    fn open_trace(&mut self, id: String) {
        self.view = View::Traces;
        self.traces.select(Some(id));
        self.traces.edit.status_msg = None;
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
    /// When `ask_before_edits` is enabled, mutating tool jobs are held in `pending_approval`
    /// until the user approves or declines them in the assistant window.
    pub fn take_jobs(&self) -> Vec<UiJob> {
        let mut out: Vec<UiJob> = self.approved_jobs.lock().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default();
        let gate = self.ask_before_edits && !self.allow_turn_edits;
        for job in self.jobs.try_iter() {
            if gate && is_mutating_job(&job.label) {
                if let Ok(mut pending) = self.pending_approval.lock() {
                    pending.push(job);
                } else {
                    out.push(job);
                }
            } else {
                out.push(job);
            }
        }
        out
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

    fn send(&mut self, ctx: &egui::Context, active: Option<&ActiveModelCtx<'_>>) {
        let idx = self.active_chat;
        let can_send = {
            let chat = &self.chats[idx];
            (!chat.input.trim().is_empty() || !chat.pending.is_empty()) && !chat.busy
        };
        if !can_send {
            return;
        }
        let current_snap = self.snapshot_for(active);
        let active_doc_id = active.map(|d| d.doc_id);
        let provider_label = self.model_label();

        // Automatically record any manual engineer edits made to the open model since the last
        // assistant turn before sending the follow-up message.
        if let (Some(tid), Some(before), Some(cur)) =
            (self.chats[idx].trace_id.clone(), self.chats[idx].last_agent_snap.clone(), current_snap.as_ref())
            && self.chats[idx].last_agent_doc_id == active_doc_id
            && cur.sha256 != before.sha256
        {
            let diff = trace::diff_snapshots(&before, cur);
            if !diff.is_empty() {
                let summary =
                    format!("Engineer edited model ({} change{})", diff.len(), if diff.len() == 1 { "" } else { "s" });
                let before_sha = Some(before.sha256.clone());
                let after_sha = Some(cur.sha256.clone());
                let _ = trace::update_trace(&tid, |t| {
                    t.record_correction(
                        CorrectionSource::AutoDetected,
                        summary,
                        "",
                        diff.clone(),
                        before_sha,
                        after_sha,
                    );
                    t.link_model(ModelLinkRole::Modified, cur);
                });
            }
        }

        let chat = &mut self.chats[idx];
        chat.clear_pending_diff();
        chat.confirm_clear = false;
        chat.turn_start_doc_id = active_doc_id;
        chat.turn_start_snap = current_snap.clone();
        chat.turn_start_project = active.map(|d| d.project.clone());
        chat.last_turn_changes = None;
        let text = chat.input.trim().to_string();
        chat.input.clear();
        let attachments = std::mem::take(&mut chat.pending);
        chat.attach_msg = None;
        let text = if text.is_empty() { "See the attached file(s).".to_string() } else { text };

        // Pre-create a durable trace if this chat does not yet have one so the UI badge and
        // Traces tab reflect it immediately.
        if chat.trace_id.is_none() {
            let t = AgentTrace::new(&text, &provider_label, current_snap.as_ref());
            if trace::save_trace(&trace::traces_dir(), &t).is_ok() {
                chat.trace_id = Some(t.id);
            }
        }
        let trace_id = chat.trace_id.clone();

        chat.history.push(Turn::User { text, attachments });
        chat.stick = true;
        chat.jump_bottom = true;
        let (history, access) = (chat.history.clone(), self.access.clone());
        self.allow_turn_edits = false;
        self.spawn(idx, ctx, true, move |settings, cancel, tx, wake, agent| {
            llm::run_agent(settings, history, access, cancel, tx, wake, agent, trace_id)
        });
    }

    /// Starts the ACP agent to list the models and thinking levels it offers.
    fn load_options(&mut self, ctx: &egui::Context) {
        let idx = self.active_chat;
        if !self.chats[idx].busy {
            self.spawn(idx, ctx, false, |settings, cancel, tx, wake, agent| {
                acp::connect(&settings, &agent, &cancel, &tx, &wake)
            });
        }
    }

    /// Runs `work` on a worker thread that reports to chat tab `idx`.
    fn spawn(
        &mut self,
        idx: usize,
        ctx: &egui::Context,
        is_prompt_turn: bool,
        work: impl FnOnce(Settings, Arc<AtomicBool>, Sender<Event>, Box<dyn Fn()>, acp::Slot) + Send + 'static,
    ) {
        // a change of agent settings not yet applied would end the process started here
        self.sync_agent();
        let settings = self.settings.clone();
        let chat = &mut self.chats[idx];
        chat.busy = true;
        chat.is_prompt_turn = is_prompt_turn;
        chat.status = "starting…".into();
        chat.cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        chat.rx = Some(rx);
        let (cancel, agent) = (chat.cancel.clone(), chat.agent.clone());
        let c = ctx.clone();
        let spawned = std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(move || work(settings, cancel, tx, Box::new(move || c.request_repaint()), agent));
        if let Err(e) = spawned {
            chat.finish(Some(format!("cannot start the assistant thread: {e}")));
        }
    }

    fn poll(&mut self, active: Option<&ActiveModelCtx<'_>>) {
        if let Some(rx) = &self.test_conn_rx {
            match rx.try_recv() {
                Ok(Ok(msg)) => {
                    self.test_conn_res = Some((true, msg));
                    self.test_conn_rx = None;
                }
                Ok(Err(e)) => {
                    self.test_conn_res = Some((false, e));
                    self.test_conn_rx = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.test_conn_rx = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        let mut finished: Vec<usize> = vec![];
        for (i, c) in self.chats.iter_mut().enumerate() {
            if c.poll(&mut self.settings, &mut self.listed) {
                finished.push(i);
            }
        }
        if !finished.is_empty() {
            self.allow_turn_edits = false;
            let snap = self.snapshot_for(active);
            let doc_id = active.map(|d| d.doc_id);
            for i in finished {
                let chat = &mut self.chats[i];
                if let (Some(before_snap), Some(before_proj), Some(start_doc), Some(cur_snap), Some(cur_doc)) = (
                    chat.turn_start_snap.take(),
                    chat.turn_start_project.take(),
                    chat.turn_start_doc_id.take(),
                    snap.as_ref(),
                    doc_id,
                ) && start_doc == cur_doc
                    && cur_snap.sha256 != before_snap.sha256
                {
                    let diff = trace::diff_snapshots(&before_snap, cur_snap);
                    if !diff.is_empty() {
                        chat.last_turn_changes = Some((diff, before_proj, cur_doc));
                    }
                }
                chat.last_agent_doc_id = doc_id;
                chat.last_agent_snap = snap.clone();
                chat.clear_pending_diff();
            }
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

    pub fn show(&mut self, ctx: &egui::Context, active_doc: Option<ActiveModelCtx<'_>>) {
        self.poll(active_doc.as_ref());
        if self.chats.iter().any(|c| c.busy) {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        if !self.open {
            return;
        }
        self.traces.sync_count();
        self.check_manual_edits(active_doc.as_ref());
        let design_log = active_doc.as_ref().map(|d| d.design_log).unwrap_or(&[]);
        let mut open = true;
        // a native OS window (an egui window when viewports are embedded); repaints go through the
        // window's own context
        super::detach::native_window(ctx, "assistant", "Assistant", [540.0, 680.0], &mut open, |ui| {
            let ctx = ui.ctx().clone();
            let ctx = &ctx;
            self.top_bar(ui, design_log.len(), self.traces.total_count);
            ui.separator();
            match self.view {
                View::Chat => self.chat(ui, ctx, active_doc.as_ref()),
                View::Traces => self.traces_tab(ui, ctx, active_doc.as_ref()),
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
    /// Traces, Design Log, Settings and Info buttons in the upper right.
    fn top_bar(&mut self, ui: &mut egui::Ui, log_count: usize, trace_count: usize) {
        let mut close_idx: Option<usize> = None;
        let mut add_chat = false;
        let mut start_rename: Option<(u64, String)> = None;
        let mut commit_rename: Option<(u64, String)> = None;
        let mut cancel_rename = false;
        let can_close = self.chats.len() > 1;
        let overflow = self.tabs_max_scroll > 1.0;
        const SCROLL_STEP: f32 = 120.0;

        let log_label = if log_count > 0 { format!("Design Log ({log_count})") } else { "Design Log".to_string() };
        let traces_label = if trace_count > 0 { format!("Traces ({trace_count})") } else { "Traces".to_string() };
        let narrow = ui.available_width() < 470.0;

        let render_view_buttons = |ui: &mut egui::Ui, view: &mut View| {
            let info_on = *view == View::Info;
            if ui
                .add(egui::Button::new(icons::atom(ic::INFO)).selected(info_on).frame_when_inactive(info_on))
                .on_hover_text("Info & setup instructions")
                .clicked()
            {
                *view = if info_on { View::Chat } else { View::Info };
            }
            let settings_on = *view == View::Settings;
            if ui
                .add(
                    egui::Button::new(icons::atom(ic::SETTINGS)).selected(settings_on).frame_when_inactive(settings_on),
                )
                .on_hover_text("Settings")
                .clicked()
            {
                *view = if settings_on { View::Chat } else { View::Settings };
            }
            let log_on = *view == View::DesignLog;
            if ui
                .add(egui::Button::new((icons::atom_sized(ic::BOOK, 13.0), RichText::new(&log_label).size(12.5))).selected(log_on).frame_when_inactive(log_on))
                .on_hover_text("Engineering Design Log (immutable traceability of DOE, optimization, surrogates, MC, verification & apply)")
                .clicked()
            {
                *view = if log_on { View::Chat } else { View::DesignLog };
            }
            let traces_on = *view == View::Traces;
            if ui
                .add(egui::Button::new((icons::atom_sized(ic::LINK, 13.0), RichText::new(&traces_label).size(12.5))).selected(traces_on).frame_when_inactive(traces_on))
                .on_hover_text("Searchable Agent Traces (prompts, plans, decisions, problems, engineer corrections, linked models & runs)")
                .clicked()
            {
                *view = if traces_on { View::Chat } else { View::Traces };
            }
        };

        ui.horizontal(|ui| {
            let measure_btn = |text: &str| -> f32 {
                let tw = egui::WidgetText::from(RichText::new(text).size(12.5))
                    .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Button)
                    .size()
                    .x;
                let sp = ui.spacing();
                (tw + 13.0 + sp.icon_spacing + 2.0 * sp.button_padding.x).ceil() + 4.0
            };
            let icon_btn_w = (icons::SIZE + 2.0 * ui.spacing().button_padding.x).ceil() + 4.0;
            let right_w = if narrow {
                0.0
            } else {
                measure_btn(&traces_label)
                    + measure_btn(&log_label)
                    + 2.0 * icon_btn_w
                    + 3.0 * ui.spacing().item_spacing.x
                    + 8.0
            };
            let plus_w = 28.0;
            let arrows_w = if overflow { 52.0 } else { 0.0 };
            let tabs_w = (ui.available_width() - right_w - plus_w - arrows_w).max(80.0);

            if overflow {
                let can_left = self.tabs_scroll > 0.5;
                if ui
                    .add_enabled(
                        can_left,
                        egui::Button::new(icons::atom_sized(ic::CHEVRON_LEFT, 13.0)).frame_when_inactive(false),
                    )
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
                            let resp =
                                ui.add(egui::TextEdit::singleline(buf).id(id).desired_width(96.0).clip_text(true));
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
                            let btn = egui::Button::new((icons::atom(icon), RichText::new(&chat.title).size(13.5)))
                                .selected(selected)
                                .frame_when_inactive(selected);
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
                                .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 12.0)).frame(false))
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
                    .add_enabled(
                        can_right,
                        egui::Button::new(icons::atom_sized(ic::CHEVRON_RIGHT, 13.0)).frame_when_inactive(false),
                    )
                    .on_hover_text("Scroll tabs right")
                    .clicked()
                {
                    self.tabs_scroll_to = Some((self.tabs_scroll + SCROLL_STEP).min(self.tabs_max_scroll));
                }
            }

            if ui
                .add(egui::Button::new(icons::atom(ic::PLUS)).frame_when_inactive(false))
                .on_hover_text("New chat tab")
                .clicked()
            {
                add_chat = true;
            }

            if !narrow {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    render_view_buttons(ui, &mut self.view);
                });
            }
        });
        if narrow {
            ui.horizontal_wrapped(|ui| {
                render_view_buttons(ui, &mut self.view);
            });
        }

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

    fn chat(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, active: Option<&ActiveModelCtx<'_>>) {
        let ready = self.settings.ready();
        let idx = self.active_chat;
        let dark = ui.visuals().dark_mode;
        self.chats[idx].take_attachments(ui);
        self.mode_bar(ui, ctx);
        let model_label = self.model_label();
        let trace_id = self.chats[idx].trace_id.clone();
        let trace_summary = trace_id.as_deref().and_then(|tid| self.traces.badge_for(tid));
        let mut open_trace_id: Option<String> = None;

        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(model_label).weak().small());
            if let Some(b) = &self.bridge {
                ui.label(RichText::new(format!("· MCP :{}", b.port)).weak().small()).on_hover_text(
                    "MCP clients (Claude Desktop / Code, Antigravity, Cursor) can edit this model; see Info (ⓘ)",
                );
            }
            if let Some(tid) = &trace_id {
                let badge_text = if let Some(s) = &trace_summary {
                    let mut parts =
                        vec![format!("Trace · {} step{}", s.step_count, if s.step_count == 1 { "" } else { "s" })];
                    if s.open_problem_count > 0 {
                        parts.push(format!("{} open", s.open_problem_count));
                    } else if s.problem_count > 0 {
                        parts.push(format!("{} issue{}", s.problem_count, if s.problem_count == 1 { "" } else { "s" }));
                    }
                    if s.run_count > 0 {
                        parts.push(format!("{} run{}", s.run_count, if s.run_count == 1 { "" } else { "s" }));
                    }
                    parts.join(" · ")
                } else {
                    "Trace".to_string()
                };
                let tint = if trace_summary.as_ref().is_some_and(|s| s.open_problem_count > 0) {
                    theme::warn(dark)
                } else {
                    theme::info(dark)
                };
                if ui
                    .add(
                        egui::Button::new((
                            icons::atom_colored(ic::LINK, 12.0, tint),
                            RichText::new(badge_text).small().color(tint),
                        ))
                        .frame_when_inactive(false),
                    )
                    .on_hover_text(format!("Open Agent Trace {tid} in the Traces tab"))
                    .clicked()
                {
                    open_trace_id = Some(tid.clone());
                }
            }
            ui.checkbox(&mut self.ask_before_edits, RichText::new("Ask before edits").small())
                .on_hover_text("Prompt for approval before the assistant applies mutating edits to the open model");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let chat = &mut self.chats[idx];
                let can_clear = !chat.history.is_empty() || chat.trace_id.is_some();
                if chat.confirm_clear {
                    let err_bg = theme::solid_error_bg(dark);
                    let confirm_lbl = if chat.busy { "Stop & clear" } else { "Confirm clear" };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(confirm_lbl).small().color(theme::on_solid(err_bg)))
                                .fill(err_bg),
                        )
                        .clicked()
                    {
                        chat.stop();
                        chat.history.clear();
                        chat.thumbs.clear();
                        chat.clear_trace_tracking();
                        acp::close(&chat.agent);
                    }
                    if ui.small_button("Cancel").clicked() {
                        chat.confirm_clear = false;
                    }
                } else if ui
                    .add_enabled(can_clear, icons::button(ic::TRASH, "Clear"))
                    .on_hover_text("Clear this conversation (the saved Agent Trace remains in the Traces tab)")
                    .clicked()
                {
                    chat.confirm_clear = true;
                }
            });
        });
        if !ready {
            egui::Frame::NONE
                .fill(theme::card_fill(dark, false))
                .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
                .corner_radius(theme::R_MD)
                .inner_margin(egui::Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_min_width((ui.available_width() - 2.0).max(0.0));
                    let msg = if self.settings.provider == Provider::Acp {
                        self.acp_missing_message()
                    } else {
                        format!("No API key configured ({}).", self.settings.key_source())
                    };
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::WARNING, 14.0, theme::warn(dark));
                        ui.label(RichText::new(msg).strong().color(theme::warn(dark)));
                    });
                    if self.settings.provider != Provider::Acp {
                        ui.add_space(theme::SP_XS);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("API key:").small());
                            let w = (ui.available_width() - 120.0).clamp(110.0, 260.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut self.settings.active_mut().api_key)
                                    .password(!self.show_key)
                                    .desired_width(w)
                                    .hint_text("Paste key here…"),
                            );
                            ui.checkbox(&mut self.show_key, RichText::new("show").small());
                        });
                    }
                    ui.add_space(theme::SP_XS);
                    ui.horizontal_wrapped(|ui| {
                        if self.settings.provider == Provider::Acp && ui.small_button("Use API key instead").clicked() {
                            self.settings.set_acp_mode(false);
                        } else if self.settings.provider != Provider::Acp
                            && ui.small_button("Use signed-in ACP agent").clicked()
                        {
                            self.settings.set_acp_mode(true);
                        }
                        if ui.link("Open Settings").clicked() {
                            self.view = View::Settings;
                        }
                        if ui.link("Setup help (Info)").clicked() {
                            self.view = View::Info;
                        }
                    });
                });
        }
        if self.settings.provider == Provider::Acp && self.bridge.is_none() {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(theme::warn(dark), "The agent reaches this model through the MCP endpoint, which is off: it would edit an in-memory model instead.");
                if ui.link("Turn it on").clicked() {
                    self.settings.mcp_server = true;
                    self.sync_bridge();
                    self.save_settings();
                }
            });
        }

        // Pending edit approval gate banner (when "Ask before edits" is enabled)
        let pending_label =
            self.pending_approval.lock().ok().and_then(|g| g.first().map(|j| (j.label.clone(), g.len())));
        if let Some((label, n_pend)) = pending_label {
            let mut decision: Option<u8> = None; // 0 = allow one, 1 = allow turn, 2 = decline
            egui::Frame::NONE
                .fill(theme::warn_bg(dark))
                .stroke(Stroke::new(1.0, theme::warn(dark).gamma_multiply(0.55)))
                .corner_radius(theme::R_MD)
                .inner_margin(egui::Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_min_width((ui.available_width() - 2.0).max(0.0));
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::WARNING, 14.0, theme::warn(dark));
                        let extra = if n_pend > 1 { format!(" (+{} queued)", n_pend - 1) } else { String::new() };
                        ui.label(
                            RichText::new(format!("Approve model edit: {label}{extra}"))
                                .small()
                                .strong()
                                .color(theme::warn(dark)),
                        );
                        let ok_bg = theme::solid_success_bg(dark);
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Allow").small().color(theme::on_solid(ok_bg)))
                                    .fill(ok_bg),
                            )
                            .clicked()
                        {
                            decision = Some(0);
                        }
                        if ui
                            .small_button("Allow turn")
                            .on_hover_text("Allow all remaining model edits in this turn")
                            .clicked()
                        {
                            decision = Some(1);
                        }
                        let err_bg = theme::solid_error_bg(dark);
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Decline").small().color(theme::on_solid(err_bg)))
                                    .fill(err_bg),
                            )
                            .clicked()
                        {
                            decision = Some(2);
                        }
                    });
                });
            if let Some(d) = decision {
                match d {
                    0 => {
                        if let (Ok(mut pend), Ok(mut appr)) = (self.pending_approval.lock(), self.approved_jobs.lock())
                            && !pend.is_empty()
                        {
                            appr.push(pend.remove(0));
                        }
                    }
                    1 => {
                        self.allow_turn_edits = true;
                        if let (Ok(mut pend), Ok(mut appr)) = (self.pending_approval.lock(), self.approved_jobs.lock())
                        {
                            appr.append(&mut pend);
                        }
                    }
                    _ => {
                        if let Ok(mut pend) = self.pending_approval.lock()
                            && !pend.is_empty()
                        {
                            let job = pend.remove(0);
                            let _ = job.reply.send(Err("Declined by user (Ask before edits is enabled).".into()));
                        }
                    }
                }
                ctx.request_repaint();
            }
        }

        let mut send = false;
        let mut stopped = false;
        let mut save_inline_note = false;
        let mut revert_project: Option<omp::model::Project> = None;
        let active_doc_id = active.map(|d| d.doc_id);
        let chat = &mut self.chats[idx];
        let chat_id = chat.id;
        let show_edit_banner = !chat.busy && !chat.pending_diff.is_empty();

        // Reserve bottom composer (plan card, turn-change / edit banners, attachments, message box) with Panel::bottom
        // so the transcript ScrollArea automatically fills exact remaining height with zero overflow math.
        egui::Panel::bottom(("assistant_composer", chat_id))
            .resizable(false)
            .show_separator_line(true)
            .frame(egui::Frame::NONE.inner_margin(egui::Margin { left: 0, right: 0, top: 6, bottom: 0 }))
            .show(ui, |ui| {
                // Jump-to-bottom pill when user scrolled up
                if !chat.at_bottom && !chat.history.is_empty() {
                    ui.horizontal(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Jump to bottom ↓").clicked() {
                                chat.stick = true;
                                chat.jump_bottom = true;
                            }
                        });
                    });
                }

                // Turn-change summary badge with Revert turn trigger
                if !chat.busy
                    && let Some((diff, prev_proj, changed_doc)) = &chat.last_turn_changes
                    && Some(*changed_doc) == active_doc_id
                {
                    let n = diff.len();
                    let tip = diff.iter().take(20).cloned().collect::<Vec<_>>().join("\n");
                    egui::Frame::NONE
                        .fill(theme::info_bg(dark))
                        .stroke(Stroke::new(1.0, theme::info(dark).gamma_multiply(0.45)))
                        .corner_radius(theme::R_SM)
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.set_min_width((ui.available_width() - 2.0).max(0.0));
                            ui.horizontal_wrapped(|ui| {
                                icons::show(ui, ic::INFO, 13.0, theme::info(dark));
                                ui.label(RichText::new(format!("Last turn edited the model ({n} change{})", if n == 1 { "" } else { "s" })).small().color(theme::info(dark)))
                                    .on_hover_text(tip);
                                if ui.add(icons::button(ic::UNDO, "Revert turn").small()).on_hover_text("Restore the model to its exact state before the last assistant turn").clicked() {
                                    revert_project = Some(prev_proj.clone());
                                }
                            });
                        });
                    ui.add_space(theme::SP_XS);
                }

                // Live Plan Progress Card
                if !chat.plan.is_empty() {
                    let done_count = chat.plan.iter().filter(|s| s.status == PlanStatus::Done).count();
                    let total_count = chat.plan.len();
                    egui::Frame::NONE
                        .fill(theme::card_fill(dark, false))
                        .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
                        .corner_radius(theme::R_MD)
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_min_width((ui.available_width() - 2.0).max(0.0));
                            ui.horizontal(|ui| {
                                let arrow = if chat.plan_open { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT };
                                let hdr = format!("Plan ({done_count}/{total_count} done)");
                                if ui.add(egui::Button::new((icons::atom_sized(arrow, 12.0), RichText::new(hdr).small().strong())).frame_when_inactive(false)).clicked() {
                                    chat.plan_open = !chat.plan_open;
                                }
                                if chat.plan.iter().any(|s| s.status == PlanStatus::InProgress) && !chat.plan_open {
                                    ui.spinner();
                                }
                            });
                            if chat.plan_open {
                                egui::ScrollArea::vertical().id_salt(("chat_plan", chat_id)).max_height(104.0).auto_shrink([false, true]).show(ui, |ui| {
                                    render_plan_rows(ui, &chat.plan, dark);
                                });
                            }
                        });
                    ui.add_space(theme::SP_XS);
                }

                // Manual Engineer Edit Banner
                if show_edit_banner {
                    let n = chat.pending_diff.len();
                    let banner_fg = theme::warn(dark);
                    let diff_tip = chat.pending_diff.join("\n");
                    egui::Frame::NONE
                        .fill(theme::warn_bg(dark))
                        .stroke(Stroke::new(1.0, banner_fg.gamma_multiply(0.45)))
                        .corner_radius(theme::R_MD)
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_min_width((ui.available_width() - 2.0).max(0.0));
                            ui.horizontal_wrapped(|ui| {
                                icons::show(ui, ic::EDIT, 13.0, banner_fg);
                                ui.label(
                                    RichText::new(format!("Engineer edits detected ({n} change{} since last assistant turn)", if n == 1 { "" } else { "s" }))
                                        .small()
                                        .color(banner_fg),
                                )
                                .on_hover_text(format!("{diff_tip}\n\nEdits are also logged automatically when you send your next message."));
                                if ui.small_button(if chat.inline_note_open { "Hide note" } else { "Record note" }).clicked() {
                                    chat.inline_note_open = !chat.inline_note_open;
                                }
                                if ui.small_button("Dismiss").on_hover_text("Hide this banner (changes will still auto-log on your next message)").clicked() {
                                    chat.dismissed_diff_sha = chat.pending_diff_sha.clone();
                                    chat.pending_diff.clear();
                                    chat.inline_note_open = false;
                                }
                            });
                            if chat.inline_note_open {
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    let w = (ui.available_width() - 96.0).max(120.0);
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut chat.inline_note_text)
                                            .desired_width(w)
                                            .hint_text("Why did you make this edit? (optional rationale)"),
                                    );
                                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                    if ui.small_button("Save to trace").clicked() || enter {
                                        save_inline_note = true;
                                    }
                                });
                            }
                        });
                    ui.add_space(theme::SP_XS);
                }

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
                    ui.colored_label(theme::warn(dark), RichText::new(m).small());
                }
                ui.horizontal(|ui| {
                    let id = egui::Id::unique(("assistant_input", chat_id));
                    // Enter sends only when idle; input stays editable while busy so user can draft next message.
                    if ui.memory(|m| m.has_focus(id)) && !chat.busy && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) {
                        send = true;
                    }
                    let text_w = ["Send", "Stop", "Attach"].into_iter().map(|t| egui::WidgetText::from(t).into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Button).size().x).fold(0.0, f32::max);
                    let sp = ui.spacing();
                    let full_w = (text_w + icons::SIZE + sp.icon_spacing + 2.0 * sp.button_padding.x).ceil() + 2.0;
                    let one_line = ui.available_width() - full_w - sp.item_spacing.x >= MIN_INPUT_W;
                    let field_w = (ui.available_width() - if one_line { full_w + sp.item_spacing.x } else { 70.0 }).max(100.0);
                    let hint = if chat.busy {
                        "Draft your next message while the assistant works…"
                    } else {
                        "Message (Enter sends, Shift+Enter for a new line; paste an image or drop a file to attach it)"
                    };
                    let te = egui::TextEdit::multiline(&mut chat.input).id(id).desired_rows(3).desired_width(field_w).hint_text(hint);
                    ui.add(te);
                    ui.vertical(|ui| {
                        if one_line {
                            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                        }
                        if chat.busy {
                            if ui.add(icons::button(ic::STOP, "Stop")).on_hover_text("Stop the assistant (a running study is cancelled)").clicked() {
                                stopped = true;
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
            });

        // Results of tool calls by id
        let results: HashMap<&str, (&str, bool)> = chat
            .history
            .iter()
            .filter_map(|t| {
                if let Turn::Tool { id, content, is_error, .. } = t {
                    Some((id.as_str(), (content.as_str(), *is_error)))
                } else {
                    None
                }
            })
            .collect();
        let mut pick: Option<String> = None;
        let scroll_h = ui.available_height().max(80.0);
        let sa = egui::ScrollArea::vertical()
            .id_salt(("chat", chat_id))
            .max_height(scroll_h)
            .min_scrolled_height(scroll_h)
            .auto_shrink([false, false])
            .stick_to_bottom(chat.stick);
        let scroll_out = sa.show(ui, |ui| {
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
                        egui::Frame::NONE
                            .fill(theme::bubble_fill(dark))
                            .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
                            .corner_radius(theme::R_MD)
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ui.set_width((ui.available_width() - 2.0).max(0.0));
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
                                ui.add(egui::Label::new(text.as_str()).wrap().selectable(true));
                            });
                    }
                    Turn::Assistant { text, calls, .. } => {
                        if !text.is_empty() {
                            ui.label(RichText::new("Assistant").small().weak());
                            if let Some(link) = markdown::show(ui, ("chat_md", chat_id, i), text) {
                                match link {
                                    markdown::DocLink::Url(u) => ctx.open_url(egui::OpenUrl::new_tab(u)),
                                    other => {
                                        ctx.data_mut(|d| d.insert_temp(egui::Id::unique("omp_doc_nav"), other));
                                    }
                                }
                            }
                        }
                        if calls.len() == 1 {
                            let c = &calls[0];
                            tool_step(ui, chat_id, i, c, results.get(c.id.as_str()).copied(), chat.busy);
                        } else if calls.len() > 1 {
                            tool_group(ui, chat_id, i, calls, &results, chat.busy);
                        }
                    }
                    Turn::Tool { .. } => {}
                    Turn::Note(n) => {
                        let err = n.starts_with("error");
                        let col = if err { theme::error(dark) } else { ui.visuals().weak_text_color() };
                        ui.colored_label(col, n);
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
            if chat.jump_bottom {
                ui.scroll_to_cursor(Some(egui::Align::BOTTOM));
                chat.jump_bottom = false;
            }
        });
        // Detect upward user scroll to unlock stick_to_bottom; re-lock when returned to bottom.
        let max_scroll_y = (scroll_out.content_size.y - scroll_out.inner_rect.height()).max(0.0);
        let cur_scroll_y = scroll_out.state.clamped_offset().y;
        let wheel_up = ui.rect_contains_pointer(scroll_out.inner_rect) && ui.input(|i| i.smooth_scroll_delta.y > 0.5);
        if (cur_scroll_y < chat.last_scroll_y - 2.0 || wheel_up) && cur_scroll_y < max_scroll_y - 10.0 {
            chat.stick = false;
        }
        let near_bottom = max_scroll_y <= 2.0 || cur_scroll_y >= max_scroll_y - 10.0;
        if near_bottom {
            chat.stick = true;
        }
        chat.at_bottom = near_bottom;
        chat.last_scroll_y = cur_scroll_y;

        if let Some(p) = pick {
            chat.input = p;
        }

        if let Some(prev_proj) = revert_project {
            let (tx, _rx) = channel();
            let job = UiJob {
                label: "revert assistant turn".into(),
                f: Box::new(move |c| {
                    *c.project = prev_proj;
                    c.touched = true;
                    c.replaced = true;
                    Ok(serde_json::json!({"reverted": true}))
                }),
                reply: tx,
            };
            if let Ok(mut appr) = self.approved_jobs.lock() {
                appr.push(job);
            }
            let chat = &mut self.chats[idx];
            chat.last_turn_changes = None;
            chat.history.push(Turn::Note("reverted changes from the last assistant turn".into()));
            chat.stick = true;
            ctx.request_repaint();
        }

        if save_inline_note {
            let snap = self.snapshot_for(active);
            let doc_id = active.map(|d| d.doc_id);
            let chat = &mut self.chats[idx];
            if let Some(tid) = chat.trace_id.clone() {
                let note_text = chat.inline_note_text.trim().to_string();
                let diff = chat.pending_diff.clone();
                let summary = if !note_text.is_empty() {
                    note_text.lines().next().unwrap_or("Engineer edit").trim().to_string()
                } else {
                    format!("Engineer edited model ({} change{})", diff.len(), if diff.len() == 1 { "" } else { "s" })
                };
                let rationale = if note_text.lines().count() > 1 { note_text } else { String::new() };
                let before_sha = chat.last_agent_snap.as_ref().map(|s| s.sha256.clone());
                let after_sha = snap.as_ref().map(|s| s.sha256.clone());
                let snap_ref = snap.as_ref();
                if trace::update_trace(&tid, |t| {
                    t.record_correction(
                        CorrectionSource::EngineerNote,
                        summary,
                        rationale,
                        diff,
                        before_sha,
                        after_sha,
                    );
                    if let Some(s) = snap_ref {
                        t.link_model(ModelLinkRole::Modified, s);
                    }
                })
                .is_ok()
                {
                    chat.last_agent_doc_id = doc_id;
                    chat.last_agent_snap = snap;
                    chat.clear_pending_diff();
                    chat.history.push(Turn::Note("recorded engineer edit to agent trace".into()));
                    chat.stick = true;
                }
            }
        }
        if stopped {
            let was_prompt = self.chats[idx].is_prompt_turn;
            let snap = if was_prompt { self.snapshot_for(active) } else { None };
            let doc_id = active.map(|d| d.doc_id);
            let chat = &mut self.chats[idx];
            chat.stop();
            if was_prompt {
                chat.last_agent_doc_id = doc_id;
                chat.last_agent_snap = snap;
                chat.clear_pending_diff();
            }
        }
        if send {
            self.send(ctx, active);
        }
        if let Some(tid) = open_trace_id {
            self.open_trace(tid);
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
            egui::ComboBox::from_id_salt(("assistant_acp", &o.id))
                .selected_text(format!("{}: {shown}", o.name))
                .show_ui(ui, |ui| {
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
        let dark = ui.visuals().dark_mode;
        let (button, tip) = if stale {
            let bg = theme::warn(dark);
            (
                egui::Button::new(RichText::new(label).color(theme::on_solid(bg))).fill(bg),
                "Start the agent to get the models and options it offers now",
            )
        } else {
            (egui::Button::new(label), "Start the agent and list the models and options it offers")
        };
        ui.add_enabled(cfg.exe().is_some(), button).on_hover_text(tip).clicked()
    }

    /// Limits and sampling of the API modes (Chat and Settings tabs).
    fn model_limits(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Reply token limit");
            super::numfield::bounded_drag(ui, &mut self.settings.max_tokens, (512) as f64, (64000) as f64, |dv| {
                dv.speed(64)
            })
            .on_hover_text("Most tokens of one reply, thinking included");
            ui.label("Most tool round trips per message");
            super::numfield::bounded_drag(ui, &mut self.settings.max_steps, (1) as f64, (100) as f64, |dv| dv);
        });
        if self.settings.provider == Provider::OpenAi {
            ui.horizontal(|ui| {
                let t = &mut self.settings.openai.temperature;
                let mut set = t.is_some();
                if ui
                    .checkbox(&mut set, "Temperature")
                    .on_hover_text("Off: the server's default. Some reasoning models accept no other")
                    .changed()
                {
                    *t = set.then_some(1.0);
                }
                if let Some(v) = t {
                    ui.add(egui::Slider::new(v, 0.0..=2.0));
                }
            });
        }
    }

    fn start_test_connection(&mut self, ctx: &egui::Context) {
        let settings = self.settings.clone();
        let bridge_port = self.bridge.as_ref().map(|b| b.port);
        let (tx, rx) = channel();
        self.test_conn_rx = Some(rx);
        self.test_conn_res = None;
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res: Result<String, String> = match settings.provider {
                Provider::Acp => match settings.acp.exe() {
                    Some(p) => {
                        if let Some(port) = bridge_port {
                            Ok(format!(
                                "ACP executable ready ({}) and MCP bridge listening on 127.0.0.1:{port}.",
                                p.display()
                            ))
                        } else {
                            Err(format!(
                                "ACP executable found ({}), but MCP bridge is off (turn it on below).",
                                p.display()
                            ))
                        }
                    }
                    None => Err(format!("ACP executable not found ({}).", settings.acp.command_line())),
                },
                Provider::Anthropic | Provider::OpenAi => {
                    let active = match settings.provider {
                        Provider::Anthropic => &settings.anthropic,
                        _ => &settings.openai,
                    };
                    if !settings.ready() {
                        Err(format!("No API key configured ({}).", settings.key_source()))
                    } else {
                        test_url_reachable(&active.base_url)
                    }
                }
            };
            let _ = tx.send(res);
            ctx.request_repaint();
        });
    }

    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let ctx = ui.ctx().clone();
        egui::ScrollArea::vertical().id_salt("settings").show(ui, |ui| {
            ui.label(RichText::new("Language model").strong());
            ui.horizontal_wrapped(|ui| {
                // the same choice as the mode dropdown of the Chat tab
                for p in [Provider::Acp, Provider::Anthropic, Provider::OpenAi] {
                    if ui.selectable_label(self.settings.provider == p, p.label()).clicked() {
                        if p == Provider::Acp { self.settings.set_acp_mode(true) } else { self.settings.set_api_provider(p) }
                        self.test_conn_res = None;
                    }
                }
            });
            ui.label(RichText::new("Setup steps for each way (Node.js, sign-in, API keys) are on the Info tab.").small().weak());
            let provider = self.settings.provider;
            let field_w = (ui.available_width() - 108.0).clamp(140.0, 340.0);
            if provider == Provider::Acp {
                self.acp_settings(ui);
            } else {
                egui::Grid::new("llm_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label("Model");
                    ui.horizontal_wrapped(|ui| {
                        let mw = (field_w - if provider == Provider::Anthropic { 90.0 } else { 0.0 }).max(110.0);
                        ui.add(egui::TextEdit::singleline(&mut self.settings.active_mut().model).desired_width(mw));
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
                    ui.add(egui::TextEdit::singleline(&mut self.settings.active_mut().base_url).desired_width(field_w));
                    ui.end_row();
                    ui.label("API key");
                    ui.horizontal_wrapped(|ui| {
                        let kw = (field_w - 64.0).max(110.0);
                        ui.add(egui::TextEdit::singleline(&mut self.settings.active_mut().api_key).password(!self.show_key).desired_width(kw).hint_text("empty: use the environment variable"));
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
                                self.test_conn_res = None;
                            }
                        }
                    });
                    ui.label(RichText::new("Any server with the OpenAI chat-completions API and tool calling works. The model must support tool calls; for Ollama pull one that does (e.g. llama3.1, qwen2.5, mistral-nemo).").small().weak());
                } else {
                    let presets = ANTHROPIC_MODELS.join(", ");
                    ui.label(RichText::new(format!("Available Anthropic presets: {presets}. The thinking level is picked on the Chat tab.")).small().weak());
                }
                ui.label(RichText::new(format!("Key in use: {}", self.settings.key_source())).small());
                ui.label(RichText::new(format!("The key is stored in {} (readable by your user only), never in model files. Environment variables {} are used when the field is empty.", Settings::path().display(), self.settings.key_env_vars().join(" / "))).small().weak());
            }
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let testing = self.test_conn_rx.is_some();
                if ui.add_enabled(!testing, egui::Button::new("Test connection")).clicked() {
                    self.start_test_connection(&ctx);
                }
                if testing {
                    ui.spinner();
                    ui.label(RichText::new("Checking endpoint…").small().weak());
                }
            });
            if let Some((ok, msg)) = &self.test_conn_res {
                viewkit::status_banner(ui, if *ok { viewkit::Severity::Success } else { viewkit::Severity::Error }, msg);
            }
            ui.add_space(6.0);
            if provider != Provider::Acp {
                self.model_limits(ui);
            }
            ui.separator();
            ui.label(RichText::new("Safety").strong());
            ui.checkbox(&mut self.ask_before_edits, "Ask before applying model edits")
                .on_hover_text("Pause mutating tool calls until you click Allow in the Chat tab");
            ui.separator();
            ui.label(RichText::new("MCP server for other assistants").strong());
            let was = (self.settings.mcp_server, self.settings.mcp_port);
            ui.checkbox(&mut self.settings.mcp_server, "Let MCP clients connect (Claude Desktop, Claude Code, Antigravity, Cursor, …)");
            ui.horizontal_wrapped(|ui| {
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
                    ui.colored_label(theme::success(dark), format!("Listening on 127.0.0.1:{} (this computer only, token protected)", b.port));
                }
                (None, Some(e)) => {
                    ui.colored_label(theme::error(dark), format!("Cannot listen: {e}"));
                }
                _ => {
                    ui.label(RichText::new("Off: MCP clients work on an in-memory model only.").weak());
                }
            }
            ui.label(RichText::new("See the Info tab for how to add omp-mcp to your assistant.").small().weak());
            if let Some(m) = &self.settings_msg {
                ui.colored_label(theme::error(dark), format!("could not save settings: {m}"));
            }
        });
        self.save_settings();
    }

    /// Settings of the ACP provider: which agent, how it starts, and how it signs in.
    fn acp_settings(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let needs_node = self.acp_needs_node();
        let cfg = &mut self.settings.acp;
        ui.horizontal_wrapped(|ui| {
            ui.label("Agent");
            for a in AcpAgent::ALL {
                ui.selectable_value(&mut cfg.agent, a, a.label());
            }
        });
        let cmd_w = (ui.available_width() - 96.0).clamp(140.0, 380.0);
        egui::Grid::new("acp_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Command");
            ui.add(
                egui::TextEdit::singleline(&mut cfg.command)
                    .desired_width(cmd_w)
                    .hint_text(cfg.agent.default_command()),
            );
            ui.end_row();
        });
        let keys = cfg.agent.key_env_vars().join(" / ");
        let label = if keys.is_empty() {
            "Use the signed-in account".to_string()
        } else {
            format!("Use the signed-in account (hide {keys} from the agent)")
        };
        ui.checkbox(&mut cfg.account_only, label).on_hover_text("Agents prefer an API key in the environment over their login; hiding it makes the account's plan run the requests");
        match cfg.exe() {
            Some(p) => {
                ui.colored_label(theme::success(dark), format!("Found {}", p.display()));
            }
            None => {
                let msg = if needs_node {
                    "Program not found. The default commands need Node.js (npx): see the Info tab, or enter the full path of the program above."
                } else {
                    "Program not found. Install the agent CLI (see the Info tab), or enter the full path of the program above."
                };
                ui.colored_label(theme::error(dark), msg);
            }
        }
        ui.label(RichText::new(format!("The agent runs as an Agent Client Protocol server and signs in with its own account, no API key needed: {} once, then chat here. It edits the open model through omp-mcp (needs the MCP endpoint below); other tools it asks for are refused. The default commands are the usual ACP launchers and can be changed. Setup steps: Info tab.", cfg.agent.login_hint())).small().weak());
    }

    /// A status line for the Info tab: green when found, red when not.
    fn status_row(ui: &mut egui::Ui, what: &str, found: Option<String>, missing: &str) {
        let dark = ui.visuals().dark_mode;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(what).strong());
            match found {
                Some(p) => ui.colored_label(theme::success(dark), format!("found: {p}")),
                None => ui.colored_label(theme::error(dark), missing),
            };
        });
    }

    /// Searchable Agent Traces tab: list & filter across projects, inspect decisions, problems,
    /// engineer corrections, linked models/runs, timeline, and export / inject into Chat.
    fn traces_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, active: Option<&ActiveModelCtx<'_>>) {
        let dark = ui.visuals().dark_mode;
        let has_active = active.is_some();

        // Only compute/fetch ModelSnapshot when "This model" filter or correction form needs it.
        let active_snap = if has_active && (self.traces.filter_this_model || self.traces.edit.corr_form_open) {
            self.snapshot_for(active)
        } else {
            None
        };
        self.traces.ensure_search(active_snap.as_ref());
        self.traces.ensure_loaded();

        // Top controls bar: search + clear + Import + Refresh
        let mut do_import = false;
        let mut do_refresh = false;
        ui.horizontal(|ui| {
            let clear_w = if self.traces.search.is_empty() { 0.0 } else { 26.0 };
            let right_btns_w = 66.0;
            let search_w = (ui.available_width() - clear_w - right_btns_w - 8.0).max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.traces.search)
                    .desired_width(search_w)
                    .hint_text("Search traces: prompts, decisions, problems, corrections, models, tags…"),
            );
            if !self.traces.search.is_empty()
                && ui
                    .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 12.0)).frame_when_inactive(false))
                    .on_hover_text("Clear search")
                    .clicked()
            {
                self.traces.search.clear();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(egui::Button::new(icons::atom_sized(ic::RELOAD, 14.0)).frame_when_inactive(false))
                    .on_hover_text("Refresh traces from disk")
                    .clicked()
                {
                    do_refresh = true;
                }
                if ui
                    .add(egui::Button::new(icons::atom_sized(ic::IMPORT, 14.0)).frame_when_inactive(false))
                    .on_hover_text("Import an exported Agent Trace (.json)")
                    .clicked()
                {
                    do_import = true;
                }
            });
        });

        // Filter chips row + count
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let model_tip = if has_active {
                "Only show traces linked to the currently open model (by name, path, or SHA-256)"
            } else {
                "Open a model to filter traces for it"
            };
            if ui
                .add_enabled(
                    has_active,
                    egui::Button::new(RichText::new("This model").small())
                        .selected(has_active && self.traces.filter_this_model),
                )
                .on_hover_text(model_tip)
                .clicked()
            {
                self.traces.filter_this_model = !self.traces.filter_this_model;
            }
            for (flag, label, tip) in [
                (&mut self.traces.filter_problems, "Problems", "Only traces with recorded problems or errors"),
                (
                    &mut self.traces.filter_corrections,
                    "Corrections",
                    "Only traces with auto-detected or manual engineer corrections",
                ),
                (&mut self.traces.filter_runs, "Runs", "Only traces linked to simulation or study runs"),
                (&mut self.traces.filter_pinned, "Pinned", "Only pinned traces"),
            ] {
                if ui.add(egui::Button::new(RichText::new(label).small()).selected(*flag)).on_hover_text(tip).clicked()
                {
                    *flag = !*flag;
                }
            }
            let shown = self.traces.hits.len();
            let total = self.traces.total_count;
            let count_txt = if shown == total {
                format!("{total} trace{}", if total == 1 { "" } else { "s" })
            } else {
                format!("{shown} of {total} traces")
            };
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(count_txt).small().weak());
            });
        });

        // Transient status feedback banner
        let mut clear_status = false;
        if let Some((ok, msg)) = &self.traces.edit.status_msg {
            let col = if *ok { theme::success(dark) } else { theme::error(dark) };
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(msg).small().color(col));
                if ui.add(egui::Button::new(icons::atom_sized(ic::CLOSE, 11.0)).frame(false)).clicked() {
                    clear_status = true;
                }
            });
        }
        if clear_status {
            self.traces.edit.status_msg = None;
        }

        if do_import {
            if let Some(path) = rfd::FileDialog::new().add_filter("Agent Trace JSON", &["json"]).pick_file() {
                match trace::import_trace(&trace::traces_dir(), &path) {
                    Ok(t) => {
                        let id = t.id.clone();
                        self.traces.select(Some(id.clone()));
                        self.traces.edit.status_msg = Some((true, format!("Imported trace {id}.")));
                    }
                    Err(e) => self.traces.edit.status_msg = Some((false, e)),
                }
            }
        }
        if do_refresh {
            self.traces.invalidate();
            self.traces.sync_count();
            self.traces.ensure_search(active_snap.as_ref());
            self.traces.ensure_loaded();
        }

        ui.separator();

        // Compute optional model-diff hint for the inline correction form in detail view.
        let active_doc_id = active.map(|d| d.doc_id);
        let model_diff_label = if self.traces.edit.corr_form_open
            && let (Some(trace_ref), Some(cur)) = (self.traces.loaded_trace(), active_snap.as_ref())
        {
            let before = self
                .chats
                .iter()
                .find(|c| {
                    c.trace_id.as_deref() == Some(trace_ref.id.as_str())
                        && c.last_agent_doc_id == active_doc_id
                        && active_doc_id.is_some()
                })
                .and_then(|c| c.last_agent_snap.as_ref());
            if let Some(b) = before
                && b.sha256 != cur.sha256
            {
                let n = trace::diff_snapshots(b, cur).len();
                Some(format!("Include current model diff ({n} change{})", if n == 1 { "" } else { "s" }))
            } else if trace_ref.model_links.last().map(|m| m.model_sha256.as_str()) != Some(cur.sha256.as_str()) {
                Some(format!("Link current model snapshot ({})", short_sha(&cur.sha256)))
            } else {
                None
            }
        } else {
            None
        };

        let avail_w = ui.available_width();
        let wide = avail_w >= 820.0;
        let mut select_id: Option<Option<String>> = None;
        let mut clear_filters = false;
        let mut action: Option<TraceAction> = None;

        if wide {
            let left_w = (avail_w * 0.40).clamp(300.0, 420.0);
            let right_w = (avail_w - left_w - 14.0).max(320.0);
            let h = ui.available_height().max(120.0);
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(left_w);
                    ui.set_min_height(h);
                    render_trace_list(
                        ui,
                        &self.traces.hits,
                        self.traces.total_count,
                        self.traces.selected_id.as_deref(),
                        !self.traces.search.trim().is_empty(),
                        dark,
                        &mut select_id,
                        &mut clear_filters,
                    );
                });
                ui.separator();
                ui.vertical(|ui| {
                    ui.set_width(right_w);
                    ui.set_min_height(h);
                    if let Some((_, _, Some(t))) = &self.traces.loaded {
                        render_trace_detail(ui, t, &mut self.traces.edit, model_diff_label.as_deref(), dark, &mut action);
                    } else {
                        ui.add_space(24.0);
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new("Select a trace to inspect").strong());
                            ui.label(RichText::new("View prompts, plans, decisions, problems, engineer corrections, linked models, runs, and timeline.").small().weak());
                        });
                    }
                });
            });
        } else if self.traces.selected_id.is_some() {
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new((
                            icons::atom_sized(ic::CHEVRON_LEFT, 13.0),
                            RichText::new("All traces").small(),
                        ))
                        .frame_when_inactive(false),
                    )
                    .clicked()
                {
                    select_id = Some(None);
                }
            });
            ui.add_space(2.0);
            if let Some((_, _, Some(t))) = &self.traces.loaded {
                render_trace_detail(ui, t, &mut self.traces.edit, model_diff_label.as_deref(), dark, &mut action);
            } else {
                ui.label(RichText::new("Trace could not be loaded.").weak());
            }
        } else {
            render_trace_list(
                ui,
                &self.traces.hits,
                self.traces.total_count,
                None,
                !self.traces.search.trim().is_empty(),
                dark,
                &mut select_id,
                &mut clear_filters,
            );
        }

        if clear_filters {
            self.traces.search.clear();
            self.traces.filter_this_model = false;
            self.traces.filter_problems = false;
            self.traces.filter_corrections = false;
            self.traces.filter_runs = false;
            self.traces.filter_pinned = false;
        }
        if let Some(new_sel) = select_id {
            self.traces.select(new_sel);
        }
        if let Some(act) = action {
            self.handle_trace_action(act, ctx, active);
        }
    }

    fn handle_trace_action(&mut self, action: TraceAction, ctx: &egui::Context, active: Option<&ActiveModelCtx<'_>>) {
        match action {
            TraceAction::UseInChat(id) => {
                if let Some(t) = self.traces.loaded_trace()
                    && t.id == id
                {
                    let brief = trace::context_brief(t);
                    let chat = &mut self.chats[self.active_chat];
                    if chat.input.trim().is_empty() {
                        chat.input = format!("{brief}\nUsing the prior trace above, ");
                    } else {
                        chat.input.push_str("\n\n");
                        chat.input.push_str(&brief);
                    }
                    self.view = View::Chat;
                }
            }
            TraceAction::TogglePin(id) => {
                if let Err(e) = trace::update_trace(&id, |t| t.pinned = !t.pinned) {
                    self.traces.edit.status_msg = Some((false, e));
                }
            }
            TraceAction::CopyMarkdown(id) => {
                if let Some(t) = self.traces.loaded_trace()
                    && t.id == id
                {
                    ctx.copy_text(trace::render_markdown(t));
                    self.traces.edit.status_msg = Some((true, "Copied Markdown to clipboard.".into()));
                }
            }
            TraceAction::ExportMarkdown(id) => {
                if let Some(t) = self.traces.loaded_trace()
                    && t.id == id
                {
                    let md = trace::render_markdown(t);
                    let dflt = format!("trace_{}.md", t.id);
                    if let Some(path) =
                        rfd::FileDialog::new().add_filter("Markdown", &["md"]).set_file_name(dflt).save_file()
                    {
                        match std::fs::write(&path, md.as_bytes()) {
                            Ok(()) => {
                                self.traces.edit.status_msg =
                                    Some((true, format!("Exported Markdown to {}.", path.display())))
                            }
                            Err(e) => self.traces.edit.status_msg = Some((false, format!("{}: {e}", path.display()))),
                        }
                    }
                }
            }
            TraceAction::ExportJson(id) => {
                if let Some(t) = self.traces.loaded_trace()
                    && t.id == id
                {
                    let dflt = format!("trace_{}.json", t.id);
                    if let Some(path) =
                        rfd::FileDialog::new().add_filter("Agent Trace JSON", &["json"]).set_file_name(dflt).save_file()
                    {
                        let res = serde_json::to_string_pretty(t)
                            .map_err(|e| format!("serialize trace: {e}"))
                            .and_then(|json| {
                                std::fs::write(&path, json.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
                            });
                        match res {
                            Ok(()) => {
                                self.traces.edit.status_msg =
                                    Some((true, format!("Exported JSON to {}.", path.display())))
                            }
                            Err(e) => self.traces.edit.status_msg = Some((false, e)),
                        }
                    }
                }
            }
            TraceAction::Delete(id) => match trace::delete_trace(&trace::traces_dir(), &id) {
                Ok(()) => {
                    for c in &mut self.chats {
                        if c.trace_id.as_deref() == Some(id.as_str()) {
                            c.clear_trace_tracking();
                        }
                    }
                    self.traces.select(None);
                    self.traces.loaded = None;
                    self.traces.edit.status_msg = Some((true, format!("Deleted trace {id}.")));
                }
                Err(e) => self.traces.edit.status_msg = Some((false, e)),
            },
            TraceAction::AddTag(id, tag) => {
                let trimmed = tag.trim().to_string();
                if !trimmed.is_empty() {
                    match trace::update_trace(&id, |t| {
                        t.add_tags(&[trimmed]);
                        t.updated_utc = now_utc();
                    }) {
                        Ok(_) => self.traces.edit.tag_draft.clear(),
                        Err(e) => self.traces.edit.status_msg = Some((false, e)),
                    }
                }
            }
            TraceAction::RemoveTag(id, tag) => {
                if let Err(e) = trace::update_trace(&id, |t| {
                    t.tags.retain(|x| x != &tag);
                    t.updated_utc = now_utc();
                }) {
                    self.traces.edit.status_msg = Some((false, e));
                }
            }
            TraceAction::ResolveProblem(id, idx, res) => {
                let res_trimmed = res.trim().to_string();
                if !res_trimmed.is_empty() {
                    match trace::update_trace(&id, |t| {
                        if let Some(p) = t.problems.get_mut(idx) {
                            p.resolution = Some(res_trimmed);
                            p.resolved = true;
                            t.updated_utc = now_utc();
                        }
                    }) {
                        Ok(_) => {
                            self.traces.edit.resolving_problem = None;
                            self.traces.edit.status_msg = Some((true, "Saved problem resolution.".into()));
                        }
                        Err(e) => self.traces.edit.status_msg = Some((false, e)),
                    }
                }
            }
            TraceAction::RecordCorrection { id, summary, rationale, include_diff } => {
                let sum = summary.trim().to_string();
                if sum.is_empty() {
                    return;
                }
                let rat = rationale.trim().to_string();
                let active_doc_id = active.map(|d| d.doc_id);
                let cur_snap = if include_diff { self.snapshot_for(active) } else { None };
                let before_snap = self
                    .chats
                    .iter()
                    .find(|c| {
                        c.trace_id.as_deref() == Some(id.as_str())
                            && c.last_agent_doc_id == active_doc_id
                            && active_doc_id.is_some()
                    })
                    .and_then(|c| c.last_agent_snap.clone());
                let diff_lines = match (&before_snap, &cur_snap) {
                    (Some(b), Some(a)) if b.sha256 != a.sha256 => trace::diff_snapshots(b, a),
                    _ => vec![],
                };
                let before_sha = before_snap.as_ref().map(|s| s.sha256.clone()).or_else(|| {
                    self.traces.loaded_trace().and_then(|t| t.model_links.last().map(|m| m.model_sha256.clone()))
                });
                let after_sha = cur_snap.as_ref().map(|s| s.sha256.clone());
                let snap_ref = cur_snap.as_ref();
                match trace::update_trace(&id, |t| {
                    t.record_correction(CorrectionSource::EngineerNote, sum, rat, diff_lines, before_sha, after_sha);
                    if let Some(s) = snap_ref {
                        t.link_model(ModelLinkRole::Modified, s);
                    }
                }) {
                    Ok(_) => {
                        self.traces.edit.corr_form_open = false;
                        self.traces.edit.corr_summary.clear();
                        self.traces.edit.corr_rationale.clear();
                        self.traces.edit.status_msg = Some((true, "Recorded engineer correction.".into()));
                        if let Some(snap) = cur_snap {
                            for c in &mut self.chats {
                                if c.trace_id.as_deref() == Some(id.as_str())
                                    && c.last_agent_doc_id == active_doc_id
                                    && active_doc_id.is_some()
                                {
                                    c.last_agent_snap = Some(snap.clone());
                                    c.clear_pending_diff();
                                }
                            }
                        }
                    }
                    Err(e) => self.traces.edit.status_msg = Some((false, e)),
                }
            }
            TraceAction::CopyText(text, label) => {
                ctx.copy_text(text);
                self.traces.edit.status_msg = Some((true, format!("Copied {label}.")));
            }
        }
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
            egui::Grid::new("assistant_design_log_grid").striped(true).num_columns(4).spacing([10.0, 6.0]).show(
                ui,
                |ui| {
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
                        } else if entry.stage.eq_ignore_ascii_case("Surrogate")
                            || entry.stage.eq_ignore_ascii_case("Screen")
                        {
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
                },
            );
        });
    }

    fn info_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        egui::ScrollArea::vertical().id_salt("info").show(ui, |ui| {
            ui.label(RichText::new("What this computer has").strong());
            Self::status_row(ui, "Node.js (npx):", config::find_exe("npx").map(|p| p.display().to_string()), "not found: install Node.js (LTS) from nodejs.org and restart the app");
            let cmd = self.settings.acp.command_line();
            Self::status_row(ui, "ACP agent program:", self.settings.acp.exe().map(|p| p.display().to_string()), &format!("not found ({cmd}); see the setup sections below"));
            let dark = ui.visuals().dark_mode;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("MCP endpoint:").strong());
                match &self.bridge {
                    Some(b) => ui.colored_label(theme::success(dark), format!("listening on 127.0.0.1:{}", b.port)),
                    None => ui.colored_label(theme::warn(dark), "off (Settings tab)"),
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

/// Heuristic to distinguish read-only inspection tools from model-mutating jobs for the safety gate.
fn is_mutating_job(label: &str) -> bool {
    let l = label.trim().to_ascii_lowercase();
    let read_prefixes = [
        "get_",
        "list_",
        "describe_",
        "search_",
        "validate",
        "check_",
        "inspect_",
        "read_",
        "query_",
        "help",
        "catalog",
        "trace_",
        "plan",
        "summary",
        "info",
        "status",
        "diff",
    ];
    !read_prefixes.iter().any(|p| l.starts_with(p))
}

/// Lightweight TCP reachability check against an API base URL (parses scheme/host/port).
fn test_url_reachable(base_url: &str) -> Result<String, String> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return Err("Base URL is empty.".into());
    }
    let (default_port, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (443u16, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (80u16, r)
    } else {
        (443u16, trimmed)
    };
    let host_port = rest.split('/').next().unwrap_or(rest).trim();
    if host_port.is_empty() {
        return Err(format!("Invalid base URL: {trimmed}"));
    }
    let addr_str = if host_port.contains(':') { host_port.to_string() } else { format!("{host_port}:{default_port}") };
    let addrs: Vec<_> =
        addr_str.to_socket_addrs().map_err(|e| format!("DNS resolution failed for {addr_str}: {e}"))?.collect();
    let Some(first) = addrs.first() else {
        return Err(format!("No addresses resolved for {addr_str}"));
    };
    TcpStream::connect_timeout(first, Duration::from_secs(4))
        .map_err(|e| format!("Could not reach {addr_str}: {e}"))?;
    Ok(format!("Connected to {addr_str} (API key present)."))
}

/// Compact collapsible group of multiple tool calls in a single assistant turn.
fn tool_group(
    ui: &mut egui::Ui,
    chat_id: u64,
    turn: usize,
    calls: &[llm::ToolCall],
    results: &HashMap<&str, (&str, bool)>,
    busy: bool,
) {
    let dark = ui.visuals().dark_mode;
    let total = calls.len();
    let mut ok = 0usize;
    let mut err = 0usize;
    let mut running = 0usize;
    for c in calls {
        match results.get(c.id.as_str()) {
            Some((_, false)) => ok += 1,
            Some((_, true)) => err += 1,
            None if busy => running += 1,
            None => {}
        }
    }
    let (mark, col) = if err > 0 {
        (ic::ERROR, theme::error(dark))
    } else if running > 0 {
        (ic::BUSY, theme::info(dark))
    } else if ok == total {
        (ic::CHECK, theme::success(dark))
    } else {
        (ic::DOT, ui.visuals().weak_text_color())
    };
    let id = ui.make_persistent_id(("tool_group", chat_id, turn));
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(running > 0);
    let summary = if running > 0 {
        format!("Tools: {ok}/{total} done ({running} running)")
    } else if err > 0 {
        format!("Tools: {total} calls ({ok} ok, {err} failed)")
    } else {
        format!("Tools: {total} calls ({ok} ok)")
    };
    let head = (
        icons::atom_colored(if open { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT }, 12.0, col),
        icons::atom_colored(mark, 13.0, col),
        RichText::new(summary).small().color(col),
    );
    if ui.add(egui::Button::new(head).frame_when_inactive(false)).clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    if open {
        ui.indent(id, |ui| {
            for c in calls {
                tool_step(ui, chat_id, turn, c, results.get(c.id.as_str()).copied(), busy);
            }
        });
    }
}

/// One tool call of the assistant: a collapsed line with the outcome, details + Copy buttons on demand.
fn tool_step(
    ui: &mut egui::Ui,
    chat_id: u64,
    turn: usize,
    c: &llm::ToolCall,
    result: Option<(&str, bool)>,
    busy: bool,
) {
    let dark = ui.visuals().dark_mode;
    let weak = ui.visuals().weak_text_color();
    let (mark, col, msize) = match result {
        Some((_, false)) => (ic::CHECK, theme::success(dark), 13.0),
        Some((_, true)) => (ic::ERROR, theme::error(dark), 13.0),
        None if busy => (ic::BUSY, weak, 13.0),
        None => (ic::DOT, weak, 10.0),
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
            ui.horizontal(|ui| {
                ui.label(RichText::new("Args").small().strong().weak());
                if icons::tool_button(ui, ic::COPY, 12.0, "Copy tool arguments").clicked() {
                    ui.ctx().copy_text(args.clone());
                }
            });
            ui.add(egui::Label::new(RichText::new(clip(&args, 1500)).monospace().small()).wrap().selectable(true));
            if let Some((r, _)) = result {
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Output").small().strong().weak());
                    if icons::tool_button(ui, ic::COPY, 12.0, "Copy tool output").clicked() {
                        ui.ctx().copy_text(r.to_string());
                    }
                });
                egui::ScrollArea::vertical().id_salt(("tool_res", chat_id, turn, &c.id)).max_height(220.0).show(
                    ui,
                    |ui| {
                        ui.add(
                            egui::Label::new(RichText::new(clip(r, 6000)).monospace().small()).wrap().selectable(true),
                        );
                    },
                );
            }
        });
    }
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.to_string() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}

fn brief_args(a: &serde_json::Value) -> String {
    let Some(o) = a.as_object() else { return String::new() };
    let s = o
        .iter()
        .map(|(k, v)| {
            format!(
                "{k}={}",
                match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                }
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    clip(&s.replace('\n', " "), 70)
}

/// A non-image attachment: file icon, name and size.
fn file_chip(ui: &mut egui::Ui, f: &File) {
    let dark = ui.visuals().dark_mode;
    egui::Frame::NONE
        .fill(theme::bubble_fill(dark))
        .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
        .corner_radius(theme::R_MD)
        .inner_margin(6.0)
        .show(ui, |ui| {
            let short: String = if f.name.chars().count() > 26 {
                format!("{}…", f.name.chars().take(25).collect::<String>())
            } else {
                f.name.clone()
            };
            icons::label(ui, ic::BOOK, format!("{short} · {}", attach::fmt_size(f.data.len() as u64)))
                .on_hover_text(format!("{} ({})", f.name, f.mime));
        });
}

/// The thumbnail texture of an attached image (made once).
fn thumb(
    thumbs: &mut HashMap<usize, (Arc<Vec<u8>>, egui::TextureHandle)>,
    ctx: &egui::Context,
    im: &Image,
) -> Option<egui::TextureHandle> {
    let key = Arc::as_ptr(&im.data) as usize;
    if let Some((_, t)) = thumbs.get(&key) {
        return Some(t.clone());
    }
    let (w, h, rgba) = im.thumbnail(192)?;
    let t = ctx.load_texture(
        "assistant_attachment",
        egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba),
        egui::TextureOptions::LINEAR,
    );
    thumbs.insert(key, (im.data.clone(), t.clone()));
    Some(t)
}

/// `size` scaled down to a height of at most `max_h`.
fn fit(size: egui::Vec2, max_h: f32) -> egui::Vec2 {
    size * (max_h / size.y.max(1.0)).min(1.0)
}

// -------------------------------------------------------------------------------------------------
// Agent Trace UI helpers
// -------------------------------------------------------------------------------------------------

enum TraceAction {
    UseInChat(String),
    TogglePin(String),
    CopyMarkdown(String),
    ExportMarkdown(String),
    ExportJson(String),
    Delete(String),
    AddTag(String, String),
    RemoveTag(String, String),
    ResolveProblem(String, usize, String),
    RecordCorrection { id: String, summary: String, rationale: String, include_diff: bool },
    CopyText(String, String),
}

fn now_utc() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    omp::attest::utc_string(secs)
}

fn short_sha(s: &str) -> String {
    s.chars().take(10).collect()
}

fn relative_time(created_unix: u64, created_utc: &str) -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if created_unix > 0 && now >= created_unix {
        let dt = now - created_unix;
        if dt < 60 {
            return "just now".into();
        }
        if dt < 3600 {
            return format!("{}m ago", dt / 60);
        }
        if dt < 86_400 {
            return format!("{}h ago", dt / 3600);
        }
        if dt < 7 * 86_400 {
            return format!("{}d ago", dt / 86_400);
        }
    }
    created_utc.chars().take(10).collect()
}

fn pill(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new().fill(bg).corner_radius(4.0).inner_margin(egui::Margin::symmetric(5, 1)).show(ui, |ui| {
        ui.label(RichText::new(text).small().strong().color(fg));
    });
}

fn status_colors(status: TraceStatus, dark: bool) -> (Color32, Color32) {
    match (status, dark) {
        (TraceStatus::Active, true) => (Color32::from_rgb(145, 200, 255), Color32::from_rgb(28, 52, 82)),
        (TraceStatus::Active, false) => (Color32::from_rgb(20, 88, 175), Color32::from_rgb(220, 236, 255)),
        (TraceStatus::Completed, true) => (Color32::from_rgb(130, 220, 145), Color32::from_rgb(28, 62, 36)),
        (TraceStatus::Completed, false) => (Color32::from_rgb(22, 118, 46), Color32::from_rgb(218, 244, 224)),
        (TraceStatus::Failed, true) => (Color32::from_rgb(245, 130, 115), Color32::from_rgb(76, 32, 28)),
        (TraceStatus::Failed, false) => (Color32::from_rgb(168, 32, 24), Color32::from_rgb(252, 224, 220)),
        (TraceStatus::Stopped, true) => (Color32::from_gray(185), Color32::from_gray(54)),
        (TraceStatus::Stopped, false) => (Color32::from_gray(85), Color32::from_gray(232)),
    }
}

fn role_colors(role: ModelLinkRole, dark: bool) -> (Color32, Color32) {
    match (role, dark) {
        (ModelLinkRole::Initial, true) => (Color32::from_gray(200), Color32::from_gray(56)),
        (ModelLinkRole::Initial, false) => (Color32::from_gray(72), Color32::from_gray(230)),
        (ModelLinkRole::Modified, true) => (Color32::from_rgb(245, 195, 95), Color32::from_rgb(72, 52, 22)),
        (ModelLinkRole::Modified, false) => (Color32::from_rgb(156, 94, 12), Color32::from_rgb(252, 236, 206)),
        (ModelLinkRole::Run, true) => (Color32::from_rgb(130, 220, 145), Color32::from_rgb(28, 62, 36)),
        (ModelLinkRole::Run, false) => (Color32::from_rgb(22, 118, 46), Color32::from_rgb(218, 244, 224)),
        (ModelLinkRole::Saved, true) => (Color32::from_rgb(145, 200, 255), Color32::from_rgb(28, 52, 82)),
        (ModelLinkRole::Saved, false) => (Color32::from_rgb(20, 88, 175), Color32::from_rgb(220, 236, 255)),
        (ModelLinkRole::Loaded, true) => (Color32::from_rgb(195, 165, 245), Color32::from_rgb(54, 40, 82)),
        (ModelLinkRole::Loaded, false) => (Color32::from_rgb(98, 54, 165), Color32::from_rgb(236, 228, 252)),
    }
}

fn step_kind_badge(kind: TraceStepKind, dark: bool) -> (&'static str, Color32, Color32) {
    match (kind, dark) {
        (TraceStepKind::Prompt, true) => ("Prompt", Color32::from_rgb(155, 205, 255), Color32::from_rgb(30, 52, 82)),
        (TraceStepKind::Prompt, false) => ("Prompt", Color32::from_rgb(22, 88, 172), Color32::from_rgb(222, 236, 254)),
        (TraceStepKind::Reasoning, true) => {
            ("Reasoning", Color32::from_rgb(198, 168, 248), Color32::from_rgb(54, 40, 82))
        }
        (TraceStepKind::Reasoning, false) => {
            ("Reasoning", Color32::from_rgb(102, 56, 168), Color32::from_rgb(238, 230, 252))
        }
        (TraceStepKind::ToolCall, true) => ("Tool", Color32::from_gray(205), Color32::from_gray(54)),
        (TraceStepKind::ToolCall, false) => ("Tool", Color32::from_gray(70), Color32::from_gray(232)),
        (TraceStepKind::AssistantReply, true) => {
            ("Reply", Color32::from_rgb(135, 220, 155), Color32::from_rgb(28, 60, 38))
        }
        (TraceStepKind::AssistantReply, false) => {
            ("Reply", Color32::from_rgb(22, 118, 50), Color32::from_rgb(220, 244, 226))
        }
        (TraceStepKind::Run, true) => ("Run", Color32::from_rgb(125, 215, 225), Color32::from_rgb(24, 58, 66)),
        (TraceStepKind::Run, false) => ("Run", Color32::from_rgb(16, 108, 122), Color32::from_rgb(216, 242, 246)),
        (TraceStepKind::EngineerEdit, true) => ("Edit", Color32::from_rgb(245, 195, 95), Color32::from_rgb(72, 52, 22)),
        (TraceStepKind::EngineerEdit, false) => {
            ("Edit", Color32::from_rgb(156, 94, 12), Color32::from_rgb(252, 236, 206))
        }
        (TraceStepKind::Note, true) => ("Note", Color32::from_gray(190), Color32::from_gray(50)),
        (TraceStepKind::Note, false) => ("Note", Color32::from_gray(85), Color32::from_gray(235)),
    }
}

/// Renders an ordered execution plan checklist (shared between the live Chat Plan card and Trace Detail).
fn render_plan_rows(ui: &mut egui::Ui, steps: &[PlanStep], dark: bool) {
    let ok_col = theme::success(dark);
    let err_col = theme::error(dark);
    let dim_col = ui.visuals().weak_text_color();
    for step in steps {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            match step.status {
                PlanStatus::InProgress => {
                    ui.spinner();
                    ui.label(RichText::new(&step.title).small().strong());
                }
                PlanStatus::Done => {
                    icons::show(ui, ic::CHECK, 13.0, ok_col);
                    ui.label(RichText::new(&step.title).small());
                }
                PlanStatus::Failed => {
                    icons::show(ui, ic::ERROR, 13.0, err_col);
                    ui.label(RichText::new(&step.title).small().color(err_col));
                }
                PlanStatus::Pending => {
                    icons::show(ui, ic::DOT, 10.0, dim_col);
                    ui.label(RichText::new(&step.title).small());
                }
                PlanStatus::Skipped => {
                    icons::show(ui, ic::MINUS, 12.0, dim_col);
                    ui.label(RichText::new(&step.title).small().weak());
                }
            }
            if !step.note.is_empty() {
                ui.label(RichText::new(format!("— {}", step.note)).small().weak());
            }
        });
    }
}

/// Renders the scrollable list of matching Agent Traces.
fn render_trace_list(
    ui: &mut egui::Ui,
    hits: &[TraceHit],
    total_count: usize,
    selected_id: Option<&str>,
    has_query: bool,
    dark: bool,
    select_id: &mut Option<Option<String>>,
    clear_filters: &mut bool,
) {
    if hits.is_empty() {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            if total_count == 0 {
                ui.label(RichText::new("No Agent Traces saved yet.").strong());
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Agent Traces automatically record prompts, execution plans, design decisions & alternatives considered, problems & resolutions, auto-detected engineer corrections, linked models (SHA-256), and simulation runs.",
                    )
                    .small()
                    .weak(),
                );
                ui.add_space(4.0);
                ui.label(RichText::new("Start a conversation in Chat (or connect an MCP client) and traces will accumulate here automatically.").small().weak());
            } else {
                ui.label(RichText::new("No traces match the current search or filters.").weak());
                if ui.small_button("Clear search & filters").clicked() {
                    *clear_filters = true;
                }
            }
        });
        return;
    }

    let tag_bg = if dark { Color32::from_gray(48) } else { Color32::from_gray(234) };
    let tag_fg = if dark { Color32::from_gray(205) } else { Color32::from_gray(70) };
    let warn_bg = if dark { Color32::from_rgb(72, 46, 24) } else { Color32::from_rgb(252, 232, 206) };
    let warn_fg = theme::warn(dark);

    let list_h = ui.available_height().max(80.0);
    egui::ScrollArea::vertical().id_salt("traces_list").max_height(list_h).auto_shrink([false, false]).show(ui, |ui| {
        for hit in hits {
            let s = &hit.summary;
            let is_selected = selected_id == Some(s.id.as_str());
            let card_id = ui.scope_id().with(("trace_card", &s.id));
            let hovered = ui.data(|d| d.get_temp::<bool>(card_id)).unwrap_or(false);
            let fill = if is_selected {
                if dark { Color32::from_rgb(36, 52, 76) } else { Color32::from_rgb(228, 238, 252) }
            } else {
                theme::card_fill(dark, hovered)
            };
            let stroke = if is_selected {
                Stroke::new(1.5, theme::accent(dark))
            } else {
                Stroke::new(1.0, theme::card_stroke(dark))
            };

            let resp = egui::Frame::new()
                .fill(fill)
                .stroke(stroke)
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    // Row 1: pin + title + status badge + timestamp
                    ui.horizontal(|ui| {
                        let (sfg, sbg) = status_colors(s.status, dark);
                        if s.pinned {
                            ui.label(RichText::new("★").small().color(theme::warn(dark)));
                        }
                        let title = if s.title.is_empty() { "Agent session" } else { s.title.as_str() };
                        ui.add(egui::Label::new(RichText::new(clip(title, 62)).strong()).truncate());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(relative_time(s.created_unix, &s.created_utc)).small().weak())
                                .on_hover_text(&s.created_utc);
                            pill(ui, s.status.label(), sfg, sbg);
                        });
                    });

                    // Row 2: linked model name(s) + short SHA chip + provider
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if !s.model_names.is_empty() {
                            ui.label(RichText::new(clip(&s.model_names.join(", "), 48)).small());
                        }
                        if let Some(sha) = s.model_sha256s.last() {
                            ui.label(RichText::new(short_sha(sha)).monospace().small().weak());
                        }
                        if !s.provider.is_empty() {
                            ui.label(RichText::new(format!("· {}", clip(&s.provider, 34))).small().weak());
                        }
                    });

                    // Row 3: metric badges + tags
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        pill(
                            ui,
                            &format!("{} step{}", s.step_count, if s.step_count == 1 { "" } else { "s" }),
                            tag_fg,
                            tag_bg,
                        );
                        if s.decision_count > 0 {
                            pill(
                                ui,
                                &format!(
                                    "{} decision{}",
                                    s.decision_count,
                                    if s.decision_count == 1 { "" } else { "s" }
                                ),
                                theme::info(dark),
                                if dark { Color32::from_rgb(28, 46, 70) } else { Color32::from_rgb(224, 236, 252) },
                            );
                        }
                        if s.problem_count > 0 {
                            let label = if s.open_problem_count > 0 {
                                format!(
                                    "{} problem{} ({} open)",
                                    s.problem_count,
                                    if s.problem_count == 1 { "" } else { "s" },
                                    s.open_problem_count
                                )
                            } else {
                                format!("{} problem{}", s.problem_count, if s.problem_count == 1 { "" } else { "s" })
                            };
                            let (fg, bg) = if s.open_problem_count > 0 { (warn_fg, warn_bg) } else { (tag_fg, tag_bg) };
                            pill(ui, &label, fg, bg);
                        }
                        if s.correction_count > 0 {
                            pill(
                                ui,
                                &format!(
                                    "{} correction{}",
                                    s.correction_count,
                                    if s.correction_count == 1 { "" } else { "s" }
                                ),
                                warn_fg,
                                warn_bg,
                            );
                        }
                        if s.run_count > 0 {
                            pill(
                                ui,
                                &format!("{} run{}", s.run_count, if s.run_count == 1 { "" } else { "s" }),
                                theme::success(dark),
                                if dark { Color32::from_rgb(28, 56, 36) } else { Color32::from_rgb(220, 244, 226) },
                            );
                        }
                        for tag in s.tags.iter().take(4) {
                            pill(ui, &format!("#{tag}"), tag_fg, tag_bg);
                        }
                    });

                    // Row 4: matching snippets when searching (or concise highlights)
                    if has_query && !hit.snippets.is_empty() {
                        ui.add_space(2.0);
                        let snip_col = theme::info(dark);
                        for sn in hit.snippets.iter().take(2) {
                            ui.add(
                                egui::Label::new(RichText::new(format!("↳ {}", clip(sn, 110))).small().color(snip_col))
                                    .wrap(),
                            );
                        }
                    }
                })
                .response;

            let click = ui.interact(resp.rect, card_id, egui::Sense::click());
            ui.data_mut(|d| d.insert_temp(card_id, click.hovered()));
            if click.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
            if click.clicked() {
                *select_id = Some(Some(s.id.clone()));
            }
            ui.add_space(5.0);
        }
    });
}

/// Renders the full Agent Trace inspector with inline editing, export, and "Use in Chat".
fn render_trace_detail(
    ui: &mut egui::Ui,
    trace: &AgentTrace,
    edit: &mut TraceDetailEdit,
    model_diff_label: Option<&str>,
    dark: bool,
    action: &mut Option<TraceAction>,
) {
    let tid = &trace.id;
    let tag_bg = if dark { Color32::from_gray(50) } else { Color32::from_gray(232) };
    let tag_fg = if dark { Color32::from_gray(210) } else { Color32::from_gray(64) };
    let sub_card_bg = if dark { Color32::from_gray(30) } else { Color32::from_rgb(247, 249, 252) };

    // Header
    ui.horizontal_wrapped(|ui| {
        if trace.pinned {
            ui.label(RichText::new("★").color(theme::warn(dark)));
        }
        ui.label(RichText::new(&trace.title).size(15.0).strong());
        let (sfg, sbg) = status_colors(trace.status, dark);
        pill(ui, trace.status.label(), sfg, sbg);
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("Created: {}", trace.created_utc)).small().weak());
        if trace.updated_utc != trace.created_utc && !trace.updated_utc.is_empty() {
            ui.label(RichText::new(format!("· Updated: {}", trace.updated_utc)).small().weak());
        }
        if !trace.provider.is_empty() {
            ui.label(RichText::new(format!("· {}", trace.provider)).small().weak());
        }
        if ui
            .add(egui::Button::new(RichText::new(tid).monospace().small().weak()).frame(false))
            .on_hover_text("Click to copy trace ID")
            .clicked()
        {
            *action = Some(TraceAction::CopyText(tid.clone(), "trace ID".into()));
        }
    });

    ui.add_space(4.0);

    // Action Toolbar
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        if ui
            .add(egui::Button::new((icons::atom_sized(ic::CHAT, 13.0), RichText::new("Use in Chat").small().strong())))
            .on_hover_text("Inject a concise engineering brief of this trace into the active Chat input")
            .clicked()
        {
            *action = Some(TraceAction::UseInChat(tid.clone()));
        }
        let pin_label = if trace.pinned { "Unpin" } else { "Pin" };
        if ui.add(egui::Button::new(RichText::new(pin_label).small()).selected(trace.pinned)).clicked() {
            *action = Some(TraceAction::TogglePin(tid.clone()));
        }
        if ui
            .add(egui::Button::new((icons::atom_sized(ic::COPY, 13.0), RichText::new("Copy").small())))
            .on_hover_text("Copy Markdown engineering record to clipboard")
            .clicked()
        {
            *action = Some(TraceAction::CopyMarkdown(tid.clone()));
        }
        if ui
            .add(egui::Button::new((icons::atom_sized(ic::EXPORT, 13.0), RichText::new("Export .md").small())))
            .clicked()
        {
            *action = Some(TraceAction::ExportMarkdown(tid.clone()));
        }
        if ui
            .add(egui::Button::new((icons::atom_sized(ic::EXPORT, 13.0), RichText::new("Export .json").small())))
            .clicked()
        {
            *action = Some(TraceAction::ExportJson(tid.clone()));
        }
        let confirming = edit.delete_confirm_id.as_deref() == Some(tid.as_str());
        if confirming {
            let err_col = theme::error(dark);
            if ui
                .add(egui::Button::new((
                    icons::atom_colored(ic::TRASH, 13.0, err_col),
                    RichText::new("Confirm delete").small().strong().color(err_col),
                )))
                .clicked()
            {
                edit.delete_confirm_id = None;
                *action = Some(TraceAction::Delete(tid.clone()));
            }
            if ui.small_button("Cancel").clicked() {
                edit.delete_confirm_id = None;
            }
        } else if ui
            .add(egui::Button::new((icons::atom_sized(ic::TRASH, 13.0), RichText::new("Delete").small())))
            .on_hover_text("Delete this trace from disk")
            .clicked()
        {
            edit.delete_confirm_id = Some(tid.clone());
        }
    });

    // Tags Row
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for tag in &trace.tags {
            egui::Frame::new().fill(tag_bg).corner_radius(4.0).inner_margin(egui::Margin::symmetric(5, 1)).show(
                ui,
                |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        ui.label(RichText::new(format!("#{tag}")).small().color(tag_fg));
                        if ui
                            .add(egui::Button::new(icons::atom_sized(ic::CLOSE, 12.5)).frame(false))
                            .on_hover_text(format!("Remove tag #{tag}"))
                            .clicked()
                        {
                            *action = Some(TraceAction::RemoveTag(tid.clone(), tag.clone()));
                        }
                    });
                },
            );
        }
        let resp = ui.add(egui::TextEdit::singleline(&mut edit.tag_draft).desired_width(86.0).hint_text("+ tag"));
        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if (ui.small_button("Add").clicked() || enter) && !edit.tag_draft.trim().is_empty() {
            *action = Some(TraceAction::AddTag(tid.clone(), edit.tag_draft.clone()));
        }
    });

    ui.separator();

    let detail_h = ui.available_height().max(80.0);
    egui::ScrollArea::vertical().id_salt(("trace_detail", tid)).max_height(detail_h).auto_shrink([false, false]).show(
        ui,
        |ui| {
            // 1. Prompt / Goal
            if !trace.prompt.is_empty() {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Prompt / Goal").small().strong().weak());
                    ui.add(egui::Label::new(trace.prompt.as_str()).wrap().selectable(true));
                });
                ui.add_space(6.0);
            }

            // 2. Plan Checklist
            if !trace.plan.is_empty() {
                let done = trace.plan.iter().filter(|s| s.status == PlanStatus::Done).count();
                egui::CollapsingHeader::new(
                    RichText::new(format!("Execution Plan ({done}/{} done)", trace.plan.len())).strong(),
                )
                .id_salt(("trace_plan", tid))
                .default_open(true)
                .show(ui, |ui| {
                    render_plan_rows(ui, &trace.plan, dark);
                });
                ui.add_space(4.0);
            }

            // 3. Decisions & Options Considered
            egui::CollapsingHeader::new(
                RichText::new(format!("Decisions & Options ({})", trace.decisions.len())).strong(),
            )
            .id_salt(("trace_decisions", tid))
            .default_open(!trace.decisions.is_empty())
            .show(ui, |ui| {
                if trace.decisions.is_empty() {
                    ui.label(RichText::new("No design decisions recorded.").small().weak());
                }
                for d in &trace.decisions {
                    egui::Frame::new()
                        .fill(sub_card_bg)
                        .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(&d.title).strong());
                                if !d.timestamp.is_empty() {
                                    ui.label(RichText::new(&d.timestamp).monospace().small().weak());
                                }
                                if let Some(sha) = &d.linked_sha256 {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new(short_sha(sha))
                                                    .monospace()
                                                    .small()
                                                    .color(theme::info(dark)),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text(format!("Click to copy full SHA-256: {sha}"))
                                        .clicked()
                                    {
                                        *action = Some(TraceAction::CopyText(sha.clone(), "model SHA-256".into()));
                                    }
                                }
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Chosen:").small().strong());
                                ui.add(egui::Label::new(RichText::new(&d.chosen).small()).wrap().selectable(true));
                            });
                            if !d.alternatives.is_empty() {
                                ui.label(RichText::new("Alternatives considered:").small().strong().weak());
                                for alt in &d.alternatives {
                                    ui.add(
                                        egui::Label::new(RichText::new(format!("• {alt}")).small())
                                            .wrap()
                                            .selectable(true),
                                    );
                                }
                            }
                            if !d.rationale.is_empty() {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Rationale:").small().strong().weak());
                                    ui.add(
                                        egui::Label::new(RichText::new(&d.rationale).small()).wrap().selectable(true),
                                    );
                                });
                            }
                        });
                    ui.add_space(4.0);
                }
            });
            ui.add_space(4.0);

            // 4. Problems Encountered & Resolutions
            let open_probs = trace.problems.iter().filter(|p| !p.resolved).count();
            let prob_hdr = if open_probs > 0 {
                format!("Problems & Resolutions ({} · {open_probs} open)", trace.problems.len())
            } else {
                format!("Problems & Resolutions ({})", trace.problems.len())
            };
            egui::CollapsingHeader::new(RichText::new(prob_hdr).strong())
                .id_salt(("trace_problems", tid))
                .default_open(!trace.problems.is_empty())
                .show(ui, |ui| {
                    if trace.problems.is_empty() {
                        ui.label(RichText::new("No problems recorded.").small().weak());
                    }
                    for (pi, p) in trace.problems.iter().enumerate() {
                        egui::Frame::new()
                            .fill(sub_card_bg)
                            .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
                            .corner_radius(5.0)
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal_wrapped(|ui| {
                                    let (st_txt, fg, bg) = if p.resolved {
                                        (
                                            "Resolved",
                                            theme::success(dark),
                                            if dark {
                                                Color32::from_rgb(28, 60, 36)
                                            } else {
                                                Color32::from_rgb(218, 244, 224)
                                            },
                                        )
                                    } else {
                                        (
                                            "Open",
                                            theme::error(dark),
                                            if dark {
                                                Color32::from_rgb(76, 32, 28)
                                            } else {
                                                Color32::from_rgb(252, 224, 220)
                                            },
                                        )
                                    };
                                    pill(ui, st_txt, fg, bg);
                                    if !p.source.is_empty() {
                                        pill(ui, &p.source, tag_fg, tag_bg);
                                    }
                                    if let Some(tool) = &p.tool_name {
                                        ui.label(RichText::new(tool).monospace().small().weak());
                                    }
                                    if !p.timestamp.is_empty() {
                                        ui.label(RichText::new(&p.timestamp).monospace().small().weak());
                                    }
                                });
                                ui.add(
                                    egui::Label::new(RichText::new(&p.summary).small().strong())
                                        .wrap()
                                        .selectable(true),
                                );
                                if !p.details.is_empty() {
                                    egui::CollapsingHeader::new(RichText::new("Details").small().weak())
                                        .id_salt(("trace_prob_det", tid, pi))
                                        .default_open(false)
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(RichText::new(&p.details).monospace().small())
                                                    .wrap()
                                                    .selectable(true),
                                            );
                                        });
                                }
                                if let Some(res) = &p.resolution {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new("Resolution:").small().strong().color(theme::success(dark)),
                                        );
                                        ui.add(egui::Label::new(RichText::new(res).small()).wrap().selectable(true));
                                    });
                                }
                                if !p.resolved {
                                    let is_editing = edit.resolving_problem.as_ref().is_some_and(|(idx, _)| *idx == pi);
                                    if is_editing {
                                        if let Some((_, buf)) = &mut edit.resolving_problem {
                                            ui.add_space(3.0);
                                            ui.add(
                                                egui::TextEdit::multiline(buf)
                                                    .desired_rows(2)
                                                    .desired_width(ui.available_width())
                                                    .hint_text("Describe how this problem was resolved…"),
                                            );
                                            let mut cancel_res = false;
                                            ui.horizontal(|ui| {
                                                if ui
                                                    .add_enabled(
                                                        !buf.trim().is_empty(),
                                                        egui::Button::new(RichText::new("Save resolution").small()),
                                                    )
                                                    .clicked()
                                                {
                                                    *action =
                                                        Some(TraceAction::ResolveProblem(tid.clone(), pi, buf.clone()));
                                                }
                                                if ui.small_button("Cancel").clicked() {
                                                    cancel_res = true;
                                                }
                                            });
                                            if cancel_res {
                                                edit.resolving_problem = None;
                                            }
                                        }
                                    } else if ui.small_button("Resolve…").clicked() {
                                        edit.resolving_problem = Some((pi, String::new()));
                                    }
                                }
                            });
                        ui.add_space(4.0);
                    }
                });
            ui.add_space(4.0);

            // 5. Engineer Corrections
            egui::CollapsingHeader::new(
                RichText::new(format!("Engineer Corrections ({})", trace.corrections.len())).strong(),
            )
            .id_salt(("trace_corrections", tid))
            .default_open(!trace.corrections.is_empty())
            .show(ui, |ui| {
                if trace.corrections.is_empty() && !edit.corr_form_open {
                    ui.label(RichText::new("No engineer corrections logged yet.").small().weak());
                }
                for c in &trace.corrections {
                    egui::Frame::new()
                        .fill(sub_card_bg)
                        .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                let (src_txt, fg, bg) = match (c.source, dark) {
                                    (CorrectionSource::AutoDetected, true) => (
                                        "Auto-detected",
                                        Color32::from_rgb(245, 195, 95),
                                        Color32::from_rgb(72, 52, 22),
                                    ),
                                    (CorrectionSource::AutoDetected, false) => (
                                        "Auto-detected",
                                        Color32::from_rgb(156, 94, 12),
                                        Color32::from_rgb(252, 236, 206),
                                    ),
                                    (CorrectionSource::EngineerNote, true) => (
                                        "Engineer note",
                                        Color32::from_rgb(130, 220, 145),
                                        Color32::from_rgb(28, 62, 36),
                                    ),
                                    (CorrectionSource::EngineerNote, false) => (
                                        "Engineer note",
                                        Color32::from_rgb(22, 118, 46),
                                        Color32::from_rgb(218, 244, 224),
                                    ),
                                    (CorrectionSource::AgentLogged, true) => (
                                        "Agent logged",
                                        Color32::from_rgb(155, 205, 255),
                                        Color32::from_rgb(28, 52, 82),
                                    ),
                                    (CorrectionSource::AgentLogged, false) => (
                                        "Agent logged",
                                        Color32::from_rgb(20, 88, 175),
                                        Color32::from_rgb(220, 236, 255),
                                    ),
                                };
                                pill(ui, src_txt, fg, bg);
                                if !c.timestamp.is_empty() {
                                    ui.label(RichText::new(&c.timestamp).monospace().small().weak());
                                }
                                if let (Some(b), Some(a)) = (&c.before_sha256, &c.after_sha256) {
                                    ui.label(
                                        RichText::new(format!("{} → {}", short_sha(b), short_sha(a)))
                                            .monospace()
                                            .small()
                                            .weak(),
                                    );
                                } else if let Some(a) = &c.after_sha256 {
                                    ui.label(RichText::new(short_sha(a)).monospace().small().weak());
                                }
                            });
                            ui.add(
                                egui::Label::new(RichText::new(&c.summary).small().strong()).wrap().selectable(true),
                            );
                            if !c.rationale.is_empty() {
                                ui.add(egui::Label::new(RichText::new(&c.rationale).small()).wrap().selectable(true));
                            }
                            if !c.diff_lines.is_empty() {
                                ui.add_space(2.0);
                                egui::Frame::new()
                                    .fill(if dark { Color32::from_gray(22) } else { Color32::from_gray(242) })
                                    .corner_radius(4.0)
                                    .inner_margin(egui::Margin::symmetric(6, 4))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        for line in &c.diff_lines {
                                            let col = if line.starts_with('+') {
                                                theme::success(dark)
                                            } else if line.starts_with('-') {
                                                theme::error(dark)
                                            } else if line.starts_with('~') {
                                                theme::warn(dark)
                                            } else {
                                                ui.visuals().weak_text_color()
                                            };
                                            ui.add(
                                                egui::Label::new(RichText::new(line).monospace().small().color(col))
                                                    .wrap()
                                                    .selectable(true),
                                            );
                                        }
                                    });
                            }
                        });
                    ui.add_space(4.0);
                }

                // Inline "+ Record correction / engineering note" form
                if !edit.corr_form_open {
                    if ui
                        .add(egui::Button::new((
                            icons::atom_sized(ic::PLUS, 12.0),
                            RichText::new("Record correction / engineering note").small(),
                        )))
                        .clicked()
                    {
                        edit.corr_form_open = true;
                        edit.corr_include_diff = true;
                    }
                } else {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new("Record correction / engineering note").small().strong());
                        ui.add(
                            egui::TextEdit::singleline(&mut edit.corr_summary)
                                .desired_width(ui.available_width())
                                .hint_text("Summary (what changed or should be remembered)"),
                        );
                        ui.add(
                            egui::TextEdit::multiline(&mut edit.corr_rationale)
                                .desired_rows(2)
                                .desired_width(ui.available_width())
                                .hint_text("Engineering rationale (optional)"),
                        );
                        if let Some(lbl) = model_diff_label {
                            ui.checkbox(&mut edit.corr_include_diff, lbl);
                        }
                        ui.horizontal(|ui| {
                            let ok = !edit.corr_summary.trim().is_empty();
                            if ui.add_enabled(ok, egui::Button::new(RichText::new("Save note").small())).clicked() {
                                *action = Some(TraceAction::RecordCorrection {
                                    id: tid.clone(),
                                    summary: edit.corr_summary.clone(),
                                    rationale: edit.corr_rationale.clone(),
                                    include_diff: model_diff_label.is_some() && edit.corr_include_diff,
                                });
                            }
                            if ui.small_button("Cancel").clicked() {
                                edit.corr_form_open = false;
                                edit.corr_summary.clear();
                                edit.corr_rationale.clear();
                            }
                        });
                    });
                }
            });
            ui.add_space(4.0);

            // 6. Linked Designs & Simulation Runs
            let links_hdr = format!("Linked Designs ({}) & Runs ({})", trace.model_links.len(), trace.run_links.len());
            egui::CollapsingHeader::new(RichText::new(links_hdr).strong())
                .id_salt(("trace_links", tid))
                .default_open(!trace.model_links.is_empty() || !trace.run_links.is_empty())
                .show(ui, |ui| {
                    if trace.model_links.is_empty() && trace.run_links.is_empty() {
                        ui.label(RichText::new("No linked models or simulation runs.").small().weak());
                    }
                    if !trace.model_links.is_empty() {
                        ui.label(RichText::new("Designs").small().strong().weak());
                        egui::ScrollArea::horizontal()
                            .id_salt(("trace_models_scroll", tid))
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                egui::Grid::new(("trace_models_grid", tid))
                                    .striped(true)
                                    .num_columns(5)
                                    .spacing([10.0, 4.0])
                                    .show(ui, |ui| {
                                        ui.label(RichText::new("Role").small().strong());
                                        ui.label(RichText::new("Model").small().strong());
                                        ui.label(RichText::new("SHA-256").small().strong());
                                        ui.label(RichText::new("Study").small().strong());
                                        ui.label(RichText::new("Size").small().strong());
                                        ui.end_row();
                                        for m in &trace.model_links {
                                            let (fg, bg) = role_colors(m.role, dark);
                                            pill(ui, m.role.label(), fg, bg);
                                            let name = if m.model_name.is_empty() {
                                                "(untitled)"
                                            } else {
                                                m.model_name.as_str()
                                            };
                                            let lbl = ui.label(RichText::new(name).small());
                                            if let Some(path) = &m.model_path {
                                                lbl.on_hover_text(format!("{path}\n{}", m.timestamp));
                                            } else if !m.timestamp.is_empty() {
                                                lbl.on_hover_text(&m.timestamp);
                                            }
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(short_sha(&m.model_sha256))
                                                            .monospace()
                                                            .small()
                                                            .color(theme::info(dark)),
                                                    )
                                                    .frame(false),
                                                )
                                                .on_hover_text(format!(
                                                    "Click to copy full SHA-256:\n{}",
                                                    m.model_sha256
                                                ))
                                                .clicked()
                                            {
                                                *action = Some(TraceAction::CopyText(
                                                    m.model_sha256.clone(),
                                                    "full SHA-256".into(),
                                                ));
                                            }
                                            ui.label(RichText::new(&m.study_kind).small().weak());
                                            ui.label(
                                                RichText::new(format!(
                                                    "{}c · {}g",
                                                    m.component_count, m.geometry_count
                                                ))
                                                .small()
                                                .weak(),
                                            );
                                            ui.end_row();
                                        }
                                    });
                            });
                        ui.add_space(6.0);
                    }
                    if !trace.run_links.is_empty() {
                        ui.label(RichText::new("Simulation Runs").small().strong().weak());
                        for r in &trace.run_links {
                            egui::Frame::new()
                                .fill(sub_card_bg)
                                .stroke(Stroke::new(1.0, theme::card_stroke(dark)))
                                .corner_radius(5.0)
                                .inner_margin(egui::Margin::symmetric(8, 5))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal_wrapped(|ui| {
                                        let failed = r.status.eq_ignore_ascii_case("failed")
                                            || r.status.eq_ignore_ascii_case("error");
                                        let (fg, bg) = if failed {
                                            (
                                                theme::error(dark),
                                                if dark {
                                                    Color32::from_rgb(76, 32, 28)
                                                } else {
                                                    Color32::from_rgb(252, 224, 220)
                                                },
                                            )
                                        } else {
                                            (
                                                theme::success(dark),
                                                if dark {
                                                    Color32::from_rgb(28, 60, 36)
                                                } else {
                                                    Color32::from_rgb(218, 244, 224)
                                                },
                                            )
                                        };
                                        pill(ui, &r.status, fg, bg);
                                        ui.label(RichText::new(&r.tool_name).monospace().small().strong());
                                        if !r.study_kind.is_empty() {
                                            ui.label(RichText::new(&r.study_kind).small());
                                        }
                                        ui.label(
                                            RichText::new(format!(
                                                "{} case{} · {:.2}s",
                                                r.case_count,
                                                if r.case_count == 1 { "" } else { "s" },
                                                r.duration_ms as f64 / 1000.0
                                            ))
                                            .small()
                                            .weak(),
                                        );
                                        if !r.model_sha256.is_empty()
                                            && ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(short_sha(&r.model_sha256))
                                                            .monospace()
                                                            .small()
                                                            .color(theme::info(dark)),
                                                    )
                                                    .frame(false),
                                                )
                                                .on_hover_text(format!(
                                                    "Click to copy full SHA-256:\n{}",
                                                    r.model_sha256
                                                ))
                                                .clicked()
                                        {
                                            *action = Some(TraceAction::CopyText(
                                                r.model_sha256.clone(),
                                                "run model SHA-256".into(),
                                            ));
                                        }
                                        if !r.timestamp.is_empty() {
                                            ui.label(RichText::new(&r.timestamp).monospace().small().weak());
                                        }
                                    });
                                    if !r.summary.is_empty() {
                                        ui.add(
                                            egui::Label::new(RichText::new(&r.summary).small()).wrap().selectable(true),
                                        );
                                    }
                                });
                            ui.add_space(4.0);
                        }
                    }
                });
            ui.add_space(4.0);

            // 7. Step-by-Step Execution Timeline
            let steps_default_open = !trace.steps.is_empty() && trace.steps.len() <= 12;
            egui::CollapsingHeader::new(
                RichText::new(format!(
                    "Execution Timeline ({} step{})",
                    trace.steps.len(),
                    if trace.steps.len() == 1 { "" } else { "s" }
                ))
                .strong(),
            )
            .id_salt(("trace_steps", tid))
            .default_open(steps_default_open)
            .show(ui, |ui| {
                if trace.steps.is_empty() {
                    ui.label(RichText::new("No timeline steps recorded.").small().weak());
                }
                for step in &trace.steps {
                    let has_body = !step.detail.is_empty()
                        || step.args_preview.as_deref().is_some_and(|s| !s.is_empty())
                        || step.output_preview.as_deref().is_some_and(|s| !s.is_empty());
                    let step_id = ui.make_persistent_id(("trace_step_open", tid, step.seq));
                    let mut open = has_body && ui.data(|d| d.get_temp::<bool>(step_id)).unwrap_or(false);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if has_body {
                            let arrow = if open { ic::CHEVRON_DOWN } else { ic::CHEVRON_RIGHT };
                            if ui.add(egui::Button::new(icons::atom_sized(arrow, 11.0)).frame(false)).clicked() {
                                open = !open;
                                ui.data_mut(|d| d.insert_temp(step_id, open));
                            }
                        }
                        ui.label(RichText::new(format!("#{}", step.seq)).monospace().small().weak());
                        let (klabel, kfg, kbg) = step_kind_badge(step.kind, dark);
                        pill(ui, klabel, kfg, kbg);
                        match step.ok {
                            Some(true) => {
                                icons::show(ui, ic::CHECK, 12.0, theme::success(dark));
                            }
                            Some(false) => {
                                icons::show(ui, ic::ERROR, 12.0, theme::error(dark));
                            }
                            None => {}
                        }
                        let title_resp = ui.add(egui::Label::new(RichText::new(&step.title).small()).wrap());
                        if !step.timestamp.is_empty() {
                            title_resp.on_hover_text(&step.timestamp);
                        }
                        if let Some(ms) = step.duration_ms {
                            ui.label(RichText::new(format!("{:.2}s", ms as f64 / 1000.0)).monospace().small().weak());
                        }
                    });
                    if open {
                        ui.indent(step_id, |ui| {
                            if let Some(args) = step.args_preview.as_deref().filter(|s| !s.is_empty()) {
                                ui.label(RichText::new("Args").small().strong().weak());
                                ui.add(
                                    egui::Label::new(RichText::new(args).monospace().small()).wrap().selectable(true),
                                );
                            }
                            if !step.detail.is_empty() {
                                ui.add(egui::Label::new(RichText::new(&step.detail).small()).wrap().selectable(true));
                            }
                            if let Some(out) = step.output_preview.as_deref().filter(|s| !s.is_empty()) {
                                ui.label(RichText::new("Output").small().strong().weak());
                                ui.add(
                                    egui::Label::new(RichText::new(out).monospace().small()).wrap().selectable(true),
                                );
                            }
                        });
                    }
                }
            });

            // 8. Final Summary
            if !trace.final_summary.is_empty() {
                ui.add_space(6.0);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Final Summary").small().strong().weak());
                    ui.add(egui::Label::new(trace.final_summary.as_str()).wrap().selectable(true));
                });
            }
            ui.add_space(10.0);
        },
    );
}
