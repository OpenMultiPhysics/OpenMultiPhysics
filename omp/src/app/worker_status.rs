//! Remote workers: status of the pool named by `OMP_REMOTE_WORKERS` (or `<config>/cloud/workers.json`),
//! shown in a window of its own, and the one-line notice for Run Setup ([`active_line`]).
//!
//! The pool is read once per process by [`omp::cloud::remote_pool`], which probes every worker over the
//! network, so every call that can block (the first pool access, the health queries of `status_json`) runs
//! on a background thread; the UI only reads the cached answer.

use super::detach;
use super::icons::{self, ui as ic};
use super::theme;
use super::viewkit::{self, Severity};
use eframe::egui::{self, RichText};
use serde_json::Value as Json;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Seconds between automatic refreshes while the window is open.
const REFRESH_S: f32 = 10.0;

#[derive(Default)]
struct Cache {
    /// a refresh thread is running
    busy: bool,
    /// answer of the last refresh (`None`: no pool is configured), `checked` tells whether there was one
    status: Option<Json>,
    checked: bool,
    at: Option<Instant>,
}

static CACHE: Mutex<Cache> = Mutex::new(Cache { busy: false, status: None, checked: false, at: None });

fn lock() -> std::sync::MutexGuard<'static, Cache> {
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts a background refresh unless one is running.
pub fn refresh(ctx: &egui::Context) {
    {
        let mut c = lock();
        if c.busy {
            return;
        }
        c.busy = true;
    }
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let status = omp::cloud::remote_pool().map(|p| p.status_json());
        {
            let mut c = lock();
            c.status = status;
            c.checked = true;
            c.at = Some(Instant::now());
            c.busy = false;
        }
        ctx.request_repaint();
    });
}

/// A worker is named by the environment or by `workers.json`, without probing the network.
fn configured_hint() -> bool {
    if std::env::var("OMP_REMOTE_WORKERS").is_ok_and(|s| !s.trim().is_empty()) {
        return true;
    }
    let f = omp::mcp::config::config_dir().join("cloud").join("workers.json");
    std::fs::read_to_string(f)
        .ok()
        .and_then(|s| serde_json::from_str::<Json>(&s).ok())
        .is_some_and(|v| v["workers"].as_array().is_some_and(|a| !a.is_empty()))
}

struct Workers {
    url: String,
    healthy: bool,
    capacity: u64,
    running: Option<u64>,
    queued: Option<u64>,
}

fn workers_of(status: &Json) -> Vec<Workers> {
    status["workers"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|w| Workers {
                    url: w["url"].as_str().unwrap_or("").to_string(),
                    healthy: w["healthy"].as_bool().unwrap_or(false),
                    capacity: w["capacity"].as_u64().unwrap_or(0),
                    running: w["running"].as_u64(),
                    queued: w["queued"].as_u64(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// One line for the Run Setup info: remote workers take the evaluations of optimization, DOE, Monte Carlo and
/// reliability studies. `None` when no worker is configured. Never blocks (a refresh runs in the background).
pub fn active_line(ctx: &egui::Context) -> Option<String> {
    let (checked, status, busy) = {
        let c = lock();
        (c.checked, c.status.clone(), c.busy)
    };
    if !checked {
        if !configured_hint() {
            return None;
        }
        if !busy {
            refresh(ctx);
        }
        return Some(
            "Remote workers are configured (OMP_REMOTE_WORKERS / workers.json): checking their health …".into(),
        );
    }
    let ws = workers_of(&status?);
    let healthy = ws.iter().filter(|w| w.healthy).count();
    let cap: u64 = ws.iter().filter(|w| w.healthy).map(|w| w.capacity).sum();
    Some(if healthy == 0 {
        format!(
            "Remote workers are configured ({} listed) but none answers: study evaluations run locally. See Tools > Remote workers.",
            ws.len()
        )
    } else {
        format!(
            "Remote workers active: {healthy} of {} healthy, {cap} parallel evaluation(s). Study evaluations (optimization, DOE, Monte Carlo, reliability) run there. See Tools > Remote workers.",
            ws.len()
        )
    })
}

fn open_id() -> egui::Id {
    egui::Id::unique("omp_worker_status_open")
}

pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(open_id())).unwrap_or(false)
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    ctx.data_mut(|d| d.insert_temp(open_id(), open));
    if open {
        refresh(ctx);
    }
    ctx.request_repaint();
}

/// Draws the window when it is open ([`set_open`]).
pub fn show(ctx: &egui::Context) {
    let mut open = is_open(ctx);
    if !open {
        return;
    }
    detach::native_window(ctx, "worker_status", "Remote workers", [640.0, 480.0], &mut open, |ui| show_contents(ui));
    if !open {
        set_open(ctx, false);
    }
}

#[derive(Clone, Default)]
struct ConfigDraft {
    loaded: bool,
    urls: Vec<String>,
    new_url: String,
    token: String,
    show_token: bool,
    feedback: Option<(bool, String)>,
}

fn workers_json_path() -> std::path::PathBuf {
    omp::mcp::config::config_dir().join("cloud").join("workers.json")
}

fn load_config_draft() -> ConfigDraft {
    let mut d = ConfigDraft { loaded: true, ..Default::default() };
    let path = workers_json_path();
    if let Ok(raw) = std::fs::read_to_string(&path)
        && let Ok(v) = serde_json::from_str::<Json>(&raw)
    {
        if let Some(arr) = v["workers"].as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let t = s.trim();
                    if !t.is_empty() {
                        d.urls.push(t.to_string());
                    }
                }
            }
        }
        if let Some(tok) = v["token"].as_str() {
            d.token = tok.to_string();
        }
    }
    d
}

fn save_config_draft(draft: &ConfigDraft) -> Result<std::path::PathBuf, String> {
    let path = workers_json_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    }
    let clean_urls: Vec<String> = draft.urls.iter().map(|u| u.trim().to_string()).filter(|u| !u.is_empty()).collect();
    let mut map = serde_json::Map::new();
    map.insert("workers".into(), serde_json::json!(clean_urls));
    let tok = draft.token.trim();
    if !tok.is_empty() {
        map.insert("token".into(), serde_json::json!(tok));
    }
    let text = serde_json::to_string_pretty(&Json::Object(map)).map_err(|e| format!("Serialization failed: {e}"))?;
    std::fs::write(&path, text).map_err(|e| format!("Could not write {}: {e}", path.display()))?;
    Ok(path)
}

/// Renders the Remote Workers status table and editable `workers.json` configuration (used in both
/// the standalone Remote Workers window and the Preferences window).
pub fn show_contents(ui: &mut egui::Ui) {
    let dark = ui.visuals().dark_mode;
    let (checked, status, busy, age) = {
        let c = lock();
        (c.checked, c.status.clone(), c.busy, c.at.map(|t| t.elapsed()))
    };
    // automatic refresh
    if !busy && age.is_none_or(|a| a > Duration::from_secs_f32(REFRESH_S)) {
        refresh(ui.ctx());
    }
    ui.ctx().request_repaint_after(Duration::from_secs(2));

    egui::ScrollArea::vertical().id_salt("worker_status_scroll").auto_shrink([false, false]).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Remote Workers").size(16.0).strong());
            if ui.add_enabled(!busy, icons::button(ic::RELOAD, "Refresh")).on_hover_text("Probe the workers again").clicked() {
                refresh(ui.ctx());
            }
            if busy {
                ui.spinner();
                ui.label(RichText::new("Probing…").small().weak());
            } else if let Some(a) = age {
                ui.label(RichText::new(format!("Updated {:.0} s ago", a.as_secs_f32())).small().weak());
            }
        });
        ui.label(RichText::new("Optimization, DOE, Monte Carlo and reliability studies send their model evaluations to these omp-worker daemons when a pool is configured; everything else runs locally.").small().weak());
        ui.separator();

        let ws = status.as_ref().map(workers_of).unwrap_or_default();
        if !checked {
            ui.label("Checking…");
        } else if status.is_none() {
            viewkit::status_banner(ui, Severity::Info, "No remote workers are currently active: every study runs on this machine.");
        } else {
            let healthy = ws.iter().filter(|w| w.healthy).count();
            let cap: u64 = ws.iter().filter(|w| w.healthy).map(|w| w.capacity).sum();
            let sev = if healthy == 0 { Severity::Error } else { Severity::Success };
            viewkit::status_banner(ui, sev, &format!("{healthy} of {} worker(s) healthy · capacity {cap} parallel evaluation(s)", ws.len()));
            ui.add_space(theme::SP_XS);
            egui::Grid::new("worker_grid").num_columns(5).striped(true).spacing([14.0, 5.0]).show(ui, |ui| {
                for h in ["Status", "Worker", "Capacity", "Running", "Queued"] {
                    ui.label(RichText::new(h).small().strong());
                }
                ui.end_row();
                let mut sorted: Vec<&Workers> = ws.iter().collect();
                sorted.sort_by(|a, b| a.url.cmp(&b.url));
                for w in sorted {
                    let (icon, c, tip) = if w.healthy {
                        (ic::CHECK, theme::success(dark), "Healthy")
                    } else {
                        (ic::ERROR, theme::error(dark), "No answer on /v1/health (probed again every 20 s)")
                    };
                    icons::show(ui, icon, 14.0, c).on_hover_text(tip);
                    ui.label(&w.url);
                    ui.label(w.capacity.to_string());
                    ui.label(w.running.map_or("–".into(), |v| v.to_string()));
                    ui.label(w.queued.map_or("–".into(), |v| v.to_string()));
                    ui.end_row();
                }
            });
        }

        ui.add_space(theme::SP_SM);
        ui.separator();
        ui.label(RichText::new("Configuration (workers.json)").strong());
        let wj = workers_json_path();
        let env_val = std::env::var("OMP_REMOTE_WORKERS").ok().filter(|s| !s.trim().is_empty());
        if let Some(ev) = &env_val {
            viewkit::status_banner(ui, Severity::Info, &format!("OMP_REMOTE_WORKERS is set in the environment ({ev}) and takes precedence over workers.json."));
            ui.add_space(theme::SP_XS);
        }

        let draft_id = egui::Id::unique("omp_worker_cfg_draft");
        let mut draft: ConfigDraft = ui.data(|d| d.get_temp(draft_id)).unwrap_or_default();
        if !draft.loaded {
            draft = load_config_draft();
        }

        ui.label(RichText::new(format!("Config file: {}", wj.display())).small().weak());
        ui.add_space(theme::SP_XS);

        // Editable list of worker URLs
        let mut remove_ix = None;
        for (i, url) in draft.urls.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(url).hint_text("http://host:port").desired_width((ui.available_width() - 36.0).max(160.0)));
                if icons::tool_button(ui, ic::TRASH, 14.0, "Remove worker URL").clicked() {
                    remove_ix = Some(i);
                }
            });
        }
        if let Some(i) = remove_ix {
            draft.urls.remove(i);
            draft.feedback = None;
        }

        ui.horizontal(|ui| {
            let add_resp = ui.add(
                egui::TextEdit::singleline(&mut draft.new_url)
                    .hint_text("Add worker URL, e.g. http://192.168.1.10:8080")
                    .desired_width((ui.available_width() - 78.0).max(160.0)),
            );
            let enter = add_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let can_add = !draft.new_url.trim().is_empty();
            if ui.add_enabled(can_add, icons::button(ic::PLUS, "Add")).clicked() || (enter && can_add) {
                let u = draft.new_url.trim().to_string();
                if !draft.urls.contains(&u) {
                    draft.urls.push(u);
                }
                draft.new_url.clear();
                draft.feedback = None;
            }
        });

        ui.add_space(theme::SP_XS);
        ui.horizontal(|ui| {
            ui.label("Bearer token (optional):");
            ui.add(
                egui::TextEdit::singleline(&mut draft.token)
                    .password(!draft.show_token)
                    .hint_text("Leave blank if workers do not require authentication")
                    .desired_width((ui.available_width() - 34.0).max(120.0)),
            );
            let eye = if draft.show_token { ic::EYE_OFF } else { ic::EYE };
            let tip = if draft.show_token { "Hide token" } else { "Show token" };
            if icons::tool_button(ui, eye, 14.0, tip).clicked() {
                draft.show_token = !draft.show_token;
            }
        });

        ui.add_space(theme::SP_SM);
        ui.horizontal_wrapped(|ui| {
            let accent_bg = theme::solid_accent_bg(dark);
            let save_btn = egui::Button::new((icons::atom_colored(ic::SAVE, 14.0, theme::on_solid(accent_bg)), RichText::new("Save workers.json").color(theme::on_solid(accent_bg)).strong())).fill(accent_bg);
            if ui.add(save_btn).on_hover_text("Write worker URLs and token to workers.json").clicked() {
                match save_config_draft(&draft) {
                    Ok(p) => {
                        draft.feedback = Some((true, format!("Saved {}. Restart OpenMultiPhysics to apply changes to the active worker pool.", p.display())));
                    }
                    Err(e) => {
                        draft.feedback = Some((false, e));
                    }
                }
            }
            if ui.add(icons::button(ic::RESET, "Reload from disk")).on_hover_text("Discard unsaved edits and reload workers.json").clicked() {
                draft = load_config_draft();
            }
        });

        if let Some((ok, msg)) = &draft.feedback {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(ui, if *ok { Severity::Success } else { Severity::Error }, msg);
        }

        ui.add_space(theme::SP_XS);
        ui.label(RichText::new("Environment overrides: OMP_REMOTE_WORKERS (comma/semicolon/space-separated URLs) and OMP_REMOTE_TOKEN. The pool is initialized once at startup.").small().weak());

        ui.data_mut(|d| d.insert_temp(draft_id, draft));
    });
}
