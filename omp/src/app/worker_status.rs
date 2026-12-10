//! Remote workers: status of the pool named by `OMP_REMOTE_WORKERS` (or `<config>/cloud/workers.json`),
//! shown in a window of its own, and the one-line notice for Run Setup ([`active_line`]).
//!
//! The pool is read once per process by [`omp::cloud::remote_pool`], which probes every worker over the
//! network, so every call that can block (the first pool access, the health queries of `status_json`) runs
//! on a background thread; the UI only reads the cached answer.

use super::detach;
use super::theme;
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
        return Some("Remote workers are configured (OMP_REMOTE_WORKERS / workers.json): checking their health …".into());
    }
    let ws = workers_of(&status?);
    let healthy = ws.iter().filter(|w| w.healthy).count();
    let cap: u64 = ws.iter().filter(|w| w.healthy).map(|w| w.capacity).sum();
    Some(if healthy == 0 {
        format!("Remote workers are configured ({} listed) but none answers: study evaluations run locally. See Tools > Remote workers.", ws.len())
    } else {
        format!("Remote workers active: {healthy} of {} healthy, {cap} parallel evaluation(s). Study evaluations (optimization, DOE, Monte Carlo, reliability) run there. See Tools > Remote workers.", ws.len())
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
    detach::native_window(ctx, "worker_status", "Remote workers", [620.0, 420.0], &mut open, |ui| body(ui));
    if !open {
        set_open(ctx, false);
    }
}

fn body(ui: &mut egui::Ui) {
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

    ui.horizontal(|ui| {
        ui.label(RichText::new("Remote workers").size(16.0).strong());
        if ui.add_enabled(!busy, egui::Button::new("Refresh")).on_hover_text("Probe the workers again").clicked() {
            refresh(ui.ctx());
        }
        if busy {
            ui.spinner();
            ui.label(RichText::new("probing …").small().weak());
        } else if let Some(a) = age {
            ui.label(RichText::new(format!("updated {:.0} s ago", a.as_secs_f32())).small().weak());
        }
    });
    ui.label(RichText::new("Optimization, DOE, Monte Carlo and reliability studies send their model evaluations to these omp-worker daemons when a pool is configured; everything else runs locally.").small().weak());
    ui.separator();

    let ws = status.as_ref().map(workers_of).unwrap_or_default();
    if !checked {
        ui.label("Checking …");
    } else if status.is_none() {
        ui.label(RichText::new("No remote workers are configured: every study runs on this machine.").strong());
    } else {
        let healthy = ws.iter().filter(|w| w.healthy).count();
        let cap: u64 = ws.iter().filter(|w| w.healthy).map(|w| w.capacity).sum();
        let col = if healthy == 0 { theme::error(dark) } else { theme::success(dark) };
        ui.label(RichText::new(format!("{healthy} of {} worker(s) healthy · capacity {cap} parallel evaluation(s)", ws.len())).strong().color(col));
        ui.add_space(4.0);
        egui::Grid::new("worker_grid").num_columns(5).striped(true).spacing([14.0, 5.0]).show(ui, |ui| {
            for h in ["", "Worker", "Capacity", "Running", "Queued"] {
                ui.label(RichText::new(h).small().strong());
            }
            ui.end_row();
            let mut sorted: Vec<&Workers> = ws.iter().collect();
            sorted.sort_by(|a, b| a.url.cmp(&b.url));
            for w in sorted {
                let c = if w.healthy { theme::success(dark) } else { theme::error(dark) };
                ui.label(RichText::new("●").color(c)).on_hover_text(if w.healthy { "healthy" } else { "no answer on /v1/health (probed again every 20 s)" });
                ui.label(&w.url);
                ui.label(w.capacity.to_string());
                ui.label(w.running.map_or("-".into(), |v| v.to_string()));
                ui.label(w.queued.map_or("-".into(), |v| v.to_string()));
                ui.end_row();
            }
        });
    }

    ui.separator();
    ui.label(RichText::new("Configuration").strong());
    let wj = omp::mcp::config::config_dir().join("cloud").join("workers.json");
    let env_set = std::env::var("OMP_REMOTE_WORKERS").is_ok_and(|s| !s.trim().is_empty());
    ui.label(RichText::new(format!("OMP_REMOTE_WORKERS (URLs separated by comma, semicolon or space): {}", if env_set { "set" } else { "not set" })).small());
    ui.label(RichText::new("OMP_REMOTE_TOKEN: bearer token of the workers (optional)").small());
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("workers.json: {} ({})", wj.display(), if wj.is_file() { "found" } else { "not found" })).small());
    });
    ui.label(RichText::new("Format: {\"workers\": [\"http://host:port\"], \"token\": \"...\"}. The pool is read once when the application starts: restart after changing it.").small().weak());
}
