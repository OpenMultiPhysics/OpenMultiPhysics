//! Named model sessions of one server process. The default session is whatever the connection works on (the app's
//! document or the headless in-memory model); a [`Hub`] holds the others. A named session is always an in-memory model of
//! this process with its own results, optimization results, PCB board and stored reduced-order models; calls reach it
//! through the reserved `session` argument. Limits and idle eviction keep forgotten sessions from growing without bound.

use super::ctx::{Access, Footprint, Local};
use super::job;
use crate::model::Project;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Bounds of a hub (all local: none of them limits CPU cores or a GPU).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// sessions that may be open at once (`OMP_MCP_MAX_SESSIONS`, default 8, at most 32)
    pub max_sessions: usize,
    /// bytes of the models and result samples of all sessions together (`OMP_MCP_SESSION_MB`, default 2048)
    pub max_bytes: u64,
    /// a session without an active job that nobody called for this long is closed (`OMP_MCP_SESSION_TTL_S`, default 2 h)
    pub idle_ttl: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_sessions: 8, max_bytes: 2048 << 20, idle_ttl: Duration::from_secs(2 * 3600) }
    }
}

impl Limits {
    pub fn from_env() -> Self {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let mut l = Limits::default();
        if let Some(n) = num("OMP_MCP_MAX_SESSIONS") {
            l.max_sessions = (n as usize).clamp(1, 32);
        }
        if let Some(mb) = num("OMP_MCP_SESSION_MB") {
            l.max_bytes = mb.max(1) << 20;
        }
        if let Some(s) = num("OMP_MCP_SESSION_TTL_S") {
            l.idle_ttl = Duration::from_secs(s);
        }
        l
    }
}

/// What a new session starts from.
pub enum SessionSource {
    Empty,
    /// a copy of this model (and the path it was saved to)
    Project(Box<Project>, Option<PathBuf>),
}

struct Entry {
    id: String,
    name: String,
    local: Local,
    last_used: Instant,
}

#[derive(Default)]
struct Inner {
    sessions: Vec<Entry>,
    /// ids that were open and are not any more, with the reason (kept to answer a late call precisely); newest last
    gone: Vec<(String, String)>,
    counter: u64,
}

/// The open sessions of one process.
pub struct Hub {
    limits: Limits,
    inner: Mutex<Inner>,
}

const GONE_KEPT: usize = 32;

/// How long closing a session waits for its cancelled jobs to stop (the wait of the server shutdown).
pub const CLOSE_GRACE: Duration = Duration::from_secs(5);

fn mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1u64 << 20) as f64)
}

fn idle_text(d: Duration) -> String {
    let s = d.as_secs();
    if s < 120 {
        format!("{s} s")
    } else if s < 7200 {
        format!("{} min", s / 60)
    } else {
        format!("{:.1} h", s as f64 / 3600.0)
    }
}

fn new_id(counter: u64) -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(counter);
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    let mut x = h.finish();
    const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
    let mut s = String::from("s_");
    for _ in 0..6 {
        s.push(ALPHABET[(x & 31) as usize] as char);
        x >>= 5;
    }
    s
}

impl Hub {
    pub fn new(limits: Limits) -> Self {
        Hub { limits, inner: Mutex::new(Inner::default()) }
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Number of open named sessions.
    pub fn count(&self) -> usize {
        self.lock().sessions.len()
    }

    fn busy(local: &Local) -> bool {
        job::global().active_for(local.session_id()).is_some()
    }

    /// Closes the sessions that were idle for longer than the limit at `now` and have no queued or running job; returns
    /// their ids.
    pub fn evict_idle_at(&self, now: Instant) -> Vec<String> {
        let ttl = self.limits.idle_ttl;
        let mut g = self.lock();
        let mut out = vec![];
        let mut i = 0;
        while i < g.sessions.len() {
            let e = &g.sessions[i];
            if now.saturating_duration_since(e.last_used) > ttl && !Self::busy(&e.local) {
                let e = g.sessions.remove(i);
                let why = format!("it was idle for more than {} and was closed", idle_text(ttl));
                g.gone.push((e.id.clone(), why));
                out.push(e.id);
            } else {
                i += 1;
            }
        }
        let extra = g.gone.len().saturating_sub(GONE_KEPT);
        g.gone.drain(..extra);
        out
    }

    fn describe_open(g: &Inner) -> String {
        if g.sessions.is_empty() {
            return "no session is open".to_string();
        }
        let list: Vec<String> = g
            .sessions
            .iter()
            .map(|e| if e.name.is_empty() { e.id.clone() } else { format!("{} ({})", e.id, e.name) })
            .collect();
        format!("open sessions: {}", list.join(", "))
    }

    /// Opens a session; `name` (optional, unique) can be used in place of the id. Fails at the limits, naming the open
    /// sessions with their sizes.
    pub fn open(&self, name: Option<&str>, source: SessionSource) -> Result<(String, Local), String> {
        self.open_at(name, source, Instant::now())
    }

    /// [`Hub::open`] at a given time (for idle eviction in tests).
    pub fn open_at(&self, name: Option<&str>, source: SessionSource, now: Instant) -> Result<(String, Local), String> {
        self.evict_idle_at(now);
        let name = name.map(str::trim).filter(|n| !n.is_empty()).unwrap_or("");
        let (project, path) = match source {
            SessionSource::Empty => (None, None),
            SessionSource::Project(p, path) => (Some(*p), path),
        };
        let new_bytes = project.as_ref().map_or(0, |p| serde_json::to_vec(p).map_or(0, |v| v.len()) as u64);
        let mut g = self.lock();
        if g.sessions.len() >= self.limits.max_sessions {
            return Err(format!(
                "too many sessions ({} open, limit {}): {}; close_session one of these",
                g.sessions.len(),
                self.limits.max_sessions,
                Self::sizes(&g)
            ));
        }
        let total: u64 = g.sessions.iter().map(|e| e.local.footprint().bytes()).sum::<u64>() + new_bytes;
        if total > self.limits.max_bytes {
            return Err(format!(
                "the sessions would hold {} (limit {}): {}; close_session one of these",
                mb(total),
                mb(self.limits.max_bytes),
                Self::sizes(&g)
            ));
        }
        if !name.is_empty() && g.sessions.iter().any(|e| e.name == name) {
            return Err(format!("a session named '{name}' is already open; give another name or use that session"));
        }
        g.counter += 1;
        let mut id = new_id(g.counter);
        while g.sessions.iter().any(|e| e.id == id) {
            g.counter += 1;
            id = new_id(g.counter);
        }
        let local = Local::named(&id);
        if let Some(p) = project {
            local.fill(p, path, vec![], None, None);
        }
        g.sessions.push(Entry { id: id.clone(), name: name.to_string(), local: local.clone(), last_used: now });
        Ok((id, local))
    }

    fn sizes(g: &Inner) -> String {
        if g.sessions.is_empty() {
            return "none open".to_string();
        }
        g.sessions.iter().map(|e| format!("{} {}", e.id, mb(e.local.footprint().bytes()))).collect::<Vec<_>>().join(", ")
    }

    /// The session an id or a name refers to; the call counts as use (idle time restarts).
    pub fn get(&self, key: &str) -> Result<Local, String> {
        self.get_at(key, Instant::now())
    }

    pub fn get_at(&self, key: &str, now: Instant) -> Result<Local, String> {
        self.evict_idle_at(now);
        let key = key.trim();
        let mut g = self.lock();
        if let Some(e) = g.sessions.iter_mut().find(|e| e.id == key || (!e.name.is_empty() && e.name == key)) {
            e.last_used = now;
            return Ok(e.local.clone());
        }
        if let Some((_, why)) = g.gone.iter().find(|(id, _)| id == key) {
            return Err(format!(
                "session {key} is not open ({why}; its model was not saved). list_sessions shows the open ones; open_session starts a new one."
            ));
        }
        Err(format!("unknown session '{key}'; {}; open_session starts a new one", Self::describe_open(&g)))
    }

    /// `id` or `id (name)` of the session a key refers to.
    pub fn label_of(&self, key: &str) -> Option<String> {
        let key = key.trim();
        let g = self.lock();
        g.sessions
            .iter()
            .find(|e| e.id == key || (!e.name.is_empty() && e.name == key))
            .map(|e| if e.name.is_empty() { e.id.clone() } else { format!("{} ({})", e.id, e.name) })
    }

    /// Closes a session and frees its model, results, PCB board and stored reduced-order models. The queued and running
    /// jobs of the session are cancelled first and given [`CLOSE_GRACE`] to stop; the reply lists them. A job that has not
    /// stopped by then keeps its own handle on the session state (it is freed when the job ends, and nothing else can
    /// reach it), so the close does not wait longer; its record stays in the job table.
    pub fn close(&self, key: &str) -> Result<String, String> {
        self.close_with_grace(key, CLOSE_GRACE)
    }

    /// [`Hub::close`] with the wait for the cancelled jobs set to `grace`.
    pub fn close_with_grace(&self, key: &str, grace: Duration) -> Result<String, String> {
        let key = key.trim();
        // find the session, then let go of the lock: waiting for jobs must not block the other sessions
        let (id, owner) = {
            let g = self.lock();
            let Some(e) = g.sessions.iter().find(|e| e.id == key || (!e.name.is_empty() && e.name == key)) else {
                let known = g.gone.iter().any(|(id, _)| id == key);
                return Err(if known {
                    format!("session {key} is already closed")
                } else {
                    format!("unknown session '{key}'; {}", Self::describe_open(&g))
                });
            };
            (e.id.clone(), e.local.session_id())
        };
        let table = job::global();
        let cancelled = table.cancel_owner(owner);
        let settled = cancelled.is_empty() || table.wait_owner_idle(owner, grace);
        let mut g = self.lock();
        let Some(i) = g.sessions.iter().position(|e| e.id == id) else {
            return Err(format!("session {id} is already closed"));
        };
        let e = g.sessions.remove(i);
        g.gone.push((e.id.clone(), "it was closed".to_string()));
        let extra = g.gone.len().saturating_sub(GONE_KEPT);
        g.gone.drain(..extra);
        drop(g);
        let mut msg = format!("session {} closed (model, results, PCB board and ROMs freed)", e.id);
        if !cancelled.is_empty() {
            let list: Vec<String> = cancelled.iter().map(|(j, t)| format!("{j} ({t})")).collect();
            msg += &format!("; cancelled job{} {}", if list.len() == 1 { "" } else { "s" }, list.join(", "));
        }
        if !settled {
            let late: Vec<String> = table.unfinished_for(owner).into_iter().map(|(j, _)| j).collect();
            if !late.is_empty() {
                msg += &format!(
                    "; {} did not stop within {} s and will end on its own (job_status shows it; the result stays readable with job_result)",
                    late.join(", "),
                    grace.as_secs_f64().max(0.1)
                );
            }
        }
        Ok(msg)
    }

    /// A table of the open sessions: id, name, model, components, cases with results, size, idle time, active jobs.
    pub fn list(&self) -> String {
        self.list_at(Instant::now())
    }

    pub fn list_at(&self, now: Instant) -> String {
        self.evict_idle_at(now);
        let g = self.lock();
        if g.sessions.is_empty() {
            return "no named sessions are open (the default session is the model the other tools work on); open_session starts one".to_string();
        }
        let mut s = String::from("session   name        model                 components  results  size       idle     jobs\n");
        let mut total = 0u64;
        for e in &g.sessions {
            let f: Footprint = e.local.footprint();
            total += f.bytes();
            let jobs = job::global().active_for(e.local.session_id());
            s += &format!(
                "{:<9} {:<11} {:<21} {:<11} {:<8} {:<10} {:<8} {}\n",
                e.id,
                if e.name.is_empty() { "-" } else { &e.name },
                f.model,
                f.components,
                f.cases_with_results,
                mb(f.bytes()),
                idle_text(now.saturating_duration_since(e.last_used)),
                jobs.map_or("-".to_string(), |(id, tool, _)| format!("{id} {tool}")),
            );
        }
        s += &format!(
            "{} of {} sessions, {} of {}; idle sessions are closed after {}",
            g.sessions.len(),
            self.limits.max_sessions,
            mb(total),
            mb(self.limits.max_bytes),
            idle_text(self.limits.idle_ttl)
        );
        s
    }
}
