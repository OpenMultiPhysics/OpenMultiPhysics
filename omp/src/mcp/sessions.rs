//! `open_session`, `list_sessions`, `close_session`: named model sessions of the server process. A session is an
//! in-memory model of its own (results, optimization results, PCB board, reduced-order models); any other tool works on it
//! when called with the reserved argument `session` (the id this tool returns, or its name). Calls without it work on the
//! default session, as before.

use super::tools::{Access, Effect, ToolEntry, call_tool};
use crate::model::Project;
use omp_core::ops::args::{b_arg, s_arg};
use omp_core::ops::session::{Hub, SessionSource};
use serde_json::{Value as Json, json};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

fn hub_of(acc: &dyn Access) -> Result<Arc<Hub>, String> {
    acc.hub().ok_or_else(|| {
        "named sessions live in the omp-mcp server process; this connection is the app's own model (use omp-mcp, which can also start from a copy of the app's model with open_session {fork_default: true})".to_string()
    })
}

/// The model `fork_default` copies: the model of `acc`, whatever the session behind it is.
fn copy_of_default(acc: &dyn Access) -> Result<(Project, Option<std::path::PathBuf>), String> {
    let slot: Arc<Mutex<Option<(Project, Option<std::path::PathBuf>)>>> = Arc::default();
    let out = slot.clone();
    acc.edit(
        "open_session fork",
        Box::new(move |c| {
            *out.lock().unwrap_or_else(|e| e.into_inner()) = Some((c.project.clone(), c.path.clone()));
            Ok(Json::Null)
        }),
    )?;
    let copy = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    copy.ok_or_else(|| "the default model could not be copied".to_string())
}

/// Opens a session. `forked` is the model to copy when the caller has fetched it elsewhere (the app's open model, read
/// over the app endpoint); without it `fork_default` copies the model of `acc`.
pub fn open_session_with(
    acc: &dyn Access,
    a: &Json,
    forked: Option<(Project, Option<std::path::PathBuf>)>,
) -> Result<String, String> {
    let hub = hub_of(acc)?;
    let name = s_arg(a, "name");
    let example = s_arg(a, "example").map(str::trim).filter(|s| !s.is_empty());
    let path = s_arg(a, "path").map(str::trim).filter(|s| !s.is_empty());
    let fork = b_arg(a, "fork_default")?.unwrap_or(false);
    if [example.is_some(), path.is_some(), fork].iter().filter(|x| **x).count() > 1 {
        return Err("give at most one of 'example', 'path' and 'fork_default' (none: an empty model)".to_string());
    }
    let (source, what) = if fork {
        let (p, path) = match forked {
            Some(f) => f,
            None => copy_of_default(acc)?,
        };
        (SessionSource::Project(Box::new(p), path), "forked from the default model".to_string())
    } else {
        (SessionSource::Empty, String::new())
    };
    let (id, local) = hub.open(name, source)?;
    let what = if let Some(ex) = example {
        let r = call_tool(&local, "load_example", &json!({"name": ex}), &Arc::new(AtomicBool::new(false)));
        match r {
            Ok(_) => format!("example {ex}"),
            Err(e) => {
                let _ = hub.close(&id);
                return Err(format!("the session was not opened: {e}"));
            }
        }
    } else if let Some(p) = path {
        let r = call_tool(&local, "open_model", &json!({"path": p}), &Arc::new(AtomicBool::new(false)));
        match r {
            Ok(_) => format!("model {p}"),
            Err(e) => {
                let _ = hub.close(&id);
                return Err(format!("the session was not opened: {e}"));
            }
        }
    } else if what.is_empty() {
        "empty model".to_string()
    } else {
        what
    };
    let named = name.map(str::trim).filter(|n| !n.is_empty()).map(|n| format!(" '{n}'")).unwrap_or_default();
    Ok(format!(
        "session {id}{named} opened ({what}); pass \"session\": \"{id}\" to any tool to work on it (calls without 'session' work on the default model); list_sessions shows the open sessions, close_session frees one"
    ))
}

fn open_session(acc: &dyn Access, a: &Json) -> Result<String, String> {
    open_session_with(acc, a, None)
}

fn list_sessions(acc: &dyn Access, _a: &Json) -> Result<String, String> {
    Ok(hub_of(acc)?.list())
}

fn close_session(acc: &dyn Access, a: &Json) -> Result<String, String> {
    let key = s_arg(a, "session").ok_or("give the session id ('session', as in s_k3f9qa)")?;
    hub_of(acc)?.close(key)
}

pub(super) fn entries() -> Vec<ToolEntry> {
    vec![
        // `Files`, not `Edits`: opening or closing a session does not edit the default model, and a busy default model
        // (a running job) does not block it
        ToolEntry::direct_access(
            "open_session",
            Effect::Files,
            "Opens a named model session in this server: an empty model of its own (or a copy of an example, a model file, or the default model with fork_default) with its own results, optimization results, PCB board and reduced-order models, so several agents or studies can work in parallel without touching each other or the open document. Returns its id; pass it as the 'session' argument to any other tool to work on that session (calls without 'session' keep working on the default model). A forked session is a copy: later edits do not flow either way. Sessions are closed with close_session, or when idle for 2 h; the limits are 8 sessions and 2 GB.",
            crate::mcp_tool_args! {
                name: string => "optional short name, usable instead of the id (unique)",
                example: string => "start from this example (as load_example)",
                path: string => "start from this model file (as open_model)",
                fork_default: boolean => "start from a copy of the default model (the app's open model when connected to the app); no merge back: save_model from the session and open_model on the default to apply the result",
            },
            open_session,
        ),
        ToolEntry::direct_access(
            "list_sessions",
            Effect::ReadOnly,
            "The open model sessions: id, name, model, components, cases with results, size, idle time and the active job. The default session is not listed.",
            crate::mcp_tool_args! {},
            list_sessions,
        ),
        ToolEntry::direct_access(
            "close_session",
            Effect::Files,
            "Closes a model session and frees its model, results, PCB board and reduced-order models. The queued and running jobs of the session are cancelled first (waiting up to 5 s for them to stop) and the reply lists them; a job that has not stopped by then keeps running on its own and its record stays readable with job_status / job_result. The default session cannot be closed.",
            crate::mcp_tool_args! {
                req session: string => "session id (s_...) or name",
            },
            close_session,
        ),
    ]
}
