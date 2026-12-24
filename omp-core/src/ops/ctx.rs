//! The live model an operation edits, and where it comes from.

use crate::model::Project;
use crate::run::CaseResult;
use serde_json::Value as Json;
use std::path::PathBuf;
use std::sync::Mutex;


/// The live model a tool edits. The flags tell a GUI what to refresh.
pub struct Ctx<'a> {
    pub project: &'a mut Project,
    pub path: &'a mut Option<PathBuf>,
    pub results: &'a mut Vec<CaseResult>,
    pub results_name: &'a mut String,
    pub opt_result: &'a mut Option<crate::opt::OptimizationResult>,
    pub mc_result: &'a mut Option<crate::opt::MonteCarloResult>,
    pub surrogates: &'a mut std::collections::BTreeMap<String, crate::opt::surrogate::SurrogateModel>,
    pub design_log: &'a mut Vec<crate::opt::DesignLogEntry>,
    /// the model was edited (re-validate, refresh the preview, record an undo step)
    pub touched: bool,
    /// another model was loaded in place of the current one
    pub replaced: bool,
    /// `results` changed
    pub results_changed: bool,
    /// `opt_result` or `mc_result` changed
    pub opt_mc_changed: bool,
    /// the model was written to `path` (it is no longer "unsaved")
    pub saved_now: bool,
    /// the call is one command run by a user on their own machine, not a tool call that reached the process through the
    /// MCP server or the app bridge; set by the command-line runner only, never by an argument of the call. Operations
    /// use it to keep file reads that a remote caller could abuse (texture files outside the model folder) for the
    /// callers that are not local users.
    pub local_user: bool,
    /// the per-session state of the front end (see [`Extensions`]); `None`: the one of the process
    pub ext: Option<std::sync::Arc<Extensions>>,
}

impl<'a> Ctx<'a> {
    pub fn new(
        project: &'a mut Project,
        path: &'a mut Option<PathBuf>,
        results: &'a mut Vec<CaseResult>,
        results_name: &'a mut String,
        opt_result: &'a mut Option<crate::opt::OptimizationResult>,
        mc_result: &'a mut Option<crate::opt::MonteCarloResult>,
        surrogates: &'a mut std::collections::BTreeMap<String, crate::opt::surrogate::SurrogateModel>,
        design_log: &'a mut Vec<crate::opt::DesignLogEntry>,
    ) -> Self {
        Ctx {
            project,
            path,
            results,
            results_name,
            opt_result,
            mc_result,
            surrogates,
            design_log,
            touched: false,
            replaced: false,
            results_changed: false,
            opt_mc_changed: false,
            saved_now: false,
            local_user: false,
            ext: None,
        }
    }
}

/// Work to do on the live model.
pub type EditFn = Box<dyn FnOnce(&mut Ctx<'_>) -> Result<Json, String> + Send>;

/// Where the live model is: runs an edit against it (and waits for it).
pub trait Access: Send + Sync {
    /// `label` names the tool call for logs.
    fn edit(&self, label: &str, f: EditFn) -> Result<Json, String>;

    /// An owned handle to the same session, for work that outlives the call (a background job). `None` when the
    /// session cannot be shared.
    fn handle(&self) -> Option<std::sync::Arc<dyn Access>> {
        None
    }

    /// Identifies the model session: handles of one session answer the same number, different sessions different ones
    /// (0 for a session that has no other: the model of the app). Jobs are tied to it.
    fn session_id(&self) -> usize {
        0
    }

    /// The per-session state of the front end; `None` for a session that shares the one of the process (the app).
    fn extensions(&self) -> Option<std::sync::Arc<Extensions>> {
        None
    }

    /// The named sessions this one can open (only the default session of a headless server has them).
    fn hub(&self) -> Option<std::sync::Arc<super::session::Hub>> {
        None
    }

    /// Name of the session for listings ("" for the default session).
    fn session_name(&self) -> String {
        String::new()
    }
}

/// Per-session state of the front end that the core does not know the type of (the PCB board, the stored reduced-order
/// models): one value per type, created on first use. Every session has its own, so two sessions never share them.
#[derive(Default)]
pub struct Extensions {
    map: Mutex<std::collections::HashMap<std::any::TypeId, std::sync::Arc<dyn std::any::Any + Send + Sync>>>,
}

impl Extensions {
    /// The value of type `T` of this session (created with `T::default()` the first time).
    pub fn get<T: Default + Send + Sync + 'static>(&self) -> std::sync::Arc<T> {
        let mut m = self.map.lock().unwrap_or_else(|e| e.into_inner());
        let any = m
            .entry(std::any::TypeId::of::<T>())
            .or_insert_with(|| std::sync::Arc::new(T::default()) as std::sync::Arc<dyn std::any::Any + Send + Sync>)
            .clone();
        any.downcast::<T>().unwrap_or_else(|_| unreachable!("the type id keys the value"))
    }
}

/// The extensions of the session behind `acc`; a session that has none of its own (the app's document) shares the ones of
/// the process, as before there were sessions.
pub fn extensions_of(acc: &dyn Access) -> std::sync::Arc<Extensions> {
    acc.extensions().unwrap_or_else(process_extensions)
}

fn process_extensions() -> std::sync::Arc<Extensions> {
    static P: std::sync::OnceLock<std::sync::Arc<Extensions>> = std::sync::OnceLock::new();
    P.get_or_init(Default::default).clone()
}

impl Ctx<'_> {
    /// The extensions of the session this edit runs in.
    pub fn extensions(&self) -> std::sync::Arc<Extensions> {
        self.ext.clone().unwrap_or_else(process_extensions)
    }
}

/// An in-memory model session (the headless MCP server). Clones share the model.
pub struct Local {
    state: std::sync::Arc<Mutex<LocalState>>,
    ext: std::sync::Arc<Extensions>,
    /// the session of one command run by a user on their own machine (see [`Ctx::local_user`])
    local_user: bool,
    /// the named sessions of the process; only the default session has it
    hub: Option<std::sync::Arc<super::session::Hub>>,
    /// the name shown in job lists ("" for the default session)
    label: std::sync::Arc<str>,
}

struct LocalState {
    project: Project,
    path: Option<PathBuf>,
    results: Vec<CaseResult>,
    results_name: String,
    opt_result: Option<crate::opt::OptimizationResult>,
    mc_result: Option<crate::opt::MonteCarloResult>,
    surrogates: std::collections::BTreeMap<String, crate::opt::surrogate::SurrogateModel>,
    design_log: Vec<crate::opt::DesignLogEntry>,
}

impl Local {
    /// The default session: an empty model, with a hub for named sessions of its own.
    pub fn new() -> Self {
        Self::build(Some(std::sync::Arc::new(super::session::Hub::new(super::session::Limits::from_env()))), "")
    }

    /// A default session whose hub has these limits.
    pub fn with_limits(limits: super::session::Limits) -> Self {
        Self::build(Some(std::sync::Arc::new(super::session::Hub::new(limits))), "")
    }

    /// A named session (no hub of its own: sessions are opened from the default one).
    pub fn named(label: &str) -> Self {
        Self::build(None, label)
    }

    fn build(hub: Option<std::sync::Arc<super::session::Hub>>, label: &str) -> Self {
        Local {
            state: std::sync::Arc::new(Mutex::new(LocalState {
                project: Project::default(),
                path: None,
                results: vec![],
                results_name: String::new(),
                opt_result: None,
                mc_result: None,
                surrogates: std::collections::BTreeMap::new(),
                design_log: vec![],
            })),
            ext: Default::default(),
            local_user: false,
            hub,
            label: label.into(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, LocalState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What the session holds, for limits and listings: the model name, its components, the cases with results and the
    /// bytes of the model (as saved) and of the result samples.
    pub fn footprint(&self) -> Footprint {
        let g = self.lock();
        let result_bytes: usize = g
            .results
            .iter()
            .map(|r| 8 * (r.time.len() + r.data.iter().map(Vec::len).sum::<usize>()))
            .sum();
        Footprint {
            model: g.project.name.clone(),
            components: g.project.components.len(),
            cases_with_results: g.results.len(),
            model_bytes: serde_json::to_vec(&g.project).map_or(0, |v| v.len()),
            result_bytes,
        }
    }

    /// A copy of the model and its path (what `open_session { fork_default }` starts from); results are not copied.
    pub fn snapshot_project(&self) -> (Project, Option<PathBuf>) {
        let g = self.lock();
        (g.project.clone(), g.path.clone())
    }
}

/// See [`Local::footprint`].
#[derive(Clone, Debug, Default)]
pub struct Footprint {
    pub model: String,
    pub components: usize,
    pub cases_with_results: usize,
    pub model_bytes: usize,
    pub result_bytes: usize,
}

impl Footprint {
    pub fn bytes(&self) -> u64 {
        (self.model_bytes + self.result_bytes) as u64
    }
}

impl Default for Local {
    fn default() -> Self {
        Self::new()
    }
}

impl Access for Local {
    fn edit(&self, _label: &str, f: EditFn) -> Result<Json, String> {
        let mut g = self.lock();
        let st = &mut *g;
        let mut c = Ctx::new(
            &mut st.project,
            &mut st.path,
            &mut st.results,
            &mut st.results_name,
            &mut st.opt_result,
            &mut st.mc_result,
            &mut st.surrogates,
            &mut st.design_log,
        );
        c.ext = Some(self.ext.clone());
        c.local_user = self.local_user;
        f(&mut c)
    }

    fn handle(&self) -> Option<std::sync::Arc<dyn Access>> {
        Some(std::sync::Arc::new(Local {
            state: self.state.clone(),
            ext: self.ext.clone(),
            local_user: self.local_user,
            hub: self.hub.clone(),
            label: self.label.clone(),
        }))
    }

    fn session_id(&self) -> usize {
        std::sync::Arc::as_ptr(&self.state) as usize
    }

    fn extensions(&self) -> Option<std::sync::Arc<Extensions>> {
        Some(self.ext.clone())
    }

    fn hub(&self) -> Option<std::sync::Arc<super::session::Hub>> {
        self.hub.clone()
    }

    fn session_name(&self) -> String {
        self.label.to_string()
    }
}

impl Clone for Local {
    fn clone(&self) -> Self {
        Local {
            state: self.state.clone(),
            ext: self.ext.clone(),
            local_user: self.local_user,
            hub: self.hub.clone(),
            label: self.label.clone(),
        }
    }
}

impl Local {
    /// Marks the session as the one of a command run by a user on their own machine (`omp-cli`): operations may then
    /// read files the user names that a tool call from a remote or agent caller may not (see [`Ctx::local_user`]).
    /// Sessions of the MCP server and of the app bridge never carry it.
    pub fn for_local_user(mut self) -> Self {
        self.local_user = true;
        self
    }

    /// A session that starts with this model (and its stored results), as when a file is opened.
    pub fn with_state(
        project: Project,
        path: Option<PathBuf>,
        results: Vec<CaseResult>,
        opt_result: Option<crate::opt::OptimizationResult>,
        mc_result: Option<crate::opt::MonteCarloResult>,
    ) -> Self {
        let l = Local::new();
        l.fill(project, path, results, opt_result, mc_result);
        l
    }

    /// Puts a model and its results into the session.
    pub fn fill(
        &self,
        project: Project,
        path: Option<PathBuf>,
        results: Vec<CaseResult>,
        opt_result: Option<crate::opt::OptimizationResult>,
        mc_result: Option<crate::opt::MonteCarloResult>,
    ) {
        let mut g = self.lock();
        g.project = project;
        g.path = path;
        g.results = results;
        g.opt_result = opt_result;
        g.mc_result = mc_result;
    }

    /// Takes the model, its path, results and the optimization / Monte Carlo results back out of the session
    /// (what a command-line front end writes to a file after the operations ran).
    pub fn into_parts(
        self,
    ) -> (Project, Option<PathBuf>, Vec<CaseResult>, Option<crate::opt::OptimizationResult>, Option<crate::opt::MonteCarloResult>)
    {
        // other handles (a background job) may still hold the state, so the parts are taken out under the lock
        let mut g = self.lock();
        (
            std::mem::take(&mut g.project),
            g.path.take(),
            std::mem::take(&mut g.results),
            g.opt_result.take(),
            g.mc_result.take(),
        )
    }
}
