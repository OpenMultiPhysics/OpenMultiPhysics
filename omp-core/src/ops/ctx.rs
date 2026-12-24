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
}

/// An in-memory model session (the headless MCP server).
pub struct Local(std::sync::Arc<Mutex<LocalState>>);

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
    pub fn new() -> Self {
        Local(std::sync::Arc::new(Mutex::new(LocalState {
            project: Project::default(),
            path: None,
            results: vec![],
            results_name: String::new(),
            opt_result: None,
            mc_result: None,
            surrogates: std::collections::BTreeMap::new(),
            design_log: vec![],
        })))
    }
}

impl Default for Local {
    fn default() -> Self {
        Self::new()
    }
}

impl Access for Local {
    fn edit(&self, _label: &str, f: EditFn) -> Result<Json, String> {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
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
        f(&mut c)
    }

    fn handle(&self) -> Option<std::sync::Arc<dyn Access>> {
        Some(std::sync::Arc::new(Local(self.0.clone())))
    }

    fn session_id(&self) -> usize {
        std::sync::Arc::as_ptr(&self.0) as usize
    }
}

impl Local {
    /// A session that starts with this model (and its stored results), as when a file is opened.
    pub fn with_state(
        project: Project,
        path: Option<PathBuf>,
        results: Vec<CaseResult>,
        opt_result: Option<crate::opt::OptimizationResult>,
        mc_result: Option<crate::opt::MonteCarloResult>,
    ) -> Self {
        let l = Local::new();
        {
            let mut g = l.0.lock().unwrap_or_else(|e| e.into_inner());
            g.project = project;
            g.path = path;
            g.results = results;
            g.opt_result = opt_result;
            g.mc_result = mc_result;
        }
        l
    }

    /// Takes the model, its path, results and the optimization / Monte Carlo results back out of the session
    /// (what a command-line front end writes to a file after the operations ran).
    pub fn into_parts(
        self,
    ) -> (Project, Option<PathBuf>, Vec<CaseResult>, Option<crate::opt::OptimizationResult>, Option<crate::opt::MonteCarloResult>)
    {
        // other handles (a background job) may still hold the state, so the parts are taken out under the lock
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut g.project),
            g.path.take(),
            std::mem::take(&mut g.results),
            g.opt_result.take(),
            g.mc_result.take(),
        )
    }
}
