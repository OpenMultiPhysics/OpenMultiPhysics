//! The operation table: one definition per operation (name, schema, effect, handler, command-line metadata) that
//! the MCP tool list, the command line, pyomp and the docs are generated from.

use super::args::{self, Envelope};
use super::ctx::{Access, Ctx};
use super::effect::Effect;
use crate::model::Project;
use serde_json::{Value as Json, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// Longest text handed back to a model (characters); command-line output is not clipped.
pub const MAX_OUT: usize = 14_000;

/// Which front end asked: decides the clipping of the result text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Frontend {
    Mcp,
    Cli,
    Py,
    App,
}

/// What the front end has to load before it calls an operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Needs {
    /// nothing: the operation works on its arguments (or on an empty model)
    None,
    /// a model
    Model,
    /// a model and its results (a command line runs the study when there are none, unless told not to)
    ModelAndResults,
}

/// How an operation is reached from the command line besides `omp-cli call <name>`.
#[derive(Clone, Copy, Debug)]
pub struct CliMeta {
    /// named subcommands that map onto the operation
    pub aliases: &'static [CliAlias],
    /// one-line usage for listings of operations
    pub synopsis: &'static str,
    pub examples: &'static [&'static str],
    /// the exit status of a finished call, from its arguments and its text: a report that is complete but states that a
    /// check was not met (`Some(kind)`), or `None` for success
    pub status: Option<fn(&Json, &str) -> Option<ErrKind>>,
}

/// A named subcommand of the command line that is generated from an operation.
#[derive(Clone, Copy, Debug)]
pub struct CliAlias {
    /// the subcommand, e.g. `export`
    pub command: &'static str,
    /// argument names that the positional words fill in order; `model` names the model to load, `results` a results file
    pub positionals: &'static [&'static str],
    /// flag spellings that differ from the property name (`--output` -> `path`); other flags are the property name with
    /// `-` for `_`. `model` as target names the model to load.
    pub flag_map: &'static [(&'static str, &'static str)],
    /// arguments the alias always sets
    pub fixed: &'static [(&'static str, &'static str)],
    /// one-line purpose for the top-level help
    pub purpose: &'static str,
}

/// What a tool needs while it runs: the cancel flag and, for the front ends that want it, progress and a deadline.
pub struct RunCtl {
    pub cancel: Arc<AtomicBool>,
    /// overall fraction 0..1 and a short message
    pub progress: Option<Arc<dyn Fn(f32, &str) + Send + Sync>>,
    pub deadline: Option<Instant>,
}

impl RunCtl {
    pub fn new(cancel: Arc<AtomicBool>) -> Self {
        RunCtl { cancel, progress: None, deadline: None }
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn report(&self, frac: f32, message: &str) {
        if let Some(p) = &self.progress {
            p(frac, message);
        }
    }
}

impl From<&Arc<AtomicBool>> for RunCtl {
    fn from(c: &Arc<AtomicBool>) -> Self {
        RunCtl::new(c.clone())
    }
}

/// Why a call failed, for the exit code of the command line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ErrKind {
    /// unknown operation, missing or unknown argument, wrong type
    Usage,
    /// a file or folder was not found
    NotFound,
    /// the model has errors that block the run
    ModelInvalid,
    /// the operation failed: a rule of the model or the solver says what to do
    Failed,
    /// a file could not be read or written
    Io,
    Cancelled,
    TimedOut,
}

impl ErrKind {
    /// 0 is success and has no kind. 1 failed, 2 usage, 3 not found / I/O, 4 model invalid, 124 time-out, 130 cancelled.
    pub fn exit_code(self) -> i32 {
        match self {
            ErrKind::Failed => 1,
            ErrKind::Usage => 2,
            ErrKind::NotFound | ErrKind::Io => 3,
            ErrKind::ModelInvalid => 4,
            ErrKind::TimedOut => 124,
            ErrKind::Cancelled => 130,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OpError {
    pub kind: ErrKind,
    pub message: String,
}

impl OpError {
    pub fn new(kind: ErrKind, message: impl Into<String>) -> Self {
        OpError { kind, message: message.into() }
    }

    pub fn usage(message: impl Into<String>) -> Self {
        OpError::new(ErrKind::Usage, message)
    }

    /// Classifies the text a handler returned. Handlers return plain strings; the few failures that have their own exit
    /// code are recognized here, in one place.
    pub fn classify(message: String) -> Self {
        let m = message.to_ascii_lowercase();
        let kind = if m == "cancelled" || m.starts_with("cancelled:") {
            ErrKind::Cancelled
        } else if m.starts_with("cannot run:") && m.contains("model error") {
            ErrKind::ModelInvalid
        } else if m.contains("time limit") && m.starts_with("stopped") {
            ErrKind::TimedOut
        } else if ((m.starts_with("folder ") || m.starts_with("file ")) && m.contains("does not exist"))
            || m.contains("no such file")
            || (m.contains("omp-fmu") && m.contains("was not found"))
            || (m.contains("library") && m.contains("does not exist"))
            || (m.starts_with("cannot load") && m.contains("not a model file or an example"))
        {
            ErrKind::NotFound
        } else if m.starts_with("cannot write")
            || m.starts_with("cannot read")
            || m.starts_with("cannot create") || m.contains("(os error") {
            ErrKind::Io
        } else {
            ErrKind::Failed
        };
        OpError { kind, message }
    }
}

impl From<String> for OpError {
    fn from(message: String) -> Self {
        OpError::classify(message)
    }
}

impl std::fmt::Display for OpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// What an operation does, for approval hints (MCP annotations).
pub struct ToolDef {
    pub name: &'static str,
    pub effect: Effect,
    pub description: &'static str,
    pub schema: Json,
}

impl ToolDef {
    /// MCP `tools/list` entry.
    pub fn mcp(&self) -> Json {
        let ro = self.effect == Effect::ReadOnly;
        json!({
            "name": self.name,
            "title": self.name.replace('_', " "),
            "description": self.description,
            "inputSchema": self.schema,
            "annotations": {"readOnlyHint": ro, "destructiveHint": matches!(self.effect, Effect::Replaces | Effect::Files), "idempotentHint": ro, "openWorldHint": false},
        })
    }
}

/// How an operation executes.
#[derive(Clone, Copy)]
pub enum Handler {
    /// Runs inside `acc.edit(...)` with mutable [`Ctx`].
    EditCtx(fn(&mut Ctx<'_>, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with shared [`Ctx`].
    ReadCtx(fn(&Ctx<'_>, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with mutable [`Project`].
    EditProject(fn(&mut Project, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with shared [`Project`].
    ReadProject(fn(&Project, &Json) -> Result<String, String>),
    /// Runs inside `acc.edit(...)` with arguments only.
    EditArgs(fn(&Json) -> Result<String, String>),
    /// Runs directly outside `acc.edit(...)` with [`Access`], arguments, and cancellation flag.
    Direct(fn(&dyn Access, &Json, &Arc<AtomicBool>) -> Result<String, String>),
    /// Runs directly outside `acc.edit(...)` with [`Access`], arguments and a [`RunCtl`] (cancel, progress, deadline).
    DirectCtl(fn(&dyn Access, &Json, &RunCtl) -> Result<String, String>),
    /// Runs directly outside `acc.edit(...)` with [`Access`] and arguments.
    DirectAccess(fn(&dyn Access, &Json) -> Result<String, String>),
    /// Runs directly outside `acc.edit(...)` with arguments only.
    DirectArgs(fn(&Json) -> Result<String, String>),
}

impl Handler {
    pub fn is_direct(self) -> bool {
        matches!(self, Self::Direct(_) | Self::DirectCtl(_) | Self::DirectAccess(_) | Self::DirectArgs(_))
    }

    /// Like [`Handler::invoke`] with a given run control (its cancel flag and progress report reach the handler).
    pub fn invoke_ctl(
        self,
        acc: &dyn Access,
        name: &str,
        args: &Json,
        effect: Effect,
        ctl: &RunCtl,
    ) -> Result<String, String> {
        match self {
            Self::DirectCtl(f) => f(acc, args, ctl),
            other => other.invoke(acc, name, args, effect, &ctl.cancel),
        }
    }

    pub fn invoke(
        self,
        acc: &dyn Access,
        name: &str,
        args: &Json,
        effect: Effect,
        cancel: &Arc<AtomicBool>,
    ) -> Result<String, String> {
        match self {
            Self::Direct(f) => f(acc, args, cancel),
            Self::DirectCtl(f) => f(acc, args, &RunCtl::new(cancel.clone())),
            Self::DirectAccess(f) => f(acc, args),
            Self::DirectArgs(f) => f(args),
            Self::EditCtx(_) | Self::ReadCtx(_) | Self::EditProject(_) | Self::ReadProject(_) | Self::EditArgs(_) => {
                let a = args.clone();
                acc.edit(name, Box::new(move |c| self.invoke_edit(c, &a, effect).map(Json::String)))
                    .map(|j| j.as_str().unwrap_or("").to_string())
            }
        }
    }

    pub fn invoke_edit(self, c: &mut Ctx<'_>, a: &Json, effect: Effect) -> Result<String, String> {
        let r = match self {
            Self::EditCtx(f) => f(c, a),
            Self::ReadCtx(f) => f(c, a),
            Self::EditProject(f) => f(c.project, a),
            Self::ReadProject(f) => f(c.project, a),
            Self::EditArgs(f) => f(a),
            Self::Direct(_) | Self::DirectCtl(_) | Self::DirectAccess(_) | Self::DirectArgs(_) => {
                unreachable!("direct tool dispatched through invoke_edit")
            }
        }?;
        if effect != Effect::ReadOnly {
            c.touched = true;
        }
        Ok(r)
    }
}

/// Declarative registration binding an operation's schema and metadata to its execution handler.
pub struct OpEntry {
    pub def: ToolDef,
    pub handler: Handler,
    /// Record a run link (and post-run snapshot) when an agent trace is active.
    pub trace_run: bool,
    /// Capture a model snapshot in an active agent trace even when `def.effect` is `Files` / `ReadOnly`.
    pub trace_snapshot: bool,
    pub needs: Needs,
    /// what the operation needs for these arguments (`None`: `needs`)
    pub needs_for: Option<fn(&Json) -> Needs>,
    pub cli: Option<&'static CliMeta>,
    /// reachable only from the command line (`omp-cli call`, aliases): not an MCP tool
    pub cli_only: bool,
    /// callable by name (and through `omp_call`) but not on the MCP tool list
    pub unlisted: bool,
}

type Schema = Json;

impl OpEntry {
    fn new(name: &'static str, effect: Effect, description: &'static str, schema: Schema, handler: Handler) -> Self {
        Self {
            def: ToolDef { name, effect, description, schema },
            handler,
            trace_run: false,
            trace_snapshot: false,
            needs: Needs::None,
            needs_for: None,
            cli: None,
            cli_only: false,
            unlisted: false,
        }
    }

    pub fn edit_ctx(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&mut Ctx<'_>, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::EditCtx(handler))
    }

    pub fn read_ctx(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Ctx<'_>, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::ReadCtx(handler))
    }

    pub fn edit_project(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&mut Project, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::EditProject(handler))
    }

    pub fn read_project(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Project, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::ReadProject(handler))
    }

    pub fn edit_args(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::EditArgs(handler))
    }

    pub fn direct(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&dyn Access, &Json, &Arc<AtomicBool>) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::Direct(handler))
    }

    pub fn direct_ctl(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&dyn Access, &Json, &RunCtl) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::DirectCtl(handler))
    }

    pub fn direct_access(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&dyn Access, &Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::DirectAccess(handler))
    }

    pub fn direct_args(
        name: &'static str,
        effect: Effect,
        description: &'static str,
        schema: Json,
        handler: fn(&Json) -> Result<String, String>,
    ) -> Self {
        Self::new(name, effect, description, schema, Handler::DirectArgs(handler))
    }

    pub fn with_trace_run(mut self) -> Self {
        self.trace_run = true;
        self
    }

    pub fn with_trace_snapshot(mut self) -> Self {
        self.trace_snapshot = true;
        self
    }

    /// Keeps the operation off the MCP tool list while it stays callable by name through MCP (and `omp_call`). Register
    /// such operations after every listed tool and before the command-line-only ones.
    pub fn unlisted(mut self) -> Self {
        self.unlisted = true;
        self
    }

    /// Keeps the operation off the MCP tool list: it exists for the command line only. Register such operations after
    /// all MCP tools.
    pub fn command_line_only(mut self) -> Self {
        self.cli_only = true;
        self
    }

    /// What a command line has to load before the call, and how the operation is reached from it.
    pub fn with_cli(mut self, needs: Needs, needs_for: Option<fn(&Json) -> Needs>, cli: &'static CliMeta) -> Self {
        self.needs = needs;
        self.needs_for = needs_for;
        self.cli = Some(cli);
        self
    }
}

/// Dispatch data of one operation (everything but the definition).
#[derive(Clone, Copy)]
pub struct OpMeta {
    pub handler: Handler,
    pub trace_run: bool,
    pub trace_snapshot: bool,
    pub needs: Needs,
    pub needs_for: Option<fn(&Json) -> Needs>,
    pub cli: Option<&'static CliMeta>,
    pub cli_only: bool,
    pub unlisted: bool,
}

impl OpMeta {
    /// What the front end must load for a call with these arguments.
    pub fn needs_of(&self, args: &Json) -> Needs {
        self.needs_for.map(|f| f(args)).unwrap_or(self.needs)
    }
}

/// A call after name resolution and argument repair: ready to run.
pub struct Prepared {
    pub idx: usize,
    pub args: Json,
    pub envelope: Envelope,
}

/// The ordered table of operations.
pub struct Registry {
    defs: Vec<ToolDef>,
    meta: Vec<OpMeta>,
    by_name: HashMap<&'static str, usize>,
    by_command: HashMap<&'static str, (usize, usize)>,
    /// the first `mcp_count` operations are the listed MCP tools; the unlisted ones follow (`callable_count` counts both),
    /// then the command-line-only ones
    mcp_count: usize,
    callable_count: usize,
}

impl Registry {
    /// Builds the table from the entries of several modules. Panics on a duplicate operation name or a duplicate
    /// command-line alias (a programming error, found by the first test that builds the table).
    pub fn build(modules: &[fn() -> Vec<OpEntry>]) -> Registry {
        let mut defs = Vec::new();
        let mut meta = Vec::new();
        let mut by_name = HashMap::new();
        let mut by_command = HashMap::new();
        let mut mcp_count = 0;
        let mut callable_count = 0;
        for module in modules {
            for entry in module() {
                let idx = defs.len();
                let prev = by_name.insert(entry.def.name, idx);
                assert!(prev.is_none(), "duplicate MCP tool registration '{}'", entry.def.name);
                if entry.cli_only {
                    assert!(entry.cli.is_some(), "command-line-only operation '{}' needs command-line metadata", entry.def.name);
                } else if entry.unlisted {
                    assert!(callable_count == idx, "unlisted operation '{}' is registered after a command-line-only operation", entry.def.name);
                    callable_count += 1;
                } else {
                    assert!(
                        mcp_count == idx,
                        "MCP tool '{}' is registered after an unlisted or command-line-only operation",
                        entry.def.name
                    );
                    mcp_count += 1;
                    callable_count += 1;
                }
                if let Some(cli) = entry.cli {
                    for (k, a) in cli.aliases.iter().enumerate() {
                        let prev = by_command.insert(a.command, (idx, k));
                        assert!(prev.is_none(), "duplicate command-line alias '{}'", a.command);
                    }
                }
                meta.push(OpMeta {
                    handler: entry.handler,
                    trace_run: entry.trace_run,
                    trace_snapshot: entry.trace_snapshot,
                    needs: entry.needs,
                    needs_for: entry.needs_for,
                    cli: entry.cli,
                    cli_only: entry.cli_only,
                    unlisted: entry.unlisted,
                });
                defs.push(entry.def);
            }
        }
        Registry { defs, meta, by_name, by_command, mcp_count, callable_count }
    }

    /// All operations, in registration order.
    pub fn defs(&self) -> &[ToolDef] {
        &self.defs
    }

    /// The MCP tools: every operation that is not command-line-only, in registration order.
    pub fn mcp_defs(&self) -> &[ToolDef] {
        &self.defs[..self.mcp_count]
    }

    /// The operations MCP can call by name: the listed tools and the unlisted ones.
    pub fn callable_defs(&self) -> &[ToolDef] {
        &self.defs[..self.callable_count]
    }

    pub fn meta(&self, idx: usize) -> &OpMeta {
        &self.meta[idx]
    }

    /// The operation of a name (a former name resolves to the current one).
    pub fn index(&self, name: &str) -> Option<usize> {
        self.by_name.get(args::canonical_tool_name(name)).copied()
    }

    pub fn def(&self, name: &str) -> Option<&ToolDef> {
        self.index(name).map(|i| &self.defs[i])
    }

    /// The operation and alias row of a command-line subcommand.
    pub fn alias(&self, command: &str) -> Option<(usize, &'static CliAlias)> {
        let (idx, k) = *self.by_command.get(command)?;
        self.meta[idx].cli.map(|c| (idx, &c.aliases[k]))
    }

    /// Every command-line alias with its operation, in registration order.
    pub fn aliases(&self) -> Vec<(&'static CliAlias, usize)> {
        let mut v = Vec::new();
        for (i, m) in self.meta.iter().enumerate() {
            if let Some(c) = m.cli {
                for a in c.aliases {
                    v.push((a, i));
                }
            }
        }
        v
    }

    /// Resolves the name, repairs the arguments (former names, JSON-in-strings), takes out the envelope keys and
    /// checks the rest against the schema.
    pub fn prepare(&self, raw_name: &str, args: &Json) -> Result<Prepared, OpError> {
        let Some(idx) = self.index(raw_name) else {
            return Err(OpError::usage(format!(
                "unknown tool '{raw_name}'; tools: {}",
                self.mcp_defs().iter().map(|d| d.name).collect::<Vec<_>>().join(", ")
            )));
        };
        let def = &self.defs[idx];
        let mut a = if args.is_null() { json!({}) } else { args.clone() };
        if let Json::String(s) = &a
            && let Some(obj) = args::parse_json_str(s, |v| v.is_object())
        {
            a = obj;
        }
        let mut a = args::former_names(def.name, &def.schema, a);
        args::coerce_args(&def.schema, &mut a);
        let mut a = args::former_names(def.name, &def.schema, a);
        let envelope = args::strip_envelope(&def.schema, &mut a);
        args::check_args(def.name, &def.schema, &a).map_err(OpError::usage)?;
        Ok(Prepared { idx, args: a, envelope })
    }

    /// The operations that accept `background: true`: every operation that runs a simulation or study (effect `Runs`) and
    /// can be stopped (a handler that takes the cancel flag). The one rule the refusal text and the tool descriptions follow.
    pub fn background_ops(&self) -> Vec<&'static str> {
        self.defs
            .iter()
            .zip(&self.meta)
            .filter(|(d, m)| {
                d.effect == Effect::Runs && !m.cli_only && matches!(m.handler, Handler::Direct(_) | Handler::DirectCtl(_))
            })
            .map(|(d, _)| d.name)
            .collect()
    }

    /// Why an operation cannot run as a background job, or `None` when it can.
    pub fn background_refusal(&self, idx: usize) -> Option<String> {
        let name = self.defs[idx].name;
        let ops = self.background_ops();
        if ops.contains(&name) {
            return None;
        }
        Some(format!(
            "'{name}' cannot run in the background (it is quick or cannot be stopped); background: true works for: {}",
            ops.join(", ")
        ))
    }

    /// Runs a prepared call.
    pub fn invoke(
        &self,
        idx: usize,
        acc: &dyn Access,
        args: &Json,
        cancel: &Arc<AtomicBool>,
    ) -> Result<String, String> {
        let def = &self.defs[idx];
        self.meta[idx].handler.invoke(acc, def.name, args, def.effect, cancel)
    }

    /// `prepare` + `invoke`, the result clipped for the front end (no agent trace: the MCP layer adds that).
    pub fn call(
        &self,
        acc: &dyn Access,
        name: &str,
        args: &Json,
        cancel: &Arc<AtomicBool>,
        fe: Frontend,
    ) -> Result<String, OpError> {
        let p = self.prepare(name, args)?;
        if fe != Frontend::Cli && self.meta[p.idx].cli_only {
            return Err(OpError::usage(format!(
                "'{}' is available on the command line only (omp-cli call {})",
                self.defs[p.idx].name, self.defs[p.idx].name
            )));
        }
        if fe == Frontend::Cli && p.envelope.background == Some(true) {
            return Err(OpError::usage(
                "'background' needs a running MCP server: a one-shot command cannot hold a job (leave it out)",
            ));
        }
        if p.envelope.session.is_some() || p.envelope.background == Some(true) {
            return Err(OpError::usage(
                "the arguments 'session' and 'background' are not available in this version; leave them out",
            ));
        }
        let r = self.invoke(p.idx, acc, &p.args, cancel).map_err(OpError::classify)?;
        Ok(if fe == Frontend::Cli { r } else { args::clip(&r, MAX_OUT) })
    }
}
