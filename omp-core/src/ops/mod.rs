//! The operation table: one definition per operation (name, JSON schema, effect, handler, command-line metadata),
//! from which the MCP tool list, `omp-cli call`, the named command-line subcommands, their help, the pyomp stubs and
//! the documentation table are generated.
//!
//! * [`registry`]: [`Operation`](registry::OpEntry) types, the [`Registry`](registry::Registry), errors and exit codes
//! * [`ctx`]: the live model an operation edits ([`Ctx`], [`Access`], [`Local`])
//! * [`args`]: argument repair, schema checks and the typed readers handlers use
//! * [`schema`]: the schema builder and the `mcp_tool_args!` macro
//! * [`cli`]: command-line parsing against a schema, generated help and listings
//! * [`job`]: the table of background jobs and the tools `job_status`, `job_result`, `job_cancel`
//! * [`session`]: the named model sessions of a server process ([`session::Hub`])
//! * [`export`]: the export family (`export_results`, `export_fmu`)
//! * [`life`], [`plc`], [`pcb`]: the reliability, PLC and PCB reports of the command line
//! * [`study`]: the studies a model carries (DOE, optimization, Monte Carlo) as the command line runs them
//! * [`target`]: the loader of the models and examples those reports read

pub mod args;
pub mod cli;
pub mod ctx;
pub mod effect;
pub mod export;
pub mod job;
pub mod life;
pub mod pcb;
pub mod plc;
pub mod registry;
pub mod schema;
pub mod session;
pub mod study;
pub mod target;

pub use ctx::{Access, Ctx, EditFn, Extensions, Footprint, Local, extensions_of};
pub use effect::Effect;
pub use registry::{
    CliAlias, CliMeta, ErrKind, Frontend, Handler, MAX_OUT, Needs, OpEntry, OpError, OpMeta, Prepared, Registry, RunCtl,
    ToolDef,
};
pub use schema::ToolSchema;
