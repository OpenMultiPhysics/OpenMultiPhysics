//! AI assistant support: a tool layer that operates on a [`crate::model::Project`], an MCP server
//! (`omp-mcp`) and the in-app assistant's language-model client.
//!
//! * [`tools`] — the tools and their JSON schemas, generic over the component library
//! * [`server`] — MCP over stdio (JSON-RPC 2.0)
//! * [`bridge`] — the localhost endpoint of a running app, and the MCP server's way to use it
//! * [`llm`] — Anthropic / OpenAI-compatible tool-use loop
//! * [`acp`] — Agent Client Protocol client: Claude Code, Codex, Antigravity … on the user's own login
//! * [`attach`] — images and files attached to a chat message (scaled PNG / JPEG, PDF, text, models)
//! * [`config`] — assistant settings in the user's config folder
//! * [`setup`] — setup instructions (assistant window, README)
//! * [`trace`] — durable step-by-step agent traces (plans, decisions, problems, corrections, search)

pub mod acp;
pub mod attach;
pub mod bridge;
mod cad_report;
mod cad_tools;
pub mod channels;
pub mod checkpoint;
pub mod cli_call;
pub mod config;
mod daq;
mod environment;
mod post_report;
mod psycho;
mod usd;
mod geom_tools;
mod inverse;
pub mod llm;
mod mat_tools;
mod opt;
pub(crate) mod params;
pub mod pcb;
mod platform;
mod post_tools;
pub mod prompt;
mod render;
mod sessions;
pub mod schema_macro;
pub mod server;
pub mod setup;
pub mod spec;
mod sub;
mod summary;
pub mod tools;
pub mod topopt;
pub mod trace;
