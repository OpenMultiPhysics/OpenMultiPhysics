//! AI assistant support: a tool layer that operates on a [`crate::model::Project`], an MCP server
//! (`omp-mcp`) and the in-app assistant's language-model client.
//!
//! * [`tools`] — the tools and their JSON schemas, generic over the component library
//! * [`server`] — MCP over stdio (JSON-RPC 2.0)
//! * [`bridge`] — the localhost endpoint of a running app, and the MCP server's way to use it
//! * [`llm`] — Anthropic / OpenAI-compatible tool-use loop
//! * [`acp`] — Agent Client Protocol client: Claude Code, Codex, Gemini CLI … on the user's own login
//! * [`config`] — assistant settings in the user's config folder
//! * [`setup`] — setup instructions (assistant window, README)

pub mod acp;
pub mod bridge;
pub mod config;
pub mod llm;
mod params;
pub mod prompt;
pub mod server;
pub mod setup;
mod summary;
pub mod tools;
