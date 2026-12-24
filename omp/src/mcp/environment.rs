//! `environment`: what this machine and this build can do (compute devices, Cantera, render back ends, helpers,
//! versions), from the capabilities report that `omp-cli info --json` prints. The operation is callable by name (and
//! through `omp_call`) but is not on the tool list.

use super::tools::{Effect, ToolEntry};
use crate::capabilities::{Level, SUMMARY_SECTIONS, probe, probe_cached};
use omp_core::ops::args::{b_arg, s_arg};
use serde_json::Value as Json;

/// The capabilities report this operation answers from; `probe_helpers` starts the CFD helper to list its devices (the
/// report of the default level never spawns a process and is computed once per process).
fn report(probe_helpers: bool) -> std::borrow::Cow<'static, crate::capabilities::Capabilities> {
    if probe_helpers {
        std::borrow::Cow::Owned(probe(Level::ProbeHelpers))
    } else {
        std::borrow::Cow::Borrowed(probe_cached())
    }
}

/// Top-level keys and group ids of the report that belong to `section` (JSON output).
fn json_parts(section: &str) -> (&'static [&'static str], &'static [&'static str]) {
    match section {
        "host" => (&["host", "threads", "platform"], &[]),
        "gpu" => (&["gpu_adapters"], &["gpu_pde", "gpu_sph", "helpers"]),
        "chemistry" => (&[], &["cantera"]),
        "render" => (&["gpu_adapters"], &["gpu_render", "oidn", "ffmpeg"]),
        "helpers" => (&[], &["helpers"]),
        "versions" => (&[], &["chrono", "cantera", "occt", "ffmpeg", "sparse_real", "dense"]),
        _ => (&[], &[]),
    }
}

/// The JSON of the report, restricted to `section` (the schema is the one of `omp-cli info --json`).
fn json_text(caps: &crate::capabilities::Capabilities, section: Option<&str>) -> Result<String, String> {
    let mut v = caps.to_value(true);
    if let Some(sec) = section
        && let Some(obj) = v.as_object_mut()
    {
        let (keys, groups) = json_parts(sec);
        obj.retain(|k, _| matches!(k.as_str(), "schema" | "schema_version" | "generated" | "groups") || keys.contains(&k.as_str()));
        if let Some(g) = obj.get_mut("groups").and_then(Json::as_object_mut) {
            if sec == "missing" {
                for grp in g.values_mut() {
                    if let Some(es) = grp.get_mut("entries").and_then(Json::as_array_mut) {
                        es.retain(|e| e["available"] == Json::Bool(false));
                    }
                }
                g.retain(|_, grp| grp["entries"].as_array().is_some_and(|e| !e.is_empty()));
            } else {
                g.retain(|k, _| groups.contains(&k.as_str()));
            }
        }
    }
    if section.is_some() {
        return Ok(serde_json::to_string_pretty(&v).unwrap_or_default());
    }
    // the whole report: compact, and never cut in the middle by the reply limit, which would leave broken JSON
    let text = serde_json::to_string(&v).unwrap_or_default();
    if text.len() > super::tools::MAX_OUT {
        return Err(format!(
            "the whole report is {} characters, over the reply limit of {}; ask for one section ({}) or run omp-cli info --json",
            text.len(),
            super::tools::MAX_OUT,
            SUMMARY_SECTIONS.join(", ")
        ));
    }
    Ok(text)
}

fn environment(a: &Json) -> Result<String, String> {
    let section = s_arg(a, "section").map(str::trim).filter(|s| !s.is_empty());
    if let Some(s) = section
        && !SUMMARY_SECTIONS.contains(&s)
    {
        return Err(format!("unknown section '{s}'; sections: {}", SUMMARY_SECTIONS.join(", ")));
    }
    let caps = report(b_arg(a, "probe_helpers")?.unwrap_or(false));
    if b_arg(a, "json")?.unwrap_or(false) {
        return json_text(&caps, section);
    }
    caps.summary(section)
}

pub(super) fn entries() -> Vec<ToolEntry> {
    vec![
        ToolEntry::direct_args(
            "environment",
            Effect::ReadOnly,
            "What this machine and build can do, before a CFD, chemistry or rendering run is planned: platform and cores, compute devices (graphics adapters, CFD helper), Cantera yes/no with version, render back ends and denoiser, bundled helpers, library versions, and what is missing with what that disables. Same data as omp-cli info --json. Never starts a helper process unless probe_helpers is true. Not on the tool list: call it by name or through omp_call.",
            crate::mcp_tool_args! {
                section: enum ["host", "gpu", "chemistry", "render", "helpers", "versions", "missing"] => "one part only (default: a few lines for all of them)",
                json: boolean => "return the capabilities report as JSON (schema omp-capabilities-v1, as omp-cli info --json) instead of the text summary (default false)",
                probe_helpers: boolean => "start the CFD helper once to list its compute devices (CUDA / wgpu), as omp-cli info --probe-helpers (default false: no process is started)",
            },
            environment,
        )
        .unlisted(),
    ]
}
