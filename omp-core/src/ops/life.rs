//! `reliability_report`: the life monitors of a model on its stored results, with an optional fatigue analysis of one
//! channel or of an FE stress-tensor history. Reached from the command line (`omp-cli reliability`, `omp-cli call
//! reliability_report`); the fatigue part is the same function as the MCP tool `fatigue_analysis`.

use super::args::{b_arg, f_arg, s_arg, u_arg};
use super::ctx::Access;
use super::effect::Effect;
use super::registry::{CliAlias, CliMeta, Needs, OpEntry, RunCtl};
use super::target::{load, pretty_line};
use serde_json::{Value as Json, json};
use std::path::Path;

const DISCLAIMER: &str = "Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.";

/// The fatigue arguments the report passes on to `life::fatigue_tool`: the `spec` object (inline JSON or a file), with
/// the individual options laid over it.
fn fatigue_spec(a: &Json) -> Result<Option<Json>, String> {
    let spec = s_arg(a, "spec");
    let channel = s_arg(a, "channel");
    let part = s_arg(a, "part");
    if spec.is_none() && channel.is_none() && part.is_none() {
        return Ok(None);
    }
    let mut v: Json = match spec {
        Some(sa) => {
            let raw = if Path::new(sa).is_file() {
                std::fs::read_to_string(sa).map_err(|e| format!("cannot read --spec '{sa}': {e}"))?
            } else {
                sa.to_string()
            };
            serde_json::from_str(&raw).map_err(|e| format!("invalid --spec JSON: {e}"))?
        }
        None => json!({}),
    };
    let obj = v.as_object_mut().ok_or_else(|| "--spec must be a JSON object".to_string())?;
    if let Some(ch) = channel {
        obj.insert("channel".into(), json!(ch));
    }
    if let Some(pt) = part {
        obj.insert("part".into(), json!(pt));
    }
    if let Some(m) = s_arg(a, "method") {
        obj.insert("method".into(), json!(m));
    }
    if let Some(x) = f_arg(a, "sf")? {
        obj.insert("sf".into(), json!(x));
    }
    if let Some(x) = f_arg(a, "b")? {
        obj.insert("b".into(), json!(x));
    }
    if let Some(m) = s_arg(a, "mean_correction") {
        obj.insert("mean_correction".into(), json!(m));
    }
    Ok(Some(v))
}

pub fn reliability_report(_acc: &dyn Access, a: &Json, ctl: &RunCtl) -> Result<String, String> {
    let tgt = s_arg(a, "target").ok_or("missing <saved.ompr|model.json|demo> path")?;
    let case_req = u_arg(a, "case")?;
    let loaded = load(tgt)?;
    let res = loaded
        .results
        .iter()
        .find(|r| case_req.is_none_or(|i| r.case == i))
        .ok_or_else(|| "no result case found; pass a .ompr file with stored simulation results".to_string())?;

    let mut monitors_json = Vec::new();
    let mut monitor_lines = Vec::new();
    for comp in loaded.project.components.iter().filter(|c| crate::life::is_life(&c.kind)) {
        if ctl.cancelled() {
            return Err("cancelled".into());
        }
        let p = crate::params::P { comp, project: &loaded.project, case: res.case };
        match crate::life::monitor::evaluate(&p, res) {
            Ok(rep) => {
                let metrics: Vec<Json> =
                    rep.metrics.iter().map(|(n, v, u)| json!({"name": n, "value": v, "unit": u})).collect();
                monitor_lines.push(format!(
                    "  {} ({}): {}",
                    comp.name,
                    comp.kind,
                    rep.metrics.iter().map(|(n, v, u)| format!("{n}={v:.4} {u}")).collect::<Vec<_>>().join(", ")
                ));
                monitors_json.push(json!({
                    "component": comp.name,
                    "kind": comp.kind,
                    "metrics": metrics,
                    "note": rep.note,
                }));
            }
            Err(e) => {
                monitor_lines.push(format!("  {} ({}): unavailable ({e})", comp.name, comp.kind));
                monitors_json.push(json!({"component": comp.name, "kind": comp.kind, "error": e}));
            }
        }
    }

    let stored_metrics: Vec<Json> = res
        .metrics
        .iter()
        .map(|(c, n, v, u)| json!({"component": c, "name": n, "value": v, "unit": u}))
        .collect();
    if ctl.cancelled() {
        return Err("cancelled".into());
    }
    let fatigue_out: Option<String> = match fatigue_spec(a)? {
        Some(spec) => Some(crate::life::fatigue_tool(res, &spec)?),
        None => None,
    };

    let text = if b_arg(a, "json")?.unwrap_or(false) {
        pretty_line(&json!({
            "target": tgt,
            "case": res.case,
            "monitors": monitors_json,
            "stored_metrics": stored_metrics,
            "fatigue_analysis": fatigue_out,
            "disclaimer": DISCLAIMER,
        }))?
    } else {
        let mut s = format!(
            "Reliability Summary: {tgt} (case {}, {} life monitor(s), {} stored metric(s))\n",
            res.case,
            monitors_json.len(),
            res.metrics.len()
        );
        if monitor_lines.is_empty() {
            s.push_str("  (no ctl_life_* monitors in model)\n");
        } else {
            for line in monitor_lines {
                s.push_str(&line);
                s.push('\n');
            }
        }
        if let Some(ft) = fatigue_out {
            s.push('\n');
            s.push_str(&ft);
            if !ft.ends_with('\n') {
                s.push('\n');
            }
        }
        s.push_str(&format!("Note: {DISCLAIMER}\n"));
        s
    };
    Ok(text)
}

static CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "reliability",
        positionals: &["target"],
        flag_map: &[("--out", "out"), ("-o", "out")],
        fixed: &[],
        purpose: "reliability monitors, fatigue life, FE stress-tensor damage",
    }],
    synopsis: "<saved.ompr|model.json|example> [--case N] [--channel <comp|name>] [--method M] [--json] [--out <file>]",
    examples: &["omp-cli reliability run.ompr --channel 'Cantilever | force' --method rainflow"],
    status: None,
};

/// The operations of this module (command line only: the MCP tools of the same results are `fatigue_analysis` and the
/// life monitors in `run_study`).
pub fn entries() -> Vec<OpEntry> {
    vec![
        OpEntry::direct_ctl(
            "reliability_report",
            Effect::Files,
            "Reliability report of a model file, a results file (.ompr) or an example: the values of every ctl_life_* monitor on the stored results, the stored metrics, and, with 'channel', 'part' or 'spec', the fatigue analysis of one channel (rainflow, dirlik, narrow_band, tovo_benasciutti, steinberg) or the FE stress-tensor damage map ('fe_map'; the same analysis as the fatigue_analysis tool). The input must hold stored results; the study is not run. The report carries the V&V / PE sign-off disclaimer.",
            crate::mcp_tool_args! {
                req target: string => "results file (.ompr), model file, or example number / id",
                case: integer => "case index (default: the first case with results)",
                channel: string => "'Component | channel' of the signal for the fatigue analysis",
                part: string => "FE part name for the stress-tensor fatigue map (method fe_map)",
                method: string => "rainflow | dirlik | narrow_band | tovo_benasciutti | steinberg | fe_map",
                sf: number => "Basquin fatigue strength coefficient [Pa]",
                b: number => "Basquin exponent (negative)",
                mean_correction: string => "none | goodman | gerber | soderberg | morrow | walker",
                spec: string => "raw arguments of the fatigue_analysis tool: a JSON object or the path of a file holding it; the options above override its keys",
                json: boolean => "write the report as JSON instead of text (default false)",
            },
            reliability_report,
        )
        .with_cli(Needs::None, None, &CLI)
        .command_line_only(),
    ]
}
