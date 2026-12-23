//! `plc_check`: the PLC check of the command line. A program source (`.st`, `.ld`, `.sfc`) is compiled and counted; a
//! model, results file or example is validated, its I/O bindings are listed, and with `steps` the interlock sequence
//! is verified. The I/O and interlock parts are the functions behind the MCP tools `plc_inspect_io` and
//! `plc_validate_interlocks`.

use super::args::{b_arg, s_arg};
use super::ctx::Access;
use super::effect::Effect;
use super::registry::{CliAlias, CliMeta, ErrKind, Needs, OpEntry, RunCtl};
use super::target::{load, pretty_line};
use serde_json::{Value as Json, json};
use std::path::Path;

fn read_json(path: &str, what: &str) -> Result<Json, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read --{what} '{path}': {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid --{what} JSON: {e}"))
}

fn compile_check(tgt: &str, ext: &str, a: &Json) -> Result<String, String> {
    let src = std::fs::read_to_string(tgt).map_err(|e| format!("cannot read '{tgt}': {e}"))?;
    let lang = match s_arg(a, "lang").map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("st") | Some("structured_text") => crate::plc::PLC_LANGS[0],
        Some("ld") | Some("ladder") => crate::plc::PLC_LANGS[1],
        Some("sfc") => crate::plc::PLC_LANGS[2],
        Some(other) => return Err(format!("unknown --lang '{other}' (expected st, ld, or sfc)")),
        None => match ext {
            "ld" => crate::plc::PLC_LANGS[1],
            "sfc" => crate::plc::PLC_LANGS[2],
            _ => crate::plc::PLC_LANGS[0],
        },
    };
    let ir = crate::plc::compile_program_for_lang(lang, &src)?;
    if b_arg(a, "json")?.unwrap_or(false) {
        return pretty_line(&json!({
            "file": tgt,
            "lang": lang,
            "program_name": ir.name,
            "var_count": ir.var_decls.len(),
            "fb_count": ir.fb_decls.len(),
            "stmt_count": ir.stmts.len(),
            "rung_count": ir.rung_labels.len(),
            "sfc_step_count": ir.sfc_step_names.len(),
            "status": "meets criterion",
            "disclaimer": crate::plc::PLC_VV_DISCLAIMER,
        }));
    }
    Ok(format!(
        "PLC compile check: {tgt} ({lang})\n  program: {}\n  vars: {}, fbs: {}, stmts: {}, rungs: {}, sfc_steps: {}\n  status: meets criterion\nNote: {}\n",
        ir.name,
        ir.var_decls.len(),
        ir.fb_decls.len(),
        ir.stmts.len(),
        ir.rung_labels.len(),
        ir.sfc_step_names.len(),
        crate::plc::PLC_VV_DISCLAIMER
    ))
}

fn model_check(tgt: &str, a: &Json, ctl: &RunCtl) -> Result<String, String> {
    let loaded = load(tgt)?;
    let comp_opt = s_arg(a, "component");
    let mut issues = Vec::new();
    crate::plc::validate(&loaded.project, &mut issues);
    let io = crate::plc::mcp_inspect_io(&loaded.project, &loaded.results, comp_opt)?;
    if ctl.cancelled() {
        return Err("cancelled".into());
    }

    let interlock_report = match s_arg(a, "steps") {
        Some(sp) => {
            let steps_json = read_json(sp, "steps")?;
            let faults_json = s_arg(a, "faults").map(|fp| read_json(fp, "faults")).transpose()?;
            let comp_name = match comp_opt {
                Some(n) => n.to_string(),
                None => {
                    let plcs: Vec<&str> = loaded
                        .project
                        .components
                        .iter()
                        .filter(|c| crate::plc::is_plc(&c.kind))
                        .map(|c| c.name.as_str())
                        .collect();
                    match plcs.len() {
                        1 => plcs[0].to_string(),
                        0 => return Err("model has no ctl_plc components".to_string()),
                        _ => {
                            return Err(format!(
                                "model has multiple ctl_plc components ({}); specify --component <name>",
                                plcs.join(", ")
                            ));
                        }
                    }
                }
            };
            Some(crate::plc::mcp_validate_interlocks(&loaded.project, &comp_name, &steps_json, faults_json.as_ref())?)
        }
        None => None,
    };

    let n_err = issues.iter().filter(|it| it.error).count();
    let n_warn = issues.len() - n_err;
    if b_arg(a, "json")?.unwrap_or(false) {
        let issue_list: Vec<Json> =
            issues.iter().map(|it| json!({"error": it.error, "comp": it.comp, "msg": it.msg})).collect();
        return pretty_line(&json!({
            "target": tgt,
            "validation_errors": n_err,
            "validation_warnings": n_warn,
            "issues": issue_list,
            "io": io,
            "interlocks": interlock_report,
            "disclaimer": crate::plc::PLC_VV_DISCLAIMER,
        }));
    }
    let mut s = format!("PLC check: {tgt} ({n_err} error(s), {n_warn} warning(s))\n");
    for it in &issues {
        let lvl = if it.error { "error" } else { "warning" };
        s.push_str(&format!("  [{lvl}] {}\n", it.msg));
    }
    s.push_str(&format!("I/O summary:\n{}\n", serde_json::to_string_pretty(&io).unwrap_or_default()));
    if let Some(rep) = &interlock_report {
        s.push_str(&format!("Interlock verification:\n{}\n", serde_json::to_string_pretty(rep).unwrap_or_default()));
    }
    s.push_str(&format!("Note: {}\n", crate::plc::PLC_VV_DISCLAIMER));
    Ok(s)
}

pub fn plc_check(_acc: &dyn Access, a: &Json, ctl: &RunCtl) -> Result<String, String> {
    let tgt = s_arg(a, "target").ok_or("missing PLC program or model path")?;
    let ext = Path::new(tgt).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if s_arg(a, "lang").is_some() || matches!(ext.as_str(), "st" | "ld" | "sfc") {
        compile_check(tgt, &ext, a)
    } else {
        model_check(tgt, a, ctl)
    }
}

/// A report that lists validation errors of the model is complete, but the check did not meet its criterion: exit 4.
fn status(a: &Json, out: &str) -> Option<ErrKind> {
    let errors = if b_arg(a, "json").ok().flatten().unwrap_or(false) {
        serde_json::from_str::<Json>(out).ok()?.get("validation_errors")?.as_u64()?
    } else {
        // "PLC check: <target> (<n> error(s), <m> warning(s))"
        let first = out.lines().next()?;
        let head = first.strip_prefix("PLC check: ")?;
        let inner = &head[head.rfind(" (")? + 2..];
        inner.split_whitespace().next()?.parse::<u64>().ok()?
    };
    (errors > 0).then_some(ErrKind::ModelInvalid)
}

static CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "plc",
        positionals: &["target"],
        flag_map: &[("-o", "out")],
        fixed: &[],
        purpose: "IEC 61131-3 PLC program check, I/O inspection, interlock verification",
    }],
    synopsis: "<program.st|ld|sfc|model.json|saved.ompr|example> [--lang L] [--component NAME] [--steps steps.json] [--faults faults.json] [--json] [--out <file>]",
    examples: &["omp-cli plc blink.st", "omp-cli plc plant.json --steps steps.json --component PLC1"],
    status: Some(status),
};

/// The operations of this module (command line only: the MCP tools are `plc_inspect_io`, `plc_set_program` and
/// `plc_validate_interlocks`).
pub fn entries() -> Vec<OpEntry> {
    vec![
        OpEntry::direct_ctl(
            "plc_check",
            Effect::ReadOnly,
            "PLC check of a program source or a model. A program file (.st, .ld, .sfc, or any file with 'lang') is parsed and compiled to the IEC 61131-3 program form and its variables, function blocks, statements, rungs and SFC steps are counted. A model file, results file (.ompr) or example is validated for ctl_plc components, its I/O bindings are inspected (the plc_inspect_io tool) and, with 'steps', the interlock sequence is verified against a ctl_plc component (the plc_validate_interlocks tool). The study is not run. The command line exits 4 when the model has validation errors. The report carries the V&V / PE sign-off disclaimer.",
            crate::mcp_tool_args! {
                req target: string => "PLC program file (.st, .ld, .sfc), model file, results file (.ompr), or example number / id",
                lang: string => "language of a program file: st | ld | sfc (default: from the file extension)",
                component: string => "ctl_plc component name (required with 'steps' when the model has several)",
                steps: string => "path of a JSON file with an array of interlock steps to verify against the component",
                faults: string => "path of a JSON file with an array of fault specifications for the interlock verification",
                json: boolean => "write the report as JSON instead of text (default false)",
            },
            plc_check,
        )
        .with_cli(Needs::None, None, &CLI)
        .command_line_only(),
    ]
}
