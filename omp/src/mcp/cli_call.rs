//! Command-line front end of the operation table: `omp-cli call <operation> key=value ...`, `omp-cli ops`, and the named
//! subcommands that are generated from operations (`omp-cli export`, `omp-cli export-fmu`).
//!
//! Every function returns an [`Outcome`] (exit code, stdout, stderr) instead of printing and exiting, so tests run the
//! same path as the binary. A call loads the model file into an in-memory session ([`Local`], the session of the
//! headless MCP server), calls the operation through the registry and writes the model back only on request.

use super::tools::{self, Local};
use crate::demos::demos;
use crate::model::Project;
use crate::run::CaseResult;
use omp_core::ops::cli::{self as opcli, CallOptions};
use omp_core::ops::{Effect, ErrKind, Frontend, Needs, OpError, Registry};
use serde_json::{Value as Json, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// What a command-line call produced.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

impl Outcome {
    fn ok(stdout: String) -> Outcome {
        Outcome { code: 0, stdout: with_newline(stdout), stderr: String::new() }
    }

    fn failed(e: &OpError, mut stderr: String) -> Outcome {
        stderr += &format!("error: {}\n", e.message);
        Outcome { code: e.kind.exit_code(), stdout: String::new(), stderr }
    }
}

fn with_newline(mut s: String) -> String {
    if !s.is_empty() && !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

/// Prints an outcome and returns its exit code.
pub fn emit(o: Outcome) -> i32 {
    use std::io::Write;
    print!("{}", o.stdout);
    eprint!("{}", o.stderr);
    let _ = std::io::stdout().flush();
    o.code
}

/// A model with the files it came from.
struct Loaded {
    project: Project,
    results: Vec<CaseResult>,
    opt: Option<crate::opt::OptimizationResult>,
    mc: Option<crate::opt::MonteCarloResult>,
    /// the file, when the model came from one
    path: Option<PathBuf>,
}

fn migrate_and_note(p: &mut Project, err: &mut String) {
    let forward = p.format > crate::model::FORMAT;
    for m in crate::migrate::migrate(p) {
        if forward {
            err.push_str(&format!("{m}\n"));
        } else {
            err.push_str(&format!("migrated: {m}\n"));
        }
    }
}

fn load_file(arg: &str, err: &mut String) -> Result<Loaded, OpError> {
    let (mut p, results, opt, mc) = crate::run::load_file_full(Path::new(arg))
        .map_err(|e| OpError::new(ErrKind::Failed, format!("cannot load '{arg}': {e}")))?;
    migrate_and_note(&mut p, err);
    Ok(Loaded { project: p, results, opt, mc, path: Some(PathBuf::from(arg)) })
}

/// A model file, an example number or an example id.
fn load(arg: &str, err: &mut String) -> Result<Loaded, OpError> {
    if Path::new(arg).is_file() {
        return load_file(arg, err);
    }
    let example = |project: Project| Loaded { project, results: vec![], opt: None, mc: None, path: None };
    if let Ok(i) = arg.parse::<usize>() {
        return demos()
            .get(i)
            .map(|d| example((d.build)()))
            .ok_or_else(|| OpError::new(ErrKind::NotFound, format!("no example {i} (omp-cli list shows them)")));
    }
    if let Some(d) = demos().into_iter().find(|d| d.id == arg) {
        return Ok(example((d.build)()));
    }
    Err(OpError::new(
        ErrKind::NotFound,
        format!("cannot load '{arg}': it is not a model file or an example (an example number or id from `omp-cli list`, or a model file)"),
    ))
}

/// The loader of the report operations (`reliability_report`, `plc_check`): a model file, an example number or an
/// example id, with the migration notes on stderr.
pub(super) fn load_target(arg: &str) -> Result<omp_core::ops::target::Target, String> {
    let mut notes = String::new();
    let loaded = load(arg, &mut notes);
    eprint!("{notes}");
    loaded
        .map(|l| omp_core::ops::target::Target { project: l.project, results: l.results, opt: l.opt, mc: l.mc })
        .map_err(|e| e.message)
}

/// Runs `cases` of `p` (as `omp-cli run` does) and returns the results in case order.
pub(super) fn run_cases(p: &Project, cases: &[usize]) -> Vec<CaseResult> {
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut all = vec![];
    std::thread::scope(|s| {
        let cancel = &cancel;
        s.spawn(move || crate::run::run_cases_with_mode(p, cases, crate::run::EvalMode::Full, cancel, &tx, false));
        // the loop ends when the runner has returned and dropped its sender
        for m in rx {
            if let crate::run::RunMsg::Done(r) = m {
                all.push(*r);
            }
        }
    });
    all.sort_by_key(|r| r.case);
    all
}

/// The session a call works on: the model of `--model` (an empty model without one), its stored results, and the study
/// run when the operation needs results and there are none.
fn open_session(needs: Needs, args: &Json, opts: &CallOptions, err: &mut String) -> Result<Local, OpError> {
    let mut loaded = match &opts.model {
        Some(m) => load(m, err)?,
        None if needs == Needs::None => Loaded { project: Project::default(), results: vec![], opt: None, mc: None, path: None },
        None => {
            return Err(OpError::usage("give the model: a file or example id as the first argument or with --model <file|example>"));
        }
    };
    if let Some(r) = &opts.results {
        let from = load_file(r, err)?;
        loaded.results = from.results;
        loaded.opt = loaded.opt.or(from.opt);
        loaded.mc = loaded.mc.or(from.mc);
    }
    if needs == Needs::ModelAndResults && (opts.run || loaded.results.is_empty()) {
        let name = opts.model.clone().unwrap_or_default();
        if opts.no_run && loaded.results.is_empty() {
            return Err(OpError::new(
                ErrKind::Failed,
                format!("'{name}' contains no stored results and --no-run was passed (run the study first or pass an .ompr file)"),
            ));
        }
        if !opts.no_run {
            let n = loaded.project.cases.cases.len();
            let cases: Vec<usize> = match args.get("case").and_then(|c| c.as_u64()) {
                Some(c) if (c as usize) < n => vec![c as usize],
                Some(_) => {
                    return Err(OpError::usage(format!("--case needs a case number 0..{}", n.saturating_sub(1))));
                }
                None => (0..n).filter(|i| loaded.project.cases.cases[*i].active).collect(),
            };
            if loaded.results.is_empty() {
                err.push_str(&format!("no stored results in '{name}'; running study ({} case(s))...\n", cases.len()));
            }
            loaded.results = run_cases(&loaded.project, &cases);
            for r in &loaded.results {
                if let Some(e) = &r.error {
                    err.push_str(&format!("warning: case '{}' reported error: {e}\n", r.case_name));
                }
            }
        }
    }
    Ok(Local::with_state(loaded.project, loaded.path, loaded.results, loaded.opt, loaded.mc).for_local_user())
}

/// Writes the session back for `--save`.
fn save_session(local: Local, opts: &CallOptions) -> Result<String, OpError> {
    let (project, path, results, opt, mc) = local.into_parts();
    let target = match &opts.save {
        Some(Some(p)) => PathBuf::from(p),
        Some(None) => path.ok_or_else(|| OpError::usage("--save needs a file name: the model did not come from a file"))?,
        None => return Ok(String::new()),
    };
    crate::run::save_file_full(
        &target,
        &project,
        (!results.is_empty()).then_some(results.as_slice()),
        opt.as_ref(),
        mc.as_ref(),
    )
    .map_err(|e| OpError::new(ErrKind::Io, format!("cannot write {}: {e}", target.display())))?;
    Ok(format!("saved {}", target.display()))
}

fn execute(reg: &Registry, idx: usize, args: Json, opts: &CallOptions) -> Outcome {
    let mut err = String::new();
    let def = &reg.defs()[idx];
    let needs = reg.meta(idx).needs_of(&args);
    let local = match open_session(needs, &args, opts, &mut err) {
        Ok(l) => l,
        Err(e) => return Outcome::failed(&e, err),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let text = match reg.call(&local, def.name, &args, &cancel, Frontend::Cli) {
        Ok(t) => t,
        Err(e) => return Outcome::failed(&e, err),
    };
    // a complete report that states a failed check (for example validation errors) still goes to stdout
    let status = reg.meta(idx).cli.and_then(|c| c.status).and_then(|f| f(&args, &text));
    let mut out = text;
    if let Some(path) = &opts.out {
        if let Err(e) = write_text(path, &out) {
            return Outcome::failed(&e, err);
        }
        out = String::new();
    }
    if opts.save.is_some() {
        match save_session(local, opts) {
            Ok(m) => out = format!("{}\n{m}", out.trim_end()),
            Err(e) => return Outcome::failed(&e, err),
        }
    } else if matches!(def.effect, Effect::Edits | Effect::Replaces) {
        out = format!("{}\nnot saved (pass --save)", out.trim_end());
    }
    let code = match status {
        Some(kind) => {
            err.push_str(&format!("error: {} reported a failed check (exit {})\n", def.name, kind.exit_code()));
            kind.exit_code()
        }
        None => 0,
    };
    Outcome { code, stdout: with_newline(out), stderr: err }
}

/// Writes the text of a result to the file of `--out`, creating its folders.
fn write_text(path: &str, text: &str) -> Result<(), OpError> {
    let p = Path::new(path);
    if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .map_err(|e| OpError::new(ErrKind::Io, format!("cannot create '{}': {e}", dir.display())))?;
    }
    std::fs::write(p, text).map_err(|e| OpError::new(ErrKind::Io, format!("cannot write '{}': {e}", p.display())))
}

/// `omp-cli call --batch ops.jsonl --model <file>`: the operations of the file, in order, on one loaded model.
fn execute_batch(reg: &Registry, opts: &CallOptions, file: &str) -> Outcome {
    let mut err = String::new();
    let text = match std::fs::read_to_string(file) {
        Ok(t) => t,
        Err(e) => return Outcome::failed(&OpError::new(ErrKind::NotFound, format!("cannot read {file}: {e}")), err),
    };
    let local = match open_session(Needs::Model, &json!({}), opts, &mut err) {
        Ok(l) => l,
        Err(e) => return Outcome::failed(&e, err),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut out = String::new();
    for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#')) {
        let step: Json = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return Outcome::failed(&OpError::usage(format!("{file} line {}: not JSON ({e})", n + 1)), err),
        };
        let Some(op) = step.get("op").and_then(|o| o.as_str()) else {
            return Outcome::failed(&OpError::usage(format!("{file} line {}: give \"op\": <operation>", n + 1)), err);
        };
        let args = step.get("args").cloned().unwrap_or_else(|| json!({}));
        match reg.call(&local, op, &args, &cancel, Frontend::Cli) {
            Ok(t) => out += &format!("== {op}\n{}\n", t.trim_end()),
            Err(e) => {
                err += &format!("{file} line {}: {op} failed\n", n + 1);
                return Outcome { stdout: out, ..Outcome::failed(&e, err) };
            }
        }
    }
    if opts.save.is_some() {
        match save_session(local, opts) {
            Ok(m) => out += &format!("{m}\n"),
            Err(e) => return Outcome::failed(&e, err),
        }
    }
    Outcome { code: 0, stdout: out, stderr: err }
}

fn wants_help(argv: &[String]) -> bool {
    argv.iter().any(|a| a == "--help" || a == "-h")
}

/// `omp-cli call <operation> [key=value ...]` (`argv` is what follows `call`).
pub fn run_call(argv: &[String]) -> Outcome {
    let reg = tools::registry();
    let mut opts = CallOptions::default();
    let first = argv.first().map(|s| s.as_str());
    if first.is_none() || first == Some("--help") || first == Some("-h") || first == Some("help") {
        return Outcome::ok(format!(
            "usage: omp-cli call <operation> [key=value ...] [key:=<json>] [--json '{{...}}'] [--model <file|example>] [--save [out]]\n       omp-cli call --batch ops.jsonl --model <file> [--save [out]]\n\noperations (omp-cli ops shows them with their aliases; omp-cli call <operation> --help shows one):\n{}",
            opcli::ops_listing(reg)
        ));
    }
    if first == Some("--batch") {
        let Some(file) = argv.get(1) else {
            return Outcome::failed(&OpError::usage("--batch requires a file"), String::new());
        };
        if let Err(e) = opcli::parse_options(&argv[2..], &mut opts) {
            return Outcome::failed(&e, String::new());
        }
        return execute_batch(reg, &opts, file);
    }
    let name = first.unwrap_or("");
    let Some(idx) = reg.index(name) else {
        let near: Vec<&str> =
            reg.defs().iter().map(|d| d.name).filter(|n| n.contains(name) || name.contains(*n)).take(6).collect();
        let hint = if near.is_empty() { "omp-cli ops lists the operations".to_string() } else { format!("did you mean: {}", near.join(", ")) };
        return Outcome::failed(&OpError::usage(format!("unknown operation '{name}'; {hint}")), String::new());
    };
    let def = &reg.defs()[idx];
    if wants_help(&argv[1..]) {
        return Outcome::ok(opcli::help_text(def, None));
    }
    let args = match opcli::parse_args(def, &argv[1..], None, &mut opts) {
        Ok(a) => a,
        Err(e) => return Outcome::failed(&e, String::new()),
    };
    if let Some(file) = opts.batch.clone() {
        return execute_batch(reg, &opts, &file);
    }
    execute(reg, idx, args, &opts)
}

/// A named subcommand generated from an operation (`argv` is what follows the command name); `None` when `command` is not
/// an alias.
pub fn run_alias(command: &str, argv: &[String]) -> Outcome {
    let reg = tools::registry();
    let Some((idx, alias)) = reg.alias(command) else {
        return Outcome::failed(&OpError::usage(format!("'{command}' is not a command")), String::new());
    };
    let def = &reg.defs()[idx];
    if wants_help(argv) {
        return Outcome::ok(opcli::help_text(def, Some(alias)));
    }
    let mut opts = CallOptions::default();
    let args = match opcli::parse_args(def, argv, Some(alias), &mut opts) {
        Ok(a) => a,
        Err(e) => {
            let usage = format!("\n(omp-cli {command} --help shows the options)\n");
            let mut o = Outcome::failed(&e, String::new());
            o.stderr += &usage;
            return o;
        }
    };
    execute(reg, idx, args, &opts)
}

/// The generated help of a command alias.
pub fn alias_help(command: &str) -> Option<String> {
    let reg = tools::registry();
    reg.alias(command).map(|(idx, a)| opcli::help_text(&reg.defs()[idx], Some(a)))
}

/// `omp-cli ops [<operation> | --json | --markdown | --emit pyi]`.
pub fn run_ops(argv: &[String]) -> Outcome {
    let reg = tools::registry();
    match argv.first().map(|s| s.as_str()) {
        None => Outcome::ok(opcli::ops_listing(reg)),
        Some("--json") => {
            let list: Vec<Json> = reg
                .defs()
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    let aliases: Vec<&str> =
                        reg.meta(i).cli.map(|c| c.aliases.iter().map(|a| a.command).collect()).unwrap_or_default();
                    json!({"name": d.name, "effect": format!("{:?}", d.effect), "summary": opcli::first_sentence(d.description), "aliases": aliases})
                })
                .collect();
            Outcome::ok(serde_json::to_string_pretty(&list).unwrap_or_default())
        }
        Some("--markdown") => Outcome::ok(opcli::markdown_table(reg)),
        Some("--emit") => match argv.get(1).map(|s| s.as_str()) {
            Some("pyi") => Outcome::ok(opcli::pyi_stubs(reg)),
            _ => Outcome::failed(&OpError::usage("--emit supports: pyi"), String::new()),
        },
        Some(name) => match reg.def(name) {
            Some(d) => Outcome::ok(opcli::help_text(d, None)),
            None => Outcome::failed(&OpError::usage(format!("unknown operation '{name}'; omp-cli ops lists them")), String::new()),
        },
    }
}

/// Exports an already loaded (and possibly just run) model: the same operation as `omp-cli export`, for `omp-cli run
/// --export`. `model_file` is the file the model came from, for the texture folder.
pub fn export_loaded(
    project: &Project,
    results: &[CaseResult],
    model_file: Option<&Path>,
    args: &Json,
) -> Result<String, String> {
    let local = Local::with_state(project.clone(), model_file.map(Path::to_path_buf), results.to_vec(), None, None).for_local_user();
    tools::registry()
        .call(&local, "export_results", args, &Arc::new(AtomicBool::new(false)), Frontend::Cli)
        .map_err(|e| e.message)
}
