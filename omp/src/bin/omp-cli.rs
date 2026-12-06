//! Headless runner: `omp-cli list`, `omp-cli run <demo number | demo id | model.json> [--case N]`,
//! `omp-cli doe <model.json|demo_id> [--out <file.ompr>] [--json]`,
//! `omp-cli opt <model.json|demo_id> [--out <file.ompr>] [--json]`,
//! `omp-cli mc <model.json|demo_id> [--out <file.ompr>] [--json]`,
//! `omp-cli info [--require-cantera] [--require-lbm]` (library versions), `omp-cli cfd-devices` (compute devices of `omp-lbm`), `omp-cli check <demo | model.json>` (validation rules), `omp-cli export [--format csv|vtu|hdf5|touchstone|spice|json] --input <model.json|results.ompr|demo> --output <path> [--case N]`.
//! `run … --save out.ompr [--export out.csv]` writes the model/results and optionally runs scientific/EDA export; `omp-cli show out.ompr`
//! summarizes a saved model with results.
//! `omp-cli audio <saved.ompr | demo | model.json> [out_dir] [--source TEXT] [--seconds S]
//! [--speed X] [--from T] [--excitation impulse|white|pink|sweep|harmonic] [--f0 HZ] [--rate HZ]
//! [--calibrated PA] [--dry] [--variation PCT] [--noise-db DB] [--room PCT]` writes WAV clips of the acoustic results (running the model first unless
//! it is a saved result file); without an output folder it lists the audio sources.

use omp::demos::demos;
use omp::export::{
    self, CsvOptions, ExportFormat, SpiceOptions, TouchstoneFormat, TouchstoneFreqUnit,
    TouchstoneOptions, TouchstoneParam, VtkOptions, VtkSource,
};
use omp::model::{Project, StudyKind};
use omp::opt::{EvalStatus, McMsg, MonteCarloResult, OptMsg, OptimizationResult};
use std::path::Path;
use std::sync::atomic::AtomicBool;

struct LoadedModel {
    project: Project,
    results: Vec<omp::run::CaseResult>,
    opt_result: Option<OptimizationResult>,
    mc_result: Option<MonteCarloResult>,
}

fn migrate_and_warn(p: &mut Project) {
    let forward = p.format > omp::model::FORMAT;
    for m in omp::migrate::migrate(p) {
        if forward {
            eprintln!("{m}");
        } else {
            eprintln!("migrated: {m}");
        }
    }
}

fn load_full(arg: &str) -> Result<LoadedModel, String> {
    if Path::new(arg).is_file() {
        let (mut p, results, opt_result, mc_result) = omp::run::load_file_full(Path::new(arg))?;
        migrate_and_warn(&mut p);
        return Ok(LoadedModel { project: p, results, opt_result, mc_result });
    }
    if let Ok(i) = arg.parse::<usize>() {
        let d = demos();
        return d
            .get(i)
            .map(|d| LoadedModel {
                project: (d.build)(),
                results: Vec::new(),
                opt_result: None,
                mc_result: None,
            })
            .ok_or_else(|| format!("no demo {i}"));
    }
    if let Some(d) = demos().into_iter().find(|d| d.id == arg) {
        return Ok(LoadedModel {
            project: (d.build)(),
            results: Vec::new(),
            opt_result: None,
            mc_result: None,
        });
    }
    let (mut p, results, opt_result, mc_result) = omp::run::load_file_full(Path::new(arg))?;
    migrate_and_warn(&mut p);
    Ok(LoadedModel { project: p, results, opt_result, mc_result })
}

fn load(arg: &str) -> Result<Project, String> {
    load_full(arg).map(|m| m.project)
}

/// Runs `cases` of `p` (at the same time where the cores allow, see `omp::run::CasePlan`), handing the log
/// lines of every case to `log` while they run; the results come back in case order.
fn run_cases_collect(p: &Project, cases: &[usize], mut log: impl FnMut(usize, &str)) -> Vec<omp::run::CaseResult> {
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut all = vec![];
    std::thread::scope(|s| {
        let cancel = &cancel;
        s.spawn(move || omp::run::run_cases(p, cases, cancel, &tx, false));
        // the loop ends when the runner has returned and dropped its sender
        for m in rx {
            match m {
                omp::run::RunMsg::Log { case, line } => log(case, &line),
                omp::run::RunMsg::Done(r) => all.push(*r),
                _ => {}
            }
        }
    });
    all.sort_by_key(|r| r.case);
    all
}

const USAGE: &str = "\
usage: omp-cli <command> [arguments]

  list [physics]                         the built-in examples (physics: %PHYSICS%)
  info [--require-cantera] [--require-lbm]   versions and data folders of the loaded libraries
  licenses                               license of OpenMultiPhysics, third-party notices and acknowledgements
  cfd-devices                            compute devices omp-lbm sees (CUDA / wgpu)
  check <example | model.json>           model check: errors and warnings (exit code 2 on errors)
  run <example | model.json> [--case N] [--save out.ompr] [--export <path>] [--export-format <fmt>]
                                         run the active cases, print results, and optionally save / export
  doe <model.json|demo_id> [--out <file.ompr>] [--json]     run Design of Experiments sampling
  opt <model.json|demo_id> [--out <file.ompr>] [--json]     run parametric optimization
  mc <model.json|demo_id> [--out <file.ompr>] [--json]      run Monte Carlo uncertainty quantification
  show <saved.ompr>                      summarize a saved model with results
  export <example | model.json> <file.json>                 write a model as JSON (legacy shorthand)
  export [--format csv|vtu|hdf5|touchstone|spice|json] --input <model|results.ompr> --output <path> [--case N] [options]
                                         headless scientific & EDA export (CSV, VTK .vtu, VTKHDF .vtkhdf/.h5, Touchstone .s1p/.s2p, SPICE .cir)
  visuals <example | model.json>         assembly diagnostics (visual entities, joint locations)
  audio <saved.ompr | example | model.json> [out_dir] [options]   WAV clips of acoustic results (see the README)

An example is its number or id from `omp-cli list`. -h / --help prints this text.";

fn usage_text() -> String {
    USAGE.replace("%PHYSICS%", &omp::library::Physics::ALL.iter().map(|p| p.name().split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_lowercase()).collect::<Vec<_>>().join(", "))
}

/// Loads the example / model named on the command line (preserving any stored results), or says why not and exits.
fn load_full_or_exit(arg: Option<&String>) -> LoadedModel {
    let a = arg.map(|s| s.as_str()).unwrap_or("0");
    load_full(a).unwrap_or_else(|e| {
        let hint = if Path::new(a).exists() || a.parse::<usize>().is_ok() { "" } else { " (an example number or id from `omp-cli list`, or a model file)" };
        eprintln!("error: cannot load '{a}': {e}{hint}");
        std::process::exit(1)
    })
}

/// Loads the example / model named on the command line, or says why not and exits.
fn load_or_exit(arg: Option<&String>) -> Project {
    load_full_or_exit(arg).project
}

struct StudyCliArgs {
    target: String,
    out_path: Option<String>,
    json: bool,
}

struct ExportCliArgs {
    input: String,
    output: String,
    format: Option<String>,
    case: Option<usize>,
    force_run: bool,
    no_run: bool,
    csv: CsvOptions,
    vtk: VtkOptions,
    touchstone: TouchstoneOptions,
    spice: SpiceOptions,
}

fn export_usage() -> &'static str {
    "usage: omp-cli export [--format csv|vtu|hdf5|touchstone|spice|json] --input <model.json|results.ompr|demo> --output <path> [--case N] [options]\n\
     \n\
     Positional shorthand: omp-cli export <input> <output> [--format <fmt>] [options]\n\
     \n\
     Common options:\n\
       --format <csv|vtu|hdf5|touchstone|spice|json>  export format (inferred from --output extension when omitted)\n\
       --input <path|demo>                        model .json, saved .ompr, or example id/number\n\
       --output <path>                            destination file path\n\
       --case <N>                                 case index (CSV default: all cases; VTU/HDF5/Touchstone/SPICE default: 0)\n\
       --run / --no-run                           force running study / forbid auto-run when input has no stored results\n\
     CSV options:\n\
       --channels <a,b,...>                       comma-separated channel/curve/spectrum filter (repeatable)\n\
       --no-metrics --no-modes --no-curves --no-spectra --no-comments\n\
     VTK (.vtu) / VTKHDF (.vtkhdf, .h5, .hdf5) options:\n\
       --source <auto|fe|mag3d|mag2d|cfd|field>   spatial field source (default: auto)\n\
       --frame <N>                                frame / frequency index (default: last frame for .vtu, or all frames for .vtkhdf)\n\
       --domain <name>                            filter by component/domain name\n\
       --all-frames                               export all frames (.vtu + ParaView .pvd collection; .vtkhdf embeds /VTKHDF/Steps)\n\
     Touchstone (.s1p/.s2p) options:\n\
       --z0 <ohms>                                reference impedance Z0 [Ohm] (default: 50)\n\
       --param <S|Z|Y>                            network parameter type (default: S)\n\
       --ts-format <RI|MA|DB>                     complex data format (default: RI)\n\
       --freq-unit <HZ|KHZ|MHZ|GHZ>               frequency unit (default: HZ)\n\
       --ports <1|2>                              port count (default: auto or from .s1p/.s2p extension)\n\
       --probe <name> --port2 <name>              Port 1 / Port 2 probe or channel selector\n\
       --s21 <name> --ref <name>                  forward transfer channel and optional denominator reference\n\
       --reciprocal                               set S12 = S21 in 2-port mode\n\
     SPICE (.cir) options:\n\
       --no-analysis --no-node-map                omit .OP/.TRAN/.AC/.DC cards or node-map header comments"
}

fn parse_export_args(args: &[String]) -> ExportCliArgs {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut format: Option<String> = None;
    let mut case: Option<usize> = None;
    let mut force_run = false;
    let mut no_run = false;
    let mut csv = CsvOptions::default();
    let mut vtk = VtkOptions::default();
    let mut touchstone = TouchstoneOptions::default();
    let mut spice = SpiceOptions::default();
    let mut chan_filters: Vec<String> = vec![];

    let need_val = |args: &[String], i: usize, flag: &str| -> String {
        args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("error: {flag} requires a value");
            std::process::exit(1);
        })
    };

    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--format" | "-f" => {
                format = Some(need_val(args, i, a));
                i += 1;
            }
            "--input" | "-i" => {
                input = Some(need_val(args, i, a));
                i += 1;
            }
            "--output" | "-o" => {
                output = Some(need_val(args, i, a));
                i += 1;
            }
            "--case" => {
                let v = need_val(args, i, a);
                case = Some(v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: --case expects a non-negative integer (got '{v}')");
                    std::process::exit(1);
                }));
                i += 1;
            }
            "--run" => force_run = true,
            "--no-run" => no_run = true,
            "--channels" => {
                let v = need_val(args, i, a);
                for part in v.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        chan_filters.push(s.to_string());
                    }
                }
                i += 1;
            }
            "--no-metrics" => csv.include_metrics = false,
            "--no-modes" => csv.include_modes = false,
            "--no-curves" => csv.include_curves = false,
            "--no-spectra" => csv.include_spectra = false,
            "--no-comments" => csv.include_header_comments = false,
            "--source" => {
                let v = need_val(args, i, a);
                vtk.source = VtkSource::parse(&v).unwrap_or_else(|| {
                    eprintln!("error: unknown --source '{v}' (use auto, fe, mag3d, mag2d, cfd, field)");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--frame" => {
                let v = need_val(args, i, a);
                vtk.frame = Some(v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: --frame expects a non-negative integer (got '{v}')");
                    std::process::exit(1);
                }));
                i += 1;
            }
            "--domain" => {
                vtk.domain = Some(need_val(args, i, a));
                i += 1;
            }
            "--all-frames" => vtk.all_frames = true,
            "--z0" => {
                let v = need_val(args, i, a);
                touchstone.z0 = v.parse::<f64>().unwrap_or_else(|_| {
                    eprintln!("error: --z0 expects a number in Ohms (got '{v}')");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--param" => {
                let v = need_val(args, i, a);
                touchstone.param = TouchstoneParam::parse(&v).unwrap_or_else(|| {
                    eprintln!("error: unknown --param '{v}' (use S, Z, or Y)");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--ts-format" => {
                let v = need_val(args, i, a);
                touchstone.format = TouchstoneFormat::parse(&v).unwrap_or_else(|| {
                    eprintln!("error: unknown --ts-format '{v}' (use RI, MA, or DB)");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--freq-unit" => {
                let v = need_val(args, i, a);
                touchstone.freq_unit = TouchstoneFreqUnit::parse(&v).unwrap_or_else(|| {
                    eprintln!("error: unknown --freq-unit '{v}' (use HZ, KHZ, MHZ, or GHZ)");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--ports" => {
                let v = need_val(args, i, a);
                touchstone.ports = Some(v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: --ports expects 1 or 2 (got '{v}')");
                    std::process::exit(1);
                }));
                i += 1;
            }
            "--probe" => {
                touchstone.probe = Some(need_val(args, i, a));
                i += 1;
            }
            "--port2" => {
                touchstone.port2_probe = Some(need_val(args, i, a));
                i += 1;
            }
            "--s21" => {
                touchstone.s21_channel = Some(need_val(args, i, a));
                i += 1;
            }
            "--ref" => {
                touchstone.ref_channel = Some(need_val(args, i, a));
                i += 1;
            }
            "--reciprocal" => touchstone.reciprocal = true,
            "--no-analysis" => spice.include_analysis = false,
            "--no-node-map" => spice.include_node_map = false,
            x if x.starts_with('-') => {
                eprintln!("error: unknown option '{x}' for `export`\n\n{}", export_usage());
                std::process::exit(1);
            }
            pos => {
                if input.is_none() {
                    input = Some(pos.to_string());
                } else if output.is_none() {
                    output = Some(pos.to_string());
                } else {
                    eprintln!("error: unexpected argument '{pos}'\n\n{}", export_usage());
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    if !chan_filters.is_empty() {
        csv.channels = Some(chan_filters);
    }
    if let Some(c) = case {
        spice.case = c;
    }

    let (Some(input), Some(output)) = (input, output) else {
        eprintln!("{}", export_usage());
        std::process::exit(1);
    };

    ExportCliArgs {
        input,
        output,
        format,
        case,
        force_run,
        no_run,
        csv,
        vtk,
        touchstone,
        spice,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_export_dispatch(
    fmt: ExportFormat,
    out_path: &Path,
    project: &Project,
    results: &[omp::run::CaseResult],
    case: Option<usize>,
    csv: &CsvOptions,
    vtk: &VtkOptions,
    touchstone: &TouchstoneOptions,
    spice: &SpiceOptions,
) -> Result<export::ExportSummary, String> {
    match fmt {
        ExportFormat::Csv => export::export_csv(out_path, results, case, csv),
        ExportFormat::Vtu => {
            let r = export::select_case(results, case)?;
            export::export_vtk(out_path, r, vtk)
        }
        ExportFormat::VtkHdf => {
            let r = export::select_case(results, case)?;
            export::export_vtkhdf(out_path, r, vtk)
        }
        ExportFormat::Touchstone => {
            let r = export::select_case(results, case)?;
            export::export_touchstone(out_path, r, touchstone)
        }
        ExportFormat::Spice => export::export_spice(out_path, project, spice),
    }
}

fn parse_study_args(cmd: &str, args: &[String]) -> StudyCliArgs {
    let mut target: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut json = false;
    let mut i = 2;
    while i < args.len() {
        let a = &args[i];
        if a == "--json" {
            json = true;
        } else if a == "--out" {
            let Some(v) = args.get(i + 1) else {
                eprintln!("error: --out needs a file name");
                std::process::exit(1);
            };
            out_path = Some(v.clone());
            i += 1;
        } else if a.starts_with('-') {
            eprintln!("error: unknown option '{a}' for `{cmd}`");
            std::process::exit(1);
        } else if target.is_none() {
            target = Some(a.clone());
        } else {
            eprintln!("error: unexpected argument '{a}'");
            std::process::exit(1);
        }
        i += 1;
    }
    let Some(target) = target else {
        eprintln!("usage: omp-cli {cmd} <model.json|demo_id> [--out <file.ompr>] [--json]");
        std::process::exit(1);
    };
    StudyCliArgs { target, out_path, json }
}

fn validate_study_or_exit(p: &Project, json_mode: bool) {
    let issues = omp::subassembly::validate(p);
    let mut has_err = false;
    for iss in &issues {
        if iss.error {
            has_err = true;
            eprintln!("ERROR   {}", iss.text(p));
        } else if !json_mode {
            eprintln!("warning {}", iss.text(p));
        }
    }
    if has_err {
        std::process::exit(2);
    }
}

fn run_opt_study(p: &Project, is_doe: bool, json_mode: bool) -> OptimizationResult {
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let res = std::thread::scope(|s| {
        let cancel = &cancel;
        let handle = s.spawn(move || {
            if is_doe {
                omp::opt::run_doe(p, cancel, Some(&tx))
            } else {
                omp::opt::run_optimization(p, cancel, Some(&tx))
            }
        });
        for msg in rx {
            if !json_mode
                && let OptMsg::Progress { done, total, best, stage } = msg
            {
                let best_s = best.map(|b| format!(" | best = {b:.6e}")).unwrap_or_default();
                println!("   [{stage}] {done}/{total}{best_s}");
            }
        }
        handle.join().unwrap_or_else(|_| Err("optimization thread panicked".into()))
    });
    res.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    })
}

fn run_mc_study(p: &Project, json_mode: bool) -> MonteCarloResult {
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let res = std::thread::scope(|s| {
        let cancel = &cancel;
        let handle = s.spawn(move || omp::opt::run_monte_carlo(p, cancel, Some(&tx)));
        for msg in rx {
            if !json_mode
                && let McMsg::Progress { done, total, stage } = msg
            {
                println!("   [{stage}] {done}/{total}");
            }
        }
        handle.join().unwrap_or_else(|_| Err("Monte Carlo thread panicked".into()))
    });
    res.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    })
}

fn print_opt_summary(title: &str, res: &OptimizationResult) {
    let ok_count = res.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok)).count();
    let feas_count = res.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
    let fail_count = res.candidates.len().saturating_sub(ok_count);
    println!("== {title} | method: {} | {:.2} s wall", res.method_used, res.wall_time);
    println!("   evaluations: {} total ({ok_count} ok, {fail_count} failed), {feas_count} feasible, {} Pareto", res.candidates.len(), res.pareto_indices.len());
    if let Some(reason) = &res.stopped_reason {
        println!("   stopped early: {reason}");
    }
    if let Some(idx) = res.best_index
        && let Some(best) = res.candidates.get(idx)
    {
        let status = if best.feasible {
            "feasible".to_string()
        } else {
            format!("infeasible, max_violation = {:.4e}", best.max_violation)
        };
        println!("   best candidate #{} ({status}):", best.id);
        for (i, &val) in best.params.iter().enumerate() {
            let name = res.var_names.get(i).map(|s| s.as_str()).unwrap_or("var");
            let unit = res.var_units.get(i).map(|s| s.as_str()).unwrap_or("");
            if unit.is_empty() {
                println!("      param  {name:<24} = {val:.6e}");
            } else {
                println!("      param  {name:<24} = {val:.6e} {unit}");
            }
        }
        for (i, &val) in best.objectives.iter().enumerate() {
            let name = res.obj_names.get(i).map(|s| s.as_str()).unwrap_or("obj");
            let unit = res.obj_units.get(i).map(|s| s.as_str()).unwrap_or("");
            if unit.is_empty() {
                println!("      obj    {name:<24} = {val:.6e}");
            } else {
                println!("      obj    {name:<24} = {val:.6e} {unit}");
            }
        }
        for (i, &val) in best.constraints.iter().enumerate() {
            let name = res.con_names.get(i).map(|s| s.as_str()).unwrap_or("con");
            println!("      con    {name:<24} = {val:+.6e} (margin <= 0)");
        }
    } else {
        println!("   best candidate: none");
    }
    if !res.surrogate_diag.is_empty() {
        println!("   surrogate diagnostics:");
        for d in &res.surrogate_diag {
            let warn = d.warning.as_deref().map(|w| format!(" [{w}]")).unwrap_or_default();
            println!("      {:<24} ({:?}, n={}): Q2_LOO = {:.4}, NRMSE = {:.4}{warn}", d.output_name, d.kind, d.n_train, d.q2_loo, d.nrmse);
        }
    }
}

fn print_mc_summary(title: &str, res: &MonteCarloResult) {
    println!("== {title} | Monte Carlo UQ | {:.2} s wall", res.wall_time);
    println!(
        "   samples: {} total ({} feasible, {} failed)",
        res.samples_x.len(),
        res.n_feasible,
        res.n_failed
    );
    println!(
        "   Pf = {:.4}% ({:.4e}), 95% CI [{:.4}%, {:.4}%], reliability beta = {:.4}",
        res.pf * 100.0,
        res.pf,
        res.pf_ci95[0] * 100.0,
        res.pf_ci95[1] * 100.0,
        res.reliability_beta
    );
    if let Some(pf_p) = res.pf_pessimistic {
        println!("   Pf (pessimistic, counting failed runs) = {:.4}% ({:.4e})", pf_p * 100.0, pf_p);
    }
    if let Some(reason) = &res.stopped_reason {
        println!("   stopped early: {reason}");
    }
    for s in &res.stats {
        let unit_s = if s.unit.is_empty() { String::new() } else { format!(" [{}]", s.unit) };
        println!("   output {}{unit_s} (n={}):", s.name, s.n);
        println!("      mean = {:.6e} +/- {:.6e} (skew = {:.3}, kurt = {:.3})", s.mean, s.std, s.skewness, s.excess_kurtosis);
        println!(
            "      quantiles: min={:.4e}  P5={:.4e}  P50={:.4e}  P95={:.4e}  max={:.4e}",
            s.min, s.p5, s.p50, s.p95, s.max
        );
        if s.lsl.is_some() || s.usl.is_some() || s.cp.is_some() || s.cpk.is_some() {
            let lsl = s.lsl.map(|v| format!("{v:.4e}")).unwrap_or_else(|| "-".into());
            let usl = s.usl.map(|v| format!("{v:.4e}")).unwrap_or_else(|| "-".into());
            let cp = s.cp.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into());
            let cpk = s.cpk.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into());
            println!("      capability: LSL={lsl}, USL={usl}, Cp={cp}, Cpk={cpk}");
        }
        if !s.sensitivities.is_empty() {
            let mut ranked: Vec<_> = s.sensitivities.iter().collect();
            ranked.sort_by(|a, b| {
                b.sobol_total
                    .abs()
                    .total_cmp(&a.sobol_total.abs())
                    .then_with(|| b.pearson_r.abs().total_cmp(&a.pearson_r.abs()))
            });
            println!("      sensitivity ranking:");
            for (rank, v) in ranked.iter().enumerate() {
                println!(
                    "        {:>2}. {:<20} S_i={:+.4}  S_Ti={:.4}  r={:+.4}  rho={:+.4}  PRCC={:+.4}",
                    rank + 1,
                    v.var_name,
                    v.sobol_first,
                    v.sobol_total,
                    v.pearson_r,
                    v.spearman_rho,
                    v.prcc
                );
            }
        }
    }
    if !res.surrogate_diag.is_empty() {
        println!("   surrogate diagnostics:");
        for d in &res.surrogate_diag {
            let warn = d.warning.as_deref().map(|w| format!(" [{w}]")).unwrap_or_default();
            println!("      {:<24} ({:?}, n={}): Q2_LOO = {:.4}, NRMSE = {:.4}{warn}", d.output_name, d.kind, d.n_train, d.q2_loo, d.nrmse);
        }
    }
}

fn main() {
    omp::platform::init();   // first: bundled libraries on the search path (Windows)
    wbm::sparse::init_runtime();   // before MKL loads: Intel OpenMP busy-wait
    omp::platform::preload();
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "export") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", export_usage());
        return;
    }
    // `help` only as the command, so that an option value spelled "help" (e.g. `--source help`) is not taken for it
    if args.get(1).is_some_and(|a| a == "help") || args.iter().skip(1).any(|a| a == "--help" || a == "-h") {
        println!("{}", usage_text());
        return;
    }
    match args.get(1).map(|s| s.as_str()) {
        Some("list") | None => {
            println!("Chrono {}", omp::chrono::chrono_version());
            // `list [physics]`: physics groups (see omp::library::Physics) per example
            let want = args.get(2).map(|w| omp::library::Physics::parse(w).unwrap_or_else(|| {
                    eprintln!("unknown physics '{w}': use {}", omp::library::Physics::ALL.iter().map(|p| p.name().split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_lowercase()).collect::<Vec<_>>().join(", "));
                    std::process::exit(2)
                }));
            let all = demos();
            let phys = omp::demos::demo_physics();
            let w_topic = all.iter().map(|d| d.topic.chars().count()).max().unwrap_or(0);
            let w_id = all.iter().map(|d| d.id.len()).max().unwrap_or(0);
            for (i, d) in all.iter().enumerate() {
                if want.is_some_and(|w| !phys[i].contains(&w)) {
                    continue;
                }
                let names: Vec<&str> = phys[i].iter().map(|p| p.name()).collect();
                println!("{i:3}  [{:5}] {:w_topic$} {:w_id$} {}  <{}>", d.dim, d.topic, d.id, d.name, names.join(", "));
            }
            println!();
            for ph in omp::library::Physics::ALL {
                let t = omp::demos::topics_in(&all, phys, Some(ph));
                let n = phys.iter().filter(|v| v.contains(&ph)).count();
                println!("{} {}: {n} examples; problem types: {}", ph.icon(), ph.name(), t.iter().map(|(t, n)| format!("{t} ({n})")).collect::<Vec<_>>().join(", "));
            }
        }
        Some("licenses") => {
            // ignore a closed pipe (`omp-cli licenses | head`)
            let _ = std::io::Write::write_all(&mut std::io::stdout(), omp::docs::LICENSES.as_bytes());
        }
        // `info [--require-cantera]`: versions and data folders of the libraries this build loaded; the package
        // smoke test (scripts/package.sh) uses --require-cantera to make sure Cantera is really linked in
        Some("info") => {
            let ct = omp::gas::cantera::available();
            for l in omp::versions::lines() {
                println!("{l}");
            }
            println!("Chrono data: {}", omp::chrono::data_dir());
            if ct {
                println!("Cantera mechanisms: {}", omp::gas::cantera::data_dir());
            }
            let lbm = omp::cfd::helper::locate_lbm();
            match &lbm {
                None => println!("omp-lbm CFD helper: not found (cargo build --release -p lbm --bin omp-lbm)"),
                Some(path) => println!("omp-lbm CFD helper: {}", path.display()),
            }
            if args.iter().any(|a| a == "--require-cantera") && !ct {
                eprintln!("error: --require-cantera: the Cantera library is not available in this build");
                std::process::exit(3);
            }
            if args.iter().any(|a| a == "--require-lbm") && lbm.is_none() {
                eprintln!("error: --require-lbm: the omp-lbm CFD helper is not installed");
                std::process::exit(4);
            }
        }
        // `cfd-devices`: compute devices `omp-lbm` sees (ids for the CFD domain's `device` / `devices` attributes)
        Some("cfd-devices") => match omp::cfd::helper::device_infos() {
            Ok(v) if v.is_empty() => println!("no compute device found (install a GPU driver for CUDA/Vulkan/Metal/DX12, or a CPU runtime)"),
            Ok(v) => {
                for d in v {
                    println!(
                        "{}: {} ({} MB, {}, runtime={}, backend={})",
                        d.id,
                        d.name,
                        d.mem_mb,
                        if d.is_gpu { "GPU" } else { "CPU / other" },
                        if d.runtime.is_empty() { "?" } else { &d.runtime },
                        if d.backend.is_empty() { "?" } else { &d.backend },
                    );
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        Some("check") => {
            let p = load_or_exit(args.get(2));
            let issues = omp::validate::validate(&p);
            for i in &issues {
                println!("{} {}", if i.error { "ERROR  " } else { "warning" }, i.text(&p));
            }
            println!("{} issue(s)", issues.len());
            if issues.iter().any(|i| i.error) {
                std::process::exit(2);
            }
        }
        Some("visuals") => {
            // assembly diagnostics: visual entities and resolved connector locations
            let p = load_or_exit(args.get(2));
            let pv = omp::run::preview(&p);
            if let Some(e) = &pv.error {
                println!("ERROR: {e}");
            }
            println!("{} visuals, {} bodies in snapshot, {} FE nodes", pv.visuals.len(), pv.snap.bodies.len(), pv.snap.nodes.len());
            for v in &pv.visuals {
                let s = format!("{v:?}");
                println!("  {}", &s[..s.len().min(140)]);
            }
            for (c, what, pos) in &pv.resolved {
                println!("  comp {c}: {what} at {pos:?}");
            }
        }
        Some("export") => {
            let cli = parse_export_args(&args);
            let out_path = Path::new(&cli.output);
            let is_json = match cli.format.as_deref() {
                Some(f) => f.trim().eq_ignore_ascii_case("json"),
                None => out_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")),
            };
            if is_json {
                let p = load_or_exit(Some(&cli.input));
                let text = serde_json::to_string_pretty(&p).unwrap_or_else(|e| {
                    eprintln!("error: cannot serialize the model: {e}");
                    std::process::exit(1)
                });
                if let Err(e) = std::fs::write(out_path, text) {
                    eprintln!("error: cannot write {}: {e}", out_path.display());
                    std::process::exit(1);
                }
                return;
            }
            let fmt = match cli.format.as_deref() {
                Some(f) => ExportFormat::parse(f).unwrap_or_else(|| {
                    eprintln!("error: unknown export format '{f}' (use csv, vtu, hdf5, touchstone, spice, or json)");
                    std::process::exit(1);
                }),
                None => ExportFormat::from_path(out_path).unwrap_or_else(|| {
                    eprintln!(
                        "error: cannot infer export format from '{}'; pass --format csv|vtu|hdf5|touchstone|spice|json",
                        out_path.display()
                    );
                    std::process::exit(1);
                }),
            };
            let loaded = load_full_or_exit(Some(&cli.input));
            let p = loaded.project;
            let mut results = loaded.results;
            if fmt.needs_results() && (cli.force_run || results.is_empty()) {
                if cli.no_run && results.is_empty() {
                    eprintln!(
                        "error: '{}' contains no stored results and --no-run was passed (run the study first or pass an .ompr file)",
                        cli.input
                    );
                    std::process::exit(1);
                }
                let cases: Vec<usize> = match cli.case {
                    Some(c) if c < p.cases.cases.len() => vec![c],
                    Some(_) => {
                        eprintln!("error: --case needs a case number 0..{}", p.cases.cases.len().saturating_sub(1));
                        std::process::exit(1);
                    }
                    None => (0..p.cases.cases.len()).filter(|i| p.cases.cases[*i].active).collect(),
                };
                if results.is_empty() {
                    eprintln!("no stored results in '{}'; running study ({} case(s))...", cli.input, cases.len());
                }
                results = run_cases_collect(&p, &cases, |_, _| {});
                for r in &results {
                    if let Some(e) = &r.error {
                        eprintln!("warning: case '{}' reported error: {e}", r.case_name);
                    }
                }
            }
            match run_export_dispatch(
                fmt,
                out_path,
                &p,
                &results,
                cli.case,
                &cli.csv,
                &cli.vtk,
                &cli.touchstone,
                &cli.spice,
            ) {
                Ok(sum) => {
                    println!("exported {} ({} bytes): {}", sum.path.display(), sum.bytes, sum.note);
                    if !sum.extra_files.is_empty() {
                        println!("  + {} frame file(s)", sum.extra_files.len());
                    }
                }
                Err(e) => {
                    eprintln!("error: export failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("run") => {
            let loaded = match load_full(args.get(2).map(|s| s.as_str()).unwrap_or("0")) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            };
            let p = loaded.project;
            let cases: Vec<usize> = if let Some(i) = args.iter().position(|a| a == "--case") {
                match args.get(i + 1).and_then(|v| v.parse::<usize>().ok()) {
                    Some(c) if c < p.cases.cases.len() => vec![c],
                    _ => {
                        eprintln!("error: --case needs a case number 0..{}", p.cases.cases.len().saturating_sub(1));
                        std::process::exit(1);
                    }
                }
            } else {
                (0..p.cases.cases.len()).filter(|i| p.cases.cases[*i].active).collect()
            };
            println!("== {} ({:?})", p.name, p.study.kind);
            let mut failed = false;
            // cases run at the same time as the application's (same plan and environment variables: OMP_MAX_PARALLEL_CASES limits
            // it, OMP_CFD_DEVICES picks the compute devices CFD cases are spread over); the first case's log starts with the plan
            let all = run_cases_collect(&p, &cases, |case, l| {
                if cases.len() > 1 {
                    println!("   log [{}]: {l}", p.cases.cases.get(case).map(|c| c.name.as_str()).unwrap_or("?"));
                } else {
                    println!("   log: {l}");
                }
            });
            for r in &all {
                println!("-- case '{}': {:.2} s wall, coords {:?}", r.case_name, r.wall_time, r.n_coords);
                let nc = r.frames.iter().filter(|f| !f.contacts.is_empty()).count();
                if nc > 0 {
                    let mx = r.frames.iter().flat_map(|f| f.contacts.iter()).map(|c| (c[3] * c[3] + c[4] * c[4] + c[5] * c[5]).sqrt()).fold(0.0f32, f32::max);
                    println!("   contact vectors in {nc} of {} frames (up to {} per frame), largest {mx:.4e} N", r.frames.len(), r.frames.iter().map(|f| f.contacts.len()).max().unwrap_or(0));
                }
                if let Some(e) = &r.error {
                    println!("   ERROR: {e}");
                    failed = true;
                }
                if r.kind == StudyKind::Modal {
                    for (i, m) in r.modes.iter().enumerate() {
                        println!("   mode {:2}: {:10.4} Hz   ζ = {:.4}", i + 1, m.freq, m.damping);
                    }
                }
                for sp in &r.spectra {
                    println!("   spectrum {:>14} | {:<34} {}", sp.comp, sp.name, sp.data.iter().zip(&sp.freq).map(|(v, f)| format!("{f:.0} Hz: {v:.3}")).collect::<Vec<_>>().join(", "));
                }
                for c in &r.curves {
                    let at = |i: usize| format!("{}={:.4}: {:.5e}", c.x_name, c.x[i], c.y[i]);
                    let n = c.x.len();
                    let pick: Vec<usize> = if n <= 6 { (0..n).collect() } else { (0..6).map(|k| k * (n - 1) / 5).collect() };
                    println!("   curve {:>14} | {:<28} [{}] {} pts: {}", c.comp, c.name, c.unit, n, pick.iter().map(|i| at(*i)).collect::<Vec<_>>().join("; "));
                }
                for (comp, name, v, unit) in &r.metrics {
                    println!("   metric {comp} | {name} = {v:.6e} {unit}");
                }
                let last = r.time.len().saturating_sub(1);
                println!("   {} samples, t_end = {:.4}", r.time.len(), r.time.get(last).copied().unwrap_or(0.0));
                for (i, ch) in r.channels.iter().enumerate() {
                    let d = &r.data[i];
                    if d.is_empty() {
                        continue;
                    }
                    let mn = d.iter().cloned().fold(f64::INFINITY, f64::min);
                    let mx = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    println!("   {:>22} | {:<34} final {:>12.5e}  [{:.4e}, {:.4e}] {}", ch.comp, ch.name, d[last.min(d.len() - 1)], mn, mx, ch.unit);
                }
            }
            if let Some(i) = args.iter().position(|a| a == "--save") {
                let Some(file) = args.get(i + 1) else {
                    eprintln!("error: --save needs a file name");
                    std::process::exit(1);
                };
                let path = Path::new(file);
                match omp::run::save_file_full(path, &p, Some(&all), loaded.opt_result.as_ref(), loaded.mc_result.as_ref()) {
                    Ok(()) => println!("saved model with {} result case(s) to {}", all.len(), path.display()),
                    Err(e) => eprintln!("save failed: {e}"),
                }
            }
            let explicit_export_fmt = args.iter().position(|a| a == "--export-format").and_then(|i| args.get(i + 1)).cloned();
            let run_case_opt = args.iter().position(|a| a == "--case").and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<usize>().ok());
            for (idx, a) in args.iter().enumerate() {
                if a == "--export" {
                    let Some(file) = args.get(idx + 1) else {
                        eprintln!("error: --export needs a file path");
                        std::process::exit(1);
                    };
                    let out_path = Path::new(file);
                    let fmt = match explicit_export_fmt.as_deref() {
                        Some(f) => ExportFormat::parse(f).unwrap_or_else(|| {
                            eprintln!("error: unknown --export-format '{f}' (use csv, vtu, hdf5, touchstone, or spice)");
                            std::process::exit(1);
                        }),
                        None => ExportFormat::from_path(out_path).unwrap_or_else(|| {
                            eprintln!(
                                "error: cannot infer export format from '{}'; pass --export-format csv|vtu|hdf5|touchstone|spice",
                                out_path.display()
                            );
                            std::process::exit(1);
                        }),
                    };
                    let spice_opts = SpiceOptions { case: run_case_opt.unwrap_or(0), ..Default::default() };
                    match run_export_dispatch(
                        fmt,
                        out_path,
                        &p,
                        &all,
                        run_case_opt,
                        &CsvOptions::default(),
                        &VtkOptions::default(),
                        &TouchstoneOptions::default(),
                        &spice_opts,
                    ) {
                        Ok(sum) => println!("exported {} ({} bytes): {}", sum.path.display(), sum.bytes, sum.note),
                        Err(e) => {
                            eprintln!("export failed ({}): {e}", out_path.display());
                            failed = true;
                        }
                    }
                }
            }
            if failed {
                std::process::exit(2);
            }
        }
        Some(cmd @ ("doe" | "opt")) => {
            let is_doe = cmd == "doe";
            let cli = parse_study_args(cmd, &args);
            let loaded = load_full_or_exit(Some(&cli.target));
            let p = &loaded.project;
            validate_study_or_exit(p, cli.json);
            if p.opt.is_none() {
                eprintln!("error: model '{}' has no optimization/DOE setup (`opt` is not configured)", p.name);
                std::process::exit(1);
            }
            if !cli.json {
                println!("== {} ({})", p.name, if is_doe { "DOE" } else { "Optimization" });
            }
            let opt_res = run_opt_study(p, is_doe, cli.json);
            if let Some(out_path) = &cli.out_path {
                let existing_results = (!loaded.results.is_empty()).then_some(loaded.results.as_slice());
                if let Err(e) = omp::run::save_file_full(
                    Path::new(out_path),
                    p,
                    existing_results,
                    Some(&opt_res),
                    loaded.mc_result.as_ref(),
                ) {
                    eprintln!("error: failed to save '{}': {e}", out_path);
                    std::process::exit(1);
                }
                if !cli.json {
                    println!("saved model and {} results to {out_path}", if is_doe { "DOE" } else { "optimization" });
                }
            }
            if cli.json {
                let s = serde_json::to_string(&opt_res).unwrap_or_else(|e| {
                    eprintln!("error: cannot serialize optimization result: {e}");
                    std::process::exit(1);
                });
                println!("{s}");
            } else {
                print_opt_summary(&p.name, &opt_res);
            }
        }
        Some("mc") => {
            let cli = parse_study_args("mc", &args);
            let loaded = load_full_or_exit(Some(&cli.target));
            let p = &loaded.project;
            validate_study_or_exit(p, cli.json);
            if p.mc.is_none() {
                eprintln!("error: model '{}' has no Monte Carlo setup (`mc` is not configured)", p.name);
                std::process::exit(1);
            }
            if !cli.json {
                println!("== {} (Monte Carlo)", p.name);
            }
            let mc_res = run_mc_study(p, cli.json);
            if let Some(out_path) = &cli.out_path {
                let existing_results = (!loaded.results.is_empty()).then_some(loaded.results.as_slice());
                if let Err(e) = omp::run::save_file_full(
                    Path::new(out_path),
                    p,
                    existing_results,
                    loaded.opt_result.as_ref(),
                    Some(&mc_res),
                ) {
                    eprintln!("error: failed to save '{}': {e}", out_path);
                    std::process::exit(1);
                }
                if !cli.json {
                    println!("saved model and Monte Carlo results to {out_path}");
                }
            }
            if cli.json {
                let s = serde_json::to_string(&mc_res).unwrap_or_else(|e| {
                    eprintln!("error: cannot serialize Monte Carlo result: {e}");
                    std::process::exit(1);
                });
                println!("{s}");
            } else {
                print_mc_summary(&p.name, &mc_res);
            }
        }
        Some("audio") => {
            let Some(arg) = args.get(2) else {
                eprintln!("usage: omp-cli audio <saved.ompr | demo | model.json> [out_dir] [--source TEXT] [--seconds S] [--speed X] [--from T] [--excitation KIND] [--f0 HZ] [--rate HZ] [--calibrated PA] [--dry] [--variation PCT] [--noise-db DB] [--room PCT]");
                std::process::exit(1);
            };
            let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
            let num = |k: &str| opt(k).and_then(|v| v.parse::<f64>().ok());
            // a saved result file, or a model / demo that is run first
            let results = match omp::run::load_file(std::path::Path::new(arg)) {
                Ok((_, r)) if !r.is_empty() => r,
                _ => {
                    let p = load(arg).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(1)
                    });
                    let cases: Vec<usize> = (0..p.cases.cases.len()).filter(|i| p.cases.cases[*i].active).collect();
                    let r = run_cases_collect(&p, &cases, |_, _| {});
                    for r in &r {
                        if let Some(e) = &r.error {
                            eprintln!("case '{}': {e}", r.case_name);
                        }
                    }
                    r
                }
            };
            let out = args.get(3).filter(|a| !a.starts_with("--")).map(std::path::PathBuf::from);
            let mut set = omp::audio::Settings::default();
            let explicit_seconds = num("--seconds");
            if let Some(v) = explicit_seconds {
                set.seconds = v;
            }
            if let Some(v) = num("--speed") {
                set.speed = v;
            }
            if let Some(v) = num("--from") {
                set.t_from = v;
            }
            if let Some(v) = num("--f0") {
                set.f0 = v;
            }
            if let Some(v) = num("--rate") {
                set.rate = v as u32;
            }
            if let Some(v) = num("--calibrated") {
                set.normalize = false;
                set.full_scale = v;
            }
            // realism layer (synthesized, listed in the clip note); --dry: the simulated signal only
            if args.iter().any(|a| a == "--dry") {
                set.realism = false;
            }
            if let Some(v) = num("--variation") {
                set.variation = v / 100.0;
            }
            if let Some(v) = num("--noise-db") {
                set.noise_db = v;
            }
            if let Some(v) = num("--room") {
                set.room = v / 100.0;
            }
            if let Some(e) = opt("--excitation") {
                match omp::audio::Excitation::parse(&e) {
                    Some(x) => set.excitation = x,
                    None => {
                        eprintln!("unknown excitation '{e}' (impulse, white, pink, sweep, harmonic)");
                        std::process::exit(1);
                    }
                }
            }
            let filter = opt("--source").map(|s| s.to_lowercase());
            let mut n = 0;
            for r in &results {
                let multi = results.len() > 1;
                for s in omp::audio::sources(r) {
                    if filter.as_ref().is_some_and(|f| !s.label().to_lowercase().contains(f)) {
                        continue;
                    }
                    match &out {
                        None => println!("{:>3}  {}{} — {}", n, if multi { format!("[{}] ", r.case_name) } else { String::new() }, s.label(), s.detail()),
                        Some(dir) => {
                            let _ = std::fs::create_dir_all(dir);
                            let stem = if multi { format!("{}_{}", r.case_name.replace(|c: char| !c.is_ascii_alphanumeric(), "_"), omp::audio::file_stem(&s)) } else { omp::audio::file_stem(&s) };
                            let path = dir.join(format!("{stem}.wav"));
                            let mut src_set = set.clone();
                            if explicit_seconds.is_none() && !s.is_spectrum() && s.duration > 0.0 {
                                src_set.seconds = s.duration;
                            }
                            match omp::audio::render(r, &s, &src_set).and_then(|c| omp::audio::write_wav(&path, &c).map(|_| c)) {
                                Ok(c) => println!("wrote {} ({} s): {}{}", path.display(), omp::model::fmt_num(c.seconds()), c.note, if c.clipped { " [clipped]" } else { "" }),
                                Err(e) => eprintln!("{}: {e}", s.label()),
                            }
                        }
                    }
                    n += 1;
                }
            }
            if n == 0 {
                eprintln!("no acoustic results to listen to");
                std::process::exit(2);
            }
        }
        Some("show") => match omp::run::load_file_full(Path::new(args.get(2).map(|s| s.as_str()).unwrap_or(""))) {
            Ok((p, r, opt_res, mc_res)) => {
                println!("{}: {} components, {} result case(s)", p.name, p.components.len(), r.len());
                for c in &r {
                    println!("  {}: {} channels, {} samples, {} frames, {} modes, {} spectra, {} visuals", c.case_name, c.channels.len(), c.time.len(), c.frames.len(), c.modes.len(), c.spectra.len(), c.visuals.len());
                }
                if let Some(opt) = &opt_res {
                    print_opt_summary("optimization/DOE", opt);
                }
                if let Some(mc) = &mc_res {
                    print_mc_summary("Monte Carlo", mc);
                }
            }
            Err(e) => {
                eprintln!("error: {e}\nusage: omp-cli show <saved.ompr>");
                std::process::exit(1);
            }
        },
        Some(x) => {
            eprintln!("unknown command '{x}'\n{}", usage_text());
            std::process::exit(2);
        }
    }
}
