//! Headless runner: `omp-cli list`, `omp-cli run <demo number | demo id | model.json> [--case N]`,
//! `omp-cli info [--require-cantera] [--require-fluidx3d]` (library versions), `omp-cli cfd-devices` (OpenCL devices of the CFD helper), `omp-cli check <demo | model.json>` (validation rules), `omp-cli export <demo> <file.json>`.
//! `run … --save out.ompr` writes the model together with its results; `omp-cli show out.ompr`
//! summarizes a saved model with results.
//! `omp-cli audio <saved.ompr | demo | model.json> [out_dir] [--source TEXT] [--seconds S]
//! [--speed X] [--from T] [--excitation impulse|white|pink|sweep|harmonic] [--f0 HZ] [--rate HZ]
//! [--calibrated PA] [--dry] [--variation PCT] [--noise-db DB] [--room PCT]` writes WAV clips of the acoustic results (running the model first unless
//! it is a saved result file); without an output folder it lists the audio sources.

use omp::demos::demos;
use omp::model::{Project, StudyKind};
use std::sync::atomic::AtomicBool;

fn load(arg: &str) -> Result<Project, String> {
    if let Ok(i) = arg.parse::<usize>() {
        let d = demos();
        return d.get(i).map(|d| (d.build)()).ok_or_else(|| format!("no demo {i}"));
    }
    if let Some(d) = demos().into_iter().find(|d| d.id == arg) {
        return Ok((d.build)());
    }
    let (mut p, _) = omp::run::load_file(std::path::Path::new(arg))?;
    for m in omp::migrate::migrate(&mut p) {
        eprintln!("migrated: {m}");
    }
    Ok(p)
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
  info [--require-cantera] [--require-fluidx3d]   versions and data folders of the loaded libraries
  licenses                               license of OpenMultiPhysics, third-party notices and acknowledgements
  cfd-devices                            OpenCL devices the CFD helper sees
  check <example | model.json>           model check: errors and warnings (exit code 2 on errors)
  run <example | model.json> [--case N] [--save out.ompr]   run the active cases and print the results
  show <saved.ompr>                      summarize a saved model with results
  export <example> <file.json>           write an example as a model file
  visuals <example | model.json>         assembly diagnostics (visual entities, joint locations)
  audio <saved.ompr | example | model.json> [out_dir] [options]   WAV clips of acoustic results (see the README)

An example is its number or id from `omp-cli list`. -h / --help prints this text.";

fn usage_text() -> String {
    USAGE.replace("%PHYSICS%", &omp::library::Physics::ALL.iter().map(|p| p.name().split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_lowercase()).collect::<Vec<_>>().join(", "))
}

/// Loads the example / model named on the command line, or says why not and exits.
fn load_or_exit(arg: Option<&String>) -> Project {
    let a = arg.map(|s| s.as_str()).unwrap_or("0");
    load(a).unwrap_or_else(|e| {
        let hint = if std::path::Path::new(a).exists() || a.parse::<usize>().is_ok() { "" } else { " (an example number or id from `omp-cli list`, or a model file)" };
        eprintln!("error: cannot load '{a}': {e}{hint}");
        std::process::exit(1)
    })
}

fn main() {
    omp::platform::init();   // first: bundled libraries on the search path (Windows)
    wbm::sparse::init_runtime();   // before MKL loads: Intel OpenMP busy-wait
    omp::platform::preload();
    let args: Vec<String> = std::env::args().collect();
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
            println!("OpenMultiPhysics {}", env!("CARGO_PKG_VERSION"));
            println!("Chrono {}", omp::chrono::chrono_version());
            println!("Chrono data: {}", omp::chrono::data_dir());
            if ct {
                println!("Cantera {} (mechanisms: {})", omp::gas::cantera::version(), omp::gas::cantera::data_dir());
            } else {
                println!("Cantera: not available (the bridge was built without it)");
            }
            let cfd = omp::cfd::helper::available();
            if cfd.is_empty() {
                println!("FluidX3D CFD helpers: not installed (scripts/build_fluidx3d.sh)");
            } else {
                for (v, path) in &cfd {
                    println!("FluidX3D CFD helper {v}: {}", path.display());
                }
            }
            if args.iter().any(|a| a == "--require-cantera") && !ct {
                eprintln!("error: --require-cantera: the Cantera library is not available in this build");
                std::process::exit(3);
            }
            if args.iter().any(|a| a == "--require-fluidx3d") && cfd.len() < omp::cfd::helper::VARIANTS.len() {
                eprintln!("error: --require-fluidx3d: not every FluidX3D CFD helper is installed");
                std::process::exit(4);
            }
        }
        // `cfd-devices`: OpenCL devices the FluidX3D helper sees (ids for the CFD domain's device attribute)
        Some("cfd-devices") => match omp::cfd::helper::devices() {
            Ok(v) if v.is_empty() => println!("no OpenCL device found (install a GPU driver, or a CPU OpenCL runtime such as PoCL)"),
            Ok(v) => {
                for (id, mb, gpu, name) in v {
                    println!("{id}: {name} ({} MB, {})", mb, if gpu { "GPU" } else { "CPU / other" });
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
            let (Some(from), Some(to)) = (args.get(2), args.get(3)) else {
                eprintln!("usage: omp-cli export <example | model.json> <file.json>");
                std::process::exit(1);
            };
            let p = load_or_exit(Some(from));
            let text = serde_json::to_string_pretty(&p).unwrap_or_else(|e| {
                eprintln!("error: cannot serialize the model: {e}");
                std::process::exit(1)
            });
            if let Err(e) = std::fs::write(to, text) {
                eprintln!("error: cannot write {to}: {e}");
                std::process::exit(1);
            }
        }
        Some("run") => {
            let p = match load(args.get(2).map(|s| s.as_str()).unwrap_or("0")) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            };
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
            // it, OMP_CFD_DEVICES picks the OpenCL devices CFD cases are spread over); the first case's log starts with the plan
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
                let path = std::path::Path::new(file);
                match omp::run::save_file(path, &p, Some(&all)) {
                    Ok(()) => println!("saved model with {} result case(s) to {}", all.len(), path.display()),
                    Err(e) => eprintln!("save failed: {e}"),
                }
            }
            if failed {
                std::process::exit(2);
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
            if let Some(v) = num("--seconds") {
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
                            match omp::audio::render(r, &s, &set).and_then(|c| omp::audio::write_wav(&path, &c).map(|_| c)) {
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
        Some("show") => match omp::run::load_file(std::path::Path::new(args.get(2).map(|s| s.as_str()).unwrap_or(""))) {
            Ok((p, r)) => {
                println!("{}: {} components, {} result case(s)", p.name, p.components.len(), r.len());
                for c in &r {
                    println!("  {}: {} channels, {} samples, {} frames, {} modes, {} spectra, {} visuals", c.case_name, c.channels.len(), c.time.len(), c.frames.len(), c.modes.len(), c.spectra.len(), c.visuals.len());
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
