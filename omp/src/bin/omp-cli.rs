//! Headless runner: `omp-cli list`, `omp-cli run <demo number | demo id | model.json> [--case N]`,
//! `omp-cli check <demo | model.json>` (validation rules), `omp-cli export <demo> <file.json>`.
//! `run … --save out.ompr` writes the model together with its results; `omp-cli show out.ompr`
//! summarizes a saved model with results.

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("list") | None => {
            println!("Chrono {}", omp::chrono::chrono_version());
            for (i, d) in demos().iter().enumerate() {
                println!("{i:3}  [{:5}] {:14} {:22} {}", d.dim, d.topic, d.id, d.name);
            }
        }
        Some("check") => {
            let p = load(args.get(2).map(|s| s.as_str()).unwrap_or("0")).unwrap();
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
            let p = load(args.get(2).map(|s| s.as_str()).unwrap_or("0")).unwrap();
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
            let p = load(&args[2]).unwrap();
            std::fs::write(&args[3], serde_json::to_string_pretty(&p).unwrap()).unwrap();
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
                vec![args[i + 1].parse().unwrap()]
            } else {
                (0..p.cases.cases.len()).filter(|i| p.cases.cases[*i].active).collect()
            };
            println!("== {} ({:?})", p.name, p.study.kind);
            let mut failed = false;
            let mut all = vec![];
            for c in cases {
                let cancel = AtomicBool::new(false);
                // the log is printed while the case runs
                let r = omp::run::run_case_logged(&p, c, &cancel, &mut |_| {}, &mut |l| println!("   log: {l}"));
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
                all.push(r);
            }
            if let Some(i) = args.iter().position(|a| a == "--save") {
                let path = std::path::Path::new(&args[i + 1]);
                match omp::run::save_file(path, &p, Some(&all)) {
                    Ok(()) => println!("saved model with {} result case(s) to {}", all.len(), path.display()),
                    Err(e) => eprintln!("save failed: {e}"),
                }
            }
            if failed {
                std::process::exit(2);
            }
        }
        Some("show") => match omp::run::load_file(std::path::Path::new(&args[2])) {
            Ok((p, r)) => {
                println!("{}: {} components, {} result case(s)", p.name, p.components.len(), r.len());
                for c in &r {
                    println!("  {}: {} channels, {} samples, {} frames, {} modes, {} spectra, {} visuals", c.case_name, c.channels.len(), c.time.len(), c.frames.len(), c.modes.len(), c.spectra.len(), c.visuals.len());
                }
            }
            Err(e) => eprintln!("{e}"),
        },
        Some(x) => eprintln!("unknown command {x}"),
    }
}
