//! `omp-cli rom train | info | export`: reduced-order models from saved runs, their summary, and their export.
//!
//! ```text
//! omp-cli rom train <saved.ompr> --field <source> [--out rom.omprom] [--kind gp|pce|rbf|mlp] [--energy E]
//!                   [--max-rank R] [--every N] [--last-only] [--time-param] [--dynamic opinf|dmd] [--inputs "a; b"]
//! omp-cli rom info <rom.omprom>
//! omp-cli rom export <rom.omprom> --format c99|onnx [--out path] [--prefix name] [--dt S]
//! ```
//!
//! Field sources: `pde:<component>` (node field of a `pde_field_2d`; `pde:` the first one), `nodes` (scalar node
//! field of the 3D FE parts), `temperature:<part>` (node temperatures of multiphysics part index `part`),
//! `stress:<part>` (element von Mises stress of stress part index `part`), `channels:<a; b; ...>` (result channels).
//!
//! `train` without `--dynamic`: a parametric field ROM over the cases of the run (POD + regressor of the POD
//! coefficients on the case parameters; `--last-only` takes one snapshot per case, `--time-param` adds the time as a
//! parameter). With `--dynamic opinf`: operator inference of a reduced dynamical system over the time frames of every
//! case (cases are trajectories, `--inputs` lists the result channels that drive it). With `--dynamic dmd`: exact DMD
//! of the frames of the first case. `export`: C99 header or ONNX graph; for a field ROM the POD decoder only (coefficients
//! → field; the regressor from the parameters to the coefficients stays in the .omprom), for a dynamic ROM its step
//! function (`--dt` the step of a continuous-time ROM).

use super::dmd::{Dmd, DmdOptions};
use super::export_c::{pod_decoder_c99, reduced_system_c99};
use super::export_onnx::{pod_decoder_onnx, reduced_system_step_onnx};
use super::field_rom::{FieldRom, FieldRomOptions, parse_kind};
use super::io::{RomFile, read_gz_json, write_gz_json};
use super::opinf::{OpInfOptions, ReducedSystem, TimeMode, opinf_from_snapshots};
use super::pod::{Pod, PodOptions};
use super::snapshots::{CollectOptions, FieldSource, collect};
use std::path::{Path, PathBuf};

pub const USAGE: &str = "usage: omp-cli rom train <saved.ompr> --field <pde:COMP | nodes | temperature:PART | stress:PART | channels:A;B> \
[--out rom.omprom] [--kind gp|pce|rbf|mlp] [--energy E] [--max-rank R] [--every N] [--last-only] [--time-param] [--dynamic opinf|dmd] [--inputs \"A; B\"]\n\
       omp-cli rom info <rom.omprom>\n\
       omp-cli rom export <rom.omprom> --format c99|onnx [--out PATH] [--prefix NAME] [--dt S]\n\
         field ROM: exports the POD decoder (field = mean + basis * a); the regressor from the parameters to the\n\
         coefficients a stays in the .omprom (ctl_rom loads it). Dynamic ROM: exports one step x -> x' and y.";

/// Parses a field source (see the module documentation).
pub fn parse_source(s: &str) -> Result<FieldSource, String> {
    let s = s.trim();
    let (k, v) = s.split_once(':').unwrap_or((s, ""));
    let idx = |v: &str| v.trim().parse::<usize>().map_err(|_| format!("'{v}' is not a part index"));
    match k.trim().to_ascii_lowercase().as_str() {
        "pde" => Ok(FieldSource::PdeField { comp: v.trim().to_string() }),
        "nodes" | "node" | "field" => Ok(FieldSource::NodeField),
        "temperature" | "temp" => Ok(FieldSource::PartTemperature { part: idx(v)? }),
        "stress" => Ok(FieldSource::Stress { part: idx(v)? }),
        "channels" | "channel" => {
            let names: Vec<String> = v.split(';').map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).collect();
            if names.is_empty() {
                return Err("channels: needs at least one channel name".into());
            }
            Ok(FieldSource::Channels { names })
        }
        _ => Err(format!("unknown field source '{s}'")),
    }
}

/// Value of option `name` (the argument after it).
fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn num(args: &[String], name: &str) -> Result<Option<f64>, String> {
    opt(args, name).map(|v| v.parse::<f64>().map_err(|_| format!("{name}: '{v}' is not a number"))).transpose()
}

/// Runs `omp-cli rom <args>` (`args` start after `rom`) and returns the text to print.
pub fn cli(args: &[String]) -> Result<String, String> {
    match args.first().map(|s| s.as_str()) {
        Some("train") => train(&args[1..]),
        Some("info") => info(Path::new(args.get(1).ok_or(USAGE)?)),
        Some("export") => export(&args[1..]),
        _ => Err(USAGE.to_string()),
    }
}

fn train(args: &[String]) -> Result<String, String> {
    let file = args.first().filter(|a| !a.starts_with("--")).ok_or(USAGE)?;
    let src = parse_source(opt(args, "--field").ok_or("--field is required")?)?;
    let (project, results, ..) = crate::run::load_file_full(Path::new(file))?;
    if results.is_empty() {
        return Err(format!("{file} holds no results (save a run first)"));
    }
    let dynamic = opt(args, "--dynamic").map(|s| s.to_ascii_lowercase());
    let copts = CollectOptions {
        every: num(args, "--every")?.map(|v| v.max(1.0) as usize).unwrap_or(1),
        last_only: flag(args, "--last-only"),
        time_as_param: flag(args, "--time-param"),
        inputs: opt(args, "--inputs")
            .map(|s| s.split(';').map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).collect())
            .unwrap_or_default(),
        ..Default::default()
    };
    let set = collect(&project, &results, &src, &copts)?;
    let pod_opts = PodOptions {
        energy: num(args, "--energy")?.unwrap_or(0.99999).clamp(1e-6, 1.0),
        max_rank: num(args, "--max-rank")?.map(|v| v.max(0.0) as usize).unwrap_or(0),
        ..Default::default()
    };
    let stem = Path::new(file).file_stem().and_then(|s| s.to_str()).unwrap_or("rom").to_string();
    let out = opt(args, "--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("{stem}.omprom")));
    let mut text = format!(
        "{} snapshots of '{}' ({} values each) from {} case(s)\n",
        set.len(),
        set.meta.name,
        set.n_dof,
        results.len()
    );
    match dynamic.as_deref() {
        None => {
            let opts = FieldRomOptions {
                pod: pod_opts,
                kind: parse_kind(opt(args, "--kind").unwrap_or("gp"))?,
                ..Default::default()
            };
            let rom = FieldRom::from_snapshots(&set, Some(set.param_bounds()), &opts)?;
            rom.save(&out)?;
            text.push_str(&field_summary(&rom));
        }
        Some("opinf") => {
            let pod = Pod::fit(&set.snapshots, &pod_opts)?;
            let sys = opinf_from_snapshots(&set, pod, &OpInfOptions::default())?;
            write_gz_json(&out, &RomFile::System(sys.clone()))?;
            text.push_str(&system_summary(&sys));
        }
        Some("dmd") => {
            let first = set.trajectory.first().copied().unwrap_or(0);
            let idx: Vec<usize> = (0..set.len()).filter(|&j| set.trajectory[j] == first).collect();
            if idx.len() < 3 {
                return Err("DMD needs at least 3 frames of the first case".into());
            }
            let snaps: Vec<Vec<f64>> = idx.iter().map(|&j| set.snapshots[j].clone()).collect();
            let dt = (set.times[idx[idx.len() - 1]] - set.times[idx[0]]) / (idx.len() - 1) as f64;
            let d = Dmd::fit(
                &snaps,
                dt,
                &DmdOptions { rank: pod_opts.max_rank, energy: pod_opts.energy, ..Default::default() },
            )?;
            let sys = d.to_reduced_system(&snaps[0]);
            write_gz_json(&out, &RomFile::System(sys.clone()))?;
            text.push_str(&system_summary(&sys));
        }
        Some(other) => return Err(format!("--dynamic {other}: use opinf or dmd")),
    }
    text.push_str(&format!("written: {}", out.display()));
    Ok(text)
}

fn field_summary(rom: &FieldRom) -> String {
    let p = rom.pod();
    let mut s = format!(
        "field ROM '{}' [{}]: {} values, {} POD modes ({:.6} of the energy), {} parameter(s)\n",
        rom.meta().name,
        rom.meta().unit,
        rom.n_dof(),
        rom.rank(),
        p.energy,
        rom.param_names().len()
    );
    for (k, (n, (lo, hi))) in rom.param_names().iter().zip(rom.bounds()).enumerate() {
        let u = rom.param_units().get(k).cloned().unwrap_or_default();
        s.push_str(&format!("  parameter {n} [{u}]: {lo} .. {hi}\n"));
    }
    for d in rom.diagnostics() {
        s.push_str(&format!("  {d:?}\n"));
    }
    s
}

fn system_summary(sys: &ReducedSystem) -> String {
    let mode = match sys.mode {
        TimeMode::Continuous { .. } => "continuous time".to_string(),
        TimeMode::Discrete { dt } => format!("discrete time, Δt = {dt} s"),
    };
    let mut s = format!(
        "reduced system '{}': {} states, {} inputs, {} outputs, {mode}{}\n",
        sys.name,
        sys.r,
        sys.m,
        sys.outputs.c.rows,
        if sys.is_quadratic() { ", quadratic" } else { "" }
    );
    for (k, n) in sys.input_names.iter().enumerate() {
        s.push_str(&format!("  input {}: {n} [{}]\n", k + 1, sys.input_units.get(k).cloned().unwrap_or_default()));
    }
    for (k, n) in sys.outputs.names.iter().enumerate() {
        s.push_str(&format!("  output {}: {n} [{}]\n", k + 1, sys.outputs.units.get(k).cloned().unwrap_or_default()));
    }
    if let Ok((lam, _)) = super::linalg::eig_nonsym(&sys.a) {
        let lead = match sys.mode {
            TimeMode::Continuous { .. } => {
                format!("max Re λ(A) = {:.4e} 1/s", lam.iter().map(|l| l.re).fold(f64::NEG_INFINITY, f64::max))
            }
            TimeMode::Discrete { .. } => {
                format!("spectral radius of A = {:.6}", lam.iter().map(|l| l.norm()).fold(0.0, f64::max))
            }
        };
        s.push_str(&format!("  {lead}\n"));
    }
    s
}

fn info(path: &Path) -> Result<String, String> {
    match read_gz_json(path)? {
        RomFile::Field(f) => Ok(field_summary(&FieldRom::from_file(f)?)),
        RomFile::System(sys) => Ok(system_summary(&sys)),
    }
}

fn export(args: &[String]) -> Result<String, String> {
    let file = args.first().filter(|a| !a.starts_with("--")).ok_or(USAGE)?;
    let format = opt(args, "--format").ok_or("--format c99|onnx is required")?.to_ascii_lowercase();
    let stem = Path::new(file).file_stem().and_then(|s| s.to_str()).unwrap_or("rom").to_string();
    let prefix = super::export_c::c_identifier(opt(args, "--prefix").unwrap_or(&stem));
    let ext = match format.as_str() {
        "c99" | "c" => "h",
        "onnx" => "onnx",
        other => return Err(format!("unknown export format '{other}' (c99, onnx)")),
    };
    let out = opt(args, "--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("{stem}.{ext}")));
    let rf = read_gz_json(Path::new(file))?;
    let field = matches!(rf, RomFile::Field(_));
    let bytes: Vec<u8> = match (rf, ext) {
        (RomFile::Field(f), "h") => {
            let rom = FieldRom::from_file(f)?;
            pod_decoder_c99(rom.pod(), &prefix, &rom.meta().name).into_bytes()
        }
        (RomFile::Field(f), _) => pod_decoder_onnx(FieldRom::from_file(f)?.pod()),
        (RomFile::System(sys), "h") => reduced_system_c99(&sys, &prefix).into_bytes(),
        (RomFile::System(sys), _) => {
            let dt = match (num(args, "--dt")?, sys.mode) {
                (Some(d), _) => d,
                (None, TimeMode::Discrete { dt }) => dt,
                (None, TimeMode::Continuous { .. }) => {
                    return Err("--dt is required to export the step of a continuous-time ROM to ONNX".into());
                }
            };
            reduced_system_step_onnx(&sys, dt)
        }
    };
    std::fs::write(&out, &bytes).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    let note = if field {
        " - POD decoder only (field = mean + basis * a); the parameter -> a regressor stays in the .omprom"
    } else {
        ""
    };
    Ok(format!("written: {} ({} bytes){note}", out.display(), bytes.len()))
}
