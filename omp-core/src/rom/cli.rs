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
use super::pino::{PinoConfig, PinoGrid, PinoModel, parse_pino_pde};
use super::pod::{Pod, PodOptions};
use super::snapshots::{CollectOptions, FieldSource, collect};
use std::path::{Path, PathBuf};

pub const USAGE: &str = "usage: omp-cli rom train <saved.ompr> --field <pde:COMP | nodes | temperature:PART | stress:PART | channels:A;B> \
[--out rom.omprom] [--kind gp|pce|rbf|mlp|pino] [--energy E] [--max-rank R] [--every N] [--last-only] [--time-param] \
[--pino-nx NX] [--pino-ny NY] [--pino-modes K] [--pino-width W] [--pino-layers L] [--pino-epochs E] [--pino-pde SPEC] [--dynamic opinf|dmd] [--inputs \"A; B\"]\n\
       omp-cli rom info <rom.omprom>\n\
       omp-cli rom export <rom.omprom> --format c99|onnx [--out PATH] [--prefix NAME] [--dt S]\n\
         field ROM: exports the POD decoder (field = mean + basis * a); the regressor from the parameters to the\n\
         coefficients a stays in the .omprom (ctl_rom loads it). Dynamic ROM: exports one step x -> x' and y.\n\
         PINO ROM: exports a standalone C99 forward-pass header (--format c99).";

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
        Some("help" | "-h" | "--help") => Ok(USAGE.to_string()),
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
            let kind_str = opt(args, "--kind").unwrap_or("gp");
            if matches!(kind_str.trim().to_ascii_lowercase().as_str(), "pino" | "fno") {
                if set.n_dof < 2 {
                    return Err(format!("PINO ROM needs at least 2 field DOFs (got {})", set.n_dof));
                }
                let mut cfg = PinoConfig::default();
                let req_nx = num(args, "--pino-nx")?.map(|v| (v.max(2.0) as usize).max(2));
                let req_ny = num(args, "--pino-ny")?.map(|v| (v.max(2.0) as usize).max(2));
                if let Some(k) = num(args, "--pino-modes")? {
                    let m = (k.max(1.0) as usize).max(1);
                    cfg.modes_x = m;
                    cfg.modes_y = m;
                }
                if let Some(w) = num(args, "--pino-width")? {
                    cfg.width = (w.max(2.0) as usize).max(2);
                }
                if let Some(l) = num(args, "--pino-layers")? {
                    cfg.n_layers = (l.max(1.0) as usize).max(1);
                }
                if let Some(e) = num(args, "--pino-epochs")? {
                    cfg.epochs = (e.max(1.0) as usize).max(1);
                }
                if let Some(pde_s) = opt(args, "--pino-pde") {
                    cfg.pde = parse_pino_pde(pde_s)?;
                }
                let (train_set, grid) = prepare_pino_snapshots(&set, req_nx, req_ny)?;
                if let PinoGrid::Grid2d { nx, ny, .. } = &grid {
                    cfg.modes_x = cfg.modes_x.min((*nx / 2).max(1));
                    cfg.modes_y = cfg.modes_y.min((*ny / 2).max(1));
                } else if let PinoGrid::Grid1d { n, .. } = &grid {
                    cfg.modes_x = cfg.modes_x.min((*n / 2).max(1));
                }
                let rom = PinoModel::from_snapshots(&train_set, grid, cfg)?;
                rom.save(&out)?;
                text.push_str(&rom.summary());
                text.push('\n');
            } else {
                let opts = FieldRomOptions {
                    pod: pod_opts,
                    kind: parse_kind(kind_str)?,
                    ..Default::default()
                };
                let rom = FieldRom::from_snapshots(&set, Some(set.param_bounds()), &opts)?;
                rom.save(&out)?;
                text.push_str(&field_summary(&rom));
            }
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
        RomFile::Pino(pf) => Ok(PinoModel::from_file(pf)?.summary()),
    }
}

/// Maps a [`SnapshotSet`] onto a structured [`PinoGrid`]: planar 2D surface meshes (`pde_field_2d`) are
/// resampled via barycentric triangle interpolation onto a regular `nx x ny` grid (avoiding feeding
/// unordered FEM nodes into a 1D FFT), while 1D or explicit `(nx, ny)` vectors use their native grid.
fn prepare_pino_snapshots(
    set: &super::snapshots::SnapshotSet,
    req_nx: Option<usize>,
    req_ny: Option<usize>,
) -> Result<(super::snapshots::SnapshotSet, PinoGrid), String> {
    use super::snapshots::{FieldLocation, FieldMesh};
    if let Some(mesh) = &set.meta.mesh
        && !mesh.tris.is_empty()
        && mesh.nodes.len() == set.n_dof
    {
        let (mut x_lo, mut x_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut y_lo, mut y_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut z_lo, mut z_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &[x, y, z] in &mesh.nodes {
            x_lo = x_lo.min(x);
            x_hi = x_hi.max(x);
            y_lo = y_lo.min(y);
            y_hi = y_hi.max(y);
            z_lo = z_lo.min(z);
            z_hi = z_hi.max(z);
        }
        let planar_2d = (z_hi - z_lo).abs() <= 1e-6 * (x_hi - x_lo).max(y_hi - y_lo).max(1.0);
        if !planar_2d {
            return Err("PINO training currently supports 1D and planar 2D fields; for 3D surface meshes use --kind gp|pce|rbf|mlp".into());
        }
        let nx = req_nx.unwrap_or(24).max(4);
        let ny = req_ny.unwrap_or(16).max(4);
        let grid = PinoGrid::Grid2d {
            nx,
            ny,
            domain_x: (x_lo, x_hi),
            domain_y: (y_lo, y_hi),
            periodic_x: false,
            periodic_y: false,
        };
        let xs = grid.coords_x();
        let ys = grid.coords_y();
        let mut weights: Vec<([usize; 3], [f64; 3])> = Vec::with_capacity(nx * ny);
        for &gx in &xs {
            for &gy in &ys {
                let mut hit: Option<([usize; 3], [f64; 3])> = None;
                for &[a, b, c] in &mesh.tris {
                    let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                    let (pa, pb, pc) = (mesh.nodes[ia], mesh.nodes[ib], mesh.nodes[ic]);
                    let den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1]);
                    if den.abs() <= 1e-30 {
                        continue;
                    }
                    let w0 = ((pb[1] - pc[1]) * (gx - pc[0]) + (pc[0] - pb[0]) * (gy - pc[1])) / den;
                    let w1 = ((pc[1] - pa[1]) * (gx - pc[0]) + (pa[0] - pc[0]) * (gy - pc[1])) / den;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                        hit = Some(([ia, ib, ic], [w0.clamp(0.0, 1.0), w1.clamp(0.0, 1.0), w2.clamp(0.0, 1.0)]));
                        break;
                    }
                }
                if let Some(h) = hit {
                    weights.push(h);
                } else {
                    let mut best = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for (idx, &[nx_p, ny_p, _]) in mesh.nodes.iter().enumerate() {
                        let d2 = (nx_p - gx).powi(2) + (ny_p - gy).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = idx;
                        }
                    }
                    weights.push(([best, best, best], [1.0, 0.0, 0.0]));
                }
            }
        }
        let mut reg_nodes = Vec::with_capacity(nx * ny);
        for &gx in &xs {
            for &gy in &ys {
                reg_nodes.push([gx, gy, 0.0]);
            }
        }
        let mut reg_tris = Vec::with_capacity((nx - 1) * (ny - 1) * 2);
        for ix in 0..(nx - 1) {
            for iy in 0..(ny - 1) {
                let p00 = (ix * ny + iy) as u32;
                let p10 = ((ix + 1) * ny + iy) as u32;
                let p01 = p00 + 1;
                let p11 = p10 + 1;
                reg_tris.push([p00, p10, p11]);
                reg_tris.push([p00, p11, p01]);
            }
        }
        let mut out = set.clone();
        out.n_dof = nx * ny;
        out.meta.location = FieldLocation::Nodes;
        out.meta.mesh = Some(FieldMesh { nodes: reg_nodes, tris: reg_tris });
        out.snapshots = set
            .snapshots
            .iter()
            .map(|snap| {
                weights
                    .iter()
                    .map(|([i0, i1, i2], [w0, w1, w2])| w0 * snap[*i0] + w1 * snap[*i1] + w2 * snap[*i2])
                    .collect()
            })
            .collect();
        return Ok((out, grid));
    }
    if let (Some(nx), Some(ny)) = (req_nx, req_ny) {
        if nx * ny != set.n_dof {
            return Err(format!("--pino-nx {nx} * --pino-ny {ny} = {} does not match snapshot DOF {}", nx * ny, set.n_dof));
        }
        let grid = PinoGrid::Grid2d {
            nx,
            ny,
            domain_x: (0.0, 1.0),
            domain_y: (0.0, 1.0),
            periodic_x: false,
            periodic_y: false,
        };
        return Ok((set.clone(), grid));
    }
    let grid = PinoGrid::Grid1d { n: set.n_dof, domain: (0.0, 1.0), periodic: false };
    Ok((set.clone(), grid))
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
        (RomFile::Pino(pf), "h") => PinoModel::from_file(pf)?.export_c99(&prefix).into_bytes(),
        (RomFile::Pino(_), _) => {
            return Err("PINO ONNX export is not supported in opset 17 (lacks portable complex RFFT); use --format c99 or load the .omprom directly".into());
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
