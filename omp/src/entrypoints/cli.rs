//! Headless runner: `omp-cli list [physics] [--complexity c] [--dim d]`, `omp-cli run <demo number | demo id | model.json> [--case N] [--restart state.omps] [--checkpoint state.omps]`,
//! `omp-cli doe <model.json|demo_id> [--out <file.ompr>] [--json]`,
//! `omp-cli opt <model.json|demo_id> [--out <file.ompr>] [--json]`,
//! `omp-cli mc <model.json|demo_id> [--out <file.ompr>] [--json]`,
//! `omp-cli diff <a.omp.json|a.ompr|demo> <b.omp.json|b.ompr|demo> [--md] [--json] [--kpi-tol 1e-3] [--fail-on-regression] [--out <path>]`,
//! `omp-cli scorecard [--list] [--domain <filter>] [--md] [--json] [--timeout <sec>] [--out <path>]`,
//! `omp-cli info [--require-cantera] [--require-gpu] [--require-lbm] [--require-mpm] [--require-vbd]` (library versions), `omp-cli cfd-devices` (compute devices of `omp-lbm`), `omp-cli check <demo | model.json>` (validation rules), `omp-cli export [--format csv|vtu|hdf5|touchstone|spice|glb|html3d|json] --input <model.json|results.ompr|demo> --output <path> [--case N]`.
//! `omp-cli post [file.ompr] --mode <mac|clt|expr> [options]`, `omp-cli psycho <file.ompr> [--channel <comp|name>] [--field free|diffuse]`, `omp-cli cad <file.urdf|3mf|stl|obj> [--migrate] [--interference] [--convert-out <out.omp.json>]`.
//! `omp-cli export-fmu <example | model.json> [<out.fmu>] [--fmi 2|3] [--case N] [--inputs a;b] [--outputs a;b] [--params a;b] [--id name] [--binary lib] [--require-binary]` writes the model as a Co-Simulation FMU.
//! `omp-cli render <example | model.json | results.ompr> --out <png> [--frame N | --all-frames | --frames first:last[:step]] [--preset raster|enhanced|pt|offline] [--size WxH] [--spp N] [--camera <json>] [--camera-path orbit|keyframes.json|follow:<body>] [--format png|png16|exr] [--aovs albedo,normal,depth,value] [--video mp4|gif] [--oidn] [--baseline-cam 0|1] [--mag3d <layers|json|none>] [--env <spec>] [--run]` writes stills (PNG, 16-bit PNG or OpenEXR), image sequences and videos of the 3D scene without a window, with a JSON sidecar per image.
//! `omp-cli post3d <map|calc|vortex|probe|diff|demo> key=value ...` (field mapping, field calculator, vortex cores, probes, case diff of 3D results),
//! `omp-cli daq|calibrate|efficiency-map|drive-cycle|report ...` (measurement import, calibration, PM machine efficiency maps and drive cycles, report templates).
//! `run … --save out.ompr [--export out.csv]` writes the model/results and optionally runs scientific/EDA export; `omp-cli show out.ompr`
//! summarizes a saved model with results.
//! `omp-cli audio <saved.ompr | demo | model.json> [out_dir] [--source TEXT] [--seconds S]
//! [--speed X] [--from T] [--excitation impulse|white|pink|sweep|harmonic] [--f0 HZ] [--rate HZ]
//! [--calibrated PA] [--dry] [--variation PCT] [--noise-db DB] [--room PCT]` writes WAV clips of the acoustic results (running the model first unless
//! it is a saved result file); without an output folder it lists the audio sources.

use crate::demos::demos;
use crate::export::{
    self, CsvOptions, ExportFormat, SpiceOptions, TouchstoneFormat, TouchstoneFreqUnit, TouchstoneOptions,
    TouchstoneParam, VtkExtendedOptions, VtkExtendedSource, VtkOptions,
};
use crate::model::{Project, StudyKind};
use crate::opt::{EvalStatus, McMsg, MonteCarloResult, OptMsg, OptimizationResult};
use std::path::Path;
use std::sync::atomic::AtomicBool;

struct LoadedModel {
    project: Project,
    results: Vec<crate::run::CaseResult>,
    opt_result: Option<OptimizationResult>,
    mc_result: Option<MonteCarloResult>,
}

fn migrate_and_warn(p: &mut Project) {
    let forward = p.format > crate::model::FORMAT;
    for m in crate::migrate::migrate(p) {
        if forward {
            eprintln!("{m}");
        } else {
            eprintln!("migrated: {m}");
        }
    }
}

fn load_full(arg: &str) -> Result<LoadedModel, String> {
    if Path::new(arg).is_file() {
        let (mut p, results, opt_result, mc_result) = crate::run::load_file_full(Path::new(arg))?;
        migrate_and_warn(&mut p);
        return Ok(LoadedModel { project: p, results, opt_result, mc_result });
    }
    if let Ok(i) = arg.parse::<usize>() {
        let d = demos();
        return d
            .get(i)
            .map(|d| LoadedModel { project: (d.build)(), results: Vec::new(), opt_result: None, mc_result: None })
            .ok_or_else(|| format!("no demo {i}"));
    }
    if let Some(d) = demos().into_iter().find(|d| d.id == arg) {
        return Ok(LoadedModel { project: (d.build)(), results: Vec::new(), opt_result: None, mc_result: None });
    }
    let (mut p, results, opt_result, mc_result) = crate::run::load_file_full(Path::new(arg))?;
    migrate_and_warn(&mut p);
    Ok(LoadedModel { project: p, results, opt_result, mc_result })
}

fn load(arg: &str) -> Result<Project, String> {
    load_full(arg).map(|m| m.project)
}

/// Runs `cases` of `p` (at the same time where the cores allow, see `crate::run::CasePlan`), handing the log
/// lines of every case to `log` while they run; the results come back in case order.
fn run_cases_collect(p: &Project, cases: &[usize], log: impl FnMut(usize, &str)) -> Vec<crate::run::CaseResult> {
    run_cases_collect_with_mode(p, cases, crate::run::EvalMode::Full, log)
}

/// Like [`run_cases_collect`], selecting `EvalMode::Full` or `EvalMode::KpiOnly`.
fn run_cases_collect_with_mode(
    p: &Project,
    cases: &[usize],
    mode: crate::run::EvalMode,
    mut log: impl FnMut(usize, &str),
) -> Vec<crate::run::CaseResult> {
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut all = vec![];
    std::thread::scope(|s| {
        let cancel = &cancel;
        s.spawn(move || crate::run::run_cases_with_mode(p, cases, mode, cancel, &tx, false));
        // the loop ends when the runner has returned and dropped its sender
        for m in rx {
            match m {
                crate::run::RunMsg::Log { case, line } => log(case, &line),
                crate::run::RunMsg::Done(r) => all.push(*r),
                _ => {}
            }
        }
    });
    all.sort_by_key(|r| r.case);
    all
}

/// Returns `true` when post-run physics analysis (`STOP` optics or FE stress-tensor fatigue)
/// requires 3D snapshots even when no `--save` / `--export` / `--render` flag was passed.
fn project_needs_full_frames(p: &Project) -> bool {
    if p.study.store_stress_tensor == Some(true) {
        return true;
    }
    let text = format!("{} {}", p.name, p.description).to_ascii_lowercase();
    let proj_opt = (text.contains("stop")
        && (text.contains("optical")
            || text.contains("lidar")
            || text.contains("telescope")
            || text.contains("athermal")))
        || text.contains("lidar optical barrel")
        || text.contains("optical_prescription");
    let has_stop_fe = |comps: &[crate::model::Component]| {
        comps.iter().any(|c| {
            if !matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "fe_plate") {
                return false;
            }
            let nl = c.name.to_ascii_lowercase();
            let note = c.note.to_ascii_lowercase();
            note.contains("stop_optics")
                || note.contains("optical_prescription")
                || nl.contains("opticalbarrel")
                || nl.contains("optical_barrel")
                || nl.contains("telescopemirror")
                || (proj_opt
                    && (nl.contains("optical")
                        || nl.contains("mirror")
                        || nl.contains("lens")
                        || nl.contains("barrel")))
        })
    };
    has_stop_fe(&p.components) || p.subs.iter().any(|s| has_stop_fe(&s.components))
}

/// One entry per command: the single source of the top-level help (one line each) and of `omp-cli help <command>`.
struct CommandHelp {
    name: &'static str,
    /// argument synopsis for the one-line top-level entry
    synopsis: &'static str,
    /// one-line purpose for the top-level entry
    purpose: &'static str,
    /// the full help text of the command (`%PHYSICS%` is replaced by the physics names)
    long: &'static str,
}

const COMMANDS: &[CommandHelp] = &[
    CommandHelp {
        name: "list",
        synopsis: r#"[physics] [--complexity C] [--dim D] [--ids|--json]"#,
        purpose: r#"the built-in examples (ids, JSON, or the full table)"#,
        long: r#"  list [physics] [--complexity simple|intermediate|advanced|flagship] [--dim 0D|1D|2D|3D] [--ids | --json]
                                         the built-in examples (physics: %PHYSICS%)
                                         --ids prints one example id per line and nothing else; --json prints an array of
                                         {id, dim, topic, title, physics, complexity}; both combine with the filters"#,
    },
    CommandHelp {
        name: "info",
        synopsis: r#"[--json [--section <id>[,..]] [--probe-helpers] [--redact]] [--require <id>[,..]] [--require-cantera|gpu|lbm|mpm|vbd|mkl]"#,
        purpose: r#"versions, capabilities report, GPU diagnostics, linear-algebra backend, data folders"#,
        long: r#"  info [--json] [--section <id>[,..]] [--probe-helpers] [--redact] [--require <id>[,..]]
       [--require-cantera] [--require-gpu] [--require-lbm] [--require-mpm] [--require-vbd] [--require-mkl]
                                         versions, GPU diagnostics, the sparse / dense linear-algebra backend (mkl, accelerate or
                                         faer) and data folders of the loaded libraries; --json prints the capabilities report
                                         (schema omp-capabilities-v1; never starts a helper unless --probe-helpers is given;
                                         --section limits it to the named groups or top-level sections; --redact replaces the
                                         home and package folders in paths and drops the executable path); --require <id>
                                         exits 9 and lists every id (backend or group) that is not available;
                                         --require-mkl exits 8 unless the build has the MKL backend (macOS builds use Accelerate)"#,
    },
    CommandHelp {
        name: "licenses",
        synopsis: r#""#,
        purpose: r#"license, third-party notices and acknowledgements"#,
        long: r#"  licenses                               license of OpenMultiPhysics, third-party notices and acknowledgements"#,
    },
    CommandHelp {
        name: "oidn-install",
        synopsis: r#""#,
        purpose: r#"download Intel Open Image Denoise (opt-in, ~50 MB)"#,
        long: r#"  oidn-install                           download Intel Open Image Denoise (opt-in, ~50 MB)"#,
    },
    CommandHelp {
        name: "cfd-devices",
        synopsis: r#""#,
        purpose: r#"compute devices omp-lbm sees (CUDA / wgpu)"#,
        long: r#"  cfd-devices                            compute devices omp-lbm sees (CUDA / wgpu)"#,
    },
    CommandHelp {
        name: "render-caps",
        synopsis: r#""#,
        purpose: r#"graphics adapters as the renderer sees them (JSON)"#,
        long: r#"  render-caps                            graphics adapters as the renderer sees them (JSON): geometry path (mesh shaders / compute / CPU),
                                         tracing tier (ray queries / compute BVH), mesh and storage limits, and the adapter that would be used"#,
    },
    CommandHelp {
        name: "geom-check",
        synopsis: r#"[<out_dir>]"#,
        purpose: r#"GPU geometry check (mesh shaders vs compute vs CPU)"#,
        long: r#"  geom-check [<out_dir>]                 check of the GPU geometry: mesh shaders vs compute vs CPU frame times and images,
                                         GPU isosurface against the CPU one (JSON; exit 1 unless it passes)"#,
    },
    CommandHelp {
        name: "export-usd",
        synopsis: r#"<model> --out <file.usda> [options]"#,
        purpose: r#"OpenUSD (.usda) export of the 3D scene"#,
        long: r#"  export-usd <example | model.json | results.ompr> --out <file.usda> [--frames all|last|N|first:last[:step]] [--size WxH] [--camera <file.json | '{...}'>] [--fps N] [--no-lights] [--run]
                                         OpenUSD (.usda) export of the 3D scene: meshes with time-sampled points and vertex colors, spheres, lines,
                                         UsdPreviewSurface materials (+ textures copied to textures/), camera and lights; for Omniverse, Blender, Houdini"#,
    },
    CommandHelp {
        name: "render-check",
        synopsis: r#"[--out <dir>] [--only <check>] [--quick]"#,
        purpose: r#"path tracer self-checks (JSON, exit code 3 on failure)"#,
        long: r#"  render-check [--out <dir>] [--only furnace|lambert|bvh|crack|determinism|colormap|hdri|g3|volume|denoise|refit|export|materials|usd|all] [--quick]
                                         checks of the path tracer (white furnace, Lambert plane under a sun, BVH traversal against
                                         brute force, watertightness, determinism, colormap fidelity, environment-map sampling) and the
                                         volume checks (Gaussian blob, slab, color ramp, single scattering against analytic values); materials:
                                         glass furnace, an IOR 1 sphere is invisible, texture lookup, emission, the default environment is the
                                         key light bit for bit, an unshadowed shadow catcher equals the background; JSON on stdout, exit
                                         code 3 unless every selected check passes (all: every check except g3 and usd; needs a GPU
                                         adapter with compute shaders, usd needs none)"#,
    },
    CommandHelp {
        name: "render",
        synopsis: r#"<model|results.ompr> --out <png> [options]"#,
        purpose: r#"headless still, frame sequence or video of the 3D scene"#,
        long: r#"  render <example | model.json | results.ompr> --out <png> [--frame N | --all-frames | --frames first:last[:step]] [--preset raster|enhanced|pt|offline]
      [--size WxH] [--spp N] [--camera <file.json | '{...}'>] [--baseline-cam 0|1] [--mag3d <layers | json | none>] [--run]
      [--format png|png16|exr] [--aovs albedo,normal,depth,value|all] [--oidn] [--repeat-frame N]
      [--camera-path orbit[:turns[:elevation]] | <keyframes.json> | follow:<body>[:dx,dy,dz]] [--video mp4|gif] [--fps N] [--crf N]
      [--color-mode data|flat|cinematic] [--max-depth N] [--seed N] [--time-budget <s>] [--exposure <EV>]
      [--volume auto|none|speed|vorticity|qcrit|temperature|pressure|<extra>|bmag|hmag|jmag|<json>] [--volume-opacity k] [--no-cfd-box]
      [--env default|studio|hdri:<studio|overcast|sunny|industrial|file.hdr|file.exr>[,intensity=k][,rot=deg][,sun=on|off][,ground=none|plane|catcher]]
                                         headless still of the 3D scene (no window): the initial state of a model (no simulation), the stored
                                         frames of a results file (last frame unless --frame N; --all-frames writes <out>_0000.png ...), or the
                                         frames of a fresh run (--run runs case 0 first when the model has no results). Presets: raster (software
                                         z-buffer, needs no GPU); pt (progressive compute-shader path tracer, 6 path vertices, --spp default 64),
                                         offline (16 path vertices, --spp default 256) and enhanced (the path tracer of the live view with 2 path
                                         vertices and the a-trous denoiser, --spp default 16). --time-budget <s> stops pt and offline from adding
                                         samples after that many seconds (--spp is still the upper limit; enhanced ignores it).
                                         --max-depth N sets the path vertices and --seed N the random seed. The path
                                         tracer colors fields per hit from the colormap (--color-mode data, the default for fields: Lambert
                                         shading normalized to 1, identity tone curve; flat: the legend color on every face; cinematic: AgX
                                         with --exposure EV, the default without a field). --size defaults to 1280x720; --spp does not
                                         affect raster. --camera is JSON with eye / target / up [m], fov [deg], ortho (true | visible height
                                         [m]) or the orbit yaw / pitch [deg], dist [m] (default: the thumbnail view of the whole model). --baseline-cam
                                         takes the fixed camera 0 (thumbnail) or 1 (orthographic, every scene generator exercised) of the scene
                                         check, as the viewer draws it. --mag3d sets the display of the 3D magnetics domains of a results file
                                         (drawn by default: surface, slice and vectors): a comma list of surface, slice, vectors, streamlines,
                                         isosurface, or JSON of the magnetics panel options (field bmag|bx|by|bz|hmag|hx|hy|hz|jmag|loss|energy|phi,
                                         slice_axis, slice_pos, vector_h, n_streamlines, iso_frac, animate_harmonic, phase [rad], ...), or none.
                                         --volume (path tracer presets): the scalar of the CFD domains (or the 3D magnetics) drawn as an
                                         emitting and absorbing medium with the colormap of the legend (auto: |vorticity| of the flow
                                         domains, and the water surface of free-surface domains; none: only the box outlines), or JSON
                                         with the keys field, opacity, tf ({colormap, range, opacity: [[u, alpha], ...], unit_distance,
                                         density_scale, albedo, emission, anisotropy}), liquid, liquid_absorption and shadows;
                                         --volume-opacity scales its extinction. Flow-only CFD results render their boxes and volume.
                                         --env (path tracer presets; the raster ignores it with a warning): the lighting environment.
                                         default is the key light and sky of the viewer; studio a soft studio map with a soft key from the
                                         viewer's light direction; hdri:<id or file> one of the bundled CC0 maps or an equirectangular .hdr /
                                         .exr (z up, relative to the model file), shown as the background. intensity scales the light at the
                                         exposure of intensity 1, rot turns the map about z [deg], sun=off clips the sun peak of a map (or
                                         removes the key light), ground adds a gray plane under the model or a shadow catcher (only the
                                         shadows, over the background; their opacity in the alpha of an EXR). Also JSON
                                         ({preset, intensity, rotation_deg, sun, ground}). Materials of the model (transmission, IOR,
                                         emission, texture maps) are used by the path tracer.
                                         Writes the PNG and <png>.json (preset, backend, size, spp, times,
                                         adapter, triangle / sphere / segment counts, camera).
                                         Export: --format png (default), png16 (16-bit PNG of the display image) or exr (32-bit float linear
                                         RGBA; with pt / offline the scene-referred radiance before the tone curve, the background transparent);
                                         --aovs adds the layers albedo (albedo.R/G/B), normal (normal.X/Y/Z, world), depth (depth.Z, camera
                                         distance in m, inf where nothing is hit) and value (value.V, the field in the units of the legend, NaN
                                         where none) to an EXR of a path tracer preset. --frames first:last[:step] (or --all-frames) writes
                                         <out>_0000.<ext>, ...; --camera-path orbit[:turns[:elevation deg]] (turntable around the model, whole
                                         turns loop), keyframes (JSON list of {t: simulation seconds, cam: {eye, target, up, fov, yaw,
                                         pitch, dist}}, a spline through the keys) or follow:<body name>[:dx,dy,dz] (body, mesh or particle cloud,
                                         offset in m) moves the camera over the frames. --video mp4 | gif (a sequence; the images are kept; mp4
                                         needs ffmpeg, gif does not and is scaled to at most 960 px wide; --fps default 30, --crf default 18,
                                         mp4 only) writes <out stem>.mp4 / .gif. --oidn denoises pt / offline images with Intel OIDN
                                         (guided by albedo and normal) when it is installed (omp-cli oidn-install), else it warns and does
                                         not denoise. --repeat-frame N repeats the one frame
                                         of a model without results N times: a turntable of a static model (--camera-path orbit --all-frames)."#,
    },
    CommandHelp {
        name: "check",
        synopsis: r#"<model>"#,
        purpose: r#"model check: errors and warnings (exit code 2 on errors)"#,
        long: r#"  check <example | model.json>           model check: errors and warnings (exit code 2 on errors)"#,
    },
    CommandHelp {
        name: "run",
        synopsis: r#"<model> [--case N] [--save out.ompr] [options]"#,
        purpose: r#"run the active cases, print results, optionally save / export"#,
        long: r#"  run <example | model.json> [--case N] [--save out.ompr] [--export <path>] [--export-format <fmt>]
      [--restart state.omps] [--checkpoint state.omps]
                                         run the active cases, print results, and optionally save / export;
                                         start from / write a state checkpoint (with several cases each
                                         case writes the same checkpoint: pick one with --case N)"#,
    },
    CommandHelp {
        name: "doe",
        synopsis: r#"<model> [--out <file.ompr>] [--json]"#,
        purpose: r#"Design of Experiments sampling"#,
        long: r#"  doe <model.json|demo_id> [--out <file.ompr>] [--json]     run Design of Experiments sampling"#,
    },
    CommandHelp {
        name: "opt",
        synopsis: r#"<model> [--out <file.ompr>] [--json]"#,
        purpose: r#"parametric optimization"#,
        long: r#"  opt <model.json|demo_id> [--out <file.ompr>] [--json]     run parametric optimization"#,
    },
    CommandHelp {
        name: "mc",
        synopsis: r#"<model> [--out <file.ompr>] [--json]"#,
        purpose: r#"Monte Carlo uncertainty quantification"#,
        long: r#"  mc <model.json|demo_id> [--out <file.ompr>] [--json]      run Monte Carlo uncertainty quantification"#,
    },
    CommandHelp {
        name: "show",
        synopsis: r#"<saved.ompr>"#,
        purpose: r#"summarize a saved model with results"#,
        long: r#"  show <saved.ompr>                      summarize a saved model with results"#,
    },
    CommandHelp {
        name: "diff",
        synopsis: r#"<a> <b> [--md] [--json] [options]"#,
        purpose: r#"semantic model and KPI regression diff (exit code 2 on regression)"#,
        long: r#"  diff <a.omp.json|a.ompr|demo> <b.omp.json|b.ompr|demo> [--md] [--json] [--kpi-tol 1e-3] [--fail-on-regression] [--out <path>]
                                         git-native semantic model and KPI regression diff (exit code 2 on regression)"#,
    },
    CommandHelp {
        name: "scorecard",
        synopsis: r#"[--list] [--domain <f>] [--md] [--json]"#,
        purpose: r#"open V&V accuracy scorecard over the built-in analytic benchmarks"#,
        long: r#"  scorecard [--list] [--domain <filter>] [--md] [--json] [--timeout <sec>] [--out <path>]
                                         public open V&V accuracy scorecard across 19 built-in analytic benchmarks"#,
    },
    CommandHelp {
        name: "chem-sensitivity",
        synopsis: r#"<mech.yaml> [options]"#,
        purpose: r#"per-reaction CVODES normalized kinetic sensitivities"#,
        long: r#"  chem-sensitivity <mech.yaml> [--phase <name>] [--fuel <F> --oxidizer <OX> --phi <1.0> | --x <mole> | --y <mass>] [--mode cp|cv] [--T <K>] [--p <Pa>] [--t-end <s> | --t-frac <0..1>] [--t-max <s>] [--species <SP>] [--top <N|all>] [--json]
                                         per-reaction CVODES normalized kinetic sensitivities S_T and S_Y"#,
    },
    CommandHelp {
        name: "export",
        synopsis: r#"<model> <file.json> | --input <model> --output <path> [options]"#,
        purpose: r#"model JSON, or CSV / VTU / VTKHDF / Touchstone / SPICE / glTF / HTML export"#,
        long: r#"  export <example | model.json> <file.json>                 write a model as JSON (legacy shorthand)
  export [--format csv|vtu|hdf5|touchstone|spice|glb|html3d|json] --input <model|results.ompr> --output <path> [--case N] [options]
                                         headless scientific & EDA export (CSV, VTK .vtu, VTKHDF .vtkhdf/.h5, Touchstone .s1p/.s2p, SPICE .cir, glTF .glb, offline WebGL2 .html)"#,
    },
    CommandHelp {
        name: "export-fmu",
        synopsis: r#"<model> [<out.fmu>] [options]"#,
        purpose: r#"FMI 2.0 / 3.0 Co-Simulation FMU of a transient model"#,
        long: r#"  export-fmu <example | model.json> [<out.fmu>] [--fmi 2|3] [--case N] [--inputs ..] [--outputs ..] [--params ..] [--id <name>] [--binary <lib>] [--require-binary]
                                         FMI 2.0 / 3.0 Co-Simulation FMU of a transient model (live controls = inputs, result channels = outputs, case parameters = parameters)"#,
    },
    CommandHelp {
        name: "post",
        synopsis: r#"[file.ompr] --mode <mac|clt|expr> [options]"#,
        purpose: r#"structural post-processing (MAC, CLT laminate, FE field expressions)"#,
        long: r#"  post [file.ompr] --mode <mac|clt|expr> [options] [--json]
                                         structural post-processing (MAC modal correlation, CLT laminate ABD/FPF, FE mesh field expressions)"#,
    },
    CommandHelp {
        name: "psycho",
        synopsis: r#"<results|model> [options]"#,
        purpose: r#"ISO 532-1 loudness, sharpness, roughness, fluctuation, tonality, SPL"#,
        long: r#"  psycho <file.ompr|demo|model.json> [--case N] [--channel <comp|name>] [--field free|diffuse] [--tv] [--epnl] [--json]
                                         ISO 532-1 Zwicker loudness, sharpness, roughness, fluctuation, tonality & A/C/Z SPL"#,
    },
    CommandHelp {
        name: "cad",
        synopsis: r#"<file.urdf|3mf|stl|obj> [options]"#,
        purpose: r#"CAD assembly inspection, migration, interference check, conversion"#,
        long: r#"  cad <file.urdf|3mf|stl|obj> [--migrate] [--interference] [--convert-out <out.omp.json>] [--json]
                                         CAD assembly inspection, Mate-to-Chrono migration, interference check & model conversion"#,
    },
    CommandHelp {
        name: "daq",
        synopsis: r#"<file.tdms|mf4|h5|csv>"#,
        purpose: r#"list the channels of a measurement file"#,
        long: r#"  daq <file.tdms|mf4|h5|csv>             list the channels of a measurement file (format detected from the content)"#,
    },
    CommandHelp {
        name: "rom",
        synopsis: r#"train|info|export|inspect|compile ..."#,
        purpose: r#"train / show / export ROMs, inspect / compile models for real-time"#,
        long: r#"  rom train|info|export|inspect|compile ...  train/show/export .omprom ROMs, or inspect/compile slow FE/CFD/gas models for real-time (omp-cli rom -h)"#,
    },
    CommandHelp {
        name: "calibrate",
        synopsis: r#"<model> [--data <file>] [options]"#,
        purpose: r#"fit case parameters to measured channels (95 % intervals)"#,
        long: r#"  calibrate <model> [--data <file>|project] [--setup setup.json] [--method auto|lbfgsb|neldermead|bo|adjoint|lm] [--max-evals N] [--span X] [--apply <out.ompr>] [--json]
                                         fit case parameters to measured channels (95 % confidence intervals)"#,
    },
    CommandHelp {
        name: "efficiency-map",
        synopsis: r#"<model> [options]"#,
        purpose: r#"PMSM torque-speed-efficiency map"#,
        long: r#"  efficiency-map <model> [--speed-max-rpm N] [--n-speed N] [--n-torque N] [--out dir] [--json]
                                         PMSM torque-speed-efficiency map (MTPA / field weakening / MTPV)"#,
    },
    CommandHelp {
        name: "drive-cycle",
        synopsis: r#"<model> [--cycle <name>] [options]"#,
        purpose: r#"energy on a drive cycle with the machine efficiency map"#,
        long: r#"  drive-cycle <model> [--cycle wltp|ftp75|us06|nedc] [--vehicle key=value,...] [--json]
                                         energy on a drive cycle with the machine efficiency map"#,
    },
    CommandHelp {
        name: "report",
        synopsis: r#"<template.md> [options]"#,
        purpose: r#"render a pointer template into Markdown, HTML and plots"#,
        long: r#"  report <template.md> [--model <model|results>] [--case N] [--cycle wltp|...] [--out dir] [--name base] [--strict]
                                         render a pointer template into Markdown, HTML and PNG / SVG plots"#,
    },
    CommandHelp {
        name: "post3d",
        synopsis: r#"<map|calc|vortex|probe|diff|demo> key=value ..."#,
        purpose: r#"3D field post-processing"#,
        long: r#"  post3d <map|calc|vortex|probe|diff|demo> key=value ...
                                         3D field post-processing: non-conformal mapping, field calculator, Q / lambda2 vortex cores, probes, case diff"#,
    },
    CommandHelp {
        name: "pcb",
        synopsis: r#"[<board>] [--fidelity L0..L3] [options]"#,
        purpose: r#"PCB layout physics inspection, evaluation and review"#,
        long: r#"  pcb [<board.kicad_pcb|board.xml|sample_mixed_signal>] [--fidelity L0|L1|L2|L3] [--board-type <t>] [--intent <file.json>] [--nets a,b] [--rails r1,r2] [--wall-budget <s>] [--review] [--json] [--out <path>]
                                         PCB layout physics inspection, L0-L3 evaluation, and severity-ranked review"#,
    },
    CommandHelp {
        name: "topopt",
        synopsis: r#"<saved.ompr> [options]"#,
        purpose: r#"topology optimization archive inspection, mesh export, benchmark"#,
        long: r#"  topopt <saved.ompr> [--case N] [--list] [--export <file.stl|3mf|obj>] [--candidate N] [--format stl_binary|3mf|obj] [--json] [--out <path>] | --bench [--samples N] [--json] [--out <path>]
                                         topology optimization archive inspection, 3D mesh export, and rebuild benchmark"#,
    },
    CommandHelp {
        name: "plc",
        synopsis: r#"<program|model|demo> [options]"#,
        purpose: r#"IEC 61131-3 PLC program check, I/O inspection, interlock verification"#,
        long: r#"  plc <program.st|ld|sfc|model.json|saved.ompr|demo> [--lang st|ld|sfc] [--component <name>] [--steps <steps.json>] [--faults <faults.json>] [--json] [--out <path>]
                                         IEC 61131-3 PLC program check, I/O inspection, and interlock verification"#,
    },
    CommandHelp {
        name: "reliability",
        synopsis: r#"<saved.ompr|model|demo> [options]"#,
        purpose: r#"reliability monitors, fatigue life, FE stress-tensor damage"#,
        long: r#"  reliability <saved.ompr|model.json|demo> [--case N] [--channel <comp|name>] [--spec <json|file.json>] [--method <m>] [--part <fe_part>] [--sf <Pa>] [--b <exp>] [--mean-correction <name>] [--json] [--out <path>]
                                         reliability monitors, fatigue life, and FE stress-tensor damage summary"#,
    },
    CommandHelp {
        name: "life",
        synopsis: r#"<saved.ompr> '<json>'"#,
        purpose: r#"fatigue / damage of a result channel"#,
        long: r#"  life <saved.ompr> '<json>'             fatigue / damage of a result channel (arguments of the fatigue_analysis tool)"#,
    },
    CommandHelp {
        name: "visuals",
        synopsis: r#"<model>"#,
        purpose: r#"assembly diagnostics (visual entities, joint locations)"#,
        long: r#"  visuals <example | model.json>         assembly diagnostics (visual entities, joint locations)"#,
    },
    CommandHelp {
        name: "audio",
        synopsis: r#"<results|model> [out_dir] [options]"#,
        purpose: r#"WAV clips of acoustic results"#,
        long: r#"  audio <saved.ompr | example | model.json> [out_dir] [options]   WAV clips of acoustic results (see the README)"#,
    },
    CommandHelp {
        name: "attest",
        synopsis: r#"<list|keygen|run|check> ..."#,
        purpose: r#"hash-signed evidence packs; `certify` is a deprecated alias"#,
        long: r#"  attest <list|keygen|run|check> ...     hash-signed evidence packs (UL 9540A, IPC-2152, EN 14825, IEEE 1547 check sets); `attest --help`; `certify` is a deprecated alias"#,
    },
    CommandHelp {
        name: "pkg",
        synopsis: r#"<init|publish|install|search|info|list|remove|verify|import> ..."#,
        purpose: r#"package registry for subassemblies, materials, models"#,
        long: r#"  pkg <init|publish|install|search|info|list|remove|verify|import> ...   package registry (folder, Git, OCI) for subassemblies, materials, models; `pkg --help`"#,
    },
    CommandHelp {
        name: "cluster",
        synopsis: r#"<slurm|endpoints> ..."#,
        purpose: r#"Slurm launcher for a personal omp-worker pool"#,
        long: r#"  cluster <slurm|endpoints> ...  Slurm launcher for a personal omp-worker pool; `cluster --help`"#,
    },
    CommandHelp {
        name: "worker-run",
        synopsis: r#"<model> --workers url[,url] [options]"#,
        purpose: r#"run the cases on omp-worker daemons"#,
        long: r#"  worker-run <model|example> --workers url[,url] [--cases 0,1] [--timeout s]   run the cases on omp-worker daemons"#,
    },
    CommandHelp {
        name: "stream",
        synopsis: r#"<model> [--endpoint URI]... [options]"#,
        purpose: r#"stream a real-time run (WebSocket / MQTT)"#,
        long: r#"  stream <model> [--endpoint URI]... [--rate HZ] [--speed X] [--format json|bin|cdr]   stream a real-time run (WebSocket / MQTT)"#,
    },
    CommandHelp {
        name: "mcp",
        synopsis: "[--headless] [--compact] [--connect PORT] [--print-config]",
        purpose: "the MCP server on stdio (same as omp-mcp)",
        long: "  mcp [--headless] [--compact] [--connect PORT] [--print-config]\n                                         the MCP server for AI assistants on stdio, same as omp-mcp (options: omp-cli mcp --help)",
    },
    CommandHelp {
        name: "server",
        synopsis: "[options]",
        purpose: "the single-user server (same as omp-server)",
        long: "  server [options]                       the single-user server, same as omp-server (options: omp-cli server --help)",
    },
    CommandHelp {
        name: "worker",
        synopsis: "[options]",
        purpose: "the remote worker (same as omp-worker)",
        long: "  worker [options]                       the remote worker, same as omp-worker (options: omp-cli worker --help)",
    },
    CommandHelp {
        name: "import-usd",
        synopsis: "<scene.usda> --out <model.json>",
        purpose: "convert an OpenUSD scene to a model",
        long: "  import-usd <scene.usda> --out <model.json>\n                                         convert an OpenUSD scene to a model",
    },
    CommandHelp {
        name: "import-robot",
        synopsis: "<robot.(xml|urdf|usda)> --out <model.json> [options]",
        purpose: "convert a robot description to a model",
        long: "  import-robot <robot.(xml|urdf|usda)> --out <model.json> [--controller none|ik|onnx] [--contact-sensors] [--name <name>]\n                                         convert a robot description to a model",
    },
];

/// Global flag shown below the command list.
const GLOBAL_FLAGS_HELP: &str = "--allow-cad-scripts                    opt in to running external CAD script generators (disabled by default; also OMP_ALLOW_CAD_SCRIPTS=1)";

const USAGE_HEAD: &str = "usage: omp-cli <command> [arguments]";

/// The physics names accepted by `list` (the `%PHYSICS%` of the help texts).
fn physics_names() -> String {
    crate::library::Physics::ALL
        .iter()
        .map(|p| p.name().split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_lowercase())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Top-level help: one line per command (name, argument synopsis, purpose).
fn usage_text() -> String {
    let heads: Vec<String> = COMMANDS
        .iter()
        .map(|c| if c.synopsis.is_empty() { c.name.to_string() } else { format!("{} {}", c.name, c.synopsis) })
        .collect();
    let w = heads.iter().map(|h| h.chars().count()).max().unwrap_or(0).min(64);
    let mut out = format!("{USAGE_HEAD}\n\n");
    for (c, h) in COMMANDS.iter().zip(&heads) {
        let pad = w.saturating_sub(h.chars().count());
        out.push_str(&format!("  {h}{}  {}\n", " ".repeat(pad), c.purpose));
    }
    out.push_str(&format!(
        "\nGlobal opt-in flags:\n  {GLOBAL_FLAGS_HELP}\n\nAn example is its number or id from `omp-cli list`. \
         `omp-cli help <command>` or `omp-cli <command> --help` prints the full help of one command."
    ));
    out
}

/// Full help of one command: its entry of [`COMMANDS`], then the usage text of its own parser when it has one.
/// Runs one of the service tools of the multi-call executable (`omp-cli stream | mcp | server | worker ...`): the
/// `omp-<tool>` executable when one is installed next to this program, otherwise this executable again under that
/// tool's name (`OMP_MULTICALL`), so the tools also work from a build tree that has only `omp-cli`.
fn run_service_tool(tool: &str, rest: &[String]) -> ! {
    let name = if cfg!(windows) { format!("omp-{tool}.exe") } else { format!("omp-{tool}") };
    let sibling = crate::platform::roots().into_iter().map(|r| r.join(&name)).find(|p| p.exists());
    let mut cmd = match sibling {
        Some(p) => {
            let mut c = std::process::Command::new(p);
            c.env_remove("OMP_MULTICALL");
            c
        }
        None => match std::env::current_exe() {
            Ok(me) => {
                let mut c = std::process::Command::new(me);
                c.env("OMP_MULTICALL", tool);
                c
            }
            Err(e) => {
                eprintln!("cannot run {name}: this executable was not found ({e})");
                std::process::exit(2)
            }
        },
    };
    cmd.args(rest);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let e = cmd.exec();
        eprintln!("cannot run {name}: {e}");
        std::process::exit(2)
    }
    #[cfg(not(unix))]
    match cmd.status() {
        Ok(st) => std::process::exit(st.code().unwrap_or(1)),
        Err(e) => {
            eprintln!("cannot run {name}: {e}");
            std::process::exit(2)
        }
    }
}

fn command_help(name: &str) -> Option<String> {
    let c = COMMANDS.iter().find(|c| c.name == name)?;
    let mut out = c.long.replace("%PHYSICS%", &physics_names());
    let extra: Option<String> = match name {
        "export" => Some(export_usage().to_string()),
        "diff" => Some(diff_usage().to_string()),
        "scorecard" => Some(scorecard_usage().to_string()),
        "post" => Some(post_usage().to_string()),
        "psycho" => Some(psycho_usage().to_string()),
        "cad" => Some(cad_usage().to_string()),
        "export-fmu" => Some(export_fmu_usage().to_string()),
        "daq" | "calibrate" | "efficiency-map" | "drive-cycle" | "report" => Some(studies_usage().to_string()),
        "pcb" => Some(pcb_usage().to_string()),
        "topopt" => Some(topopt_usage().to_string()),
        "plc" => Some(plc_usage().to_string()),
        "reliability" => Some(reliability_usage().to_string()),
        "attest" => Some(crate::attest::usage().to_string()),
        "pkg" => Some(crate::pkg::usage().to_string()),
        "cluster" => Some(crate::cloud::cluster::usage().to_string()),
        _ => None,
    };
    if let Some(x) = extra {
        out.push_str("\n\n");
        out.push_str(&x);
    }
    Some(out)
}

/// Loads the example / model named on the command line (preserving any stored results), or says why not and exits.
fn load_full_or_exit(arg: Option<&String>) -> LoadedModel {
    let a = arg.map(|s| s.as_str()).unwrap_or("0");
    load_full(a).unwrap_or_else(|e| {
        let hint = if Path::new(a).exists() || a.parse::<usize>().is_ok() {
            ""
        } else {
            " (an example number or id from `omp-cli list`, or a model file)"
        };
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
    vtk_ext: VtkExtendedOptions,
    all_domains: bool,
    glb_all_scalars: bool,
    touchstone: TouchstoneOptions,
    spice: SpiceOptions,
    viewer_mode: crate::html3d::HtmlViewerMode,
    quantities: Option<Vec<String>>,
    initial_field: Option<String>,
}

fn export_usage() -> &'static str {
    "usage: omp-cli export [--format csv|vtu|hdf5|touchstone|spice|glb|html3d|json] --input <model.json|results.ompr|demo> --output <path> [--case N] [options]\n\
     \n\
     Positional shorthand: omp-cli export <input> <output> [--format <fmt>] [options]\n\
     \n\
     Common options:\n\
       --format <csv|vtu|hdf5|touchstone|spice|glb|html3d|json>  export format (inferred from --output extension when omitted)\n\
       --input <path|demo>                        model .json, saved .ompr, or example id/number\n\
       --output <path>                            destination file path\n\
       --case <N>                                 case index (CSV/multi-case HDF5 default: all cases; VTU/Touchstone/SPICE/GLB/HTML3D default: 0)\n\
       --run / --no-run                           force running study / forbid auto-run when input has no stored results\n\
     CSV options:\n\
       --channels <a,b,...>                       comma-separated channel/curve/spectrum filter (repeatable)\n\
       --circuit-nets                             append named circuit net voltage sections\n\
       --pipe-profiles                            append gas pipe spatial pressure/Mach profile sections\n\
       --no-metrics --no-modes --no-curves --no-spectra --no-comments\n\
     VTK (.vtu) / VTKHDF (.vtkhdf, .h5, .hdf5) options:\n\
       --source <auto|fe|mag3d|mag2d|cfd|field|pde|particles|nozzle|harmonics>  spatial field source (default: auto)\n\
       --frame <N>                                frame / frequency index (default: last frame for .vtu, or all frames for .vtkhdf)\n\
       --mode <N>                                 0-based modal shape index for modal VTU / VTKHDF / GLB export (default: 0)\n\
       --domain <name>                            filter by component/domain name\n\
       --all-frames                               export all frames (.vtu + ParaView .pvd collection; .vtkhdf embeds /VTKHDF/Steps)\n\
       --all-domains                              export every available physics domain (.vtu per domain + .vtm/.pvd; .vtkhdf /omp_domains/*)\n\
     glTF 2.0 (.glb) / Interactive Three.js + MuTracer 3D HTML Viewer (.html):\n\
       --format glb | html3d                      exports 3D meshes, rigid bodies, CFD, magnetics, acoustics, modes, and harmonics\n\
       --all-scalars                              GLB: attach all available FE scalar fields as custom _OMP_SCALAR_* vertex attributes\n\
       --viewer-mode <interactive|raytraced|offline>  HTML3D engine: Three.js + lazy MuTracer (default), auto-start MuTracer, or offline WebGL2\n\
       --quantities <k1,k2,...> (alias --fields)  HTML3D: comma-separated result quantities to include (e.g. fe:stress,cfd:speed, stress,speed, cfd:*, or none for geometry only; repeatable)\n\
       --initial-field <key>                      HTML3D: optional initial scalar field key to activate on load\n\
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
    let mut source_ext: Option<VtkExtendedSource> = None;
    let mut mode_index: Option<usize> = None;
    let mut all_domains = false;
    let mut glb_all_scalars = false;
    let mut touchstone = TouchstoneOptions::default();
    let mut spice = SpiceOptions::default();
    let mut viewer_mode = crate::html3d::HtmlViewerMode::Interactive;
    let mut quantities: Option<Vec<String>> = None;
    let mut initial_field: Option<String> = None;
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
            "--circuit-nets" => csv.include_circuit_nets = true,
            "--pipe-profiles" => csv.include_pipe_profiles = true,
            "--no-metrics" => csv.include_metrics = false,
            "--no-modes" => csv.include_modes = false,
            "--no-curves" => csv.include_curves = false,
            "--no-spectra" => csv.include_spectra = false,
            "--no-comments" => csv.include_header_comments = false,
            "--source" => {
                let v = need_val(args, i, a);
                let parsed = VtkExtendedSource::parse(&v).unwrap_or_else(|| {
                    eprintln!(
                        "error: unknown --source '{v}' (use auto, fe, mag3d, mag2d, cfd, field, pde, particles, nozzle, harmonics)"
                    );
                    std::process::exit(1);
                });
                source_ext = Some(parsed);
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
            "--mode" => {
                let v = need_val(args, i, a);
                mode_index = Some(v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: --mode expects a non-negative integer (got '{v}')");
                    std::process::exit(1);
                }));
                i += 1;
            }
            "--domain" => {
                vtk.domain = Some(need_val(args, i, a));
                i += 1;
            }
            "--all-frames" => vtk.all_frames = true,
            "--all-domains" => all_domains = true,
            "--all-scalars" => glb_all_scalars = true,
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
            "--viewer-mode" => {
                let v = need_val(args, i, a);
                viewer_mode = crate::html3d::HtmlViewerMode::parse(&v).unwrap_or_else(|| {
                    eprintln!("error: unknown --viewer-mode '{v}' (use interactive, raytraced, or offline)");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--quantities" | "--fields" => {
                let v = need_val(args, i, a);
                let list = quantities.get_or_insert_with(Vec::new);
                for part in v.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        list.push(s.to_string());
                    }
                }
                i += 1;
            }
            "--initial-field" => {
                initial_field = Some(need_val(args, i, a));
                i += 1;
            }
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
        vtk_ext: VtkExtendedOptions { vtk, source_ext, mode_index },
        all_domains,
        glb_all_scalars,
        touchstone,
        spice,
        viewer_mode,
        quantities,
        initial_field,
    }
}

fn run_export_dispatch(
    fmt: ExportFormat,
    out_path: &Path,
    project: &Project,
    results: &[crate::run::CaseResult],
    case: Option<usize>,
    csv: &CsvOptions,
    vtk_ext: &VtkExtendedOptions,
    all_domains: bool,
    glb_all_scalars: bool,
    touchstone: &TouchstoneOptions,
    spice: &SpiceOptions,
    viewer_mode: crate::html3d::HtmlViewerMode,
    quantities: Option<&[String]>,
    initial_field: Option<&str>,
    model_dir: Option<&Path>,
) -> Result<export::ExportSummary, String> {
    let glb = || crate::gltf_export::GlbOptions {
        appearances: crate::materials::component_appearances(project),
        texture_dir: model_dir.map(|d| d.to_path_buf()),
        ..Default::default()
    };
    match fmt {
        ExportFormat::Csv => export::export_csv(out_path, results, case, csv),
        ExportFormat::Vtu => {
            let r = export::select_case(results, case)?;
            if all_domains {
                export::export_vtk_all_domains(out_path, r, &vtk_ext.vtk)
            } else {
                export::export_vtk_ext(out_path, r, vtk_ext)
            }
        }
        ExportFormat::VtkHdf => {
            if all_domains {
                let r = export::select_case(results, case)?;
                export::export_vtkhdf_all_domains(out_path, r, &vtk_ext.vtk)
            } else if case.is_none()
                && results.len() > 1
                && vtk_ext.source_ext.is_none()
                && vtk_ext.mode_index.is_none()
            {
                export::export_vtkhdf_cases(out_path, results, &vtk_ext.vtk)
            } else {
                let r = export::select_case(results, case)?;
                export::export_vtkhdf_ext(out_path, r, vtk_ext)
            }
        }
        ExportFormat::Touchstone => {
            let r = export::select_case(results, case)?;
            export::export_touchstone(out_path, r, touchstone)
        }
        ExportFormat::Spice => export::export_spice(out_path, project, spice),
        ExportFormat::Glb => {
            if vtk_ext.mode_index.is_some() || glb_all_scalars {
                let g_ext = crate::gltf_export::GlbExtendedOptions {
                    base: glb(),
                    mode_index: vtk_ext.mode_index,
                    attach_all_scalars: glb_all_scalars,
                    ..Default::default()
                };
                export::export_glb_ext(out_path, results, case, &g_ext)
            } else {
                export::export_glb(out_path, results, case, &glb())
            }
        }
        ExportFormat::Html3d => {
            let include_quantities = match quantities {
                None => None,
                Some(qs) => {
                    let r = export::select_case(results, case)?;
                    Some(crate::html3d::resolve_quantities(r, qs)?)
                }
            };
            let h_opts = crate::html3d::Html3dOptions {
                mode: viewer_mode,
                initial_field: initial_field.map(str::to_string),
                include_quantities,
                appearances: crate::materials::component_appearances(project),
                texture_dir: model_dir.map(|d| d.to_path_buf()),
                ..Default::default()
            };
            export::export_html3d(out_path, &project.name, results, case, &h_opts)
        }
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
    let issues = crate::subassembly::validate(p);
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
                crate::opt::run_doe(p, cancel, Some(&tx))
            } else {
                crate::opt::run_optimization(p, cancel, Some(&tx))
            }
        });
        for msg in rx {
            if !json_mode && let OptMsg::Progress { done, total, best, stage } = msg {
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
        let handle = s.spawn(move || crate::opt::run_monte_carlo(p, cancel, Some(&tx)));
        for msg in rx {
            if !json_mode && let McMsg::Progress { done, total, stage } = msg {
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

fn fmt_compact(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let a = v.abs();
    if a == 0.0 || (1e-3..1e5).contains(&a) {
        let s = format!("{v:.4}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s == "-0" { "0".to_string() } else { s.to_string() }
    } else {
        format!("{v:.4e}")
    }
}

fn show_spectrum_peaks(freq: &[f64], data: &[f64], max_peaks: usize) -> Vec<(f64, f64)> {
    let n = freq.len().min(data.len());
    if n == 0 || max_peaks == 0 {
        return Vec::new();
    }
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for i in 0..n {
        let v = data[i];
        if !v.is_finite() || !freq[i].is_finite() {
            continue;
        }
        let left_ok = i == 0 || !data[i - 1].is_finite() || v >= data[i - 1];
        let right_ok = i + 1 == n || !data[i + 1].is_finite() || v >= data[i + 1];
        if left_ok && right_ok {
            peaks.push((freq[i], v));
        }
    }
    if peaks.is_empty()
        && let Some((idx, &v)) = data[..n]
            .iter()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
    {
        peaks.push((freq[idx], v));
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    peaks.truncate(max_peaks);
    peaks
}

fn fmt_case_rt_suffix(c: &crate::run::CaseResult) -> String {
    match (c.solver_wall_time, c.realtime_speedup()) {
        (Some(sw), Some(sp)) => format!(" (solve: {sw:.2} s, {} real-time)", crate::run::format_realtime_speed(sp)),
        (None, Some(sp)) => format!(" ({} real-time)", crate::run::format_realtime_speed(sp)),
        (Some(sw), None) => format!(" (solve: {sw:.2} s)"),
        (None, None) => String::new(),
    }
}

fn print_show_case(p: &Project, c: &crate::run::CaseResult) {
    println!(
        "  {} [{}]: {} channels, {} samples, {} frames, {} modes, {} spectra, {} curves, {} visuals ({:.2} s wall){}",
        c.case_name,
        c.kind.name(),
        c.channels.len(),
        c.sample_count(),
        c.frame_count(),
        c.modes.len(),
        c.spectra.len(),
        c.curves.len(),
        c.visuals.len(),
        c.wall_time,
        fmt_case_rt_suffix(c),
    );
    if let Some(err) = &c.error {
        println!("    error: {err}");
    }
    if !c.metrics.is_empty() {
        println!("    metrics ({}):", c.metrics.len());
        for (comp, name, val, unit) in &c.metrics {
            let u = if unit.is_empty() { String::new() } else { format!(" [{unit}]") };
            println!("      {comp} | {name}: {}{u}", fmt_compact(*val));
        }
    }
    if !c.modes.is_empty() {
        let buck = c.kind == StudyKind::Buckling;
        let mut tot = [0.0f64; 3];
        if !buck {
            for m in &c.modes {
                for k in 0..3 {
                    if m.eff_mass[k].is_finite() {
                        tot[k] += m.eff_mass[k];
                    }
                }
            }
        }
        let has_eff = !buck && tot.iter().any(|&v| v > 1e-12);
        println!("    {} ({}):", if buck { "buckling modes" } else { "modes" }, c.modes.len());
        if buck {
            for (i, m) in c.modes.iter().enumerate() {
                println!("      #{:>2}  lambda = {:.6e}", i + 1, m.freq);
            }
        } else if has_eff {
            println!(
                "      {:>4}  {:>12}  {:>9}  {:>11}  {:>11}  {:>11}  {:>7}  {:>7}  {:>7}",
                "mode", "freq [Hz]", "damping", "M_eff,x", "M_eff,y", "M_eff,z", "fx [%]", "fy [%]", "fz [%]"
            );
            for (i, m) in c.modes.iter().enumerate() {
                let fx = if tot[0] > 1e-12 { 100.0 * m.eff_mass[0] / tot[0] } else { 0.0 };
                let fy = if tot[1] > 1e-12 { 100.0 * m.eff_mass[1] / tot[1] } else { 0.0 };
                let fz = if tot[2] > 1e-12 { 100.0 * m.eff_mass[2] / tot[2] } else { 0.0 };
                println!(
                    "      {:>4}  {:>12.4}  {:>9.5}  {:>11.4e}  {:>11.4e}  {:>11.4e}  {:>7.1}  {:>7.1}  {:>7.1}",
                    i + 1,
                    m.freq,
                    m.damping,
                    m.eff_mass[0],
                    m.eff_mass[1],
                    m.eff_mass[2],
                    fx,
                    fy,
                    fz,
                );
            }
            println!(
                "      {:>4}  {:>12}  {:>9}  {:>11.4e}  {:>11.4e}  {:>11.4e}  {:>7}  {:>7}  {:>7}",
                "sum", "", "", tot[0], tot[1], tot[2], "100.0", "100.0", "100.0"
            );
        } else {
            for (i, m) in c.modes.iter().enumerate() {
                println!("      #{:>2}  {:10.4} Hz   zeta = {:.5}", i + 1, m.freq, m.damping);
            }
        }
    }
    if !c.spectra.is_empty() {
        println!("    spectra ({}):", c.spectra.len());
        for sp in &c.spectra {
            let pks = show_spectrum_peaks(&sp.freq, &sp.data, 3);
            let f0 = sp.freq.first().copied().unwrap_or(0.0);
            let f1 = sp.freq.last().copied().unwrap_or(0.0);
            let pk_str = if pks.is_empty() {
                "none".to_string()
            } else {
                pks.iter().map(|(f, v)| format!("{} Hz: {}", fmt_compact(*f), fmt_compact(*v))).collect::<Vec<_>>().join(", ")
            };
            let u = if sp.unit.is_empty() { String::new() } else { format!(" [{}]", sp.unit) };
            println!(
                "      {} | {}{u}: {} pts ({}..{} Hz); peaks: {pk_str}",
                sp.comp,
                sp.name,
                sp.freq.len(),
                fmt_compact(f0),
                fmt_compact(f1),
            );
        }
    }
    if !c.curves.is_empty() {
        println!("    curves ({}):", c.curves.len());
        for cv in &c.curves {
            let x_lo = cv.x.iter().copied().filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
            let x_hi = cv.x.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
            let y_lo = cv.y.iter().copied().filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
            let y_hi = cv.y.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
            let yu = if cv.unit.is_empty() { String::new() } else { format!(" [{}]", cv.unit) };
            let xu = if cv.x_unit.is_empty() { String::new() } else { format!(" [{}]", cv.x_unit) };
            if x_lo.is_finite() && y_lo.is_finite() {
                println!(
                    "      {} | {}{yu} vs {}{xu}: {} pts, x={}..{}, y={}..{}",
                    cv.comp,
                    cv.name,
                    cv.x_name,
                    cv.x.len().min(cv.y.len()),
                    fmt_compact(x_lo),
                    fmt_compact(x_hi),
                    fmt_compact(y_lo),
                    fmt_compact(y_hi),
                );
            } else {
                println!(
                    "      {} | {}{yu} vs {}{xu}: {} pts",
                    cv.comp,
                    cv.name,
                    cv.x_name,
                    cv.x.len().min(cv.y.len()),
                );
            }
        }
    }
    let computed_audit;
    let audit = match c.audit.as_ref() {
        Some(a) => Some(a),
        None if c.error.is_none() => {
            computed_audit = crate::audit::audit_case(p, c);
            Some(&computed_audit)
        }
        None => None,
    };
    if let Some(a) = audit {
        let overall = match a.status {
            crate::audit::AuditStatus::Pass => "meets criteria",
            crate::audit::AuditStatus::Warn => "warning",
            crate::audit::AuditStatus::Fail => "exceeds tolerance",
        };
        println!("    physics audit [{overall}]: {}", a.summary);
        for chk in &a.checks {
            let st = match chk.status {
                crate::audit::AuditStatus::Pass => "meets criterion",
                crate::audit::AuditStatus::Warn => "warning",
                crate::audit::AuditStatus::Fail => "exceeds tolerance",
            };
            if let Some(res) = chk.residual {
                println!("      [{}] {} / {}: {} (residual={res:.3e})", st, chk.category, chk.name, chk.detail);
            } else {
                println!("      [{}] {} / {}: {}", st, chk.category, chk.name, chk.detail);
            }
        }
        println!("    note: {}", crate::attest::DISCLAIMER);
    }
}

fn print_opt_summary(title: &str, res: &OptimizationResult) {
    let ok_count = res.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok)).count();
    let feas_count = res.candidates.iter().filter(|c| matches!(c.status, EvalStatus::Ok) && c.feasible).count();
    let fail_count = res.candidates.len().saturating_sub(ok_count);
    println!("== {title} | method: {} | {:.2} s wall", res.method_used, res.wall_time);
    println!(
        "   evaluations: {} total ({ok_count} ok, {fail_count} failed), {feas_count} feasible, {} Pareto",
        res.candidates.len(),
        res.pareto_indices.len()
    );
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
            println!(
                "      {:<24} ({:?}, n={}): Q2_LOO = {:.4}, NRMSE = {:.4}{warn}",
                d.output_name, d.kind, d.n_train, d.q2_loo, d.nrmse
            );
        }
    }
}

fn print_mc_summary(title: &str, res: &MonteCarloResult) {
    println!("== {title} | Monte Carlo UQ | {:.2} s wall", res.wall_time);
    println!("   samples: {} total ({} feasible, {} failed)", res.samples_x.len(), res.n_feasible, res.n_failed);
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
        println!(
            "      mean = {:.6e} +/- {:.6e} (skew = {:.3}, kurt = {:.3})",
            s.mean, s.std, s.skewness, s.excess_kurtosis
        );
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
            println!(
                "      {:<24} ({:?}, n={}): Q2_LOO = {:.4}, NRMSE = {:.4}{warn}",
                d.output_name, d.kind, d.n_train, d.q2_loo, d.nrmse
            );
        }
    }
}

struct DiffCliArgs {
    left: String,
    right: String,
    md: bool,
    json: bool,
    rel_tol: f64,
    abs_tol: f64,
    fail_on_regression: bool,
    out_path: Option<String>,
}

fn diff_usage() -> &'static str {
    "usage: omp-cli diff <a.omp.json|a.ompr|demo> <b.omp.json|b.ompr|demo> [options]\n\
     \n\
     Compares two OpenMultiPhysics models (and their stored simulation results, when both files\n\
     contain them) semantically: project metadata, study settings, components (matched by name\n\
     then id), normalized connections, geometry assets, case setup, and KPI deltas.\n\
     \n\
     Options:\n\
       --md                    render GitHub-flavored Markdown tables (for PR reviews)\n\
       --json                  render structured JSON (`ModelDiff`)\n\
       --kpi-tol <float>       relative KPI regression tolerance (default: 1e-3)\n\
       --abs-tol <float>       absolute KPI tolerance near zero (default: 1e-9)\n\
       --fail-on-regression    exit with code 2 if any KPI regression exceeds tolerance\n\
       --out, -o <path>        write the diff report to a file"
}

fn parse_diff_args(args: &[String]) -> DiffCliArgs {
    let mut left: Option<String> = None;
    let mut right: Option<String> = None;
    let mut md = false;
    let mut json = false;
    let mut rel_tol = crate::diff::DiffOptions::default().rel_tol;
    let mut abs_tol = crate::diff::DiffOptions::default().abs_tol;
    let mut fail_on_regression = false;
    let mut out_path: Option<String> = None;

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
            "--md" | "--markdown" => md = true,
            "--json" => json = true,
            "--fail-on-regression" => fail_on_regression = true,
            "--kpi-tol" => {
                let v = need_val(args, i, a);
                rel_tol = v.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0).unwrap_or_else(|| {
                    eprintln!("error: --kpi-tol expects a non-negative finite number (got '{v}')");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--abs-tol" => {
                let v = need_val(args, i, a);
                abs_tol = v.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0).unwrap_or_else(|| {
                    eprintln!("error: --abs-tol expects a non-negative finite number (got '{v}')");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--out" | "-o" => {
                out_path = Some(need_val(args, i, a));
                i += 1;
            }
            x if x.starts_with('-') => {
                eprintln!("error: unknown option '{x}' for `diff`\n\n{}", diff_usage());
                std::process::exit(1);
            }
            pos => {
                if left.is_none() {
                    left = Some(pos.to_string());
                } else if right.is_none() {
                    right = Some(pos.to_string());
                } else {
                    eprintln!("error: unexpected argument '{pos}'\n\n{}", diff_usage());
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    let (Some(left), Some(right)) = (left, right) else {
        eprintln!("{}", diff_usage());
        std::process::exit(1);
    };

    DiffCliArgs { left, right, md, json, rel_tol, abs_tol, fail_on_regression, out_path }
}

struct ScorecardCliArgs {
    list: bool,
    domains: Vec<String>,
    md: bool,
    json: bool,
    timeout_s: f64,
    out_path: Option<String>,
    telemetry_json: Option<String>,
}

fn scorecard_usage() -> &'static str {
    "usage: omp-cli scorecard [--list] [--domain <filter>] [--md] [--json] [--timeout <sec>] [--out <path>] [--telemetry-json <path>]\n\
     \n\
     Runs the public Open V&V Accuracy Scorecard (19 fast built-in analytic/reference benchmarks\n\
     across FEA, modal, multibody, electrical, magnetics, thermal, gas, WBM acoustics, and\n\
     refrigeration) and reports measured vs. analytic error. Exits with code 2 on any failure.\n\
     \n\
     Options:\n\
       --list                  list the benchmarks without running simulations\n\
       --domain <filter>       filter by domain, benchmark id, or demo id (comma-separated or repeatable)\n\
       --md                    render GitHub-flavored Markdown scorecard\n\
       --json                  render structured JSON report\n\
       --timeout <sec>         per-benchmark wall-time limit in seconds (default: 60)\n\
       --out, -o <path>        write the scorecard report to a file\n\
       --telemetry-json <path> write omp-website-telemetry-v1 JSON report to a file"
}

fn parse_scorecard_args(args: &[String]) -> ScorecardCliArgs {
    let mut list = false;
    let mut domains = Vec::new();
    let mut md = false;
    let mut json = false;
    let mut timeout_s = crate::scorecard::ScorecardOptions::default().timeout_s;
    let mut out_path: Option<String> = None;
    let mut telemetry_json: Option<String> = None;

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
            "--list" => list = true,
            "--md" | "--markdown" => md = true,
            "--json" => json = true,
            "--domain" | "-d" => {
                let v = need_val(args, i, a);
                for part in v.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        domains.push(s.to_string());
                    }
                }
                i += 1;
            }
            "--timeout" => {
                let v = need_val(args, i, a);
                timeout_s = v.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0).unwrap_or_else(|| {
                    eprintln!("error: --timeout expects a positive number of seconds (got '{v}')");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--out" | "-o" => {
                out_path = Some(need_val(args, i, a));
                i += 1;
            }
            "--telemetry-json" => {
                telemetry_json = Some(need_val(args, i, a));
                i += 1;
            }
            x => {
                eprintln!("error: unknown option '{x}' for `scorecard`\n\n{}", scorecard_usage());
                std::process::exit(1);
            }
        }
        i += 1;
    }

    ScorecardCliArgs { list, domains, md, json, timeout_s, out_path, telemetry_json }
}

/// `WxH` of `--size`.
fn parse_size(s: &str) -> Option<(usize, usize)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    let (w, h) = (w.parse::<usize>().ok()?, h.parse::<usize>().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

fn parse_camera_exposure(s: &str) -> Result<crate::render::pt::PhysicalCameraSettings, String> {
    let mut cam = crate::render::pt::PhysicalCameraSettings::default();
    let parse_on_off = |k: &str, v: &str| -> Result<bool, String> {
        match v.trim().to_ascii_lowercase().as_str() {
            "on" | "1" | "true" | "yes" => Ok(true),
            "off" | "0" | "false" | "no" => Ok(false),
            _ => Err(format!("--camera-exposure {k} expects on|off (got '{v}')")),
        }
    };
    let parse_pos = |k: &str, v: &str| -> Result<f32, String> {
        v.trim()
            .parse::<f32>()
            .ok()
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| format!("--camera-exposure {k} expects a number > 0 (got '{v}')"))
    };
    for raw in s.split(',') {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if let Some((k, v)) = low.split_once('=') {
            match k.trim() {
                "hud" => cam.show_hud = parse_on_off("hud", v)?,
                "noise" => cam.sensor_noise = parse_on_off("noise", v)?,
                "sensor_mm" => cam.sensor_width_mm = parse_pos("sensor_mm", v)?,
                "focus" => {
                    let vt = v.trim();
                    cam.focus_dist_m = if matches!(vt, "none" | "inf" | "hyperfocal" | "0") {
                        None
                    } else {
                        Some(parse_pos("focus", vt)?)
                    };
                }
                "f" | "fstop" | "aperture" => cam.aperture_f_stop = parse_pos(k, v)?,
                "shutter" => {
                    let vt = v.trim();
                    cam.shutter_s = if let Some((a, b)) = vt.split_once('/') {
                        parse_pos("shutter num", a)? / parse_pos("shutter den", b)?
                    } else {
                        parse_pos("shutter", vt)?
                    };
                }
                "iso" => cam.iso = parse_pos("iso", v)?,
                "transmittance" => cam.lens_transmittance = parse_pos("transmittance", v)?.min(1.0),
                "vignetting" => {
                    let x = v
                        .trim()
                        .parse::<f32>()
                        .ok()
                        .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                        .ok_or_else(|| format!("--camera-exposure vignetting expects 0..=1 (got '{v}')"))?;
                    cam.vignetting = x;
                }
                other => return Err(format!("unknown --camera-exposure option '{other}'")),
            }
        } else if let Some(rest) = low.strip_prefix("f/") {
            cam.aperture_f_stop = parse_pos("f-stop", rest)?;
        } else if let Some(rest) = low.strip_prefix("iso") {
            cam.iso = parse_pos("iso", rest)?;
        } else if let Some((a, b)) = low.split_once('/') {
            let num = parse_pos("shutter numerator", a)?;
            let den = parse_pos("shutter denominator", b)?;
            cam.shutter_s = num / den;
        } else if let Some(rest) = low.strip_suffix('s') {
            cam.shutter_s = parse_pos("shutter", rest)?;
        } else {
            return Err(format!(
                "invalid --camera-exposure token '{tok}' (expected e.g. f/8,1/250,iso100[,hud=on|off,noise=on|off,sensor_mm=36,focus=3.0])"
            ));
        }
    }
    Ok(cam)
}

/// `omp-cli render`: stills of the 3D scene (see `crate::render::export`).
fn render_command(args: &[String]) {
    use crate::render::export::{
        Aovs, CameraParams, CameraPath, CameraSpec, ExportJob, ExportProgress, FrameSel, ImageFormat, MagSetting,
        Preset, StillRequest, StillSource, VideoFormat, VolumeSetting, render_mag_case, render_still, run_export,
        select_backend, write_still,
    };
    const USAGE: &str = "usage: omp-cli render <example | model.json | results.ompr> --out <png> [--frame N | --all-frames | --frames first:last[:step]] [--preset raster|enhanced|pt|offline|pbr] [--size WxH] [--spp N] [--camera <file.json | '{...}'>] [--camera-path orbit[:turns[:elev]] | <keyframes.json> | follow:<body>[:dx,dy,dz]] [--format png|png16|exr] [--aovs albedo,normal,depth,value|all] [--video mp4|gif] [--fps N] [--crf N] [--oidn] [--repeat-frame N] [--baseline-cam 0|1] [--mag3d <surface,slice,vectors,streamlines,isosurface | json | none>] [--color-mode data|flat|cinematic|physical] [--spectral] [--camera-exposure f/8,1/250,iso100[,hud=on|off,noise=on|off,sensor_mm=36,focus=3.0]] [--max-depth N] [--seed N] [--time-budget <s>] [--exposure <EV>] [--volume <quantity | json | none>] [--volume-opacity k] [--no-cfd-box] [--env default|studio|solar_vacuum|physical_sky|hdri:<id|file>[,intensity=k,rot=deg,sun=on|off,ground=none|plane|catcher]] [--run]";
    fn die(msg: &str) -> ! {
        eprintln!("error: {msg}");
        std::process::exit(1)
    }
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let has = |n: &str| args.iter().any(|a| a == n);
    let num = |n: &str| {
        flag(n).map(|v| {
            v.parse::<usize>().unwrap_or_else(|_| die(&format!("{n} expects a non-negative integer (got '{v}')")))
        })
    };
    let Some(out) = flag("--out") else {
        eprintln!("{USAGE}");
        std::process::exit(1);
    };
    let preset = flag("--preset").map(|p| Preset::parse(&p).unwrap_or_else(|e| die(&e))).unwrap_or(Preset::Raster);
    if let Err(e) = select_backend(preset) {
        die(&e);
    }
    let (width, height) = match flag("--size") {
        Some(sz) => parse_size(&sz).unwrap_or_else(|| die(&format!("--size expects WxH, e.g. 1920x1080 (got '{sz}')"))),
        None => (1280, 720),
    };
    let spp = num("--spp").map_or(StillRequest::default_spp(preset), |v| v.max(1) as u32);
    let color_mode = flag("--color-mode").map(|m| crate::render::pt::ColorMode::parse(&m).unwrap_or_else(|e| die(&e)));
    let max_depth = num("--max-depth").map(|v| v.max(1) as u32);
    let seed = num("--seed").map_or(1, |v| v as u32);
    let time_budget_ms = flag("--time-budget").map(|v| {
        v.parse::<f64>()
            .ok()
            .filter(|t| *t > 0.0)
            .unwrap_or_else(|| die(&format!("--time-budget expects seconds > 0 (got '{v}')")))
            * 1e3
    });
    let env = flag("--env")
        .map(|e| crate::render::env::parse_env(&e).unwrap_or_else(|e| die(&format!("--env: {e}"))))
        .unwrap_or_default();
    let exposure_ev = flag("--exposure").map_or(0.0, |v| {
        v.parse::<f32>().unwrap_or_else(|_| die(&format!("--exposure expects EV as a number (got '{v}')")))
    });
    let spectral = has("--spectral");
    let phys_cam = flag("--camera-exposure")
        .map(|s| parse_camera_exposure(&s).unwrap_or_else(|e| die(&e)))
        .unwrap_or_default();
    if has("--camera") && has("--baseline-cam") {
        die("--camera and --baseline-cam exclude each other");
    }
    if [has("--frame"), has("--all-frames"), has("--frames")].iter().filter(|b| **b).count() > 1 {
        die("--frame, --all-frames and --frames exclude each other");
    }
    if has("--camera-path") && (has("--camera") || has("--baseline-cam")) {
        die("--camera-path and --camera / --baseline-cam exclude each other");
    }
    let cams: Vec<CameraSpec> = if let Some(b) = flag("--baseline-cam") {
        // `--examples-from` also takes 0,1 (both cameras of every example)
        b.split(',')
            .map(|c| match c.trim().parse::<u8>() {
                Ok(v) if v < crate::render::baseline::VARIANTS => CameraSpec::Baseline(v),
                _ => die(&format!("--baseline-cam expects 0 or 1 (got '{b}')")),
            })
            .collect()
    } else if let Some(c) = flag("--camera") {
        vec![CameraSpec::Custom(CameraParams::parse(&c).unwrap_or_else(|e| die(&e)))]
    } else {
        vec![CameraSpec::Fit]
    };
    let baseline_cam = has("--baseline-cam");
    let mag3d = flag("--mag3d").map(|m| MagSetting::parse(&m).unwrap_or_else(|e| die(&e))).unwrap_or_default();
    let mut volume = flag("--volume").map(|v| VolumeSetting::parse(&v).unwrap_or_else(|e| die(&e))).unwrap_or_default();
    if let Some(k) = flag("--volume-opacity") {
        volume.opacity *= k
            .parse::<f32>()
            .ok()
            .filter(|k| *k >= 0.0 && k.is_finite())
            .unwrap_or_else(|| die(&format!("--volume-opacity expects a factor >= 0 (got '{k}')")));
    }
    let show_cfd_box = !has("--no-cfd-box");
    let request = |camera: CameraSpec, frame: Option<usize>| StillRequest {
        frame,
        preset,
        width,
        height,
        spp,
        camera,
        mag3d: mag3d.clone(),
        color_mode,
        max_depth,
        seed,
        time_budget_ms,
        exposure_ev,
        spectral,
        phys_cam,
        volume: volume.clone(),
        env: env.clone(),
        show_cfd_box,
    };
    // hidden: the 3D magnetics cases (every display variant of the Helmholtz coil result and of the scratch models in the
    // folder, both baseline cameras): <out>/<kind>_<case>_cam<k>.png; the argument is the folder with the cached runs
    if let Some(cache) = flag("--mag-baseline") {
        let scenarios = crate::render::baseline::mag_scenarios(Path::new(&cache)).unwrap_or_else(|e| die(&e));
        let dir = Path::new(&out);
        let mut count = 0;
        for sc in &scenarios {
            let Some(viz) = sc.result.mag_3d.as_ref() else { continue };
            for case in crate::render::baseline::mag_cases(sc.kind, viz) {
                for k in 0..crate::render::baseline::VARIANTS {
                    let name = format!("{}_{}_cam{k}.png", sc.kind.id(), case.name);
                    match render_mag_case(sc, &case, k, &request(CameraSpec::Baseline(k), None))
                        .and_then(|st| write_still(&dir.join(&name), &st).map(|_| st))
                    {
                        Ok(st) => println!(
                            "wrote {name} ({} tris, {} spheres, {} segs, {:.0} ms)",
                            st.sidecar.tris, st.sidecar.spheres, st.sidecar.segs, st.sidecar.time_ms
                        ),
                        Err(e) => eprintln!("render: {name}: {e}"),
                    }
                    count += 1;
                }
            }
        }
        println!("{count} image(s) written into {out}");
        return;
    }
    // batch mode for the raster sweeps: one process, every example of a list, <out>/<id>[_cam<k>].png
    if let Some(list) = flag("--examples-from") {
        let text = std::fs::read_to_string(&list).unwrap_or_else(|e| die(&format!("cannot read {list}: {e}")));
        let all = demos();
        let dir = Path::new(&out);
        let mut count = 0;
        for id in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let Some(d) = all.iter().find(|d| d.id == id) else {
                eprintln!("render: unknown example '{id}'");
                continue;
            };
            let t0 = std::time::Instant::now();
            let src = StillSource::from_project_with_cad(id, &(d.build)(), true);
            if src.visuals.is_empty() {
                continue;
            }
            for cam in &cams {
                let name = match cam {
                    CameraSpec::Baseline(k) if baseline_cam => format!("{id}_cam{k}.png"),
                    _ => format!("{id}.png"),
                };
                match render_still(&src, &request(cam.clone(), None))
                    .and_then(|st| write_still(&dir.join(&name), &st).map(|_| st))
                {
                    Ok(st) => println!(
                        "wrote {name} ({} tris, {} spheres, {} segs, {:.0} ms)",
                        st.sidecar.tris, st.sidecar.spheres, st.sidecar.segs, st.sidecar.time_ms
                    ),
                    Err(e) => eprintln!("render: {id}: {e}"),
                }
            }
            count += 1;
            eprintln!("render: {id} ({:.1} s)", t0.elapsed().as_secs_f64());
        }
        println!("{count} example(s) rendered into {out}");
        return;
    }
    if cams.len() != 1 {
        die("--baseline-cam takes one camera here (0 or 1)");
    }
    let Some(name) = args.get(2).filter(|a| !a.starts_with("--")).cloned() else {
        eprintln!("{USAGE}");
        std::process::exit(1);
    };
    let loaded = load_full_or_exit(Some(&name));
    let mut results = loaded.results;
    if results.is_empty() && has("--run") {
        results = run_cases_collect(&loaded.project, &[0], |_, _| {});
        if let Some(e) = results.first().and_then(|r| r.error.as_ref()) {
            eprintln!("warning: the run reported an error: {e}");
        }
    }
    let mut frame_sel = if has("--all-frames") {
        FrameSel::All
    } else if let Some(f) = flag("--frames") {
        FrameSel::parse(&f).unwrap_or_else(|e| die(&e))
    } else {
        num("--frame").map_or(FrameSel::Last, FrameSel::One)
    };
    let mut src = match results.iter().find(|r| {
        r.frame_count() > 0
            || crate::mag::viz::has_mag3d_frames(&r.mag_3d)
            || r.cfd.as_ref().is_some_and(|c| !c.domains.is_empty())
    }) {
        Some(r) if r.frames.is_empty() && r.frame_count() > 0 => {
            let nf = r.frame_count();
            let mut tmp = r.clone();
            let fetch = |i: usize| r.frame_at(i).map(|f| f.into_owned()).unwrap_or_default();
            match frame_sel {
                FrameSel::Last => tmp.frames = if nf == 1 { vec![fetch(0)] } else { vec![fetch(0), fetch(nf - 1)] },
                FrameSel::One(k) => {
                    let k = k.min(nf - 1);
                    tmp.frames = if k == 0 { vec![fetch(0)] } else { vec![fetch(0), fetch(k)] };
                    frame_sel = FrameSel::Last;
                }
                FrameSel::All => tmp.frames = (0..nf).map(fetch).collect(),
                FrameSel::Range { first, last, step } => {
                    let end = last.min(nf - 1);
                    let mut idxs: Vec<usize> = (first.min(end)..=end).step_by(step.max(1)).collect();
                    if idxs.first() != Some(&0) {
                        idxs.insert(0, 0);
                    }
                    tmp.frames = idxs.into_iter().map(fetch).collect();
                    frame_sel = if first == 0 {
                        FrameSel::All
                    } else {
                        FrameSel::Range { first: 1, last: tmp.frames.len() - 1, step: 1 }
                    };
                }
            }
            StillSource::from_result(&name, &tmp).unwrap_or_else(|e| die(&e))
        }
        Some(r) => StillSource::from_result(&name, r).unwrap_or_else(|e| die(&e)),
        None => StillSource::from_project_with_cad(&name, &loaded.project, true),
    }
    .with_materials(&loaded.project, crate::render::export::model_dir(Path::new(&name)).as_deref());
    for w in &src.warnings {
        eprintln!("warning: {w}");
    }
    if src.visuals.is_empty() && !crate::mag::viz::has_mag3d_frames(&src.mag_3d) && !src.has_cfd() {
        die("the model has no 3D visuals to render");
    }
    if let Some(n) = num("--repeat-frame") {
        if src.frames.len() != 1 || n == 0 {
            die("--repeat-frame N needs a source with one frame (a model without results) and N >= 1");
        }
        let f = src.frames[0].clone();
        src.frames = vec![f; n];
    }
    let format = flag("--format").map_or(ImageFormat::Png8, |f| ImageFormat::parse(&f).unwrap_or_else(|e| die(&e)));
    let aovs = flag("--aovs").map_or(Aovs::default(), |a| Aovs::parse(&a).unwrap_or_else(|e| die(&e)));
    let camera_path = match flag("--camera-path") {
        Some(c) => CameraPath::parse(&c).unwrap_or_else(|e| die(&e)),
        None => CameraPath::Fixed(cams[0].clone()),
    };
    let fps = flag("--fps").map_or(30.0, |v| {
        v.parse::<f64>()
            .ok()
            .filter(|f| *f > 0.0 && f.is_finite())
            .unwrap_or_else(|| die(&format!("--fps expects a number > 0 (got '{v}')")))
    });
    let crf = num("--crf").map_or(18, |v| v.min(51) as u8);
    let video = match flag("--video").as_deref() {
        None => VideoFormat::None,
        Some("mp4") => VideoFormat::Mp4 { fps, crf },
        Some("gif") => VideoFormat::Gif { fps },
        Some(v) => die(&format!("--video expects mp4 or gif (got '{v}')")),
    };
    if video != VideoFormat::None && !frame_sel.is_sequence() {
        die("--video needs a sequence: add --all-frames or --frames first:last[:step]");
    }
    let job = ExportJob {
        frames: frame_sel,
        request: request(cams[0].clone(), None),
        format,
        aovs,
        camera_path,
        out: Path::new(&out).to_path_buf(),
        video,
        oidn: has("--oidn"),
    };
    let mut last_reported: Option<std::path::PathBuf> = None;
    let mut encoding_said = false;
    let report = run_export(&src, &job, &mut |p: &ExportProgress| {
        if p.last_file != last_reported {
            if let Some(f) = &p.last_file {
                let eta = p.eta_s.map_or(String::new(), |e| format!(", ~{e:.0}s remaining"));
                eprintln!("render: [{}/{}] {}{eta}", p.done, p.total, f.display());
            }
            last_reported = p.last_file.clone();
        }
        if p.stage.starts_with("encoding") && !encoding_said {
            eprintln!("render: {}", p.stage);
            encoding_said = true;
        }
        true
    })
    .unwrap_or_else(|e| die(&e));
    for w in &report.warnings {
        eprintln!("warning: {w}");
    }
    for f in &report.files {
        let mut side = f.as_os_str().to_owned();
        side.push(".json");
        let sc: Option<serde_json::Value> =
            std::fs::read_to_string(&side).ok().and_then(|t| serde_json::from_str(&t).ok());
        match sc {
            Some(sc) => println!(
                "wrote {} ({}x{}, {}, frame {} of {}, t = {:.4} s): {} triangles, {} spheres, {} segments, {:.0} ms; sidecar {}",
                f.display(),
                sc["width"],
                sc["height"],
                sc["backend"].as_str().unwrap_or("?"),
                sc["frame"],
                sc["frames"],
                sc["t"].as_f64().unwrap_or(0.0),
                sc["tris"],
                sc["spheres"],
                sc["segs"],
                sc["time_ms"].as_f64().unwrap_or(0.0),
                Path::new(&side).display()
            ),
            None => println!("wrote {}", f.display()),
        }
    }
    if let Some(v) = &report.video {
        println!("wrote {} ({} frames, {:.1} s)", v.display(), report.files.len(), report.seconds);
    }
}

pub fn main() {
    crate::platform::init(); // first: bundled libraries on the search path (Windows)
    wbm::sparse::init_runtime(); // before MKL loads: Intel OpenMP busy-wait
    crate::platform::preload();
    let raw_args: Vec<String> = std::env::args().collect();
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    for (idx, a) in raw_args.into_iter().enumerate() {
        if idx > 0 && a == "--allow-cad-scripts" {
            crate::geom::eval::set_allow_cad_scripts(true);
        } else {
            args.push(a);
        }
    }
    if args.get(1).is_some_and(|a| a == "export") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", export_usage());
        return;
    }
    if args.get(1).is_some_and(|a| a == "diff") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", diff_usage());
        return;
    }
    if args.get(1).is_some_and(|a| a == "scorecard") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", scorecard_usage());
        return;
    }
    if args.get(1).is_some_and(|a| a == "post") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", post_usage());
        return;
    }
    if args.get(1).is_some_and(|a| a == "psycho") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", psycho_usage());
        return;
    }
    if args.get(1).is_some_and(|a| a == "cad") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", cad_usage());
        return;
    }
    if args.get(1).is_some_and(|a| a == "export-fmu") && args.iter().skip(2).any(|a| a == "--help" || a == "-h") {
        println!("{}", export_fmu_usage());
        return;
    }
    if args
        .get(1)
        .is_some_and(|a| matches!(a.as_str(), "daq" | "calibrate" | "efficiency-map" | "drive-cycle" | "report"))
        && args.iter().skip(2).any(|a| a == "--help" || a == "-h")
    {
        println!("{}", studies_usage());
        return;
    }
    if let Some(c @ ("attest" | "certify" | "pkg" | "cluster")) = args.get(1).map(|a| a.as_str())
        && args.iter().skip(2).any(|a| a == "--help" || a == "-h")
    {
        println!(
            "{}",
            match c {
                "attest" | "certify" => crate::attest::usage(),
                "pkg" => crate::pkg::usage(),
                _ => crate::cloud::cluster::usage(),
            }
        );
        return;
    }
    // `help [command]` only as the command, so that an option value spelled "help" (e.g. `--source help`) is not taken for it
    if args.get(1).is_some_and(|a| a == "help") {
        match args.get(2).map(|s| s.as_str()) {
            None => println!("{}", usage_text()),
            Some(c) => match command_help(c) {
                Some(t) => println!("{t}"),
                None => {
                    eprintln!("unknown command '{c}'\n{}", usage_text());
                    std::process::exit(2);
                }
            },
        }
        return;
    }
    if args.iter().skip(1).any(|a| a == "--help" || a == "-h") {
        // `rom inspect -h` / `rom compile -h` have their own one-line usage in the subcommand
        let rom_sub = args.get(1).is_some_and(|a| a == "rom")
            && args.get(2).is_some_and(|a| matches!(a.as_str(), "inspect" | "compile"));
        // the service tools print their own help
        let service = args.get(1).is_some_and(|a| matches!(a.as_str(), "stream" | "mcp" | "server" | "worker"));
        if !rom_sub && !service {
            match args.get(1).and_then(|c| command_help(c)) {
                Some(t) => println!("{t}"),
                None => println!("{}", usage_text()),
            }
            return;
        }
    }
    match args.get(1).map(|s| s.as_str()) {
        Some("list") | None => {
            // `--ids`: one example id per line; `--json`: array of {id, dim, topic, title, physics, complexity}
            let ids_only = args.iter().skip(2).any(|a| a == "--ids");
            let json_out = args.iter().skip(2).any(|a| a == "--json");
            if ids_only && json_out {
                eprintln!("error: `list` takes --ids or --json, not both");
                std::process::exit(2);
            }
            if !ids_only && !json_out {
                println!("Chrono {}", crate::chrono::chrono_version());
            }
            // `list [physics]`: physics groups (see crate::library::Physics) per example
            let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).map(|s| s.as_str());
            let want_phys = args
                .iter()
                .enumerate()
                .skip(2)
                .find(|(i, a)| !a.starts_with("--") && !matches!(args[i - 1].as_str(), "--complexity" | "--dim"))
                .map(|(_, a)| a);
            let want = want_phys.map(|w| {
                crate::library::Physics::parse(w).unwrap_or_else(|| {
                    eprintln!(
                        "unknown physics '{w}': use {}",
                        crate::library::Physics::ALL
                            .iter()
                            .map(|p| p.name().split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_lowercase())
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                    std::process::exit(2)
                })
            });
            let want_cx = flag("--complexity").map(|c| {
                crate::demos::Complexity::ALL.into_iter().find(|x| x.name().eq_ignore_ascii_case(c)).unwrap_or_else(
                    || {
                        eprintln!("unknown complexity '{c}': use simple, intermediate, advanced or flagship");
                        std::process::exit(2)
                    },
                )
            });
            let want_dim = flag("--dim").map(|d| {
                let d = d.to_uppercase();
                if !["0D", "1D", "2D", "3D"].contains(&d.as_str()) {
                    eprintln!("unknown dimension '{d}': use 0D, 1D, 2D or 3D");
                    std::process::exit(2);
                }
                d
            });
            let all = demos();
            let phys = crate::demos::demo_physics();
            let w_topic = all.iter().map(|d| d.topic.chars().count()).max().unwrap_or(0);
            let w_id = all.iter().map(|d| d.id.len()).max().unwrap_or(0);
            let mut rows: Vec<serde_json::Value> = Vec::new();
            for (i, d) in all.iter().enumerate() {
                if want.is_some_and(|w| !phys[i].contains(&w)) {
                    continue;
                }
                if want_cx.is_some_and(|c| d.complexity != c) || want_dim.as_deref().is_some_and(|x| !d.has_dim(x)) {
                    continue;
                }
                let names: Vec<&str> = phys[i].iter().map(|p| p.name()).collect();
                if ids_only {
                    println!("{}", d.id);
                } else if json_out {
                    rows.push(serde_json::json!({
                        "id": d.id,
                        "dim": d.dim,
                        "topic": d.topic,
                        "title": d.name,
                        "physics": phys[i]
                            .iter()
                            .map(|p| p.name().split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_lowercase())
                            .collect::<Vec<_>>(),
                        "complexity": d.complexity.name().to_lowercase(),
                    }));
                } else {
                    println!(
                        "{i:3}  [{:5}] {:w_topic$} {:w_id$} {}  <{}>",
                        d.dim,
                        d.topic,
                        d.id,
                        d.name,
                        names.join(", ")
                    );
                }
            }
            if ids_only {
                return;
            }
            if json_out {
                println!("{}", serde_json::to_string(&rows).unwrap_or_else(|_| "[]".to_string()));
                return;
            }
            println!();
            for ph in crate::library::Physics::ALL {
                let t = crate::demos::topics_in(&all, phys, Some(ph));
                let n = phys.iter().filter(|v| v.contains(&ph)).count();
                println!(
                    "{} {}: {n} examples; problem types: {}",
                    ph.icon(),
                    ph.name(),
                    t.iter().map(|(t, n)| format!("{t} ({n})")).collect::<Vec<_>>().join(", ")
                );
            }
        }
        Some("oidn-install") => match crate::render::oidn::install(|m| eprintln!("{m}")) {
            Ok(dir) => println!("Open Image Denoise installed: {}", dir.display()),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1)
            }
        },
        Some("licenses") => {
            // ignore a closed pipe (`omp-cli licenses | head`)
            let _ = std::io::Write::write_all(&mut std::io::stdout(), crate::docs::LICENSES.as_bytes());
        }
        // `info [--require-cantera] [--require-gpu] [--require-lbm] [--require-mpm] [--require-vbd]`:
        // versions, GPU diagnostics, and data folders of the libraries this build loaded; the package
        // smoke test (scripts/package.sh) uses --require-* to make sure required libraries/helpers are present
        Some("info") => {
            let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
            let json = args.iter().any(|a| a == "--json");
            let level = if args.iter().any(|a| a == "--probe-helpers") {
                crate::capabilities::Level::ProbeHelpers
            } else {
                crate::capabilities::Level::Default
            };
            let want_ids: Vec<String> = flag("--require")
                .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
                .unwrap_or_default();
            let ct = crate::gas::cantera::available();
            let gpu_helper = crate::cfd::helper::locate_gpu();
            let lbm = crate::cfd::helper::locate_lbm();
            let mpm = crate::mpm::link::locate_mpm();
            let vbd = crate::vbd::link::locate_vbd();
            let compiled_la = crate::pde::accel::compiled_backend();
            if json || !want_ids.is_empty() {
                let report = crate::capabilities::probe(level);
                if json {
                    let mut v = report.to_value(args.iter().any(|a| a == "--redact"));
                    if let Some(sections) = flag("--section") {
                        let keep: Vec<&str> = sections.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
                        if let Some(obj) = v.as_object_mut() {
                            obj.retain(|k, _| {
                                matches!(k.as_str(), "schema" | "schema_version" | "generated") || keep.contains(&k.as_str())
                            });
                            if !keep.contains(&"groups") {
                                if let Some(groups) = obj.get_mut("groups").and_then(|g| g.as_object_mut()) {
                                    groups.retain(|k, _| keep.contains(&k.as_str()));
                                }
                                if obj.get("groups").and_then(|g| g.as_object()).is_some_and(|g| g.is_empty()) {
                                    obj.remove("groups");
                                }
                            }
                        }
                    }
                    println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                }
                let missing: Vec<String> = want_ids
                    .iter()
                    .filter(|id| report.is_available(id) != Some(true))
                    .map(|id| match report.is_available(id) {
                        None => format!("{id}: unknown capability id"),
                        Some(_) => format!("{id}: {}", report.reason(id).unwrap_or_else(|| "not available".to_string())),
                    })
                    .collect();
                if !missing.is_empty() {
                    for m in &missing {
                        eprintln!("error: --require {m}");
                    }
                    std::process::exit(9);
                }
            }
            if !json {
                for l in crate::versions::lines() {
                    println!("{l}");
                }
                println!(
                    "Build: profile={}, omp-core opt-level={}",
                    crate::run::BUILD_PROFILE,
                    crate::run::CORE_OPT_LEVEL
                );
                println!("Chrono data: {}", crate::chrono::data_dir());
                if ct {
                    println!("Cantera mechanisms: {}", crate::gas::cantera::data_dir());
                }
                let sensor_status = match crate::chrono::sensor_available() {
                    2 => "available (IMU/GPS + ray-traced Camera/LiDAR/Radar)",
                    1 => "dynamic only (IMU/GPS; no ray-tracing backend)",
                    _ => "not available in this build",
                };
                println!("Chrono::Sensor: {sensor_status}");
                match &gpu_helper {
                    None => println!("omp-gpu unified helper: not found (cargo build --release -p omp-gpu)"),
                    Some(path) => println!("omp-gpu unified helper: {}", path.display()),
                }
                match crate::cfd::helper::locate_lbm_standalone() {
                    Some(path) => println!("omp-lbm CFD helper: {}", path.display()),
                    None => match &gpu_helper {
                        Some(path) => println!("omp-lbm CFD helper: {} (via omp-gpu lbm)", path.display()),
                        None => println!("omp-lbm CFD helper: not found (cargo build --release -p omp-gpu)"),
                    },
                }
                match crate::mpm::link::locate_mpm_standalone() {
                    Some(path) => println!("omp-mpm helper: {}", path.display()),
                    None => match &gpu_helper {
                        Some(path) => println!("omp-mpm helper: {} (via omp-gpu mpm)", path.display()),
                        None => println!("omp-mpm helper: not found (CPU fallback; cargo build --release -p omp-gpu)"),
                    },
                }
                match crate::vbd::link::locate_vbd_standalone() {
                    Some(path) => println!("omp-vbd helper: {}", path.display()),
                    None => match &gpu_helper {
                        Some(path) => println!("omp-vbd helper: {} (via omp-gpu vbd)", path.display()),
                        None => println!("omp-vbd helper: not found (CPU fallback; cargo build --release -p omp-gpu)"),
                    },
                }
                match crate::fmu_export::locate_fmu_library() {
                    None => println!("omp-fmu FMU library: not found (cargo build --release -p omp-fmu)"),
                    Some(path) => println!("omp-fmu FMU library: {}", path.display()),
                }
                match (crate::render::oidn::version(), crate::render::oidn::library_path()) {
                    (Some(v), Some(p)) => println!("Open Image Denoise: {v} ({})", p.display()),
                    _ => println!("Open Image Denoise: not installed (omp-cli oidn-install)"),
                }
                println!(
                    "Sparse / dense linear algebra (omp-sparse-accel): compiled {}, active {}",
                    compiled_la.as_str(),
                    crate::pde::accel::backend_name()
                );
                println!("PDE matrix engine: {}", crate::pde::accel::backend_name());
                match crate::pde::gpu::status() {
                    Ok(info) => println!(
                        "PDE GPU: {} ({}, {}, {})",
                        info.name,
                        info.backend,
                        info.device_type,
                        if info.has_f64 { "f64" } else { "f32+refinement" }
                    ),
                    Err(err) => println!("PDE GPU: unavailable ({err})"),
                }
                if crate::sph::gpu::gpu_available() {
                    let dev = crate::sph::gpu::gpu_device_name().unwrap_or_else(|| "wgpu compute adapter".to_string());
                    println!("SPH GPU: available ({dev})");
                } else {
                    println!("SPH GPU: unavailable (CPU fallback)");
                }
                let npu = crate::opt::probe_npu_runtime();
                if npu.available {
                    let ver = npu.runtime_version.as_deref().unwrap_or("?");
                    let eps = if npu.available_providers.is_empty() {
                        "none".to_string()
                    } else {
                        npu.available_providers.join(", ")
                    };
                    println!("NPU / ONNX Runtime: v{ver} (selected={}, providers=[{eps}])", npu.selected_provider);
                } else {
                    println!(
                        "NPU / ONNX Runtime: not loaded (selected={}, set OMP_ONNXRUNTIME_LIB to enable)",
                        npu.selected_provider
                    );
                }
            }
            if args.iter().any(|a| a == "--require-cantera") && !ct {
                eprintln!("error: --require-cantera: the Cantera library is not available in this build");
                std::process::exit(3);
            }
            if args.iter().any(|a| a == "--require-lbm") && lbm.is_none() {
                eprintln!("error: --require-lbm: neither omp-lbm nor omp-gpu CFD helper is installed");
                std::process::exit(4);
            }
            if args.iter().any(|a| a == "--require-gpu") && gpu_helper.is_none() {
                eprintln!("error: --require-gpu: the unified omp-gpu helper is not installed");
                std::process::exit(5);
            }
            if args.iter().any(|a| a == "--require-mpm") && mpm.is_none() {
                eprintln!("error: --require-mpm: neither omp-mpm nor omp-gpu helper is installed");
                std::process::exit(6);
            }
            if args.iter().any(|a| a == "--require-vbd") && vbd.is_none() {
                eprintln!("error: --require-vbd: neither omp-vbd nor omp-gpu helper is installed");
                std::process::exit(7);
            }
            if args.iter().any(|a| a == "--require-mkl") && compiled_la != crate::pde::accel::CpuMatrixBackend::Mkl {
                if compiled_la == crate::pde::accel::CpuMatrixBackend::Accelerate {
                    eprintln!(
                        "error: --require-mkl: this build uses Accelerate (the designed backend on macOS), not MKL"
                    );
                } else {
                    eprintln!(
                        "error: --require-mkl: this build has no MKL backend (compiled backend: faer); install MKL \
                         (see MKLROOT in the build instructions) and rebuild"
                    );
                }
                std::process::exit(8);
            }
        }
        // `cfd-devices`: compute devices `omp-lbm` sees (ids for the CFD domain's `device` / `devices` attributes)
        Some("cfd-devices") => match crate::cfd::helper::device_infos() {
            Ok(v) if v.is_empty() => {
                println!("no compute device found (install a GPU driver for CUDA/Vulkan/Metal/DX12, or a CPU runtime)")
            }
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
            let issues = crate::validate::validate(&p);
            for i in &issues {
                println!("{} {}", if i.error { "ERROR  " } else { "warning" }, i.text(&p));
            }
            println!("{} issue(s)", issues.len());
            if issues.iter().any(|i| i.error) {
                std::process::exit(2);
            }
        }
        Some("render-caps") => {
            let selected = crate::render::device::RenderDevice::create(&crate::render::device::DeviceOptions {
                allow_software: true,
                ..Default::default()
            });
            match crate::render::device::enumerate() {
                Ok(list) => {
                    let sel = selected.as_ref().ok().map(|d| d.adapter.get_info());
                    let adapters: Vec<serde_json::Value> = list
                        .iter()
                        .enumerate()
                        .map(|(i, (a, caps))| {
                            let info = a.get_info();
                            let is_selected = sel.as_ref().is_some_and(|s| {
                                s.name == info.name
                                    && s.backend == info.backend
                                    && s.device == info.device
                                    && s.vendor == info.vendor
                            });
                            serde_json::json!({ "index": i, "selected": is_selected, "caps": caps })
                        })
                        .collect();
                    let sel_json = match &selected {
                        Ok(d) => {
                            serde_json::json!({ "adapter": d.caps.adapter, "summary": d.caps.summary_line(), "request": d.request })
                        }
                        Err(e) => serde_json::json!({ "error": e.to_string() }),
                    };
                    let out = serde_json::json!({
                        "renderer_env": crate::render::device::requested_renderer(),
                        "overrides": crate::render::gpu_caps::Overrides::from_env(),
                        "adapters": adapters,
                        "selected": sel_json,
                    });
                    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("render") => render_command(&args),
        Some("export-usd") => {
            use crate::render::export::{CameraParams, CameraSpec, FrameSel, StillRequest, StillSource};
            const USAGE: &str = "usage: omp-cli export-usd <example | model.json | results.ompr> --out <file.usda> [--frames all|last|N|first:last[:step]] [--size WxH] [--camera <file.json | '{...}'>] [--fps N] [--no-lights] [--physics | --physics-only] [--run]";
            fn die(msg: &str) -> ! {
                eprintln!("error: {msg}");
                std::process::exit(1)
            }
            let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
            let has = |n: &str| args.iter().any(|a| a == n);
            let (Some(out), Some(name)) = (flag("--out"), args.get(2).filter(|a| !a.starts_with("--")).cloned()) else {
                eprintln!("{USAGE}");
                std::process::exit(1);
            };
            let (width, height) = match flag("--size") {
                Some(sz) => {
                    parse_size(&sz).unwrap_or_else(|| die(&format!("--size expects WxH, e.g. 1920x1080 (got '{sz}')")))
                }
                None => (1280, 720),
            };
            let camera = flag("--camera")
                .map_or(CameraSpec::Fit, |c| CameraSpec::Custom(CameraParams::parse(&c).unwrap_or_else(|e| die(&e))));
            let fps = flag("--fps").map(|v| {
                v.parse::<f64>()
                    .ok()
                    .filter(|f| *f > 0.0 && f.is_finite())
                    .unwrap_or_else(|| die(&format!("--fps expects a number > 0 (got '{v}')")))
            });
            let loaded = load_full_or_exit(Some(&name));
            if has("--physics-only") {
                let report = crate::usd_export::export_usd_physics_project(&loaded.project, Path::new(&out))
                    .unwrap_or_else(|e| die(&e));
                for w in &report.warnings {
                    eprintln!("warning: {w}");
                }
                println!("wrote {} ({} physics prims)", out, report.prims);
                return;
            }
            let mut results = loaded.results;
            if results.is_empty() && has("--run") {
                results = run_cases_collect(&loaded.project, &[0], |_, _| {});
                if let Some(e) = results.first().and_then(|r| r.error.as_ref()) {
                    eprintln!("warning: the run reported an error: {e}");
                }
            }
            let src = match results.iter().find(|r| {
                r.frame_count() > 0
                    || crate::mag::viz::has_mag3d_frames(&r.mag_3d)
                    || r.cfd.as_ref().is_some_and(|c| !c.domains.is_empty())
            }) {
                Some(r) => StillSource::from_result(&name, r).unwrap_or_else(|e| die(&e)),
                None => StillSource::from_preview(&name, &loaded.project),
            };
            if src.visuals.is_empty() && !crate::mag::viz::has_mag3d_frames(&src.mag_3d) && !src.has_cfd() {
                die("the model has no 3D visuals to export");
            }
            let frames = match flag("--frames") {
                Some(f) => FrameSel::parse(&f).unwrap_or_else(|e| die(&e)),
                None => FrameSel::All,
            };
            let opts = crate::usd_export::UsdOptions {
                fps,
                appearances: crate::materials::component_appearances(&loaded.project),
                texture_dir: crate::render::export::model_dir(Path::new(&name)),
                lights: !has("--no-lights"),
                physics_project: if has("--physics") { Some(loaded.project.clone()) } else { None },
                ..Default::default()
            };
            let req = StillRequest { width, height, camera, ..Default::default() };
            let mut last = 0usize;
            let report =
                crate::usd_export::export_usda_with(&src, &frames, &req, Path::new(&out), &opts, &mut |done, total| {
                    if done != last && (done % 10 == 0 || done == total) {
                        eprintln!("export-usd: [{done}/{total}]");
                        last = done;
                    }
                    true
                })
                .unwrap_or_else(|e| die(&e));
            for w in &report.warnings {
                eprintln!("warning: {w}");
            }
            println!(
                "wrote {} ({} prims, {} time samples){}",
                out,
                report.prims,
                report.time_samples,
                if report.files.len() > 1 {
                    format!(" + {} texture file(s)", report.files.len() - 1)
                } else {
                    String::new()
                }
            );
        }
        Some("import-usd") => {
            const USAGE: &str = "usage: omp-cli import-usd <scene.usda> --out <model.json>";
            let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
            let (Some(src), Some(out)) = (args.get(2).filter(|a| !a.starts_with("--")).cloned(), flag("--out")) else {
                eprintln!("{USAGE}");
                std::process::exit(1);
            };
            let proj = crate::usd_import::import_usd_physics_file(Path::new(&src)).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let json = serde_json::to_string_pretty(&proj).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            std::fs::write(&out, json).unwrap_or_else(|e| {
                eprintln!("error: cannot write {out}: {e}");
                std::process::exit(1);
            });
            println!(
                "imported {} ({} components, {} connections) -> {}",
                src,
                proj.components.len(),
                proj.connections.len(),
                out
            );
        }
        Some("import-robot") => {
            const USAGE: &str = "usage: omp-cli import-robot <robot.(xml|urdf|usda)> --out <model.json> [--controller none|ik|onnx] [--contact-sensors] [--name <name>]";
            let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
            let (Some(src), Some(out)) = (args.get(2).filter(|a| !a.starts_with("--")).cloned(), flag("--out")) else {
                eprintln!("{USAGE}");
                std::process::exit(1);
            };
            let controller = flag("--controller")
                .map(|s| crate::robotics::RobotControllerKind::parse(&s))
                .transpose()
                .unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                })
                .unwrap_or(crate::robotics::RobotControllerKind::None);
            let opts = crate::robotics::RobotImportOptions {
                controller,
                add_contact_sensors: args.iter().any(|a| a == "--contact-sensors"),
                model_name: flag("--name"),
            };
            let (proj, rep) = crate::robotics::import_robot_from_path(Path::new(&src), &opts).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let json = serde_json::to_string_pretty(&proj).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            std::fs::write(&out, json).unwrap_or_else(|e| {
                eprintln!("error: cannot write {out}: {e}");
                std::process::exit(1);
            });
            println!(
                "imported {} [{}] -> {} ({} bodies, {} joints, {} motors, {} tendons, {} contact sensors, controller={}, validation_errors={})",
                src,
                rep.format,
                out,
                rep.bodies,
                rep.joints,
                rep.motors,
                rep.tendons,
                rep.contact_sensors.len(),
                rep.controller_kind,
                rep.validation_errors
            );
        }
        Some("render-check") => {
            let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
            let out = flag("--out").unwrap_or_else(|| "render_check".to_string());
            let only = flag("--only").unwrap_or_else(|| "all".to_string());
            let quick = args.iter().any(|a| a == "--quick");
            let report = if only == "g3" {
                Ok(crate::render::pt_rq::check_g3(Path::new(&out), quick))
            } else if only == "usd" {
                let mut r = crate::usd_export::check(&Path::new(&out).join("usd"));
                r["pass"] = r["ok"].clone();
                Ok(r)
            } else {
                crate::render::pt_check::run(&only, quick, Path::new(&out))
            };
            match report {
                Ok(report) => {
                    println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
                    if !report["pass"].as_bool().unwrap_or(false) {
                        std::process::exit(3);
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("geom-check") => {
            let out = args.get(2).cloned().unwrap_or_else(|| "g3m_out".to_string());
            let r = crate::render::geom::check::check_g3m(Path::new(&out));
            println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
            std::process::exit(if r["pass"].as_bool() == Some(true) { 0 } else { 1 });
        }
        Some("visuals") => {
            // assembly diagnostics: visual entities and resolved connector locations
            let p = load_or_exit(args.get(2));
            let pv = crate::run::preview(&p);
            if let Some(e) = &pv.error {
                println!("ERROR: {e}");
            }
            println!(
                "{} visuals, {} bodies in snapshot, {} FE nodes",
                pv.visuals.len(),
                pv.snap.bodies.len(),
                pv.snap.nodes.len()
            );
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
                    eprintln!("error: unknown export format '{f}' (use csv, vtu, hdf5, touchstone, spice, glb, html3d, or json)");
                    std::process::exit(1);
                }),
                None => ExportFormat::from_path(out_path).unwrap_or_else(|| {
                    eprintln!(
                        "error: cannot infer export format from '{}'; pass --format csv|vtu|hdf5|touchstone|spice|glb|html3d|json",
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
                &cli.vtk_ext,
                cli.all_domains,
                cli.glb_all_scalars,
                &cli.touchstone,
                &cli.spice,
                cli.viewer_mode,
                cli.quantities.as_deref(),
                cli.initial_field.as_deref(),
                crate::render::export::model_dir(Path::new(&cli.input)).as_deref(),
            ) {
                Ok(sum) => {
                    println!("exported {} ({} bytes): {}", sum.path.display(), sum.bytes, sum.note);
                    if !sum.extra_files.is_empty() {
                        println!("  + {} companion file(s)", sum.extra_files.len());
                    }
                    for w in &sum.warnings {
                        eprintln!("warning: {w}");
                    }
                }
                Err(e) => {
                    eprintln!("error: export failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("run") => {
            let loaded = load_full_or_exit(args.get(2));
            let mut p = loaded.project;
            let flag_val = |name: &str| -> Option<String> {
                args.iter().position(|a| a == name).map(|i| match args.get(i + 1) {
                    Some(v) if !v.starts_with("--") => v.clone(),
                    _ => {
                        eprintln!("error: {name} needs a file path");
                        std::process::exit(1)
                    }
                })
            };
            if let Some(f) = flag_val("--restart") {
                if !Path::new(&f).is_file() {
                    eprintln!("error: --restart file '{f}' does not exist");
                    std::process::exit(1);
                }
                p.study.restart_file = f;
            }
            if let Some(f) = flag_val("--checkpoint") {
                p.study.save_checkpoint_file = f;
            }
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
            // it, OMP_CFD_DEVICES picks the compute devices CFD cases are spread over); the first case's log starts with the plan.
            // Without `--save` / `--export` / `--render` (and unless STOP optics or FE stress-tensor fatigue needs 3D frames),
            // run in `EvalMode::KpiOnly` so unused 3D snapshots are skipped while metrics, channels, and audits stay identical.
            let needs_visual_output = args.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "--save" | "--export" | "--render" | "--quantities" | "--fields" | "--initial-field"
                )
            });
            let run_mode = if needs_visual_output || project_needs_full_frames(&p) {
                crate::run::EvalMode::Full
            } else {
                crate::run::EvalMode::KpiOnly
            };
            let all = run_cases_collect_with_mode(&p, &cases, run_mode, |case, l| {
                if cases.len() > 1 {
                    println!("   log [{}]: {l}", p.cases.cases.get(case).map(|c| c.name.as_str()).unwrap_or("?"));
                } else {
                    println!("   log: {l}");
                }
            });
            for r in &all {
                println!(
                    "-- case '{}': {:.2} s wall{}, coords {:?}",
                    r.case_name,
                    r.wall_time,
                    fmt_case_rt_suffix(r),
                    r.n_coords
                );
                if !r.frames.is_empty() {
                    let nc = r.frames.iter().filter(|f| !f.contacts.is_empty()).count();
                    if nc > 0 {
                        let mx = r
                            .frames
                            .iter()
                            .flat_map(|f| f.contacts.iter())
                            .map(|c| (c[3] * c[3] + c[4] * c[4] + c[5] * c[5]).sqrt())
                            .fold(0.0f32, f32::max);
                        println!(
                            "   contact vectors in {nc} of {} frames (up to {} per frame), largest {mx:.4e} N",
                            r.frames.len(),
                            r.frames.iter().map(|f| f.contacts.len()).max().unwrap_or(0)
                        );
                    }
                } else if r.has_contacts() {
                    println!("   contact vectors recorded across {} disk-backed frames", r.frame_count());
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
                    println!(
                        "   spectrum {:>14} | {:<34} {}",
                        sp.comp,
                        sp.name,
                        sp.data
                            .iter()
                            .zip(&sp.freq)
                            .map(|(v, f)| format!("{f:.0} Hz: {v:.3}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
                for c in &r.curves {
                    let at = |i: usize| format!("{}={:.4}: {:.5e}", c.x_name, c.x[i], c.y[i]);
                    let n = c.x.len();
                    let pick: Vec<usize> =
                        if n <= 6 { (0..n).collect() } else { (0..6).map(|k| k * (n - 1) / 5).collect() };
                    println!(
                        "   curve {:>14} | {:<28} [{}] {} pts: {}",
                        c.comp,
                        c.name,
                        c.unit,
                        n,
                        pick.iter().map(|i| at(*i)).collect::<Vec<_>>().join("; ")
                    );
                }
                for (comp, name, v, unit) in &r.metrics {
                    println!("   metric {comp} | {name} = {v:.6e} {unit}");
                }
                let n_samples = r.sample_count();
                let last = n_samples.saturating_sub(1);
                println!("   {} samples, t_end = {:.4}", n_samples, r.time_at(last).unwrap_or(0.0));
                for (i, ch) in r.channels.iter().enumerate() {
                    let n_ch = r.channel_len(i);
                    if n_ch == 0 {
                        continue;
                    }
                    let fin_v = r.channel_at(i, last.min(n_ch - 1)).unwrap_or(f64::NAN);
                    let (mn, mx) = match r.channel_summary(i) {
                        Some(cs) if cs.finite_count > 0 => (cs.min, cs.max),
                        _ => (f64::INFINITY, f64::NEG_INFINITY),
                    };
                    println!(
                        "   {:>22} | {:<34} final {:>12.5e}  [{:.4e}, {:.4e}] {}",
                        ch.comp, ch.name, fin_v, mn, mx, ch.unit
                    );
                }
            }
            if let Some(i) = args.iter().position(|a| a == "--save") {
                let Some(file) = args.get(i + 1) else {
                    eprintln!("error: --save needs a file name");
                    std::process::exit(1);
                };
                let path = Path::new(file);
                match crate::run::save_file_full(
                    path,
                    &p,
                    Some(&all),
                    loaded.opt_result.as_ref(),
                    loaded.mc_result.as_ref(),
                ) {
                    Ok(()) => println!("saved model with {} result case(s) to {}", all.len(), path.display()),
                    Err(e) => {
                        eprintln!("error: cannot save '{}': {e}", path.display());
                        failed = true;
                    }
                }
            }
            let explicit_export_fmt =
                args.iter().position(|a| a == "--export-format").and_then(|i| args.get(i + 1)).cloned();
            let run_case_opt = args
                .iter()
                .position(|a| a == "--case")
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse::<usize>().ok());
            let run_quantities: Option<Vec<String>> = {
                let mut acc: Option<Vec<String>> = None;
                for (qi, qa) in args.iter().enumerate() {
                    if (qa == "--quantities" || qa == "--fields")
                        && let Some(v) = args.get(qi + 1)
                    {
                        let list = acc.get_or_insert_with(Vec::new);
                        for part in v.split(',') {
                            let s = part.trim();
                            if !s.is_empty() {
                                list.push(s.to_string());
                            }
                        }
                    }
                }
                acc
            };
            let run_initial_field =
                args.iter().position(|a| a == "--initial-field").and_then(|i| args.get(i + 1)).cloned();
            for (idx, a) in args.iter().enumerate() {
                if a == "--export" {
                    let Some(file) = args.get(idx + 1) else {
                        eprintln!("error: --export needs a file path");
                        std::process::exit(1);
                    };
                    let out_path = Path::new(file);
                    let fmt = match explicit_export_fmt.as_deref() {
                        Some(f) => ExportFormat::parse(f).unwrap_or_else(|| {
                            eprintln!("error: unknown --export-format '{f}' (use csv, vtu, hdf5, touchstone, spice, glb, or html3d)");
                            std::process::exit(1);
                        }),
                        None => ExportFormat::from_path(out_path).unwrap_or_else(|| {
                            eprintln!(
                                "error: cannot infer export format from '{}'; pass --export-format csv|vtu|hdf5|touchstone|spice|glb|html3d",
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
                        &VtkExtendedOptions::default(),
                        false,
                        false,
                        &TouchstoneOptions::default(),
                        &spice_opts,
                        crate::html3d::HtmlViewerMode::Interactive,
                        run_quantities.as_deref(),
                        run_initial_field.as_deref(),
                        crate::render::export::model_dir(Path::new(args.get(2).map(|s| s.as_str()).unwrap_or("0")))
                            .as_deref(),
                    ) {
                        Ok(sum) => {
                            println!("exported {} ({} bytes): {}", sum.path.display(), sum.bytes, sum.note);
                            for w in &sum.warnings {
                                eprintln!("warning: {w}");
                            }
                        }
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
                if let Err(e) = crate::run::save_file_full(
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
                if let Err(e) = crate::run::save_file_full(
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
                eprintln!(
                    "usage: omp-cli audio <saved.ompr | demo | model.json> [out_dir] [--source TEXT] [--seconds S] [--speed X] [--from T] [--excitation KIND] [--f0 HZ] [--rate HZ] [--calibrated PA] [--dry] [--variation PCT] [--noise-db DB] [--room PCT]"
                );
                std::process::exit(1);
            };
            let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
            let num = |k: &str| opt(k).and_then(|v| v.parse::<f64>().ok());
            // a saved result file, or a model / demo that is run first
            let results = match crate::run::load_file(std::path::Path::new(arg)) {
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
            let mut set = crate::audio::Settings::default();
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
                match crate::audio::Excitation::parse(&e) {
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
                for s in crate::audio::sources(r) {
                    if filter.as_ref().is_some_and(|f| !s.label().to_lowercase().contains(f)) {
                        continue;
                    }
                    match &out {
                        None => println!(
                            "{:>3}  {}{} — {}",
                            n,
                            if multi { format!("[{}] ", r.case_name) } else { String::new() },
                            s.label(),
                            s.detail()
                        ),
                        Some(dir) => {
                            let _ = std::fs::create_dir_all(dir);
                            let stem = if multi {
                                format!(
                                    "{}_{}",
                                    r.case_name.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
                                    crate::audio::file_stem(&s)
                                )
                            } else {
                                crate::audio::file_stem(&s)
                            };
                            let path = dir.join(format!("{stem}.wav"));
                            let mut src_set = set.clone();
                            if explicit_seconds.is_none() && !s.is_spectrum() && s.duration > 0.0 {
                                src_set.seconds = s.duration;
                            }
                            match crate::audio::render(r, &s, &src_set)
                                .and_then(|c| crate::audio::write_wav(&path, &c).map(|_| c))
                            {
                                Ok(c) => println!(
                                    "wrote {} ({} s): {}{}",
                                    path.display(),
                                    crate::model::fmt_num(c.seconds()),
                                    c.note,
                                    if c.clipped { " [clipped]" } else { "" }
                                ),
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
        Some("rom") => match args.get(2).map(|s| s.as_str()) {
            Some("inspect") => {
                let mut target: Option<String> = None;
                let mut json_out = false;
                for a in &args[3..] {
                    match a.as_str() {
                        "--json" => json_out = true,
                        "-h" | "--help" => {
                            println!("usage: omp-cli rom inspect <model.json|demo_id> [--json]");
                            return;
                        }
                        x if x.starts_with('-') => {
                            eprintln!("error: unknown option '{x}' for `rom inspect`");
                            std::process::exit(1);
                        }
                        pos if target.is_none() => target = Some(pos.to_string()),
                        pos => {
                            eprintln!("error: unexpected argument '{pos}'");
                            std::process::exit(1);
                        }
                    }
                }
                let Some(target) = target else {
                    eprintln!("usage: omp-cli rom inspect <model.json|demo_id> [--json]");
                    std::process::exit(1);
                };
                let project = load_or_exit(Some(&target));
                let candidates = crate::rom::rt_compile::inspect_rt_compile_candidates(&project);
                if json_out {
                    let payload = serde_json::json!({
                        "model": project.name,
                        "candidate_count": candidates.len(),
                        "candidates": candidates,
                        "disclaimer": crate::attest::DISCLAIMER,
                    });
                    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
                } else {
                    print!("{}", crate::rom::rt_compile::format_candidates_text(&candidates));
                }
            }
            Some("compile") => {
                let mut target: Option<String> = None;
                let mut out_path: Option<String> = None;
                let mut json_out = false;
                let mut cfg = crate::rom::rt_compile::RtCompileConfig::default();
                let mut i = 3;
                while i < args.len() {
                    let a = args[i].as_str();
                    match a {
                        "--out" | "-o" => {
                            out_path = Some(args.get(i + 1).cloned().unwrap_or_else(|| {
                                eprintln!("error: {a} requires an output file path");
                                std::process::exit(1);
                            }));
                            i += 1;
                        }
                        "--json" => json_out = true,
                        "--allow-mvem-gas" => cfg.allow_mvem_gas = true,
                        "--no-motor" => cfg.bake_motor_lut = false,
                        "--no-thermal" => cfg.bake_thermal_rom = false,
                        "--no-cfd" => cfg.bake_cfd_surrogate = false,
                        "--no-passivity" => cfg.verify_passivity = false,
                        "--id-points" | "--iq-points" | "--theta-points" | "--rom-rank" => {
                            let raw = args.get(i + 1).cloned().unwrap_or_else(|| {
                                eprintln!("error: {a} requires an integer value");
                                std::process::exit(1);
                            });
                            let val: usize = raw.parse().unwrap_or_else(|_| {
                                eprintln!("error: {a} expects a positive integer (got '{raw}')");
                                std::process::exit(1);
                            });
                            match a {
                                "--id-points" => cfg.id_points = val.max(3),
                                "--iq-points" => cfg.iq_points = val.max(3),
                                "--theta-points" => cfg.theta_points = val.max(3),
                                "--rom-rank" => cfg.rom_rank = val.max(2),
                                _ => {}
                            }
                            i += 1;
                        }
                        "--max-rel-error" => {
                            let raw = args.get(i + 1).cloned().unwrap_or_else(|| {
                                eprintln!("error: --max-rel-error requires a number");
                                std::process::exit(1);
                            });
                            cfg.max_rel_error = raw.parse::<f64>().unwrap_or_else(|_| {
                                eprintln!("error: --max-rel-error expects a positive number (got '{raw}')");
                                std::process::exit(1);
                            });
                            i += 1;
                        }
                        "-h" | "--help" => {
                            println!(
                                "usage: omp-cli rom compile <model.json|demo_id> --out <compiled.json> [--json] [--allow-mvem-gas] [--no-motor] [--no-thermal] [--no-cfd] [--id-points N] [--iq-points N] [--theta-points N] [--rom-rank R] [--max-rel-error E] [--no-passivity]"
                            );
                            return;
                        }
                        x if x.starts_with('-') => {
                            eprintln!("error: unknown option '{x}' for `rom compile`");
                            std::process::exit(1);
                        }
                        pos if target.is_none() => target = Some(pos.to_string()),
                        pos => {
                            eprintln!("error: unexpected argument '{pos}'");
                            std::process::exit(1);
                        }
                    }
                    i += 1;
                }
                let (Some(target), Some(out_path)) = (target, out_path) else {
                    eprintln!(
                        "usage: omp-cli rom compile <model.json|demo_id> --out <compiled.json> [--json] [--allow-mvem-gas] [--no-motor] [--no-thermal] [--no-cfd] [--id-points N] [--iq-points N] [--theta-points N] [--rom-rank R] [--max-rel-error E] [--no-passivity]"
                    );
                    std::process::exit(1);
                };
                let project = load_or_exit(Some(&target));
                let compiled = crate::rom::rt_compile::compile_for_realtime(&project, &cfg).unwrap_or_else(|e| {
                    eprintln!("error: real-time compilation failed: {e}");
                    std::process::exit(1);
                });
                let report = compiled.report(cfg.max_rel_error);
                crate::run::save_file(Path::new(&out_path), &compiled.project, None).unwrap_or_else(|e| {
                    eprintln!("error: cannot write '{out_path}': {e}");
                    std::process::exit(1);
                });
                if json_out {
                    let payload = serde_json::json!({
                        "model": compiled.project.name,
                        "output_path": out_path,
                        "report": report,
                        "disclaimer": crate::attest::DISCLAIMER,
                    });
                    println!("{}", serde_json::to_string_pretty(&payload).unwrap());
                } else {
                    print!("{}", report.format_text());
                    println!("written: {out_path}");
                }
            }
            _ => match crate::rom::cli::cli(&args[2..]) {
                Ok(t) => println!("{t}"),
                Err(e) => {
                    eprintln!("error: {e}\n       omp-cli rom inspect <model.json|demo_id> [--json]\n       omp-cli rom compile <model.json|demo_id> --out <compiled.json> [--json] [--allow-mvem-gas]");
                    std::process::exit(1);
                }
            },
        },
        Some("show") => match crate::run::load_file_paged(Path::new(args.get(2).map(|s| s.as_str()).unwrap_or(""))) {
            Ok((p, r, opt_res, mc_res)) => {
                println!("{}: {} components, {} result case(s)", p.name, p.components.len(), r.len());
                for c in &r {
                    print_show_case(&p, c);
                }
                if let Some(opt) = &opt_res {
                    print_opt_summary("optimization/DOE", opt);
                }
                if let Some(mc) = &mc_res {
                    print_mc_summary("Monte Carlo", mc);
                }
            }
            Err(e) => {
                eprintln!(
                    "error: cannot load '{}': {e}\nusage: omp-cli show <saved.ompr>",
                    args.get(2).map(|s| s.as_str()).unwrap_or("")
                );
                std::process::exit(1);
            }
        },
        Some("diff") => {
            let cli = parse_diff_args(&args);
            let left = crate::diff::load_target(&cli.left).unwrap_or_else(|e| {
                eprintln!("error: cannot load '{}': {e}", cli.left);
                std::process::exit(1);
            });
            let right = crate::diff::load_target(&cli.right).unwrap_or_else(|e| {
                eprintln!("error: cannot load '{}': {e}", cli.right);
                std::process::exit(1);
            });
            let opts = crate::diff::DiffOptions { rel_tol: cli.rel_tol, abs_tol: cli.abs_tol };
            let diff = crate::diff::diff_targets(&left, &right, opts);
            let rendered = if cli.json {
                serde_json::to_string_pretty(&diff).unwrap_or_else(|e| {
                    eprintln!("error: cannot serialize diff: {e}");
                    std::process::exit(1);
                })
            } else if cli.md {
                crate::diff::format_markdown(&diff)
            } else {
                crate::diff::format_text(&diff)
            };
            if let Some(out) = &cli.out_path {
                if let Err(e) = std::fs::write(out, &rendered) {
                    eprintln!("error: cannot write '{out}': {e}");
                    std::process::exit(1);
                }
                if !cli.json {
                    eprintln!("wrote diff report to {out} ({} bytes)", rendered.len());
                }
            } else {
                print!("{rendered}");
                if !rendered.ends_with('\n') {
                    println!();
                }
            }
            if cli.fail_on_regression && diff.has_regressions() {
                eprintln!(
                    "diff failed: {} KPI regression(s) exceeded tolerance (rel_tol = {:.2e}, abs_tol = {:.2e})",
                    diff.regression_count(),
                    opts.rel_tol,
                    opts.abs_tol
                );
                std::process::exit(2);
            }
        }
        Some("chem-sensitivity") => match crate::chem::cli_sensitivity(&args[2..]) {
            Ok(out) => print!("{out}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        },
        Some("scorecard") => {
            let cli = parse_scorecard_args(&args);
            if cli.list {
                let specs = crate::scorecard::select_benchmarks(&cli.domains);
                let rendered = if cli.json {
                    let infos: Vec<crate::scorecard::BenchmarkInfo> =
                        specs.iter().map(|s| crate::scorecard::BenchmarkInfo::from(*s)).collect();
                    serde_json::to_string_pretty(&infos).unwrap_or_else(|e| {
                        eprintln!("error: cannot serialize benchmark list: {e}");
                        std::process::exit(1);
                    })
                } else if cli.md {
                    crate::scorecard::format_list_markdown(&specs)
                } else {
                    crate::scorecard::format_list_text(&specs)
                };
                if let Some(out) = &cli.out_path {
                    if let Err(e) = std::fs::write(out, &rendered) {
                        eprintln!("error: cannot write '{out}': {e}");
                        std::process::exit(1);
                    }
                    if !cli.json {
                        eprintln!("wrote benchmark list to {out} ({} bytes)", rendered.len());
                    }
                } else {
                    print!("{rendered}");
                    if !rendered.ends_with('\n') {
                        println!();
                    }
                }
                return;
            }
            let selected = crate::scorecard::select_benchmarks(&cli.domains);
            if selected.is_empty() {
                eprintln!("error: no benchmarks matched --domain {:?}", cli.domains);
                std::process::exit(1);
            }
            let total = selected.len();
            let opts = crate::scorecard::ScorecardOptions { domains: cli.domains, timeout_s: cli.timeout_s };
            let mut idx = 0usize;
            let report = crate::scorecard::run_scorecard(&opts, |o| {
                idx += 1;
                if !cli.json {
                    let err_s = o
                        .rel_error_pct
                        .map(|e| format!("err={e:.4}% (tol {:.2}%)", o.tol_pct))
                        .or_else(|| o.detail.clone())
                        .unwrap_or_default();
                    eprintln!(
                        "[{idx:>2}/{total}] {:<7} {:<24} {:>5.2}s  {err_s}",
                        o.status.label(),
                        o.id,
                        o.wall_time_s
                    );
                }
            });
            let rendered = if cli.json {
                serde_json::to_string_pretty(&report).unwrap_or_else(|e| {
                    eprintln!("error: cannot serialize scorecard report: {e}");
                    std::process::exit(1);
                })
            } else if cli.md {
                crate::scorecard::format_markdown(&report)
            } else {
                crate::scorecard::format_text(&report)
            };
            if let Some(out) = &cli.out_path {
                if let Err(e) = std::fs::write(out, &rendered) {
                    eprintln!("error: cannot write '{out}': {e}");
                    std::process::exit(1);
                }
                if !cli.json {
                    eprintln!("wrote scorecard report to {out} ({} bytes)", rendered.len());
                }
            } else {
                print!("{rendered}");
                if !rendered.ends_with('\n') {
                    println!();
                }
            }
            if let Some(ref path) = cli.telemetry_json {
                if let Err(e) = crate::scorecard::write_telemetry_json(std::path::Path::new(path), &report) {
                    eprintln!("error: failed to write telemetry JSON '{path}': {e}");
                    std::process::exit(1);
                }
                if !cli.json {
                    eprintln!("wrote telemetry JSON to {path}");
                }
            }
            if !report.all_passed() {
                std::process::exit(2);
            }
        }
        Some(c @ ("attest" | "certify")) => {
            // `certify` is the old name of `attest` (and `certify verify` of `attest check`); kept for one release
            let mut rest: Vec<String> = args[2..].to_vec();
            if c == "certify" {
                eprintln!(
                    "note: `omp-cli certify` is deprecated: use `omp-cli attest` (`certify verify` is now `attest check`)"
                );
                if rest.first().is_some_and(|a| a == "verify") {
                    rest[0] = "check".into();
                }
            }
            match crate::attest::cli(&rest) {
                Ok(o) => {
                    print!("{}", o.text);
                    if o.code != 0 {
                        std::process::exit(o.code);
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        Some("pkg") => match crate::pkg::cli(&args[2..]) {
            Ok(t) => print!("{t}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        Some("cluster") => match crate::cloud::cluster::cli(&args[2..]) {
            Ok(t) => print!("{t}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        // `omp-cli stream|mcp|server|worker <arguments>` is `omp-stream|omp-mcp|omp-server|omp-worker <arguments>`
        Some(tool @ ("stream" | "mcp" | "server" | "worker")) => run_service_tool(tool, &args[2..]),
        Some("worker-run") => match crate::cloud::run_cli(&args[2..]) {
            Ok(t) => print!("{t}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        },
        Some("post") => run_post_cli(&args),
        Some("psycho") => run_psycho_cli(&args),
        Some("cad") => run_cad_cli(&args),
        Some("export-fmu") => run_export_fmu_cli(&args),
        Some("daq") | Some("calibrate") | Some("efficiency-map") | Some("drive-cycle") | Some("report") => {
            run_studies_cli(&args)
        }
        Some("post3d") => match crate::post3d::tools::cli(&args[2..]) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(2)
            }
        },
        Some("pcb") => run_pcb_cli(&args[2..]),
        Some("topopt") => run_topopt_cli(&args[2..]),
        Some("plc") => run_plc_cli(&args[2..]),
        Some("reliability") => run_reliability_cli(&args[2..]),
        Some("life") => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("");
            let spec = args.get(3).map(|s| s.as_str()).unwrap_or("{}");
            let a: serde_json::Value = serde_json::from_str(spec).unwrap_or_else(|e| {
                eprintln!("error: arguments are not JSON: {e}\nusage: omp-cli life <saved.ompr> '{{\"channel\":\"Component | channel\",\"scale\":1.0,...}}'");
                std::process::exit(1);
            });
            match crate::run::load_file_full(Path::new(path)) {
                Ok((_, results, _, _)) => {
                    let case = a.get("case").and_then(|v| v.as_u64()).map(|v| v as usize);
                    let hit = results.iter().find(|r| case.is_none_or(|i| r.case == i));
                    match hit.ok_or_else(|| "no result case".to_string()).and_then(|r| crate::life::fatigue_tool(r, &a))
                    {
                        Ok(s) => print!("{s}"),
                        Err(e) => {
                            eprintln!("error: {e}");
                            std::process::exit(1);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}\nusage: omp-cli life <saved.ompr> '<json>'");
                    std::process::exit(1);
                }
            }
        }
        Some(x) => {
            eprintln!("unknown command '{x}'\n{}", usage_text());
            std::process::exit(2);
        }
    }
}

fn post_usage() -> &'static str {
    "usage: omp-cli post [file.ompr] --mode <mac|clt|expr> [options] [--json]\n\
     \n\
     Modes:\n\
       --mode mac     Modal Assurance Criterion matrix between modal cases\n\
         --case-a <N>            first case index (default: 0)\n\
         --case-b <N>            second case index (default: case-a for auto-MAC)\n\
         --other <file2.ompr>    optional second .ompr file for cross-model MAC\n\
       --mode clt     Classical Laminate Theory (ABD stiffness + first-ply failure; no file required)\n\
         --stackup <str>         layup notation (default: '[0/45/-45/90]s')\n\
         --ply-t <m>             single ply thickness [m] (default: 0.000125)\n\
         --material <preset>     carbon_epoxy | e_glass | nafems_r0031 (default: carbon_epoxy)\n\
         --nx/--ny/--nxy <N/m>   in-plane force resultants (default: 0)\n\
         --mx/--my/--mxy <N*m/m> bending/twisting moments (default: 0)\n\
         --criterion <name>      tsai_wu | hashin | puck | max_stress | max_strain (default: tsai_wu)\n\
       --mode expr    Evaluate derived expression over FE mesh fields (x, y, z, ux, uy, uz, umag, field, vm_stress)\n\
         --expr <expression>     expression to evaluate (required)\n\
         --case <N>              case index (default: 0)\n\
         --frame <N>             snapshot frame index (default: last frame)\n\
     Common:\n\
       --json                    emit structured JSON output"
}

fn run_post_cli(args: &[String]) {
    let mut input: Option<String> = None;
    let mut other_file: Option<String> = None;
    let mut mode: Option<String> = None;
    let mut case_a: usize = 0;
    let mut case_b: Option<usize> = None;
    let mut frame: Option<usize> = None;
    let mut expr_str: Option<String> = None;
    let mut stackup = "[0/45/-45/90]s".to_string();
    let mut ply_t: f64 = 0.125e-3;
    let mut material = "carbon_epoxy".to_string();
    let mut criterion = "tsai_wu".to_string();
    let mut n_force = [0.0f64; 3];
    let mut m_moment = [0.0f64; 3];
    let mut json_out = false;

    let need_val = |args: &[String], i: usize, flag: &str| -> String {
        args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("error: {flag} requires a value");
            std::process::exit(1);
        })
    };
    let parse_f64 = |v: &str, flag: &str| -> f64 {
        v.parse::<f64>().ok().filter(|x| x.is_finite()).unwrap_or_else(|| {
            eprintln!("error: {flag} expects a finite number (got '{v}')");
            std::process::exit(1);
        })
    };
    let parse_usize = |v: &str, flag: &str| -> usize {
        v.parse::<usize>().unwrap_or_else(|_| {
            eprintln!("error: {flag} expects a non-negative integer (got '{v}')");
            std::process::exit(1);
        })
    };

    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--mode" | "-m" => {
                mode = Some(need_val(args, i, a));
                i += 1;
            }
            "--other" => {
                other_file = Some(need_val(args, i, a));
                i += 1;
            }
            "--case" | "--case-a" => {
                case_a = parse_usize(&need_val(args, i, a), a);
                i += 1;
            }
            "--case-b" => {
                case_b = Some(parse_usize(&need_val(args, i, a), a));
                i += 1;
            }
            "--frame" => {
                frame = Some(parse_usize(&need_val(args, i, a), a));
                i += 1;
            }
            "--expr" => {
                expr_str = Some(need_val(args, i, a));
                i += 1;
            }
            "--stackup" => {
                stackup = need_val(args, i, a);
                i += 1;
            }
            "--ply-t" => {
                ply_t = parse_f64(&need_val(args, i, a), a);
                i += 1;
            }
            "--material" => {
                material = need_val(args, i, a);
                i += 1;
            }
            "--criterion" => {
                criterion = need_val(args, i, a);
                i += 1;
            }
            "--nx" => {
                n_force[0] = parse_f64(&need_val(args, i, a), a);
                i += 1;
            }
            "--ny" => {
                n_force[1] = parse_f64(&need_val(args, i, a), a);
                i += 1;
            }
            "--nxy" => {
                n_force[2] = parse_f64(&need_val(args, i, a), a);
                i += 1;
            }
            "--mx" => {
                m_moment[0] = parse_f64(&need_val(args, i, a), a);
                i += 1;
            }
            "--my" => {
                m_moment[1] = parse_f64(&need_val(args, i, a), a);
                i += 1;
            }
            "--mxy" => {
                m_moment[2] = parse_f64(&need_val(args, i, a), a);
                i += 1;
            }
            "--json" => json_out = true,
            x if x.starts_with('-') => {
                eprintln!("error: unknown option '{x}' for `post`\n\n{}", post_usage());
                std::process::exit(1);
            }
            pos => {
                if input.is_none() {
                    input = Some(pos.to_string());
                } else {
                    eprintln!("error: unexpected argument '{pos}'\n\n{}", post_usage());
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    let mode_s = mode.unwrap_or_else(|| {
        eprintln!("error: --mode <mac|clt|expr> is required\n\n{}", post_usage());
        std::process::exit(1);
    });

    match mode_s.to_ascii_lowercase().as_str() {
        "mac" => {
            let inp = input.unwrap_or_else(|| {
                eprintln!("error: `post --mode mac` requires an input <file.ompr>");
                std::process::exit(1);
            });
            let loaded_a = load_full_or_exit(Some(&inp));
            let ra = export::select_case(&loaded_a.results, Some(case_a)).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let loaded_b_opt = other_file.as_ref().map(|p| load_full_or_exit(Some(p)));
            let rb = if let Some(ref lb) = loaded_b_opt {
                export::select_case(&lb.results, Some(case_b.unwrap_or(0)))
            } else {
                export::select_case(&loaded_a.results, Some(case_b.unwrap_or(case_a)))
            }
            .unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let ma = crate::post::extract_mode_vectors(&ra.modes);
            let mb = crate::post::extract_mode_vectors(&rb.modes);
            if ma.is_empty() || mb.is_empty() {
                eprintln!("error: no modal mode shapes found in selected case(s)");
                std::process::exit(1);
            }
            let mac = crate::post::mac_matrix(&ma, &mb);
            if json_out {
                let out = serde_json::json!({
                    "mode": "mac",
                    "frequencies_a_hz": ra.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
                    "frequencies_b_hz": rb.modes.iter().map(|m| m.freq).collect::<Vec<_>>(),
                    "mac": mac,
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!("MAC matrix ({} x {}):", ma.len(), mb.len());
                for (r_i, row) in mac.iter().enumerate() {
                    let f_a = ra.modes.get(r_i).map(|m| m.freq).unwrap_or(0.0);
                    let vals: Vec<String> = row.iter().map(|v| format!("{v:6.3}")).collect();
                    println!("  M{:>2} ({:8.2} Hz): {}", r_i + 1, f_a, vals.join(" "));
                }
            }
        }
        "clt" => {
            let mat = match material.to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
                "carbon_epoxy" | "carbon" | "cfrp" | "as4_3501_6" => {
                    crate::comp::PlyMaterial::carbon_epoxy_as4_3501_6()
                }
                "e_glass" | "eglass" | "glass" | "gfrp" => crate::comp::PlyMaterial::e_glass_epoxy(),
                "nafems_r0031" | "nafems" => crate::comp::PlyMaterial::nafems_r0031(),
                other => {
                    eprintln!("error: unknown --material '{other}' (use carbon_epoxy, e_glass, or nafems_r0031)");
                    std::process::exit(1);
                }
            };
            let crit = match criterion.to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
                "tsai_wu" | "tsaiwu" => crate::comp::FailureCriterion::TsaiWu,
                "hashin" => crate::comp::FailureCriterion::Hashin,
                "puck" => crate::comp::FailureCriterion::Puck,
                "max_stress" | "maxstress" => crate::comp::FailureCriterion::MaxStress,
                "max_strain" | "maxstrain" => crate::comp::FailureCriterion::MaxStrain,
                other => {
                    eprintln!(
                        "error: unknown --criterion '{other}' (use tsai_wu, hashin, puck, max_stress, or max_strain)"
                    );
                    std::process::exit(1);
                }
            };
            let layup = crate::comp::parse_stackup_notation(&stackup, ply_t, &mat).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let abd = crate::comp::compute_abd(&layup).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let resp = crate::comp::solve_clt(&abd, n_force, m_moment).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let fpf = crate::comp::first_ply_failure(&resp, &abd, crit).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            if json_out {
                let out = serde_json::json!({
                    "mode": "clt",
                    "stackup": stackup,
                    "material": mat.name,
                    "ply_count": abd.plies.len(),
                    "total_thickness_m": abd.total_thickness,
                    "areal_mass_kg_m2": abd.areal_mass,
                    "Ex_pa": abd.ex,
                    "Ey_pa": abd.ey,
                    "Gxy_pa": abd.gxy,
                    "nuxy": abd.nuxy,
                    "Ex_flex_pa": abd.ex_flex,
                    "Ey_flex_pa": abd.ey_flex,
                    "A": abd.a,
                    "B": abd.b,
                    "D": abd.d,
                    "midplane_strain": resp.midplane_strain,
                    "curvature": resp.curvature,
                    "fpf_criterion": fpf.criterion,
                    "fpf_load_factor": fpf.load_factor,
                    "fpf_critical_ply": fpf.critical_ply,
                    "fpf_mode": fpf.mode,
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!(
                    "CLT Laminate {} ({}, {} plies, t = {:.3} mm, areal mass = {:.3} kg/m²):",
                    stackup,
                    mat.name,
                    abd.plies.len(),
                    abd.total_thickness * 1e3,
                    abd.areal_mass
                );
                println!(
                    "  Effective moduli: Ex = {:.3} GPa, Ey = {:.3} GPa, Gxy = {:.3} GPa, nuxy = {:.4}",
                    abd.ex * 1e-9,
                    abd.ey * 1e-9,
                    abd.gxy * 1e-9,
                    abd.nuxy
                );
                println!(
                    "  Flexural moduli:  Ex_flex = {:.3} GPa, Ey_flex = {:.3} GPa, Gxy_flex = {:.3} GPa",
                    abd.ex_flex * 1e-9,
                    abd.ey_flex * 1e-9,
                    abd.gxy_flex * 1e-9
                );
                println!(
                    "  First-ply failure ({:?}): load factor = {:.4}, critical ply = {}, mode = {}",
                    fpf.criterion, fpf.load_factor, fpf.critical_ply, fpf.mode
                );
            }
        }
        "expr" => {
            let inp = input.unwrap_or_else(|| {
                eprintln!("error: `post --mode expr` requires an input <file.ompr>");
                std::process::exit(1);
            });
            let ex = expr_str.unwrap_or_else(|| {
                eprintln!("error: `post --mode expr` requires --expr <expression>");
                std::process::exit(1);
            });
            let loaded = load_full_or_exit(Some(&inp));
            let r = export::select_case(&loaded.results, Some(case_a)).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let (snap_ref, ref_snap_ref) = if r.frame_count() > 0 {
                let nf = r.frame_count();
                let fi = frame.unwrap_or(nf - 1).min(nf - 1);
                (r.frame_at(fi).unwrap(), r.frame_at(0).unwrap())
            } else if let Some(m) = r.modes.first()
                && !m.frames.is_empty()
            {
                let fi = frame.unwrap_or(m.frames.len() - 1).min(m.frames.len() - 1);
                (crate::run::FrameRef::Borrowed(&m.frames[fi]), crate::run::FrameRef::Borrowed(&m.frames[0]))
            } else {
                eprintln!("error: case {} contains no mesh frames", r.case);
                std::process::exit(1);
            };
            let (snap, ref_snap) = (&*snap_ref, &*ref_snap_ref);
            let mut fields = std::collections::BTreeMap::<String, Vec<f64>>::new();
            let n = snap.nodes.len();
            if n > 0 {
                let (mut xs, mut ys, mut zs) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
                let (mut ux, mut uy, mut uz, mut umag) =
                    (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
                for k in 0..n {
                    let pt = snap.nodes[k];
                    let p0 = ref_snap.nodes.get(k).copied().unwrap_or(pt);
                    let (dx, dy, dz) =
                        (pt[0] as f64 - p0[0] as f64, pt[1] as f64 - p0[1] as f64, pt[2] as f64 - p0[2] as f64);
                    xs.push(pt[0] as f64);
                    ys.push(pt[1] as f64);
                    zs.push(pt[2] as f64);
                    ux.push(dx);
                    uy.push(dy);
                    uz.push(dz);
                    umag.push((dx * dx + dy * dy + dz * dz).sqrt());
                }
                fields.insert("x".into(), xs);
                fields.insert("y".into(), ys);
                fields.insert("z".into(), zs);
                fields.insert("ux".into(), ux);
                fields.insert("uy".into(), uy);
                fields.insert("uz".into(), uz);
                fields.insert("umag".into(), umag);
                if snap.field.len() == n {
                    fields.insert("field".into(), snap.field.iter().map(|&v| v as f64).collect());
                }
            } else if let Some(st0) = snap.stress.first()
                && !st0.is_empty()
            {
                fields.insert("vm_stress".into(), st0.iter().map(|&v| v as f64).collect());
            } else {
                eprintln!("error: frame {i} has neither FE nodes nor elemental stress values");
                std::process::exit(1);
            }
            let res = crate::post::eval_mesh_field_expr(&ex, &fields).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            if json_out {
                let out = serde_json::json!({
                    "mode": "expr",
                    "expression": res.expression,
                    "frame": i,
                    "count": res.count,
                    "min": res.min,
                    "max": res.max,
                    "mean": res.mean,
                    "rms": res.rms,
                });
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!(
                    "Mesh expression '{}' (frame {}, {} entities): min = {:.6e}, max = {:.6e}, mean = {:.6e}, rms = {:.6e}",
                    res.expression, i, res.count, res.min, res.max, res.mean, res.rms
                );
            }
        }
        other => {
            eprintln!("error: unknown --mode '{other}' (use mac, clt, or expr)\n\n{}", post_usage());
            std::process::exit(1);
        }
    }
}

fn psycho_usage() -> &'static str {
    "usage: omp-cli psycho <file.ompr|demo|model.json> [--case N] [--channel <comp|name>] [--field free|diffuse] [--tv] [--epnl] [--json]\n\
     \n\
     Computes ISO 532-1 Zwicker loudness (sone/phon), DIN 45692 sharpness (acum), Daniel & Weber\n\
     roughness (asper), Fastl & Zwicker fluctuation strength (vacil), ECMA-74 / tonal audibility / Aures\n\
     tonality, and A/C/Z-weighted equivalent SPL on an acoustic channel.\n\
     \n\
     Options:\n\
       --case <N>                case index (default: 0)\n\
       --channel <comp|name>     audio track or channel substring selector (default: first acoustic track/Pa channel)\n\
       --field <free|diffuse>    ISO 532-1 acoustic field incidence (default: free)\n\
       --tv                      also compute time-varying loudness (N5, N50, N_max)\n\
       --epnl                    also compute ICAO Annex 16 / FAR 36 EPNL [EPNdB]\n\
       --json                    emit structured JSON output"
}

fn run_psycho_cli(args: &[String]) {
    let mut input: Option<String> = None;
    let mut case_idx: Option<usize> = None;
    let mut channel: Option<String> = None;
    let mut field_s = "free".to_string();
    let mut tv = false;
    let mut epnl = false;
    let mut json_out = false;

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
            "--case" => {
                let v = need_val(args, i, a);
                case_idx = Some(v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: --case expects a non-negative integer (got '{v}')");
                    std::process::exit(1);
                }));
                i += 1;
            }
            "--channel" => {
                channel = Some(need_val(args, i, a));
                i += 1;
            }
            "--field" => {
                field_s = need_val(args, i, a);
                i += 1;
            }
            "--tv" => tv = true,
            "--epnl" => epnl = true,
            "--json" => json_out = true,
            x if x.starts_with('-') => {
                eprintln!("error: unknown option '{x}' for `psycho`\n\n{}", psycho_usage());
                std::process::exit(1);
            }
            pos => {
                if input.is_none() {
                    input = Some(pos.to_string());
                } else {
                    eprintln!("error: unexpected argument '{pos}'\n\n{}", psycho_usage());
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    let inp = input.unwrap_or_else(|| {
        eprintln!("{}", psycho_usage());
        std::process::exit(1);
    });
    let field = match field_s.to_ascii_lowercase().as_str() {
        "free" => crate::psychoacoustics::FieldType::Free,
        "diffuse" => crate::psychoacoustics::FieldType::Diffuse,
        other => {
            eprintln!("error: unknown --field '{other}' (use free or diffuse)");
            std::process::exit(1);
        }
    };

    let loaded = load_full_or_exit(Some(&inp));
    let mut results = loaded.results;
    if results.is_empty() {
        let p = &loaded.project;
        let cases: Vec<usize> = match case_idx {
            Some(c) if c < p.cases.cases.len() => vec![c],
            _ => (0..p.cases.cases.len()).filter(|k| p.cases.cases[*k].active).collect(),
        };
        if !json_out {
            eprintln!("no stored results in '{inp}'; running study ({} case(s))...", cases.len());
        }
        results = run_cases_collect(p, &cases, |_, _| {});
    }

    let r = export::select_case(&results, case_idx).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });

    let q = channel.as_deref().map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());
    let (samples, fs, label) = if let Some(tr) = r.audio.iter().find(|tr| {
        !tr.data.is_empty()
            && tr.dt > 0.0
            && match &q {
                None => true,
                Some(f) => {
                    let full = format!("{} | {}", tr.comp, tr.name).to_lowercase();
                    full.contains(f) || tr.comp.to_lowercase().contains(f) || tr.name.to_lowercase().contains(f)
                }
            }
    }) {
        (
            tr.data.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            1.0 / tr.dt,
            format!("{} | {} (audio track)", tr.comp, tr.name),
        )
    } else {
        let n_t = r.sample_count();
        if n_t < 4 {
            eprintln!("error: case {} has no audio tracks and fewer than 4 time samples", r.case);
            std::process::exit(1);
        }
        let dt_avg = (r.time_at(n_t - 1).unwrap_or(0.0) - r.time_at(0).unwrap_or(0.0)) / (n_t - 1) as f64;
        if !(dt_avg > 0.0 && dt_avg.is_finite()) {
            eprintln!("error: non-positive time step in case {}", r.case);
            std::process::exit(1);
        }
        let pick = if let Some(ref f) = q {
            r.channels.iter().enumerate().find_map(|(idx, ch)| {
                let full = format!("{} | {}", ch.comp, ch.name).to_lowercase();
                (r.channel_len(idx) >= 4
                    && (full.contains(f) || ch.comp.to_lowercase().contains(f) || ch.name.to_lowercase().contains(f)))
                .then_some(idx)
            })
        } else {
            r.channels
                .iter()
                .enumerate()
                .find_map(|(idx, ch)| {
                    let nl = ch.name.to_lowercase();
                    (r.channel_len(idx) >= 4
                        && (ch.unit == "Pa" || nl.contains("pressure") || nl.contains("sound") || nl.contains("mic")))
                    .then_some(idx)
                })
                .or_else(|| r.channels.iter().enumerate().find_map(|(idx, _)| (r.channel_len(idx) >= 4).then_some(idx)))
        };
        let Some(ci) = pick else {
            eprintln!("error: no matching acoustic channel in case {}", r.case);
            std::process::exit(1);
        };
        let raw = r.channel_cow(ci);
        let mean = raw.iter().sum::<f64>() / raw.len() as f64;
        let ch = &r.channels[ci];
        (
            raw.iter().map(|&v| v - mean).collect::<Vec<_>>(),
            1.0 / dt_avg,
            format!("{} | {} [{}]", ch.comp, ch.name, ch.unit),
        )
    };

    let laeq = crate::psychoacoustics::equivalent_level(&samples, fs, crate::psychoacoustics::Weighting::A);
    let lceq = crate::psychoacoustics::equivalent_level(&samples, fs, crate::psychoacoustics::Weighting::C);
    let lzeq = crate::psychoacoustics::equivalent_level(&samples, fs, crate::psychoacoustics::Weighting::Z);
    let loud = crate::psychoacoustics::zwicker_loudness(&samples, fs, field);
    let sharp = crate::psychoacoustics::sharpness_from_specific(&loud.specific_loudness);
    let rough = crate::psychoacoustics::roughness(&samples, fs);
    let fluc = crate::psychoacoustics::fluctuation_strength(&samples, fs);
    let ton = crate::psychoacoustics::analyze_tonality(&samples, fs);
    let tv_res = tv.then(|| crate::psychoacoustics::loudness_time_varying(&samples, fs, field));
    let ep_res = epnl.then(|| crate::psychoacoustics::compute_epnl(&samples, fs, 0.5));

    if json_out {
        let mut map = serde_json::Map::new();
        map.insert("case".into(), serde_json::json!(r.case));
        map.insert("channel".into(), serde_json::json!(label));
        map.insert("sample_rate_hz".into(), serde_json::json!(fs));
        map.insert("samples".into(), serde_json::json!(samples.len()));
        map.insert("field".into(), serde_json::json!(field));
        map.insert("laeq_dba".into(), serde_json::json!(laeq));
        map.insert("lceq_dbc".into(), serde_json::json!(lceq));
        map.insert("lzeq_db_spl".into(), serde_json::json!(lzeq));
        map.insert("loudness_sone".into(), serde_json::json!(loud.loudness_sone));
        map.insert("loudness_phon".into(), serde_json::json!(loud.loudness_phon));
        map.insert("sharpness_acum".into(), serde_json::json!(sharp));
        map.insert("roughness_asper".into(), serde_json::json!(rough));
        map.insert("fluctuation_vacil".into(), serde_json::json!(fluc));
        map.insert("tnr_db".into(), serde_json::json!(ton.tnr_db));
        map.insert("pr_db".into(), serde_json::json!(ton.pr_db));
        map.insert("prominent_tone".into(), serde_json::json!(ton.prominent));
        map.insert("tone_freq_hz".into(), serde_json::json!(ton.tone_freq_hz));
        map.insert("din_kt_db".into(), serde_json::json!(ton.din_kt_db));
        map.insert("aures_tu".into(), serde_json::json!(ton.aures_tu));
        if let Some(ref t) = tv_res {
            map.insert(
                "time_varying".into(),
                serde_json::json!({"n5_sone": t.n5, "n50_sone": t.n50, "n_max_sone": t.n_max}),
            );
        }
        if let Some(ref e) = ep_res {
            map.insert("epnl_epndb".into(), serde_json::json!(e.epnl_epndb));
        }
        println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(map)).unwrap());
    } else {
        println!(
            "Psychoacoustics — {} (case {}, {:.1} Hz, {} samples, {:?} field):",
            label,
            r.case,
            fs,
            samples.len(),
            field
        );
        println!("  SPL:         LAeq = {:.2} dBA, LCeq = {:.2} dBC, LZeq = {:.2} dB", laeq, lceq, lzeq);
        println!("  Loudness:    {:.2} sone ({:.2} phon)", loud.loudness_sone, loud.loudness_phon);
        println!("  Sharpness:   {:.3} acum", sharp);
        println!("  Roughness:   {:.3} asper", rough);
        println!("  Fluctuation: {:.3} vacil", fluc);
        println!(
            "  Tonality:    TNR = {:.2} dB, PR = {:.2} dB (prominent={}, f = {:.1} Hz), DIN K_T = {:.2} dB, Aures = {:.3} tu",
            ton.tnr_db, ton.pr_db, ton.prominent, ton.tone_freq_hz, ton.din_kt_db, ton.aures_tu
        );
        if let Some(ref t) = tv_res {
            println!(
                "  Time-varying loudness: N5 = {:.2} sone, N50 = {:.2} sone, N_max = {:.2} sone",
                t.n5, t.n50, t.n_max
            );
        }
        if let Some(ref e) = ep_res {
            println!(
                "  EPNL:        {:.2} EPNdB (PNLTM = {:.2} PNdB, D = {:.2} dB)",
                e.epnl_epndb, e.pnltm, e.duration_corr_d
            );
        }
    }
}

fn export_fmu_usage() -> &'static str {
    "usage: omp-cli export-fmu <example | model.json> [<out.fmu>] [--fmi 2|3] [--case N] [options]\n\
     \n\
     Writes a transient model as a Co-Simulation FMU (FMI 2.0 or 3.0). The live controls of the model\n\
     (actuators, sources, set-points: the inputs of the real-time mode) become input variables, its\n\
     result channels ('Component | channel') outputs and its case parameters parameters; the FMU\n\
     advances the model by its study step per internal step.\n\
     \n\
     Options:\n\
       --output <out.fmu>, -o      destination (default: <model identifier>.fmu in the current folder)\n\
       --fmi <2|3>                 FMI version (default: 2)\n\
       --case <N>                  case of the model to export (default: 0)\n\
       --inputs <a;b;...>          live controls to expose as inputs (default: all); repeatable, ';' separates names\n\
       --outputs <a;b;...>         result channels to expose as outputs (default: all, at most 1000)\n\
       --params <a;b;...>          case parameters to expose (default: all)\n\
       --id <name>                 modelIdentifier = file name of the FMU's library (default: the model name)\n\
       --binary <lib>              the omp-fmu shared library to pack (default: OMP_FMU_LIB, then next to omp-cli / in lib/fmu)\n\
       --bundle <lib>              a further shared library to copy next to it; repeatable\n\
       --require-binary            fail instead of writing an FMU without a library (exit code 3)\n\
       --author <text>             author in modelDescription.xml\n\
     \n\
     Build the library with `cargo build --release -p omp-fmu`. Without it the FMU holds the description and\n\
     resources only and an importer cannot simulate it."
}

fn run_export_fmu_cli(args: &[String]) {
    use crate::fmu_export::{FmiVersion, FmuOptions};

    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut opts = FmuOptions::default();

    let need_val = |args: &[String], i: usize, flag: &str| -> String {
        args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("error: {flag} requires a value");
            std::process::exit(1);
        })
    };
    // `a;b` or one name per repeated flag; the names of live controls and channels contain spaces and `|`, never `;`
    let add_names = |slot: &mut Option<Vec<String>>, v: &str| {
        slot.get_or_insert_with(Vec::new).extend(crate::fmu_import::split_names(v));
    };

    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--output" | "-o" => {
                output = Some(need_val(args, i, a));
                i += 1;
            }
            "--fmi" | "--version" => {
                let v = need_val(args, i, a);
                opts.version = FmiVersion::parse(&v).unwrap_or_else(|| {
                    eprintln!("error: {a} expects 2 or 3 (got '{v}')");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--case" => {
                let v = need_val(args, i, a);
                opts.case = v.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("error: --case expects a non-negative integer (got '{v}')");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--inputs" => {
                let v = need_val(args, i, a);
                add_names(&mut opts.inputs, &v);
                i += 1;
            }
            "--outputs" => {
                let v = need_val(args, i, a);
                add_names(&mut opts.outputs, &v);
                i += 1;
            }
            "--params" => {
                let v = need_val(args, i, a);
                add_names(&mut opts.params, &v);
                i += 1;
            }
            "--id" => {
                opts.model_identifier = Some(need_val(args, i, a));
                i += 1;
            }
            "--binary" => {
                opts.binary = Some(std::path::PathBuf::from(need_val(args, i, a)));
                i += 1;
            }
            "--bundle" => {
                opts.bundle.push(std::path::PathBuf::from(need_val(args, i, a)));
                i += 1;
            }
            "--author" => {
                opts.author = need_val(args, i, a);
                i += 1;
            }
            "--require-binary" => opts.require_binary = true,
            x if x.starts_with('-') => {
                eprintln!("error: unknown option '{x}' for `export-fmu`\n\n{}", export_fmu_usage());
                std::process::exit(1);
            }
            pos => {
                if input.is_none() {
                    input = Some(pos.to_string());
                } else if output.is_none() {
                    output = Some(pos.to_string());
                } else {
                    eprintln!("error: unexpected argument '{pos}'\n\n{}", export_fmu_usage());
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    let Some(inp) = input else {
        eprintln!("{}", export_fmu_usage());
        std::process::exit(1);
    };
    let project = load_or_exit(Some(&inp));
    let out_path = output.unwrap_or_else(|| {
        format!(
            "{}.fmu",
            opts.model_identifier
                .clone()
                .map(|s| crate::fmu_export::sanitize_identifier(&s))
                .unwrap_or_else(|| crate::fmu_export::sanitize_identifier(&project.name))
        )
    });
    match crate::fmu_export::write_fmu(&project, &opts, Path::new(&out_path)) {
        Ok(out) => {
            println!(
                "wrote {out_path}: FMI {} Co-Simulation, {} inputs, {} outputs, {} parameters, step {} s, end {} s, platform {}{}",
                out.version.text(),
                out.spec.inputs.len(),
                out.spec.outputs.len(),
                out.spec.params.len(),
                out.spec.dt,
                out.spec.t_end,
                out.platform,
                if out.has_binary { "" } else { " (no library inside)" }
            );
            for n in &out.notes {
                eprintln!("note: {n}");
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            // a missing library is the one failure a build script can test for
            std::process::exit(if opts.require_binary && e.contains("omp-fmu") { 3 } else { 1 });
        }
    }
}

fn studies_usage() -> &'static str {
    "usage:\n\
     \x20 omp-cli daq <file.tdms|mf4|h5|csv>\n\
     \x20 omp-cli calibrate <model> [--data <file>|project] [--setup setup.json] [--method auto|lbfgsb|neldermead|bo|adjoint|lm] [--max-evals N] [--span X] [--max-time-shift S] [--apply <out.ompr>] [--json]\n\
     \x20 omp-cli efficiency-map <model> [--speed-max-rpm N] [--n-speed N] [--n-torque N] [--out dir] [--json]\n\
     \x20 omp-cli drive-cycle <model> [--cycle wltp|ftp75|us06|nedc] [--vehicle key=value,...] [--json]\n\
     \x20 omp-cli report <template.md> [--model <model|results>] [--case N] [--cycle wltp|...] [--out dir] [--name base] [--strict]\n\
     \n\
     daq: reads NI TDMS, ASAM MDF4, HDF5 and oscilloscope / generic CSV and prints channels, units, sample counts and ranges.\n\
     calibrate: without --setup the measured channels are mapped to model result channels of the same name and every positive case\n\
     parameter is fitted within a factor --span (default 10); --data project uses the 1-D project tables meas_<channel>.\n\
     --apply writes the calibrated model (with a run of case 0) to the given .ompr file.\n\
     efficiency-map / drive-cycle: use the first el_pmsm of the model (dc link from the inverter, current limit from the FOC); --out writes the\n\
     map as CSV files. Vehicle keys: mass_kg, cd_a_m2, c_rr, rho_air, wheel_radius_m, gear_ratio, gear_eff, rotating_mass_kg, motor_inertia,\n\
     n_motors, aux_power_w, battery_eff_discharge, battery_eff_charge, regen_share.\n\
     report: pointers {{kpi: ...}} {{channel: ...}} {{metric: ...}} {{param: ...}} {{value: ...}} {{plot: ...}} {{table: ...}} {{check: ...}}; results come from --model\n\
     (stored results, else the study is run) or from --cycle (drive-cycle simulation of the machine in --model). Exit code 2 when a check fails."
}

fn run_studies_cli(args: &[String]) {
    use crate::opt::calibrate as cal;
    use crate::studies::{drive_cycle as dcy, effmap as eff};
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let die = |msg: String| -> ! {
        eprintln!("error: {msg}");
        std::process::exit(1)
    };
    // `--flag value` options, `--json` / `--strict` switches, positionals
    let mut pos: Vec<String> = Vec::new();
    let mut opts: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--json" || a == "--strict" {
            opts.insert(a.trim_start_matches("--").to_string(), String::new());
        } else if let Some(k) = a.strip_prefix("--") {
            i += 1;
            let v = args.get(i).cloned().unwrap_or_else(|| die(format!("--{k} requires a value")));
            opts.insert(k.to_string(), v);
        } else {
            pos.push(a.to_string());
        }
        i += 1;
    }
    let json_out = opts.contains_key("json");
    let num = |k: &str| -> Option<f64> {
        opts.get(k).map(|v| v.parse::<f64>().unwrap_or_else(|_| die(format!("--{k} expects a number (got '{v}')"))))
    };
    let first =
        pos.first().cloned().unwrap_or_else(|| die(format!("`{cmd}` needs an argument\n\n{}", studies_usage())));
    match cmd {
        "daq" => {
            let d = crate::daq::read_daq_file(Path::new(&first)).unwrap_or_else(|e| die(e));
            print!("{}", d.summary());
        }
        "calibrate" => {
            let loaded = load_full_or_exit(Some(&first));
            let mut project = loaded.project;
            let cancel = AtomicBool::new(false);
            let data = match opts.get("data").map(|s| s.as_str()).unwrap_or("project") {
                "project" => cal::daq_from_tables(&project, cal::MEASURED_TABLE_PREFIX).unwrap_or_else(|e| die(e)),
                path => crate::daq::read_daq_file(Path::new(path)).unwrap_or_else(|e| die(e)),
            };
            let mut setup: cal::CalSetup = if let Some(p) = opts.get("setup") {
                let text = std::fs::read_to_string(p).unwrap_or_else(|e| die(format!("cannot read '{p}': {e}")));
                serde_json::from_str(&text).unwrap_or_else(|e| die(format!("'{p}': {e}")))
            } else {
                let first_run = crate::run::run_case(&project, 0, &cancel, &mut |_| {});
                if let Some(e) = &first_run.error {
                    die(format!("the model does not run: {e}"));
                }
                let (s, log) = cal::guide_setup(&project, &data, &first_run, num("span").unwrap_or(10.0))
                    .unwrap_or_else(|e| die(e));
                for l in log {
                    eprintln!("{l}");
                }
                s
            };
            if let Some(m) = opts.get("method") {
                setup.method = cal::CalMethod::parse(m).unwrap_or_else(|| die(format!("unknown --method '{m}'")));
            }
            if let Some(n) = num("max-evals") {
                setup.max_evals = n.max(1.0) as usize;
            }
            if let Some(v) = num("max-time-shift") {
                setup.max_time_shift = Some(v);
            }
            let res = cal::calibrate_project(&project, &data, &setup, &cancel).unwrap_or_else(|e| die(e));
            if json_out {
                println!("{}", serde_json::to_string_pretty(&res).unwrap_or_default());
            } else {
                print!("{}", res.summary());
            }
            if !setup.luts.is_empty() {
                let tables = cal::export_luts(&setup, &res).unwrap_or_else(|e| die(e));
                eprintln!(
                    "exported {} lookup table(s): {}",
                    tables.len(),
                    tables.iter().map(|t| t.name.clone()).collect::<Vec<_>>().join(", ")
                );
                cal::install_tables(&mut project, tables);
            }
            if let Some(out) = opts.get("apply") {
                res.apply_to_project(&mut project);
                let r = run_cases_collect(&project, &[0], |_, _| {});
                crate::run::save_file(Path::new(out), &project, Some(r.as_slice())).unwrap_or_else(|e| die(e));
                eprintln!("wrote the calibrated model to {out}");
            }
        }
        "efficiency-map" | "drive-cycle" => {
            let p = load_or_exit(Some(&first));
            let (name, spec, lim) = eff::drive_from_project(&p).unwrap_or_else(|e| die(e));
            let dflt = if cmd == "drive-cycle" { (33, 31) } else { (49, 41) };
            let st = eff::EffMapSettings {
                speed_max_rpm: num("speed-max-rpm").unwrap_or(12000.0),
                n_speed: num("n-speed").map(|v| v as usize).unwrap_or(dflt.0),
                n_torque: num("n-torque").map(|v| v as usize).unwrap_or(dflt.1),
            };
            let map = eff::compute_map(&eff::MotorDrive::new(spec, lim), &st).unwrap_or_else(|e| die(e));
            if cmd == "efficiency-map" {
                println!("{name}: {}", map.summary());
                if let Some(dir) = opts.get("out") {
                    std::fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("cannot create '{dir}': {e}")));
                    let tables = map.to_tables(&name.replace(' ', "_")).unwrap_or_else(|e| die(e));
                    for t in &tables {
                        let mut csv = String::new();
                        if t.axes.len() == 1 {
                            csv.push_str(&format!(
                                "{} [{}],{} [{}]\n",
                                t.axes[0].name, t.axes[0].unit, t.name, t.value_unit
                            ));
                            for (x, v) in t.axes[0].coords.iter().zip(&t.values) {
                                csv.push_str(&format!("{x},{v}\n"));
                            }
                        } else {
                            csv.push_str(&format!(
                                "{} [{}] \\ {} [{}]",
                                t.axes[0].name, t.axes[0].unit, t.axes[1].name, t.axes[1].unit
                            ));
                            for y in &t.axes[1].coords {
                                csv.push_str(&format!(",{y}"));
                            }
                            csv.push('\n');
                            let ny = t.axes[1].coords.len();
                            for (i, x) in t.axes[0].coords.iter().enumerate() {
                                csv.push_str(&format!("{x}"));
                                for j in 0..ny {
                                    csv.push_str(&format!(",{}", t.values[i * ny + j]));
                                }
                                csv.push('\n');
                            }
                        }
                        let path = Path::new(dir).join(format!("{}.csv", t.name));
                        std::fs::write(&path, csv)
                            .unwrap_or_else(|e| die(format!("cannot write '{}': {e}", path.display())));
                    }
                    eprintln!("wrote {} CSV file(s) to {dir}", tables.len());
                }
            } else {
                let cname = opts.get("cycle").map(|s| s.as_str()).unwrap_or("wltp");
                let cycle = dcy::DriveCycle::by_name(cname)
                    .unwrap_or_else(|| die(format!("unknown --cycle '{cname}' (wltp, ftp75, us06, nedc)")));
                let mut car = dcy::VehicleSpec::default();
                if let Some(kv) = opts.get("vehicle") {
                    for item in kv.split(',').filter(|s| !s.trim().is_empty()) {
                        let (k, v) = item
                            .split_once('=')
                            .unwrap_or_else(|| die(format!("--vehicle expects key=value pairs (got '{item}')")));
                        let v: f64 =
                            v.trim().parse().unwrap_or_else(|_| die(format!("--vehicle {k}: '{v}' is not a number")));
                        car.set(k.trim(), v).unwrap_or_else(|e| die(e));
                    }
                }
                let r = dcy::simulate_drive_cycle(&cycle, &car, &map).unwrap_or_else(|e| die(e));
                if json_out {
                    println!("{}", serde_json::to_string_pretty(&r.scalars()).unwrap_or_default());
                } else {
                    println!("{}", map.summary());
                    println!("{}", r.summary());
                }
            }
        }
        "report" => {
            let template =
                std::fs::read_to_string(&first).unwrap_or_else(|e| die(format!("cannot read '{first}': {e}")));
            let mut scalars = std::collections::BTreeMap::new();
            let (project, result) = if let Some(cname) = opts.get("cycle") {
                let m = opts
                    .get("model")
                    .cloned()
                    .unwrap_or_else(|| die("--cycle needs --model (the model with the el_pmsm)".into()));
                let p = load_or_exit(Some(&m));
                let (_, spec, lim) = eff::drive_from_project(&p).unwrap_or_else(|e| die(e));
                let map = eff::compute_map(
                    &eff::MotorDrive::new(spec, lim),
                    &eff::EffMapSettings { speed_max_rpm: 12000.0, n_speed: 33, n_torque: 31 },
                )
                .unwrap_or_else(|e| die(e));
                let cycle =
                    dcy::DriveCycle::by_name(cname).unwrap_or_else(|| die(format!("unknown --cycle '{cname}'")));
                let r =
                    dcy::simulate_drive_cycle(&cycle, &dcy::VehicleSpec::default(), &map).unwrap_or_else(|e| die(e));
                scalars = r.scalars();
                (p, r.to_case_result())
            } else {
                let m = opts
                    .get("model")
                    .cloned()
                    .unwrap_or_else(|| die("give --model <model|results> (or --cycle)".into()));
                let loaded = load_full_or_exit(Some(&m));
                let case = num("case").map(|v| v as usize);
                let mut results = loaded.results;
                if results.is_empty() {
                    let p = &loaded.project;
                    let cases: Vec<usize> = match case {
                        Some(c) if c < p.cases.cases.len() => vec![c],
                        _ => (0..p.cases.cases.len()).filter(|k| p.cases.cases[*k].active).collect(),
                    };
                    eprintln!("no stored results in '{m}'; running study ({} case(s))...", cases.len());
                    results = run_cases_collect(p, &cases, |_, _| {});
                }
                let r = export::select_case(&results, case).unwrap_or_else(|e| die(e)).clone();
                (loaded.project, r)
            };
            let ctx = crate::report::ReportContext {
                project: Some(&project),
                result: Some(&result),
                named: Vec::new(),
                scalars,
            };
            let report_quantities: Option<Vec<String>> = opts
                .get("quantities")
                .or_else(|| opts.get("channels"))
                .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect());
            let rep_opts =
                crate::report::ReportOptions { strict: opts.contains_key("strict"), quantities: report_quantities };
            let rep = crate::report::render_report_with(&template, &ctx, &rep_opts).unwrap_or_else(|e| die(e));
            for w in &rep.warnings {
                eprintln!("warning: {w}");
            }
            let base = opts.get("name").cloned().unwrap_or_else(|| "report".into());
            match opts.get("out") {
                Some(dir) => {
                    let files = rep.write_to_dir(Path::new(dir), &base).unwrap_or_else(|e| die(e));
                    eprintln!("wrote {} file(s) to {dir}", files.len());
                }
                None => print!("{}", rep.markdown),
            }
            if !rep.all_checks_passed() {
                eprintln!("report checks FAILED");
                std::process::exit(2);
            }
        }
        _ => die(format!("unknown command '{cmd}'")),
    }
}

fn cad_usage() -> &'static str {
    "usage: omp-cli cad <file.urdf|3mf|stl|obj> [--migrate] [--interference] [--convert-out <out.omp.json>] [--density <kg/m3>] [--json]\n\
     \n\
     Imports a CAD/robotics assembly (URDF, 3MF, STL, OBJ), prints part/instance/joint counts and\n\
     bounding box, and optionally runs Mate-to-Chrono migration, exact triangle-triangle\n\
     interference detection, and conversion to an OpenMultiPhysics project file.\n\
     \n\
     Options:\n\
       --migrate                    run Mate-to-Chrono Migration Wizard (OMP kinds, Grübler DOF M, warnings)\n\
       --interference               run AABB + Möller triangle-triangle interference & clearance check\n\
       --convert-out <out.omp.json> convert assembly to live OMP bodies/joints/motors and write JSON\n\
       --density <kg/m3>            fallback density when converting parts without assigned material (default: 7850)\n\
       --json                       emit structured JSON output"
}

fn run_cad_cli(args: &[String]) {
    let mut input: Option<String> = None;
    let mut do_migrate = false;
    let mut do_interference = false;
    let mut convert_out: Option<String> = None;
    let mut density: f64 = 7850.0;
    let mut json_out = false;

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
            "--migrate" => do_migrate = true,
            "--interference" => do_interference = true,
            "--convert-out" | "-o" => {
                convert_out = Some(need_val(args, i, a));
                i += 1;
            }
            "--density" => {
                let v = need_val(args, i, a);
                density = v.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0).unwrap_or_else(|| {
                    eprintln!("error: --density expects a positive finite number (got '{v}')");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--json" => json_out = true,
            x if x.starts_with('-') => {
                eprintln!("error: unknown option '{x}' for `cad`\n\n{}", cad_usage());
                std::process::exit(1);
            }
            pos => {
                if input.is_none() {
                    input = Some(pos.to_string());
                } else {
                    eprintln!("error: unexpected argument '{pos}'\n\n{}", cad_usage());
                    std::process::exit(1);
                }
            }
        }
        i += 1;
    }

    let inp = input.unwrap_or_else(|| {
        eprintln!("{}", cad_usage());
        std::process::exit(1);
    });
    let path = Path::new(&inp);
    if !path.is_file() {
        eprintln!("error: file not found: {}", path.display());
        std::process::exit(1);
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Imported");
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();

    let wrap_solid = |solid: omp_cad::EvaluatedSolid, tag: &str| -> omp_cad::AssemblyAsset {
        let mut asm = omp_cad::AssemblyAsset::new(stem);
        let part = omp_cad::CadPart::from_solid(stem, stem, &solid, tag);
        asm.parts.push(part);
        asm.instances.push(omp_cad::PartInstance {
            id: stem.to_string(),
            name: stem.to_string(),
            part_id: stem.to_string(),
            transform: omp_cad::Transform3D::identity(),
            fixed: false,
            material_override: None,
            physics_role: omp_cad::PhysicsRole::RigidBody,
        });
        asm
    };

    let asm = match ext.as_str() {
        "urdf" => {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{}': {e}", path.display());
                std::process::exit(1);
            });
            omp_cad::import_urdf(&text)
        }
        "mjcf" => {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{}': {e}", path.display());
                std::process::exit(1);
            });
            omp_cad::import_mjcf_str(&text).map(|m| omp_cad::mjcf_to_assembly(&m))
        }
        "xml" => {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{}': {e}", path.display());
                std::process::exit(1);
            });
            if omp_cad::is_mjcf_xml(&text) {
                omp_cad::import_mjcf_str(&text).map(|m| omp_cad::mjcf_to_assembly(&m))
            } else {
                omp_cad::import_urdf(&text)
            }
        }
        "3mf" => {
            let bytes = std::fs::read(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{}': {e}", path.display());
                std::process::exit(1);
            });
            omp_cad::import_3mf(&bytes)
        }
        "stl" => {
            let bytes = std::fs::read(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{}': {e}", path.display());
                std::process::exit(1);
            });
            omp_cad::import_stl(&bytes).map(|s| wrap_solid(s, "stl_mesh"))
        }
        "obj" => {
            let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{}': {e}", path.display());
                std::process::exit(1);
            });
            omp_cad::import_obj(&text).map(|s| wrap_solid(s, "obj_mesh"))
        }
        other => {
            eprintln!("error: unsupported CAD format '{other}'; supported: urdf, 3mf, stl, obj");
            std::process::exit(1);
        }
    }
    .unwrap_or_else(|e| {
        eprintln!("error: failed to import '{}': {e}", path.display());
        std::process::exit(1);
    });

    let mut solids = std::collections::BTreeMap::<String, omp_cad::EvaluatedSolid>::new();
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut any_v = false;
    for pt in &asm.parts {
        if let Ok(s) = omp_cad::evaluate_part_solid(pt) {
            solids.insert(pt.id.clone(), s);
        }
    }
    for inst in &asm.instances {
        if let Some(s) = solids.get(&inst.part_id) {
            for &v in &s.verts {
                let w = inst.transform.transform_point(v);
                any_v = true;
                for k in 0..3 {
                    bmin[k] = bmin[k].min(w[k]);
                    bmax[k] = bmax[k].max(w[k]);
                }
            }
        }
    }
    if !any_v {
        bmin = [0.0; 3];
        bmax = [0.0; 3];
    }

    let mig_opt = do_migrate.then(|| omp_cad::migrate_joints(&asm));
    let int_opt = do_interference.then(|| omp_cad::measure_interference(&asm, &solids));
    let conv_opt = convert_out.as_ref().map(|out_path| {
        let mut proj = Project::default();
        proj.name = asm.name.clone();
        proj.assemblies.push(asm.clone());
        let summary = crate::mcp::tools::convert_assembly_to_project(&asm, &mut proj, density, false, true)
            .unwrap_or_else(|e| {
                eprintln!("error: conversion failed: {e}");
                std::process::exit(1);
            });
        let text = serde_json::to_string_pretty(&proj).unwrap_or_else(|e| {
            eprintln!("error: cannot serialize project: {e}");
            std::process::exit(1);
        });
        if let Err(e) = std::fs::write(out_path, &text) {
            eprintln!("error: cannot write '{out_path}': {e}");
            std::process::exit(1);
        }
        (out_path.clone(), summary)
    });

    if json_out {
        let mut map = serde_json::Map::new();
        map.insert("assembly".into(), serde_json::json!(asm.name));
        map.insert("parts".into(), serde_json::json!(asm.parts.len()));
        map.insert("instances".into(), serde_json::json!(asm.instances.len()));
        map.insert("joints".into(), serde_json::json!(asm.joints.len()));
        map.insert("bbox".into(), serde_json::json!({"min": bmin, "max": bmax}));
        if let Some(ref m) = mig_opt {
            let val = serde_json::to_value(m).unwrap_or_else(|e| {
                eprintln!("error: cannot serialize migration summary: {e}");
                std::process::exit(1);
            });
            map.insert("migration".into(), val);
        }
        if let Some(ref pairs) = int_opt {
            let val = serde_json::to_value(pairs).unwrap_or_else(|e| {
                eprintln!("error: cannot serialize interference pairs: {e}");
                std::process::exit(1);
            });
            map.insert("interference".into(), val);
        }
        if let Some((ref path_s, ref sum)) = conv_opt {
            map.insert("converted_file".into(), serde_json::json!(path_s));
            map.insert("conversion".into(), sum.clone());
        }
        let text = serde_json::to_string_pretty(&serde_json::Value::Object(map)).unwrap_or_else(|e| {
            eprintln!("error: cannot serialize CAD report: {e}");
            std::process::exit(1);
        });
        println!("{text}");
    } else {
        println!(
            "CAD Assembly '{}' ({}): {} part(s), {} instance(s), {} joint(s)",
            asm.name,
            ext,
            asm.parts.len(),
            asm.instances.len(),
            asm.joints.len()
        );
        println!(
            "  BBox [m]: min=[{:.4}, {:.4}, {:.4}], max=[{:.4}, {:.4}, {:.4}]",
            bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
        );
        if let Some(ref m) = mig_opt {
            println!(
                "  Mate migration: Grübler DOF M = {}, over_constrained = {}, mappings = {}, warnings = {}",
                m.grubler_dof,
                m.over_constrained,
                m.mappings.len(),
                m.warnings.len()
            );
            for w in &m.warnings {
                println!("    warning: {w}");
            }
            for s in &m.suggestions {
                println!("    suggestion: {} -> {}", s.issue, s.suggestion);
            }
        }
        if let Some(ref pairs) = int_opt {
            let hits: Vec<_> = pairs.iter().filter(|pr| pr.intersects).collect();
            println!("  Interference: {} pair(s) checked, {} intersecting", pairs.len(), hits.len());
            for pr in hits {
                println!(
                    "    CLASH {} <-> {}: penetration = {:.4e} m, intersecting_tri_pairs = {}",
                    pr.instance_a, pr.instance_b, pr.penetration_depth, pr.intersecting_tri_pairs
                );
            }
        }
        if let Some((ref path_s, ref sum)) = conv_opt {
            println!(
                "  Converted model written to {}: {} bodies, {} joints, {} motors, {} connections (validation_errors={})",
                path_s,
                sum["bodies_created"],
                sum["joints_created"],
                sum["motors_created"],
                sum["connections_created"],
                sum["validation_errors"]
            );
        }
    }
}

fn write_cli_text(out_path: Option<&str>, text: &str) -> Result<(), String> {
    if let Some(p) = out_path {
        let path = Path::new(p);
        if let Some(parent) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
        }
        std::fs::write(path, text).map_err(|e| format!("cannot write '{}': {e}", path.display()))?;
    } else {
        print!("{text}");
    }
    Ok(())
}

fn cli_next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i).map(|s| s.as_str()).ok_or_else(|| format!("missing value for {flag}"))
}

fn pcb_usage() -> &'static str {
    "usage: omp-cli pcb [<board.kicad_pcb|board.xml|board.cvg|sample_mixed_signal>] [options]\n\
     \n\
     Options:\n\
       --fidelity <L0|L1|L2|L3>        evaluation fidelity level (default: L1)\n\
       --board-type <type>             general | mixed_signal | power | rf | high_speed (default: mixed_signal)\n\
       --intent <intent.json>          optional DesignIntent JSON file\n\
       --nets <n1,n2,...>              optional comma-separated net filter\n\
       --rails <r1,r2,...>             optional comma-separated power rail filter\n\
       --wall-budget <s>               optional wall-time budget [s] (default: 30)\n\
       --review                        emit severity-ranked physics review report (default behavior)\n\
       --json                          emit structured JSON output\n\
       --out <path>                    write report to file instead of stdout\n\
       -h, --help                      print this help and exit"
}

fn run_pcb_cli(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", pcb_usage());
        return;
    }
    let mut target: Option<String> = None;
    let mut fidelity_s = "L1".to_string();
    let mut board_type_s = "mixed_signal".to_string();
    let mut intent_path: Option<String> = None;
    let mut nets: Vec<String> = Vec::new();
    let mut rails: Vec<String> = Vec::new();
    let mut wall_budget_s = 30.0_f64;
    let mut as_json = false;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let res: Result<(), String> = match a {
            "--fidelity" => cli_next_arg(args, &mut i, a).map(|v| fidelity_s = v.to_string()),
            "--board-type" => cli_next_arg(args, &mut i, a).map(|v| board_type_s = v.to_string()),
            "--intent" => cli_next_arg(args, &mut i, a).map(|v| intent_path = Some(v.to_string())),
            "--nets" => cli_next_arg(args, &mut i, a).map(|v| {
                nets = v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
            }),
            "--rails" => cli_next_arg(args, &mut i, a).map(|v| {
                rails = v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
            }),
            "--wall-budget" => cli_next_arg(args, &mut i, a).and_then(|v| {
                let x = v.parse::<f64>().map_err(|_| format!("invalid --wall-budget '{v}'"))?;
                if !x.is_finite() || x < 0.0 {
                    return Err(format!("--wall-budget must be finite and non-negative (got '{v}')"));
                }
                wall_budget_s = x;
                Ok(())
            }),
            "--review" => Ok(()),
            "--json" => {
                as_json = true;
                Ok(())
            }
            "--out" | "-o" => cli_next_arg(args, &mut i, a).map(|v| out_path = Some(v.to_string())),
            x if x.starts_with('-') => Err(format!("unknown flag '{x}'")),
            pos => {
                if target.is_none() {
                    target = Some(pos.to_string());
                    Ok(())
                } else {
                    Err(format!("unexpected positional argument '{pos}'"))
                }
            }
        };
        if let Err(e) = res {
            eprintln!("error: {e}\n{}", pcb_usage());
            std::process::exit(1);
        }
        i += 1;
    }

    let exec = (|| -> Result<String, String> {
        let fidelity = crate::pcb::Fidelity::parse(&fidelity_s)?;
        let board = match target.as_deref() {
            None | Some("sample_mixed_signal") | Some("mixed_signal") | Some("default") => {
                crate::pcb::board::BoardModel::sample_4layer_mixed_signal()
            }
            Some(p) => {
                let path = Path::new(p);
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if ext == "xml" || ext == "cvg" {
                    crate::pcb::ipc2581::read_ipc2581_file(path)?
                } else {
                    crate::pcb::kicad::read_kicad_pcb_file(path)?
                }
            }
        };
        let board_type = match board_type_s.trim().to_ascii_lowercase().as_str() {
            "general" | "mixed_signal" | "power" | "rf" | "high_speed" => {
                crate::pcb::intent::BoardType::parse(&board_type_s)
            }
            other => {
                return Err(format!(
                    "unknown --board-type '{other}'; expected general, mixed_signal, power, rf, or high_speed"
                ));
            }
        };
        let intent = match intent_path.as_deref() {
            Some(ip) => {
                let txt = std::fs::read_to_string(ip)
                    .map_err(|e| format!("failed to read DesignIntent '{ip}': {e}"))?;
                crate::pcb::intent::DesignIntent::from_json(&txt)?
            }
            None => crate::pcb::intent::DesignIntent::from_board_defaults(&board, board_type),
        };
        let opts = crate::pcb::EvalOptions { fidelity, nets, rails, wall_budget_s };
        let mut cache = crate::pcb::PcbCache::new();
        let eval = crate::pcb::evaluate_pcb(&board, &intent, &opts, &mut cache)?;
        let review = crate::pcb::review::build_review_report(&eval, &intent);
        if as_json {
            let payload = serde_json::json!({
                "board": {
                    "name": board.name,
                    "source_format": board.source_format,
                    "board_hash": board.board_hash(),
                    "layers": board.stackup.layers.len(),
                    "nets": board.nets.len(),
                    "footprints": board.footprints.len(),
                    "tracks": board.tracks.len(),
                    "vias": board.vias.len(),
                    "zones": board.zones.len(),
                },
                "eval": eval,
                "review": review,
            });
            let mut s = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
            s.push('\n');
            Ok(s)
        } else {
            let mut s = format!(
                "Board: {} (format: {}, hash: {}, layers: {}, nets: {}, footprints: {}, tracks: {}, vias: {}, zones: {})\n\n",
                board.name,
                board.source_format,
                board.board_hash(),
                board.stackup.layers.len(),
                board.nets.len(),
                board.footprints.len(),
                board.tracks.len(),
                board.vias.len(),
                board.zones.len(),
            );
            s.push_str(&review.to_markdown());
            if !s.ends_with('\n') {
                s.push('\n');
            }
            Ok(s)
        }
    })();

    match exec.and_then(|s| write_cli_text(out_path.as_deref(), &s)) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

fn topopt_usage() -> &'static str {
    "usage: omp-cli topopt <saved.ompr> [--case N] [--list] [--export <out.stl|3mf|obj>] [--candidate N] [--format stl_binary|3mf|obj] [--json] [--out <path>]\n\
            omp-cli topopt --bench [--samples N] [--json] [--out <path>]\n\
     \n\
     Options:\n\
       --case <N>                      case index containing CaseResult::topopt (default: first case with archive)\n\
       --list                          list archived topology optimization candidates (default)\n\
       --candidate <N>                 candidate index to export (default: best feasible, else last with 3D mesh)\n\
       --export <path>                 export selected candidate 3D surface mesh (.stl, .3mf, or .obj)\n\
       --format <stl_binary|3mf|obj>   mesh export format (default: inferred from --export extension)\n\
       --bench                         run the 3D implicit lights-out rebuild reliability benchmark\n\
       --samples <N>                   sample count for --bench (default: 16)\n\
       --json                          emit structured JSON output\n\
       --out <path>                    write text/JSON summary to file instead of stdout\n\
       -h, --help                      print this help and exit"
}

fn run_topopt_cli(args: &[String]) {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", topopt_usage());
        return;
    }
    let mut target: Option<String> = None;
    let mut case_req: Option<usize> = None;
    let mut cand_req: Option<usize> = None;
    let mut export_path: Option<String> = None;
    let mut fmt_opt: Option<String> = None;
    let mut bench = false;
    let mut samples: usize = 16;
    let mut as_json = false;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let res: Result<(), String> = match a {
            "--case" => cli_next_arg(args, &mut i, a).and_then(|v| {
                case_req = Some(v.parse::<usize>().map_err(|_| format!("invalid --case '{v}'"))?);
                Ok(())
            }),
            "--candidate" => cli_next_arg(args, &mut i, a).and_then(|v| {
                cand_req = Some(v.parse::<usize>().map_err(|_| format!("invalid --candidate '{v}'"))?);
                Ok(())
            }),
            "--export" => cli_next_arg(args, &mut i, a).map(|v| export_path = Some(v.to_string())),
            "--format" | "-f" => cli_next_arg(args, &mut i, a).map(|v| fmt_opt = Some(v.to_string())),
            "--list" => Ok(()),
            "--bench" => {
                bench = true;
                Ok(())
            }
            "--samples" => cli_next_arg(args, &mut i, a).and_then(|v| {
                samples = v.parse::<usize>().map_err(|_| format!("invalid --samples '{v}'"))?;
                Ok(())
            }),
            "--json" => {
                as_json = true;
                Ok(())
            }
            "--out" | "-o" => cli_next_arg(args, &mut i, a).map(|v| out_path = Some(v.to_string())),
            x if x.starts_with('-') => Err(format!("unknown flag '{x}'")),
            pos => {
                if target.is_none() {
                    target = Some(pos.to_string());
                    Ok(())
                } else {
                    Err(format!("unexpected positional argument '{pos}'"))
                }
            }
        };
        if let Err(e) = res {
            eprintln!("error: {e}\n{}", topopt_usage());
            std::process::exit(1);
        }
        i += 1;
    }

    let exec = (|| -> Result<String, String> {
        if bench {
            let n = samples.max(1);
            let rep = crate::topopt::run_lights_out_rebuild_benchmark(n);
            if as_json {
                let mut s = serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?;
                s.push('\n');
                return Ok(s);
            }
            return Ok(format!(
                "TopOpt 3D lights-out rebuild benchmark ({} samples)\n\
                 exact_builds:             {}/{}\n\
                 watertight_surfaces:      {}/{}\n\
                 zero_inverted_tet_meshes: {}/{}\n\
                 volume range:             [{:.3}, {:.3}] cm^3\n\
                 mean rebuild/surf/tet:    {:.2} / {:.2} / {:.2} ms (total {:.2} ms)\n\
                 Note: Verification & validation benchmark report only; not a regulatory certification.\n",
                rep.n_samples,
                rep.exact_builds,
                rep.n_samples,
                rep.watertight_surfaces,
                rep.n_samples,
                rep.zero_inverted_tet_meshes,
                rep.n_samples,
                rep.min_volume_cm3,
                rep.max_volume_cm3,
                rep.mean_rebuild_ms,
                rep.mean_surface_ms,
                rep.mean_tet_mesh_ms,
                rep.total_elapsed_ms
            ));
        }

        let path_str = target.as_deref().ok_or_else(|| "missing <saved.ompr> path (or pass --bench)".to_string())?;
        let (_, results, _, _) = crate::run::load_file_full(Path::new(path_str))?;
        let res = match case_req {
            Some(ci) => results
                .iter()
                .find(|r| r.case == ci)
                .ok_or_else(|| format!("no results for case {ci}"))?,
            None => results
                .iter()
                .find(|r| r.topopt.is_some())
                .ok_or("no CaseResult contains a topopt archive")?,
        };
        let archive = res
            .topopt
            .as_ref()
            .ok_or_else(|| format!("case {} has no topopt archive", res.case))?;

        let mut exported_json = serde_json::Value::Null;
        if let Some(exp_p) = export_path.as_deref() {
            let cand = if let Some(idx) = cand_req {
                archive
                    .candidates
                    .get(idx)
                    .ok_or_else(|| format!("candidate {idx} out of range ({} candidates)", archive.candidates.len()))?
            } else if let Some(best) = archive.best_feasible_index.and_then(|idx| archive.candidates.get(idx)) {
                best
            } else {
                archive
                    .candidates
                    .iter()
                    .rev()
                    .find(|cd| cd.snapshot.as_ref().is_some_and(|s| s.mesh_3d.is_some()))
                    .or_else(|| archive.baseline_candidate.as_ref())
                    .ok_or("topopt archive has no candidate with a 3D mesh")?
            };
            let snap = cand.snapshot.as_ref().ok_or("selected candidate has no TopologySnapshot")?;
            let preview = snap
                .mesh_3d
                .as_ref()
                .ok_or("selected candidate snapshot has no 3D surface mesh (mesh_3d is None)")?;
            let mesh = crate::geom::export_implicit::SurfaceMesh3D {
                verts: preview.verts.iter().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]).collect(),
                tris: preview.tris.clone(),
                normals: preview.vertex_normals.iter().map(|n| [n[0] as f64, n[1] as f64, n[2] as f64]).collect(),
            };
            let out_exp = Path::new(exp_p);
            let inferred = out_exp
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("stl")
                .to_ascii_lowercase();
            let fmt = fmt_opt.as_deref().unwrap_or(&inferred).trim().to_ascii_lowercase();
            let name = if archive.problem_name.trim().is_empty() {
                format!("topopt_cand_{}", cand.id)
            } else {
                format!("{}_cand_{}", archive.problem_name.replace(' ', "_"), cand.id)
            };
            let bytes = match fmt.as_str() {
                "stl_binary" | "stl" => crate::geom::export_implicit::export_stl_binary_3d(&mesh, &name),
                "3mf" => crate::geom::export_implicit::export_3mf_zip_bytes(
                    &mesh,
                    crate::geom::export_implicit::ThreeMfUnit::Millimeter,
                    &name,
                ),
                "obj" => crate::geom::export_implicit::export_obj_3d(&mesh, &name).into_bytes(),
                other => return Err(format!("unknown export format '{other}' (expected stl_binary, 3mf, or obj)")),
            };
            if let Some(parent) = out_exp.parent().filter(|d| !d.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(|e| format!("cannot create '{}': {e}", parent.display()))?;
            }
            std::fs::write(out_exp, &bytes).map_err(|e| format!("cannot write '{}': {e}", out_exp.display()))?;
            exported_json = serde_json::json!({
                "candidate_id": cand.id,
                "format": fmt,
                "path": exp_p,
                "vertices": mesh.verts.len(),
                "triangles": mesh.tris.len(),
                "bytes": bytes.len(),
            });
        }

        let candidates_json: Vec<serde_json::Value> = archive
            .candidates
            .iter()
            .enumerate()
            .map(|(idx, cd)| {
                serde_json::json!({
                    "index": idx,
                    "id": cd.id,
                    "feasible": cd.feasible,
                    "max_violation": cd.max_violation,
                    "objectives": cd.objectives,
                    "highest_stage_reached": cd.highest_stage_reached,
                    "has_mesh_3d": cd.snapshot.as_ref().is_some_and(|s| s.mesh_3d.is_some()),
                })
            })
            .collect();

        if as_json {
            let payload = serde_json::json!({
                "case": res.case,
                "problem_name": archive.problem_name,
                "objective_specs": archive.objective_specs,
                "var_names": archive.var_names,
                "total_evals": archive.total_evals,
                "total_elapsed_ms": archive.total_elapsed_ms,
                "best_feasible_index": archive.best_feasible_index,
                "pareto_indices": archive.pareto_indices,
                "stage_eval_counts": archive.stage_eval_counts,
                "stage_pass_counts": archive.stage_pass_counts,
                "candidates": candidates_json,
                "exported": exported_json,
                "disclaimer": "Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and PE sign-off.",
            });
            let mut s = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
            s.push('\n');
            Ok(s)
        } else {
            let mut s = format!(
                "TopOpt Archive: {} (case {}, evals: {}, elapsed: {:.1} ms, candidates: {}, best_feasible: {:?}, pareto: {:?})\n",
                archive.problem_name,
                res.case,
                archive.total_evals,
                archive.total_elapsed_ms,
                archive.candidates.len(),
                archive.best_feasible_index,
                archive.pareto_indices
            );
            for (idx, cd) in archive.candidates.iter().enumerate() {
                let mesh_flag = if cd.snapshot.as_ref().is_some_and(|sn| sn.mesh_3d.is_some()) {
                    "mesh3d"
                } else {
                    "no-mesh"
                };
                let status = if cd.feasible { "meets" } else { "outside" };
                s.push_str(&format!(
                    "  [{idx}] id={} {status} max_viol={:.3e} obj={:?} {mesh_flag}\n",
                    cd.id, cd.max_violation, cd.objectives
                ));
            }
            if !exported_json.is_null() {
                s.push_str(&format!(
                    "Exported candidate {} to {} ({}, {} verts, {} tris, {} bytes)\n",
                    exported_json["candidate_id"],
                    exported_json["path"],
                    exported_json["format"],
                    exported_json["vertices"],
                    exported_json["triangles"],
                    exported_json["bytes"]
                ));
            }
            s.push_str("Note: Verification & validation benchmark report only; not a regulatory certification.\n");
            Ok(s)
        }
    })();

    match exec.and_then(|s| write_cli_text(out_path.as_deref(), &s)) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

fn plc_usage() -> &'static str {
    "usage: omp-cli plc <program.st|program.ld|program.sfc|model.json|saved.ompr|demo> [options]\n\
     \n\
     Modes:\n\
       Standalone program file (.st, .ld, .sfc, or --lang st|ld|sfc): parses and compiles IEC 61131-3 source to ProgramIr.\n\
       Model / results (.json, .ompr, demo id/number): runs PLC validation, inspects I/O bindings, and optionally runs interlock verification.\n\
     \n\
     Options:\n\
       --lang <st|ld|sfc>              override language when checking a standalone PLC program file\n\
       --component <name>              filter ctl_plc component name (required with --steps when multiple PLCs exist)\n\
       --steps <steps.json>            JSON array of InterlockStep objects to verify against ctl_plc\n\
       --faults <faults.json>          optional JSON array of FaultSpec overrides for interlock verification\n\
       --json                          emit structured JSON output\n\
       --out <path>                    write report to file instead of stdout\n\
       -h, --help                      print this help and exit"
}

fn run_plc_cli(args: &[String]) {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", plc_usage());
        return;
    }
    let mut target: Option<String> = None;
    let mut lang_opt: Option<String> = None;
    let mut comp_opt: Option<String> = None;
    let mut steps_path: Option<String> = None;
    let mut faults_path: Option<String> = None;
    let mut as_json = false;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let res: Result<(), String> = match a {
            "--lang" => cli_next_arg(args, &mut i, a).map(|v| lang_opt = Some(v.to_string())),
            "--component" => cli_next_arg(args, &mut i, a).map(|v| comp_opt = Some(v.to_string())),
            "--steps" => cli_next_arg(args, &mut i, a).map(|v| steps_path = Some(v.to_string())),
            "--faults" => cli_next_arg(args, &mut i, a).map(|v| faults_path = Some(v.to_string())),
            "--json" => {
                as_json = true;
                Ok(())
            }
            "--out" | "-o" => cli_next_arg(args, &mut i, a).map(|v| out_path = Some(v.to_string())),
            x if x.starts_with('-') => Err(format!("unknown flag '{x}'")),
            pos => {
                if target.is_none() {
                    target = Some(pos.to_string());
                    Ok(())
                } else {
                    Err(format!("unexpected positional argument '{pos}'"))
                }
            }
        };
        if let Err(e) = res {
            eprintln!("error: {e}\n{}", plc_usage());
            std::process::exit(1);
        }
        i += 1;
    }

    let exec = (|| -> Result<(String, bool), String> {
        let tgt = target.as_deref().ok_or_else(|| "missing PLC program or model path".to_string())?;
        let ext = Path::new(tgt).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let is_prog = lang_opt.is_some() || matches!(ext.as_str(), "st" | "ld" | "sfc");

        if is_prog {
            let src = std::fs::read_to_string(tgt).map_err(|e| format!("cannot read '{tgt}': {e}"))?;
            let lang = match lang_opt.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("st") | Some("structured_text") => crate::plc::PLC_LANGS[0],
                Some("ld") | Some("ladder") => crate::plc::PLC_LANGS[1],
                Some("sfc") => crate::plc::PLC_LANGS[2],
                Some(other) => return Err(format!("unknown --lang '{other}' (expected st, ld, or sfc)")),
                None => match ext.as_str() {
                    "ld" => crate::plc::PLC_LANGS[1],
                    "sfc" => crate::plc::PLC_LANGS[2],
                    _ => crate::plc::PLC_LANGS[0],
                },
            };
            let ir = crate::plc::compile_program_for_lang(lang, &src)?;
            if as_json {
                let payload = serde_json::json!({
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
                });
                let mut s = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
                s.push('\n');
                Ok((s, false))
            } else {
                Ok((
                    format!(
                        "PLC compile check: {tgt} ({lang})\n  program: {}\n  vars: {}, fbs: {}, stmts: {}, rungs: {}, sfc_steps: {}\n  status: meets criterion\nNote: {}\n",
                        ir.name,
                        ir.var_decls.len(),
                        ir.fb_decls.len(),
                        ir.stmts.len(),
                        ir.rung_labels.len(),
                        ir.sfc_step_names.len(),
                        crate::plc::PLC_VV_DISCLAIMER
                    ),
                    false,
                ))
            }
        } else {
            let loaded = load_full(tgt)?;
            let mut issues = Vec::new();
            crate::plc::validate(&loaded.project, &mut issues);
            let has_errors = issues.iter().any(|it| it.error);
            let io = crate::plc::mcp_inspect_io(&loaded.project, &loaded.results, comp_opt.as_deref())?;

            let interlock_report = if let Some(sp) = steps_path.as_deref() {
                let steps_txt =
                    std::fs::read_to_string(sp).map_err(|e| format!("cannot read --steps '{sp}': {e}"))?;
                let steps_json: serde_json::Value =
                    serde_json::from_str(&steps_txt).map_err(|e| format!("invalid --steps JSON: {e}"))?;
                let faults_json: Option<serde_json::Value> = match faults_path.as_deref() {
                    Some(fp) => {
                        let ft =
                            std::fs::read_to_string(fp).map_err(|e| format!("cannot read --faults '{fp}': {e}"))?;
                        Some(serde_json::from_str(&ft).map_err(|e| format!("invalid --faults JSON: {e}"))?)
                    }
                    None => None,
                };
                let comp_name = match comp_opt.as_deref() {
                    Some(n) => n.to_string(),
                    None => {
                        let plcs: Vec<&str> = loaded
                            .project
                            .components
                            .iter()
                            .filter(|c| crate::plc::is_plc(&c.kind))
                            .map(|c| c.name.as_str())
                            .collect();
                        if plcs.len() == 1 {
                            plcs[0].to_string()
                        } else if plcs.is_empty() {
                            return Err("model has no ctl_plc components".to_string());
                        } else {
                            return Err(format!(
                                "model has multiple ctl_plc components ({}); specify --component <name>",
                                plcs.join(", ")
                            ));
                        }
                    }
                };
                Some(crate::plc::mcp_validate_interlocks(
                    &loaded.project,
                    &comp_name,
                    &steps_json,
                    faults_json.as_ref(),
                )?)
            } else {
                None
            };

            let issue_list: Vec<serde_json::Value> = issues
                .iter()
                .map(|it| serde_json::json!({"error": it.error, "comp": it.comp, "msg": it.msg}))
                .collect();
            if as_json {
                let payload = serde_json::json!({
                    "target": tgt,
                    "validation_errors": issues.iter().filter(|it| it.error).count(),
                    "validation_warnings": issues.iter().filter(|it| !it.error).count(),
                    "issues": issue_list,
                    "io": io,
                    "interlocks": interlock_report,
                    "disclaimer": crate::plc::PLC_VV_DISCLAIMER,
                });
                let mut s = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
                s.push('\n');
                Ok((s, has_errors))
            } else {
                let mut s = format!(
                    "PLC check: {tgt} ({} error(s), {} warning(s))\n",
                    issues.iter().filter(|it| it.error).count(),
                    issues.iter().filter(|it| !it.error).count()
                );
                for it in &issues {
                    let lvl = if it.error { "error" } else { "warning" };
                    s.push_str(&format!("  [{lvl}] {}\n", it.msg));
                }
                s.push_str(&format!("I/O summary:\n{}\n", serde_json::to_string_pretty(&io).unwrap_or_default()));
                if let Some(ref rep) = interlock_report {
                    s.push_str(&format!(
                        "Interlock verification:\n{}\n",
                        serde_json::to_string_pretty(rep).unwrap_or_default()
                    ));
                }
                s.push_str(&format!("Note: {}\n", crate::plc::PLC_VV_DISCLAIMER));
                Ok((s, has_errors))
            }
        }
    })();

    match exec {
        Ok((s, has_errors)) => {
            if let Err(e) = write_cli_text(out_path.as_deref(), &s) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
            if has_errors {
                std::process::exit(2);
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

fn reliability_usage() -> &'static str {
    "usage: omp-cli reliability <saved.ompr|model.json|demo> [options]\n\
     \n\
     Evaluates all ctl_life_* reliability monitors on the loaded results and optionally runs\n\
     channel or FE stress-tensor fatigue analysis via omp_core::life.\n\
     \n\
     Options:\n\
       --case <N>                      case index (default: first case with results)\n\
       --channel <comp|name>           result channel to run fatigue analysis on\n\
       --part <fe_part>                FE part name for stress-tensor fatigue map (method=fe_map)\n\
       --method <name>                 rainflow | dirlik | narrow_band | tovo_benasciutti | steinberg | fe_map\n\
       --sf <Pa>                       Basquin fatigue strength coefficient [Pa]\n\
       --b <exp>                       Basquin exponent (negative)\n\
       --mean-correction <name>        none | goodman | gerber | soderberg | morrow | walker\n\
       --spec <json|file.json>         raw JSON arguments passed to fatigue_analysis\n\
       --json                          emit structured JSON output\n\
       --out <path>                    write report to file instead of stdout\n\
       -h, --help                      print this help and exit"
}

fn run_reliability_cli(args: &[String]) {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{}", reliability_usage());
        return;
    }
    let mut target: Option<String> = None;
    let mut case_req: Option<usize> = None;
    let mut channel: Option<String> = None;
    let mut part: Option<String> = None;
    let mut method: Option<String> = None;
    let mut sf: Option<f64> = None;
    let mut b_exp: Option<f64> = None;
    let mut mean_corr: Option<String> = None;
    let mut spec_arg: Option<String> = None;
    let mut as_json = false;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let res: Result<(), String> = match a {
            "--case" => cli_next_arg(args, &mut i, a).and_then(|v| {
                case_req = Some(v.parse::<usize>().map_err(|_| format!("invalid --case '{v}'"))?);
                Ok(())
            }),
            "--channel" => cli_next_arg(args, &mut i, a).map(|v| channel = Some(v.to_string())),
            "--part" => cli_next_arg(args, &mut i, a).map(|v| part = Some(v.to_string())),
            "--method" => cli_next_arg(args, &mut i, a).map(|v| method = Some(v.to_string())),
            "--sf" => cli_next_arg(args, &mut i, a).and_then(|v| {
                sf = Some(v.parse::<f64>().map_err(|_| format!("invalid --sf '{v}'"))?);
                Ok(())
            }),
            "--b" => cli_next_arg(args, &mut i, a).and_then(|v| {
                b_exp = Some(v.parse::<f64>().map_err(|_| format!("invalid --b '{v}'"))?);
                Ok(())
            }),
            "--mean-correction" => cli_next_arg(args, &mut i, a).map(|v| mean_corr = Some(v.to_string())),
            "--spec" => cli_next_arg(args, &mut i, a).map(|v| spec_arg = Some(v.to_string())),
            "--json" => {
                as_json = true;
                Ok(())
            }
            "--out" | "-o" => cli_next_arg(args, &mut i, a).map(|v| out_path = Some(v.to_string())),
            x if x.starts_with('-') => Err(format!("unknown flag '{x}'")),
            pos => {
                if target.is_none() {
                    target = Some(pos.to_string());
                    Ok(())
                } else {
                    Err(format!("unexpected positional argument '{pos}'"))
                }
            }
        };
        if let Err(e) = res {
            eprintln!("error: {e}\n{}", reliability_usage());
            std::process::exit(1);
        }
        i += 1;
    }

    let exec = (|| -> Result<String, String> {
        let tgt = target.as_deref().ok_or_else(|| "missing <saved.ompr|model.json|demo> path".to_string())?;
        let loaded = load_full(tgt)?;
        let res = loaded
            .results
            .iter()
            .find(|r| case_req.is_none_or(|i| r.case == i))
            .ok_or_else(|| "no result case found; pass a .ompr file with stored simulation results".to_string())?;

        let mut monitors_json = Vec::new();
        let mut monitor_lines = Vec::new();
        for comp in loaded.project.components.iter().filter(|c| crate::life::is_life(&c.kind)) {
            let p = omp_core::params::P { comp, project: &loaded.project, case: res.case };
            match crate::life::monitor::evaluate(&p, res) {
                Ok(rep) => {
                    let metrics: Vec<serde_json::Value> = rep
                        .metrics
                        .iter()
                        .map(|(n, v, u)| serde_json::json!({"name": n, "value": v, "unit": u}))
                        .collect();
                    monitor_lines.push(format!(
                        "  {} ({}): {}",
                        comp.name,
                        comp.kind,
                        rep.metrics
                            .iter()
                            .map(|(n, v, u)| format!("{n}={v:.4} {u}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                    monitors_json.push(serde_json::json!({
                        "component": comp.name,
                        "kind": comp.kind,
                        "metrics": metrics,
                        "note": rep.note,
                    }));
                }
                Err(e) => {
                    monitor_lines.push(format!("  {} ({}): unavailable ({e})", comp.name, comp.kind));
                    monitors_json.push(serde_json::json!({
                        "component": comp.name,
                        "kind": comp.kind,
                        "error": e,
                    }));
                }
            }
        }

        let stored_metrics: Vec<serde_json::Value> = res
            .metrics
            .iter()
            .map(|(c, n, v, u)| serde_json::json!({"component": c, "name": n, "value": v, "unit": u}))
            .collect();

        let fatigue_out: Option<String> = if spec_arg.is_some() || channel.is_some() || part.is_some() {
            let mut spec_val: serde_json::Value = if let Some(sa) = spec_arg.as_deref() {
                let raw = if Path::new(sa).is_file() {
                    std::fs::read_to_string(sa).map_err(|e| format!("cannot read --spec '{sa}': {e}"))?
                } else {
                    sa.to_string()
                };
                serde_json::from_str(&raw).map_err(|e| format!("invalid --spec JSON: {e}"))?
            } else {
                serde_json::json!({})
            };
            let obj = spec_val
                .as_object_mut()
                .ok_or_else(|| "--spec must be a JSON object".to_string())?;
            if let Some(ch) = channel {
                obj.insert("channel".to_string(), serde_json::json!(ch));
            }
            if let Some(pt) = part {
                obj.insert("part".to_string(), serde_json::json!(pt));
            }
            if let Some(m) = method {
                obj.insert("method".to_string(), serde_json::json!(m));
            }
            if let Some(v) = sf {
                obj.insert("sf".to_string(), serde_json::json!(v));
            }
            if let Some(v) = b_exp {
                obj.insert("b".to_string(), serde_json::json!(v));
            }
            if let Some(mc) = mean_corr {
                obj.insert("mean_correction".to_string(), serde_json::json!(mc));
            }
            Some(crate::life::fatigue_tool(res, &spec_val)?)
        } else {
            None
        };

        let disclaimer = "Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.";
        if as_json {
            let payload = serde_json::json!({
                "target": tgt,
                "case": res.case,
                "monitors": monitors_json,
                "stored_metrics": stored_metrics,
                "fatigue_analysis": fatigue_out,
                "disclaimer": disclaimer,
            });
            let mut s = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
            s.push('\n');
            Ok(s)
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
            s.push_str(&format!("Note: {disclaimer}\n"));
            Ok(s)
        }
    })();

    match exec.and_then(|s| write_cli_text(out_path.as_deref(), &s)) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
