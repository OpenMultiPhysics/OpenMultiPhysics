//! Export operations: `export_results` (results and models to csv, vtu, hdf5, touchstone, spice, glb, html3d, usda,
//! json) and `export_fmu` (the model as a Co-Simulation FMU). One implementation for the MCP tools, `omp-cli call` and
//! the `omp-cli export` / `export-fmu` commands.

use super::args::{arg, b_arg, f_arg, norm, s_arg, str_list, u_arg};
use super::ctx::{Access, Ctx};
use super::effect::Effect;
use super::registry::{CliAlias, CliMeta, Needs, OpEntry};
use crate::model::Project;
use serde_json::{Value as Json, json};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Writes the OpenUSD scene of a result (needs the renderer, so the `omp` crate registers it).
pub type UsdaHook = fn(&Ctx<'_>, &Path, &Json) -> Result<String, String>;

static USDA_HOOK: OnceLock<UsdaHook> = OnceLock::new();

/// Registers the renderer-based `usda` export. Later calls are ignored.
pub fn set_usda_hook(f: UsdaHook) {
    let _ = USDA_HOOK.set(f);
}

/// What a command line has to load for these arguments: results for every format that draws from them.
fn export_needs(a: &Json) -> Needs {
    let fmt = s_arg(a, "format")
        .map(str::to_string)
        .or_else(|| s_arg(a, "path").and_then(|p| Path::new(p).extension().map(|e| e.to_string_lossy().into_owned())));
    let Some(f) = fmt.map(|f| f.trim().trim_start_matches('.').to_ascii_lowercase()) else {
        return Needs::Model;
    };
    // an unknown format fails before it needs results, so a typo does not start a run
    match crate::export::ExportFormat::parse(&f) {
        Some(x) if x.needs_results() => Needs::ModelAndResults,
        _ => Needs::Model,
    }
}

/// Exports the results (or the model) of the session to a file.
pub fn export_results(c: &Ctx<'_>, a: &Json) -> Result<String, String> {
    use crate::export::{
        self, CsvOptions, ExportFormat, SpiceOptions, TouchstoneFormat, TouchstoneFreqUnit, TouchstoneOptions,
        TouchstoneParam, VtkExtendedOptions, VtkExtendedSource, VtkOptions,
    };

    let raw_path = s_arg(a, "path").ok_or("give a destination 'path'")?;
    let path = PathBuf::from(raw_path);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && !parent.is_dir()
    {
        return Err(format!("folder {} does not exist", parent.display()));
    }

    // the model itself
    let is_json = match s_arg(a, "format") {
        Some(f) => f.trim().eq_ignore_ascii_case("json"),
        None => path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")),
    };
    if is_json {
        let text = serde_json::to_string_pretty(&*c.project).map_err(|e| format!("cannot serialize the model: {e}"))?;
        std::fs::write(&path, &text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        return Ok(format!("exported {} ({} bytes): model JSON", path.display(), text.len()));
    }

    // OpenUSD scene (not an `ExportFormat`: it draws from the renderer's scene, not from the result channels)
    let is_usd = |t: &str| matches!(t.trim().trim_start_matches('.').to_ascii_lowercase().as_str(), "usda" | "usd");
    let usd_by_ext = s_arg(a, "format").is_none() && path.extension().is_some_and(|e| is_usd(&e.to_string_lossy()));
    if s_arg(a, "format").is_some_and(is_usd) || usd_by_ext {
        return match USDA_HOOK.get() {
            Some(f) => f(c, &path, a),
            None => Err("the usda export needs the renderer, which this build does not include".into()),
        };
    }

    let fmt = match s_arg(a, "format") {
        Some(f) => ExportFormat::parse(f).ok_or_else(|| {
            format!("unknown export format '{f}' (use csv, vtu, hdf5, touchstone, spice, glb, html3d, usda, or json)")
        })?,
        None => ExportFormat::from_path(&path).ok_or_else(|| {
            format!(
                "cannot infer export format from '{}'; specify 'format' (--format on a command line): csv, vtu, hdf5, touchstone, spice, glb, html3d, usda, json",
                path.display()
            )
        })?,
    };
    let case = u_arg(a, "case")?;
    let flag = |k: &str| -> Result<bool, String> { Ok(b_arg(a, k)?.unwrap_or(false)) };

    let summary = match fmt {
        ExportFormat::Csv => {
            let channels = arg(a, "channels")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>())
                .filter(|v| !v.is_empty());
            let mut opts = CsvOptions { channels, ..Default::default() };
            opts.include_circuit_nets = flag("circuit_nets")?;
            opts.include_pipe_profiles = flag("pipe_profiles")?;
            if flag("no_metrics")? {
                opts.include_metrics = false;
            }
            if flag("no_modes")? {
                opts.include_modes = false;
            }
            if flag("no_curves")? {
                opts.include_curves = false;
            }
            if flag("no_spectra")? {
                opts.include_spectra = false;
            }
            if flag("no_comments")? {
                opts.include_header_comments = false;
            }
            export::export_csv(&path, c.results, case, &opts)?
        }
        ExportFormat::Vtu | ExportFormat::VtkHdf => {
            let vtk = VtkOptions {
                frame: u_arg(a, "frame")?,
                domain: s_arg(a, "domain").map(str::to_string),
                all_frames: flag("all_frames")?,
                ..Default::default()
            };
            let source_ext = match s_arg(a, "source") {
                Some(s) => Some(VtkExtendedSource::parse(s).ok_or_else(|| {
                    format!(
                        "unknown VTK source '{s}' (use auto, fe, mag3d, mag2d, cfd, field, pde, particles, nozzle, or harmonics)"
                    )
                })?),
                None => None,
            };
            let vtk_ext = VtkExtendedOptions { vtk, source_ext, mode_index: u_arg(a, "mode")? };
            let all_domains = flag("all_domains")?;
            if fmt == ExportFormat::Vtu {
                let r = export::select_case(c.results, case)?;
                if all_domains {
                    export::export_vtk_all_domains(&path, r, &vtk_ext.vtk)?
                } else {
                    export::export_vtk_ext(&path, r, &vtk_ext)?
                }
            } else if all_domains {
                let r = export::select_case(c.results, case)?;
                export::export_vtkhdf_all_domains(&path, r, &vtk_ext.vtk)?
            } else if case.is_none()
                && c.results.len() > 1
                && vtk_ext.source_ext.is_none()
                && vtk_ext.mode_index.is_none()
            {
                export::export_vtkhdf_cases(&path, c.results, &vtk_ext.vtk)?
            } else {
                let r = export::select_case(c.results, case)?;
                export::export_vtkhdf_ext(&path, r, &vtk_ext)?
            }
        }
        ExportFormat::Touchstone => {
            let r = export::select_case(c.results, case)?;
            let mut opts = TouchstoneOptions::default();
            if let Some(z0) = f_arg(a, "z0")? {
                opts.z0 = z0;
            }
            if let Some(p) = s_arg(a, "param") {
                opts.param = TouchstoneParam::parse(p)
                    .ok_or_else(|| format!("unknown Touchstone param '{p}' (use S, Z, or Y)"))?;
            }
            if let Some(f) = s_arg(a, "ts_format") {
                opts.format = TouchstoneFormat::parse(f)
                    .ok_or_else(|| format!("unknown Touchstone format '{f}' (use RI, MA, or DB)"))?;
            }
            if let Some(u) = s_arg(a, "freq_unit") {
                opts.freq_unit = TouchstoneFreqUnit::parse(u)
                    .ok_or_else(|| format!("unknown Touchstone freq_unit '{u}' (use HZ, KHZ, MHZ, or GHZ)"))?;
            }
            opts.ports = u_arg(a, "ports")?;
            opts.probe = s_arg(a, "probe").map(str::to_string);
            opts.port2_probe = s_arg(a, "port2_probe").map(str::to_string);
            opts.s21_channel = s_arg(a, "s21_channel").map(str::to_string);
            opts.ref_channel = s_arg(a, "ref_channel").map(str::to_string);
            opts.reciprocal = flag("reciprocal")?;
            export::export_touchstone(&path, r, &opts)?
        }
        ExportFormat::Spice => {
            let opts = SpiceOptions {
                case: case.unwrap_or(0),
                include_analysis: b_arg(a, "include_analysis")?.unwrap_or(!flag("no_analysis")?),
                include_node_map: b_arg(a, "include_node_map")?.unwrap_or(!flag("no_node_map")?),
            };
            export::export_spice(&path, c.project, &opts)?
        }
        ExportFormat::Glb | ExportFormat::Html3d => {
            let cmap_raw = s_arg(a, "colormap").map(norm);
            let colormap = match cmap_raw.as_deref() {
                None | Some("turbo") => crate::gltf_export::Colormap::Turbo,
                Some("viridis") => crate::gltf_export::Colormap::Viridis,
                Some("coolwarm") | Some("diverging") => crate::gltf_export::Colormap::Coolwarm,
                Some("plasma") => crate::gltf_export::Colormap::Plasma,
                Some("default") | Some("phase") if fmt == ExportFormat::Html3d => crate::gltf_export::Colormap::Turbo,
                Some(cm) => return Err(format!("unknown colormap '{cm}' (use turbo, viridis, coolwarm, or plasma)")),
            };
            let opts = crate::gltf_export::GlbOptions {
                frame: u_arg(a, "frame")?,
                animate: b_arg(a, "animate")?.unwrap_or(false),
                max_frames: u_arg(a, "max_frames")?.unwrap_or(24).max(2),
                displacement_scale: f_arg(a, "displacement_scale")?.unwrap_or(1.0) as f32,
                colormap,
                include_bodies: true,
                include_fe: true,
                appearances: crate::materials::component_appearances(c.project),
                texture_dir: c
                    .path
                    .as_ref()
                    .and_then(|p| p.parent())
                    .filter(|d| !d.as_os_str().is_empty())
                    .map(|d| d.to_path_buf()),
                // a remote or agent caller may read texture files only from the model folder
                confine_textures: !c.local_user,
            };
            if fmt == ExportFormat::Glb {
                let mode_index = u_arg(a, "mode")?;
                let all_scalars = flag("all_scalars")?;
                if mode_index.is_some() || all_scalars {
                    let g_ext = crate::gltf_export::GlbExtendedOptions {
                        base: opts,
                        mode_index,
                        attach_all_scalars: all_scalars,
                        ..Default::default()
                    };
                    export::export_glb_ext(&path, c.results, case, &g_ext)?
                } else {
                    export::export_glb(&path, c.results, case, &opts)?
                }
            } else {
                let mode = match s_arg(a, "viewer_mode") {
                    None => crate::html3d::HtmlViewerMode::Interactive,
                    Some(m) => crate::html3d::HtmlViewerMode::parse(m)
                        .ok_or_else(|| format!("unknown viewer_mode '{m}' (use interactive, raytraced, or offline)"))?,
                };
                let mut h_opts = crate::html3d::Html3dOptions::from_glb_options(&opts, mode);
                h_opts.animate = b_arg(a, "animate")?.unwrap_or(true);
                if let Some(cm) = cmap_raw {
                    h_opts.colormap = match cm.as_str() {
                        "coolwarm" => "diverging".into(),
                        "plasma" => "turbo".into(),
                        other => other.into(),
                    };
                }
                h_opts.initial_field = s_arg(a, "initial_field").map(str::to_string);
                if let Some(qval) = arg(a, "quantities") {
                    let arr = qval.as_array().ok_or("quantities must be an array of strings")?;
                    let mut specs = Vec::with_capacity(arr.len());
                    for item in arr {
                        let s = item.as_str().ok_or("each entry in quantities must be a string")?;
                        specs.push(s.to_string());
                    }
                    let r = export::select_case(c.results, case)?;
                    let resolved = crate::html3d::resolve_quantities(r, &specs)?;
                    h_opts.include_quantities = Some(resolved);
                }
                let title = s_arg(a, "title").unwrap_or(&c.project.name);
                export::export_html3d(&path, title, c.results, case, &h_opts)?
            }
        }
    };

    let extra = if summary.extra_files.is_empty() {
        String::new()
    } else {
        format!(" (+ {} frame file(s))", summary.extra_files.len())
    };
    let mut text = format!("exported {} ({} bytes): {}{extra}", summary.path.display(), summary.bytes, summary.note);
    for w in &summary.warnings {
        text += &format!("\nwarning: {w}");
    }
    Ok(text)
}

/// Writes the model as a Co-Simulation FMU. Works on a copy of the model (taken like `run_study` does), so the
/// session is not locked while the model is assembled once to find its inputs and outputs.
pub fn export_fmu(acc: &dyn Access, a: &Json) -> Result<String, String> {
    use crate::fmu_export::{FmiVersion, FmuOptions};

    let given = s_arg(a, "path").map(PathBuf::from);
    if let Some(path) = &given {
        if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("fmu")) {
            return Err(format!("FMUs end in .fmu (got '{}')", path.display()));
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
            && !parent.is_dir()
        {
            return Err(format!("folder {} does not exist", parent.display()));
        }
    }
    let version = match arg(a, "version") {
        None => FmiVersion::V2,
        Some(v) => {
            let text = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
            FmiVersion::parse(&text).ok_or_else(|| format!("'version' must be 2 or 3 (got {text})"))?
        }
    };
    // a list of names, or one text with ';' between them
    let names = |k: &str| str_list(a, k, ';');
    let opts = FmuOptions {
        version,
        case: u_arg(a, "case")?.unwrap_or(0),
        model_identifier: s_arg(a, "model_identifier").map(str::to_string),
        inputs: names("inputs")?,
        outputs: names("outputs")?,
        params: names("params")?,
        binary: s_arg(a, "binary").map(PathBuf::from),
        require_binary: b_arg(a, "require_binary")?.unwrap_or(false),
        bundle: str_list(a, "bundle", ';')?.unwrap_or_default().into_iter().map(PathBuf::from).collect(),
        author: s_arg(a, "author").unwrap_or("").to_string(),
    };
    let snap = acc.edit(
        "export_fmu",
        Box::new(|c| serde_json::to_value(&*crate::subassembly::rooted(c.project)).map_err(|e| e.to_string())),
    )?;
    let project: Project = serde_json::from_value(snap).map_err(|e| e.to_string())?;
    if !project.cases.cases.is_empty() && opts.case >= project.cases.cases.len() {
        return Err(format!("no case {} (cases 0..{})", opts.case, project.cases.cases.len() - 1));
    }
    let path = given.unwrap_or_else(|| {
        let id = opts.model_identifier.as_deref().unwrap_or(&project.name);
        PathBuf::from(format!("{}.fmu", crate::fmu_export::sanitize_identifier(id)))
    });
    let out = crate::fmu_export::write_fmu(&project, &opts, &path)?;
    let list = |v: Vec<&str>| -> String {
        let shown = v.iter().take(8).copied().collect::<Vec<_>>().join(", ");
        if v.len() > 8 { format!("{shown}, ... ({} in all)", v.len()) } else { shown }
    };
    let mut s = format!(
        "wrote {} ({} bytes): FMI {} Co-Simulation FMU '{}', internal step {} s, end time {} s, platform {}{}\n",
        path.display(),
        out.bytes.len(),
        out.version.text(),
        out.spec.model_identifier,
        out.spec.dt,
        out.spec.t_end,
        out.platform,
        if out.has_binary { "" } else { " (no library inside)" }
    );
    s += &format!(
        "inputs ({}): {}\n",
        out.spec.inputs.len(),
        list(out.spec.inputs.iter().map(|i| i.name.as_str()).collect())
    );
    s += &format!(
        "outputs ({}): {}\n",
        out.spec.outputs.len(),
        list(out.spec.outputs.iter().map(|o| o.name.as_str()).collect())
    );
    s += &format!(
        "parameters ({}): {}\n",
        out.spec.params.len(),
        list(out.spec.params.iter().map(|p| p.name.as_str()).collect())
    );
    for n in &out.notes {
        s += &format!("note: {n}\n");
    }
    Ok(s)
}

static EXPORT_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "export",
        positionals: &["model", "path"],
        flag_map: &[
            ("--input", "model"),
            ("-i", "model"),
            ("--output", "path"),
            ("-o", "path"),
            ("-f", "format"),
            ("--port2", "port2_probe"),
            ("--s21", "s21_channel"),
            ("--ref", "ref_channel"),
            ("--fields", "quantities"),
        ],
        fixed: &[],
        purpose: "results or the model to csv, vtu, hdf5, touchstone, spice, glb, html3d, usda or json",
    }],
    synopsis: "<model.json|results.ompr|example> <out> [--format F] [--case N] [--run | --no-run] [options]",
    examples: &["omp-cli export rc_step out.csv", "omp-cli export model.json out.vtu --case 2 --all-frames"],
    status: None,
};

static EXPORT_FMU_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "export-fmu",
        positionals: &["model", "path"],
        flag_map: &[
            ("--output", "path"),
            ("-o", "path"),
            ("--fmi", "version"),
            ("--id", "model_identifier"),
        ],
        fixed: &[],
        purpose: "the model as a Co-Simulation FMU (FMI 2.0 or 3.0)",
    }],
    synopsis: "<model.json|example> [<out.fmu>] [--fmi 2|3] [--case N] [--inputs a;b] [--outputs a;b] [--params a;b]",
    examples: &["omp-cli export-fmu rc_step rc.fmu --fmi 3"],
    status: None,
};

/// The operations of this module.
pub fn entries() -> Vec<OpEntry> {
    use Effect::*;
    vec![
        OpEntry::read_ctx("export_results", Files, "Export simulation results or circuit netlists directly to disk in scientific / EDA / 3D formats without truncation: CSV time-series / curves / spectra ('csv'), VTK UnstructuredGrid for ParaView / PyVista ('vtu'), compressed VTKHDF 2.1 HDF5 ('hdf5' / 'vtkhdf', .vtkhdf/.h5/.hdf5), Touchstone v1.1 RF/SI/PI network parameters ('touchstone', .s1p/.s2p), standard SPICE3 netlist ('spice', .cir; does not require running the study first), binary glTF 2.0 3D scene ('glb', .glb; KHR transmission / IOR / emissive strength and textures of the component materials), self-contained offline WebGL2 HTML 3D viewer ('html3d', .html), or animated OpenUSD text scene for Omniverse / Blender / Houdini ('usda', .usda; time-sampled meshes, UsdPreviewSurface materials, camera; also works for a model without results). Texture files of 'glb' / 'usda' must lie inside the model's folder when called as a tool (the command line reads any path). 'json' writes the model itself as a JSON file (no results needed). The formats csv, vtu, hdf5, touchstone, glb and html3d need results: a command line runs the study first when the input has none (--no-run forbids it).",
            crate::mcp_tool_args! {
                req path: string => "destination file path (extension .csv, .vtu, .pvd, .vtkhdf, .h5, .hdf5, .s1p, .s2p, .cir, .glb, .html, .usda, or .json)",
                format: string => "export format: 'csv', 'vtu', 'hdf5', 'touchstone', 'spice', 'glb', 'html3d', 'usda', or 'json' (the model itself) (optional: inferred from path extension)",
                case: integer => "case index (CSV and multi-case HDF5 default: all cases; VTU / Touchstone / SPICE / GLB / HTML3D default: 0)",
                channels: array(string) => "CSV: optional channel/curve/spectrum name filters",
                circuit_nets: boolean => "CSV: append the named circuit net voltage sections (default false)",
                pipe_profiles: boolean => "CSV: append the gas pipe pressure / Mach profile sections (default false)",
                no_metrics: boolean => "CSV: leave out the metrics section (default false)",
                no_modes: boolean => "CSV: leave out the modes section (default false)",
                no_curves: boolean => "CSV: leave out the x-y curves (default false)",
                no_spectra: boolean => "CSV: leave out the spectra (default false)",
                no_comments: boolean => "CSV: leave out the leading # comment lines (default false)",
                source: string => "VTU / HDF5: spatial field source ('auto', 'fe', 'mag3d', 'mag2d', 'cfd', 'field', 'pde' = pde_field_2d, 'particles', 'nozzle', 'harmonics')",
                frame: integer => "VTU / GLB / HTML3D: frame or frequency index (default: last frame, or 0 for complex fields)",
                mode: integer => "VTU / HDF5 / GLB: 0-based modal shape index (default: 0 for modal results)",
                domain: string => "VTU: optional component / domain name filter",
                all_frames: boolean => "VTU: export all frames as <stem>_NNNN.vtu plus a ParaView .pvd collection (default false)",
                all_domains: boolean => "VTU / HDF5: export every available physics domain (a .vtu per domain with a .vtm / .pvd, or /omp_domains/* in HDF5) (default false)",
                all_scalars: boolean => "GLB: attach every FE scalar field as custom _OMP_SCALAR_* vertex attributes (default false)",
                z0: number => "Touchstone: reference impedance Z0 in Ohms (default 50)",
                param: string => "Touchstone: network parameter kind ('S', 'Z', or 'Y', default 'S')",
                ts_format: string => "Touchstone: complex data format ('RI', 'MA', or 'DB', default 'RI')",
                freq_unit: string => "Touchstone: frequency unit ('HZ', 'KHZ', 'MHZ', or 'GHZ', default 'HZ')",
                ports: integer => "Touchstone: 1 (.s1p) or 2 (.s2p) (default: inferred from extension or probes)",
                probe: string => "Touchstone: Port 1 impedance probe or response channel name",
                port2_probe: string => "Touchstone: Port 2 impedance probe name (2-port mode)",
                s21_channel: string => "Touchstone: forward transfer channel for S21 (2-port mode)",
                ref_channel: string => "Touchstone: reference denominator channel so H = out / ref",
                reciprocal: boolean => "Touchstone: assume S12 = S21 in 2-port mode (default false)",
                include_analysis: boolean => "SPICE: emit .OP/.TRAN/.AC/.DC study directive (default true)",
                include_node_map: boolean => "SPICE: emit node-connectivity header comments (default true)",
                no_analysis: boolean => "SPICE: leave out the study directives (same as include_analysis false)",
                no_node_map: boolean => "SPICE: leave out the node-map comments (same as include_node_map false)",
                animate: boolean => "GLB / HTML3D: embed morph-target keyframe animation across frames (default false)",
                max_frames: integer => "GLB / HTML3D: maximum animation frames when animate=true (default 24)",
                frames: raw(json!({"type": ["string", "integer", "object"], "description": "USDA: 'all' (default), 'last', a frame index, or {first, last, step} (indices, inclusive)"})),
                camera: any => "USDA: the camera of the scene, as render_view: 'fit' (default), or an object {eye, target, up, fov, ortho}",
                width: integer => "USDA: image width [px] that gives the aspect of the camera (default 1600)",
                height: integer => "USDA: image height [px] (default 900)",
                fps: number => "USDA: time codes per second (default: from the frame times, else 24)",
                lights: boolean => "USDA: write a dome and a distant light (default true)",
                displacement_scale: number => "GLB / HTML3D: deformation amplification factor (default 1.0)",
                colormap: string => "GLB / HTML3D: scalar field colormap ('default', 'turbo', 'viridis', 'diverging', 'phase', 'coolwarm', 'plasma')",
                viewer_mode: string => "HTML3D: 'interactive' (default: Three.js + lazy MuTracer ray tracing + offline fallback), 'raytraced' (auto-start MuTracer), or 'offline' (zero-CDN glTF WebGL2)",
                initial_field: string => "HTML3D: optional initial scalar field key to activate on load",
                quantities: array(string) => "HTML3D: optional allow-list of result quantities to embed (exact keys such as 'fe:stress', 'cfd:speed', 'mag3d:b_mag', 'mag2d:az', 'nozzle:mach', 'wbm:spl', 'modes', 'harmonics', domain wildcards such as 'cfd:*', or short names such as 'stress', 'speed'); omit for all quantities, or pass [] / ['none'] for geometry only",
                title: string => "HTML3D: optional viewer page title (default: project name)",
            }, export_results)
            .with_cli(Needs::ModelAndResults, Some(export_needs), &EXPORT_CLI),
        OpEntry::direct_access("export_fmu", Files, "Write the open model as a Co-Simulation FMU (a .fmu file, FMI 2.0 or 3.0) that other tools can import: the live controls of the model (actuators, sources, heat sources, set-points, ...: the inputs of the real-time mode) become input variables, its result channels ('Component | channel', as in get_results) become outputs, and its case parameters become parameters (a drop-down case parameter becomes a String parameter). The FMU advances the model by the study step of the transient study per internal step; communication steps must be multiples of it. The model must have a Transient study. The FMU also needs the omp-fmu shared library (cargo build --release -p omp-fmu, or OMP_FMU_LIB): without it the file holds the description and resources only, and the result says so. Without 'path' the file is <model identifier>.fmu in the current folder.",
            crate::mcp_tool_args! {
                path: string => "destination file, ending in .fmu (the folder must exist; default <model identifier>.fmu in the current folder)",
                version: raw(json!({"type": ["string", "integer"], "description": "FMI version: 2 or 3 (default 2)"})),
                case: integer => "case of the model to export (default 0): its case-parameter values are the start values of the FMU's parameters",
                inputs: raw(json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "live controls to expose as inputs, named 'Component | label' as in the real-time mode (default: all). A list, or one text with ';' between the names"})),
                outputs: raw(json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "result channels to expose as outputs, named 'Component | channel' (default: all, at most 1000). A list, or one text with ';' between the names"})),
                params: raw(json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "case parameters to expose as parameters (default: all; an empty list exposes none)"})),
                model_identifier: string => "modelIdentifier = the file name of the library inside the FMU (default: the model name made of letters, digits and _)",
                binary: string => "path of the omp-fmu shared library to pack (default: OMP_FMU_LIB, then next to the executable / in lib/fmu)",
                bundle: raw(json!({"type": ["array", "string"], "items": {"type": "string"}, "description": "further shared libraries to copy next to the library (a list, or one text with ';' between the paths)"})),
                author: string => "author written to modelDescription.xml",
                require_binary: boolean => "fail when no omp-fmu library is found instead of writing an FMU without one (default false)",
            }, export_fmu)
            .with_cli(Needs::Model, None, &EXPORT_FMU_CLI),
    ]
}
