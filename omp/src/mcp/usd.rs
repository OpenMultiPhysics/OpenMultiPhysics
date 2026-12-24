//! `export_usd`: the OpenUSD (.usda) export of the 3D scene of a model or of its stored results, as `omp-cli export-usd`
//! runs it. The operation is callable by name and through `omp_call` but is not on the tool list: the `usda` format of
//! `export_results` covers the visual scene as a JSON-reporting tool, this one adds the physics prims, the file or JSON
//! camera, the image size and the one-line report of the command.

use super::tools::{Ctx, Effect, ToolEntry};
use crate::render::export::{CameraParams, CameraSpec, FrameSel, StillRequest, StillSource};
use omp_core::ops::args::{arg, b_arg, f_arg, s_arg};
use omp_core::ops::registry::{CliAlias, CliMeta, Needs};
use serde_json::{Value as Json, json};
use std::path::Path;

/// The frame selection: text (`all`, `last`, `N`, `first:last[:step]`) or a frame index.
fn frames_of(a: &Json) -> Result<FrameSel, String> {
    match arg(a, "frames") {
        None => Ok(FrameSel::All),
        Some(Json::String(s)) => FrameSel::parse(s).map_err(|e| e.replace("--frames", "'frames'")),
        Some(v) if v.is_u64() => Ok(FrameSel::One(v.as_u64().unwrap_or(0) as usize)),
        Some(_) => Err("'frames' must be 'all', 'last', a frame index or 'first:last[:step]'".into()),
    }
}

/// The camera: `fit` (default), a JSON object, JSON text or the path of a JSON file.
fn camera_of(a: &Json) -> Result<CameraSpec, String> {
    match arg(a, "camera") {
        None => Ok(CameraSpec::Fit),
        Some(Json::String(s)) if s.trim().eq_ignore_ascii_case("fit") => Ok(CameraSpec::Fit),
        Some(Json::String(s)) => CameraParams::parse(s).map(CameraSpec::Custom),
        Some(o @ Json::Object(_)) => {
            serde_json::from_value(o.clone()).map(CameraSpec::Custom).map_err(|e| format!("bad 'camera': {e}"))
        }
        Some(_) => Err("'camera' must be 'fit', a camera file, or an object {eye, target, up, fov, ortho}".into()),
    }
}

fn export_usd(c: &Ctx<'_>, a: &Json) -> Result<String, String> {
    let out = s_arg(a, "path").ok_or("give the destination 'path' (a .usda file)")?;
    let out_path = Path::new(out);
    let flag = |k: &str| -> Result<bool, String> { Ok(b_arg(a, k)?.unwrap_or(false)) };
    let mut notes: Vec<String> = Vec::new();

    if flag("physics_only")? {
        let report = crate::usd_export::export_usd_physics_project(c.project, out_path)?;
        notes.extend(report.warnings.iter().map(|w| format!("warning: {w}")));
        notes.insert(0, format!("wrote {out} ({} physics prims)", report.prims));
        return Ok(notes.join("\n"));
    }

    let (width, height) = match s_arg(a, "size") {
        Some(sz) => crate::entrypoints::cli::parse_size(sz)
            .ok_or_else(|| format!("'size' expects WxH, e.g. 1920x1080 (got '{sz}')"))?,
        None => (1280, 720),
    };
    let camera = camera_of(a)?;
    let fps = match f_arg(a, "fps")? {
        Some(f) if f > 0.0 && f.is_finite() => Some(f),
        Some(f) => return Err(format!("'fps' expects a number > 0 (got {f})")),
        None => None,
    };
    let frames = frames_of(a)?;

    let name = c
        .path
        .as_ref()
        .and_then(|p| p.file_stem())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| c.project.name.clone());
    let ran;
    let results: &[crate::run::CaseResult] = if c.results.is_empty() && flag("run")? {
        ran = super::cli_call::run_cases(c.project, &[0]);
        if let Some(e) = ran.first().and_then(|r| r.error.as_ref()) {
            notes.push(format!("warning: the run reported an error: {e}"));
        }
        &ran
    } else {
        &c.results[..]
    };
    let src = match results.iter().find(|r| {
        r.frame_count() > 0
            || crate::mag::viz::has_mag3d_frames(&r.mag_3d)
            || r.cfd.as_ref().is_some_and(|d| !d.domains.is_empty())
    }) {
        Some(r) => StillSource::from_result(&name, r)?,
        None => StillSource::from_preview(&name, c.project),
    };
    if src.visuals.is_empty() && !crate::mag::viz::has_mag3d_frames(&src.mag_3d) && !src.has_cfd() {
        return Err("the model has no 3D visuals to export".into());
    }
    let opts = crate::usd_export::UsdOptions {
        fps,
        appearances: crate::materials::component_appearances(c.project),
        texture_dir: c.path.as_ref().and_then(|p| crate::render::export::model_dir(p)),
        confine_textures: !c.local_user,
        lights: !flag("no_lights")?,
        physics_project: if flag("physics")? { Some(c.project.clone()) } else { None },
        ..Default::default()
    };
    let req = StillRequest { width, height, camera, ..Default::default() };
    let mut last = 0usize;
    let report = crate::usd_export::export_usda_with(&src, &frames, &req, out_path, &opts, &mut |done, total| {
        if done != last && (done % 10 == 0 || done == total) {
            eprintln!("export-usd: [{done}/{total}]");
            last = done;
        }
        true
    })?;
    let textures = if report.files.len() > 1 {
        format!(" + {} texture file(s)", report.files.len() - 1)
    } else {
        String::new()
    };
    let mut text = format!("wrote {out} ({} prims, {} time samples){textures}", report.prims, report.time_samples);
    for w in notes.iter().cloned().chain(report.warnings.iter().map(|w| format!("warning: {w}"))) {
        text += &format!("\n{w}");
    }
    Ok(text)
}

static EXPORT_USD_CLI: CliMeta = CliMeta {
    aliases: &[CliAlias {
        command: "export-usd",
        positionals: &["model"],
        flag_map: &[("--out", "path")],
        fixed: &[],
        purpose: "OpenUSD (.usda) export of the 3D scene",
    }],
    synopsis: "<example|model.json|results.ompr> --out <file.usda> [--frames F] [--size WxH] [--camera C] [--fps N] [--no-lights] [--physics | --physics-only] [--run]",
    examples: &["omp-cli export-usd rc_step --out scene.usda --frames last"],
    status: None,
};

pub(super) fn entries() -> Vec<ToolEntry> {
    vec![
        ToolEntry::read_ctx(
            "export_usd",
            Effect::Files,
            "Write the 3D scene of the model, or of its stored results, as an OpenUSD text file (.usda) for Omniverse, Blender or Houdini: meshes with time-sampled points and vertex colors, spheres, lines, UsdPreviewSurface materials (texture files are copied next to the file; from the MCP server only files in the folder of the model), a camera and lights; optionally the UsdPhysics prims of the model. Uses the first stored result with frames, else the initial state of the model. Same as omp-cli export-usd (the usda format of export_results returns a JSON report and takes the camera as an object only). Not on the tool list: call it by name or through omp_call.",
            crate::mcp_tool_args! {
                req path: string => "destination file, .usda (the folder must exist)",
                frames: raw(json!({"type": ["string", "integer"], "description": "frames to write: 'all' (default), 'last', a frame index, or 'first:last[:step]' (indices, inclusive)"})),
                size: string => "image size 'WxH' [px] that gives the aspect of the camera (default 1280x720)",
                camera: raw(json!({"type": ["string", "object"], "description": "'fit' (default), the path of a camera JSON file, JSON text, or an object {eye, target, up, fov, ortho} (or yaw, pitch, dist around target)"})),
                fps: number => "time codes per second, above 0 (default: from the frame times, else 24)",
                no_lights: boolean => "leave out the dome and the distant light (default false)",
                physics: boolean => "add the UsdPhysics prims of the model to the visual scene (default false)",
                physics_only: boolean => "write only the UsdPhysics prims, no visual scene (default false)",
                run: boolean => "run case 0 first when the input has no stored results (default false: the initial state is drawn)",
            },
            export_usd,
        )
        .with_cli(Needs::Model, None, &EXPORT_USD_CLI)
        .unlisted(),
    ]
}
