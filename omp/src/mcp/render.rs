//! Figures for the assistant: `render_view` (one image of the model or of its last results) and `render_animation` (a frame
//! sequence along a camera path, optionally encoded to mp4 / gif) on the headless renderer of [`crate::render::export`].
//!
//! Both follow the `calibrate_model` pattern: the scene is extracted inside a brief `acc.edit` (the model, or the stored result,
//! becomes a [`StillSource`]), and the image work runs outside it, so the live model is not blocked. They need no window or GPU
//! for `preset = raster` (software z-buffer); the path tracer presets need a compute device and say so when there is none.

use super::tools::{Access, Ctx, Effect, ToolDef, arg, b_arg, f_arg, int, nu, obj, s_arg, st, u_arg};
use crate::render::export::{self, CameraParams, CameraPath, CameraSpec, ExportJob, ExportProgress, FrameSel, ImageFormat, Preset, StillRequest, StillSource, VideoFormat, VolumeSetting};
use crate::render::pt::ColorMode;
use serde_json::{Value as Json, json};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Largest image side [px].
const MAX_SIDE: usize = 4096;
/// Largest samples per pixel.
const MAX_SPP: usize = 8192;
/// Largest frames x samples per pixel of one animation.
const MAX_FRAME_SPP: usize = 200_000;
/// Default and largest wall-clock budget of an animation [s].
const DEFAULT_SECONDS: f64 = 600.0;
const MAX_SECONDS: f64 = 3600.0;
/// Files listed in a result before the middle is elided.
const LIST_EDGE: usize = 3;

fn camera_schema() -> Json {
    json!({"description": "camera: 'fit' (default, the thumbnail view of the whole model), 'baseline0' / 'baseline1' (the two fixed reference cameras), or an object {eye:[x,y,z], target:[x,y,z], up:[x,y,z], fov:<deg of the smaller image side>, ortho:true|<visible height m>} (eye and target in world coordinates [m], z up), or an orbit {target:[x,y,z], yaw:<deg>, pitch:<deg>, dist:<m>}"})
}

fn env_schema() -> Json {
    json!({"type": ["string", "object"], "description": "lighting environment of the path tracer presets: 'default', 'studio', 'hdri:<id|path>[,intensity=k,rot=deg,sun=off,ground=plane|catcher|none]' (bundled ids: studio, overcast, sunny, industrial; a path is a .hdr or .exr file), or an object {preset: 'default' | 'studio' | {Hdri: id-or-path}, intensity, rotation_deg, sun, ground: 'None' | 'Plane' | 'ShadowCatcher'} (omp-cli render --env)"})
}

fn common_props() -> serde_json::Map<String, Json> {
    let p = json!({
        "preset": st("raster (default; software rasterizer, works without a GPU) | enhanced | pt | offline (path tracers: need a GPU compute device)"),
        "width": int("image width [px] (default 1600, max 4096)"),
        "height": int("image height [px] (default 900, max 4096)"),
        "spp": int("samples per pixel of the path tracer presets (default: 16 enhanced, 64 pt, 256 offline; ignored by raster; max 8192)"),
        "camera": camera_schema(),
        "color_mode": st("path tracer color pipeline: data (colormapped fields, default when the scene has a field) | flat | cinematic"),
        "env": env_schema(),
        "volume": st("path tracer: scalar volume of CFD / 3D magnetics results as omp-cli render --volume: a quantity name, 'none', or inline JSON {field, opacity, tf, liquid, ...}"),
        "source": st("what to draw: 'auto' (default: the stored result of 'case' when there is one, else the model's initial state), 'model' (initial state, ignores results) or 'results'"),
        "case": int("result index when drawing results (default 0)")
    });
    p.as_object().cloned().unwrap_or_default()
}

/// Tool definitions appended to [`super::tools::tool_defs`].
pub(super) fn defs() -> Vec<ToolDef> {
    let mut view = common_props();
    view.insert("frame".into(), json!({"type": ["integer", "string"], "description": "result frame: an index or 'last' (default; a model without results has one frame)"}));
    view.insert("format".into(), st("png (default, 8 bit) | png16 | exr"));
    view.insert("out".into(), st("output image path (default: <model folder>/renders/<model>_view.png, or the system temp folder for an unsaved model); a JSON sidecar with the render details is written next to it"));
    let mut anim = common_props();
    anim.insert("frames".into(), json!({"description": "'all' (default), 'last', a frame index, or {first, last, step} (indices, inclusive)", "type": ["string", "integer", "object"]}));
    anim.insert("orbit".into(), json!({"type": "object", "description": "camera orbits the model: {turns: revolutions over the sequence (default 1), elevation_deg: height angle [deg] (default: the thumbnail view's), frames: image count when the source has one frame (a turntable of the initial model, default 72)}", "properties": {"turns": nu("revolutions (default 1)"), "elevation_deg": nu("elevation [deg]"), "frames": int("images of a turntable of a model with one frame (no results), 2 to 3600 (default 72)")}}));
    anim.insert("follow".into(), json!({"type": "object", "description": "camera follows a body: {body: component name, offset: [dx, dy, dz] from the body [m]}", "properties": {"body": st("body component name"), "offset": json!({"type": "array", "items": {"type": "number"}, "description": "camera offset [dx, dy, dz] [m]"})}, "required": ["body"]}));
    anim.insert("fps".into(), nu("frame rate of the video (default 30)"));
    anim.insert("video".into(), st("mp4 | gif | none (default none: only the image files). mp4 needs ffmpeg (bundled in release packages, otherwise found on the PATH); gif needs nothing (at most 960 px wide, 256 colors)"));
    anim.insert("crf".into(), int("mp4 quality, 0 (best) to 51 (default 18, as omp-cli render)"));
    anim.insert("format".into(), st("image format: png (default) | png16 | exr"));
    anim.insert("out".into(), st("output path of the images, e.g. /path/anim.png gives anim_0000.png ... (default: <model folder>/renders/<model>_anim.png, or the system temp folder)"));
    anim.insert("max_seconds".into(), nu("wall-clock budget [s]; the job stops after the frame in progress and reports the files written so far (default 600, max 3600)"));
    vec![
        ToolDef {
            name: "render_view",
            effect: Effect::Files,
            description: "Render the open model, or its stored results (field coloring), to an image file and return its path, so a figure can be put in a report or looked at. The raster preset works headless (no GPU); enhanced / pt / offline are path-traced and need a GPU compute device. Writes the image and <image>.json (preset, backend, size, camera, timings). 3D geometry only: models without visuals or CFD domains give an error.",
            schema: obj(Json::Object(view), &[]),
        },
        ToolDef {
            name: "render_animation",
            effect: Effect::Files,
            description: "Render the frames of the stored results (or a camera orbit around the initial model) to numbered image files and optionally an mp4 / gif video. Bounded: at most 200000 frames x spp and max_seconds of wall time (default 600 s); a job stopped by the limit returns the files written so far. Raster works headless; path-traced presets need a GPU. Returns the first and last files, the video path, time and warnings.",
            schema: obj(Json::Object(anim), &[]),
        },
    ]
}

fn parse_format(a: &Json) -> Result<ImageFormat, String> {
    match s_arg(a, "format").map(str::to_ascii_lowercase).as_deref() {
        None | Some("png") | Some("png8") => Ok(ImageFormat::Png8),
        Some("png16") => Ok(ImageFormat::Png16),
        Some("exr") => Ok(ImageFormat::Exr),
        Some(f) => Err(format!("unknown format '{f}' (png | png16 | exr)")),
    }
}

fn side(a: &Json, k: &str, default: usize) -> Result<usize, String> {
    match u_arg(a, k)? {
        None => Ok(default),
        Some(v) if (16..=MAX_SIDE).contains(&v) => Ok(v),
        Some(v) => Err(format!("'{k}' = {v} is out of range: use 16 to {MAX_SIDE} px")),
    }
}

fn parse_camera(a: &Json) -> Result<CameraSpec, String> {
    match arg(a, "camera") {
        None => Ok(CameraSpec::Fit),
        Some(Json::String(s)) => match s.to_ascii_lowercase().as_str() {
            "fit" => Ok(CameraSpec::Fit),
            "baseline0" | "baseline_0" => Ok(CameraSpec::Baseline(0)),
            "baseline1" | "baseline_1" => Ok(CameraSpec::Baseline(1)),
            _ if s.trim_start().starts_with('{') => Ok(CameraSpec::Custom(CameraParams::parse(s)?)),
            other => Err(format!("unknown camera '{other}': use 'fit', 'baseline0', 'baseline1' or an object {{eye, target, up, fov}}")),
        },
        Some(o @ Json::Object(_)) => serde_json::from_value::<CameraParams>(o.clone()).map(CameraSpec::Custom).map_err(|e| format!("bad 'camera': {e} (keys: eye, target, up, fov, ortho, yaw, pitch, dist)")),
        Some(_) => Err("'camera' must be a string or an object".into()),
    }
}

/// The still request shared by both tools; `frame` is set by the caller.
fn request(a: &Json) -> Result<StillRequest, String> {
    let preset = Preset::parse(s_arg(a, "preset").unwrap_or("raster"))?;
    let (width, height) = (side(a, "width", 1600)?, side(a, "height", 900)?);
    let spp = match u_arg(a, "spp")? {
        None => StillRequest::default_spp(preset),
        Some(v) if (1..=MAX_SPP).contains(&v) => v as u32,
        Some(v) => return Err(format!("'spp' = {v} is out of range: use 1 to {MAX_SPP}")),
    };
    let color_mode = s_arg(a, "color_mode").map(ColorMode::parse).transpose()?;
    let volume = match s_arg(a, "volume") {
        Some(v) => VolumeSetting::parse(v)?,
        None => match arg(a, "volume") {
            Some(o @ Json::Object(_)) => VolumeSetting::parse(&o.to_string())?,
            _ => VolumeSetting::default(),
        },
    };
    let env = match arg(a, "env") {
        None => Default::default(),
        Some(Json::String(s)) => crate::render::env::parse_env(s)?,
        Some(o @ Json::Object(_)) => crate::render::env::parse_env(&o.to_string())?,
        Some(_) => return Err("'env' must be a string ('default', 'studio', 'hdri:<id|path>[,...]') or an object".into()),
    };
    Ok(StillRequest { preset, width, height, spp, camera: parse_camera(a)?, color_mode, volume, env, ..Default::default() })
}

/// Hint appended to a failure of a path tracer preset.
fn gpu_hint(preset: Preset, e: String) -> String {
    if preset == Preset::Raster { e } else { format!("{e}. The {} preset needs a GPU compute device; use preset=raster (software rasterizer, works headless)", preset.name()) }
}

/// What the brief edit hands back besides the source.
struct Prepared {
    src: StillSource,
    stem: String,
    dir: PathBuf,
    from_results: bool,
}

/// Builds the [`StillSource`] inside `acc.edit` and moves it out through a side channel.
fn prepare(acc: &dyn Access, label: &str, a: &Json) -> Result<Prepared, String> {
    let source = s_arg(a, "source").unwrap_or("auto").to_ascii_lowercase();
    if !["auto", "model", "results"].contains(&source.as_str()) {
        return Err(format!("unknown source '{source}' (auto | model | results)"));
    }
    let case = u_arg(a, "case")?.unwrap_or(0);
    let slot: Arc<Mutex<Option<Result<Prepared, String>>>> = Arc::default();
    let put = slot.clone();
    acc.edit(
        label,
        Box::new(move |c| {
            let path = c.path.clone();
            let stem = path.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
            let dir = match path.as_ref().and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()) {
                Some(d) => d.join("renders"),
                None => std::env::temp_dir().join("omp_renders"),
            };
            let have = c.results.get(case).is_some_and(|r| !r.frames.is_empty() || r.cfd.is_some() || r.mag_3d.is_some());
            let model_dir = path.as_ref().and_then(|p| crate::render::export::model_dir(p));
            let r = if source != "model" && have {
                let root = crate::subassembly::rooted(c.project).into_owned();
                StillSource::from_result(&stem, &c.results[case]).map(|src| Prepared { src: src.with_materials(&root, model_dir.as_deref()), stem, dir, from_results: true })
            } else if source == "results" {
                Err(if c.results.is_empty() { "no stored results: run_study first, or use source=model".to_string() } else { format!("result {case} has no frames to draw (results: {})", c.results.len()) })
            } else {
                let root = crate::subassembly::rooted(c.project).into_owned();
                Ok(Prepared { src: StillSource::from_preview(&stem, &root).with_materials(&root, model_dir.as_deref()), stem, dir, from_results: false })
            };
            *put.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
            Ok(Json::Null)
        }),
    )?;
    let r = slot.lock().unwrap_or_else(|e| e.into_inner()).take().ok_or("the model session returned nothing")?;
    r
}

fn out_path(a: &Json, p: &Prepared, suffix: &str, ext: &str) -> Result<PathBuf, String> {
    let path = match s_arg(a, "out") {
        Some(o) => PathBuf::from(o),
        None => p.dir.join(format!("{}_{suffix}.{ext}", p.stem)),
    };
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    Ok(path)
}

fn empty_scene(p: &Prepared) -> Result<(), String> {
    if p.src.visuals.is_empty() && !p.src.has_cfd() {
        return Err("nothing to draw: the model has no 3D geometry (bodies, parts, geometries) and no CFD domain".into());
    }
    Ok(())
}

/// `render_view`.
pub(super) fn render_view(acc: &dyn Access, a: &Json, _cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let mut req = request(a)?;
    let fmt = parse_format(a)?;
    export::select_backend(req.preset).map_err(|e| gpu_hint(req.preset, e))?;
    let p = prepare(acc, "render_view", a)?;
    empty_scene(&p)?;
    req.frame = match arg(a, "frame") {
        None => None,
        Some(Json::String(s)) if s.eq_ignore_ascii_case("last") => None,
        Some(v) => Some(v.as_u64().map(|n| n as usize).or_else(|| v.as_str().and_then(|s| s.parse().ok())).ok_or("'frame' must be an index or 'last'")?),
    };
    if let Some(f) = req.frame
        && f >= p.src.frame_count()
    {
        return Err(format!("frame {f} out of range: the source has {} frame(s) (0..{})", p.src.frame_count(), p.src.frame_count().saturating_sub(1)));
    }
    let ext = match fmt {
        ImageFormat::Exr => "exr",
        _ => "png",
    };
    let out = out_path(a, &p, "view", ext)?;
    let t0 = Instant::now();
    // one frame through the export job, so the format (png16 / exr) and the file naming are those of the animation
    let job = ExportJob { frames: req.frame.map_or(FrameSel::Last, FrameSel::One), request: req.clone(), format: fmt, aovs: Default::default(), camera_path: CameraPath::Fixed(req.camera.clone()), out: out.clone(), video: VideoFormat::None, oidn: false };
    let rep = export::run_export(&p.src, &job, &mut |_| true).map_err(|e| gpu_hint(req.preset, e))?;
    let file = rep.files.first().cloned().ok_or("the renderer wrote no file")?;
    let mut side = file.as_os_str().to_owned();
    side.push(".json");
    let side = PathBuf::from(side);
    let sc: Json = std::fs::read_to_string(&side).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Json::Null);
    let mut warnings: Vec<String> = p.src.warnings.clone();
    warnings.extend(rep.warnings.iter().cloned());
    warnings.dedup();
    Ok(serde_json::to_string_pretty(&json!({
        "path": file.display().to_string(),
        "sidecar": if side.is_file() { Json::String(side.display().to_string()) } else { Json::Null },
        "width": req.width,
        "height": req.height,
        "preset": req.preset.name(),
        "backend": sc.get("backend").cloned().unwrap_or(Json::Null),
        "frame": sc.get("frame").cloned().unwrap_or(Json::Null),
        "t": sc.get("t").cloned().unwrap_or(Json::Null),
        "source": if p.from_results { "results" } else { "model" },
        "seconds": (rep.seconds.max(t0.elapsed().as_secs_f64()) * 100.0).round() / 100.0,
        "warnings": warnings,
    }))
    .unwrap_or_default())
}

fn parse_frames(a: &Json, n: usize) -> Result<FrameSel, String> {
    let check = |i: usize| if i < n { Ok(i) } else { Err(format!("frame {i} out of range: the source has {n} frame(s)")) };
    match arg(a, "frames") {
        None => Ok(FrameSel::All),
        Some(Json::String(s)) => match s.to_ascii_lowercase().as_str() {
            "all" => Ok(FrameSel::All),
            "last" => Ok(FrameSel::Last),
            o => o.parse::<usize>().map_err(|_| format!("bad 'frames' '{s}': use 'all', 'last', an index or {{first, last, step}}")).and_then(check).map(FrameSel::One),
        },
        Some(v) if v.is_u64() => check(v.as_u64().unwrap_or(0) as usize).map(FrameSel::One),
        Some(o @ Json::Object(_)) => {
            let first = u_arg(o, "first")?.unwrap_or(0);
            let last = u_arg(o, "last")?.unwrap_or(n.saturating_sub(1));
            let step = u_arg(o, "step")?.unwrap_or(1);
            if step == 0 || first > last {
                return Err("'frames' needs first <= last and step >= 1".into());
            }
            check(last)?;
            Ok(FrameSel::Range { first, last, step })
        }
        Some(_) => Err("'frames' must be 'all', 'last', an index or {first, last, step}".into()),
    }
}

fn frame_count(sel: &FrameSel, n: usize) -> usize {
    match sel {
        FrameSel::One(_) | FrameSel::Last => 1,
        FrameSel::All => n,
        FrameSel::Range { first, last, step } => (last - first) / step + 1,
    }
}

fn parse_path(a: &Json, cam: CameraSpec) -> Result<CameraPath, String> {
    let (orbit, follow) = (arg(a, "orbit"), arg(a, "follow"));
    if orbit.is_some() && follow.is_some() {
        return Err("'orbit' and 'follow' exclude each other".into());
    }
    if let Some(o) = orbit {
        return Ok(CameraPath::Orbit { turns: f_arg(o, "turns")?.unwrap_or(1.0), elevation_deg: f_arg(o, "elevation_deg")? });
    }
    if let Some(f) = follow {
        let body = s_arg(f, "body").ok_or("'follow' needs 'body' (a component name)")?.to_string();
        let off = match arg(f, "offset") {
            None => [3.0, 3.0, 2.0],
            Some(v) => {
                let t: Vec<f64> = v.as_array().map(|x| x.iter().filter_map(Json::as_f64).collect()).unwrap_or_default();
                <[f64; 3]>::try_from(t).map_err(|_| "'follow.offset' must be [dx, dy, dz] [m]")?
            }
        };
        return Ok(CameraPath::Follow { body, offset: off });
    }
    Ok(CameraPath::Fixed(cam))
}

/// `render_animation`.
pub(super) fn render_animation(acc: &dyn Access, a: &Json, cancel: &Arc<AtomicBool>) -> Result<String, String> {
    let req = request(a)?;
    let fmt = parse_format(a)?;
    export::select_backend(req.preset).map_err(|e| gpu_hint(req.preset, e))?;
    let fps = f_arg(a, "fps")?.unwrap_or(30.0);
    if !(fps > 0.0 && fps <= 240.0) {
        return Err("'fps' must be within 0 and 240".into());
    }
    let video = match s_arg(a, "video").map(str::to_ascii_lowercase).as_deref() {
        None | Some("none") => VideoFormat::None,
        Some("mp4") => VideoFormat::Mp4 { fps, crf: u_arg(a, "crf")?.unwrap_or(18).min(51) as u8 },
        Some("gif") => VideoFormat::Gif { fps },
        Some(v) => return Err(format!("unknown video '{v}' (mp4 | gif | none)")),
    };
    if matches!(video, VideoFormat::Mp4 { .. }) && export::ffmpeg_path().is_none() {
        return Err("mp4 needs ffmpeg and none was found (release packages bundle it; otherwise install it so that it is on the PATH), or use video=gif or none".into());
    }
    let max_seconds = f_arg(a, "max_seconds")?.unwrap_or(DEFAULT_SECONDS);
    if !(max_seconds > 0.0 && max_seconds <= MAX_SECONDS) {
        return Err(format!("'max_seconds' must be within 0 and {MAX_SECONDS}"));
    }
    let mut p = prepare(acc, "render_animation", a)?;
    empty_scene(&p)?;
    // a turntable of a source with one frame (the initial model): that frame repeated for the images of the orbit
    if let Some(o) = arg(a, "orbit")
        && p.src.frames.len() == 1
    {
        let k = o.get("frames").map_or(Ok(72), |v| v.as_u64().filter(|k| (2..=3600).contains(k)).ok_or_else(|| "'orbit.frames' must be an integer within 2 and 3600".to_string()))? as usize;
        let f = p.src.frames[0].clone();
        p.src.frames = vec![f; k];
    }
    let n = p.src.frame_count();
    let sel = parse_frames(a, n)?;
    let orbit_or_follow = arg(a, "orbit").is_some() || arg(a, "follow").is_some();
    let camera_path = parse_path(a, req.camera.clone())?;
    let count = frame_count(&sel, n);
    // an orbit around a model with one frame needs frames of its own: the job renders one image per selected frame
    if orbit_or_follow && count < 2 && matches!(sel, FrameSel::All) {
        return Err("a camera orbit / follow path needs several frames, and the source has one (the initial state): run_study first and draw the results, or pick source=results".into());
    }
    let cost = count.saturating_mul(req.spp.max(1) as usize);
    if req.preset != Preset::Raster && cost > MAX_FRAME_SPP {
        return Err(format!("{count} frames x {} spp = {cost} exceeds the limit {MAX_FRAME_SPP}: lower spp, or pick fewer frames (frames: {{first, last, step}})", req.spp));
    }
    if count > 5000 {
        return Err(format!("{count} frames is too many for one call (max 5000): use frames: {{first, last, step}} with a step"));
    }
    let out = out_path(a, &p, "anim", if fmt == ImageFormat::Exr { "exr" } else { "png" })?;
    let job = ExportJob { frames: sel, request: req.clone(), format: fmt, aovs: Default::default(), camera_path, out, video, oidn: false };
    let t0 = Instant::now();
    let stopped = Arc::new(AtomicBool::new(false));
    let flag = stopped.clone();
    let rep = export::run_export(&p.src, &job, &mut |_: &ExportProgress| {
        if cancel.load(Ordering::Relaxed) {
            flag.store(true, Ordering::Relaxed);
            return false;
        }
        if t0.elapsed().as_secs_f64() > max_seconds {
            flag.store(true, Ordering::Relaxed);
            return false;
        }
        true
    })
    .map_err(|e| gpu_hint(req.preset, e))?;
    let mut warnings: Vec<String> = p.src.warnings.clone();
    warnings.extend(rep.warnings.iter().cloned());
    if stopped.load(Ordering::Relaxed) {
        warnings.push(if cancel.load(Ordering::Relaxed) { "cancelled: the files written so far are listed".into() } else { format!("stopped after the {max_seconds:.0} s budget (max_seconds): {} of {count} frames written", rep.files.len()) });
    }
    let total = rep.files.len();
    let list = |f: &[PathBuf]| f.iter().map(|x| Json::String(x.display().to_string())).collect::<Vec<_>>();
    let files: Vec<Json> = if total <= 2 * LIST_EDGE { list(&rep.files) } else { list(&rep.files[..LIST_EDGE]).into_iter().chain(std::iter::once(json!(format!("... {} more ...", total - 2 * LIST_EDGE)))).chain(list(&rep.files[total - LIST_EDGE..])).collect() };
    Ok(serde_json::to_string_pretty(&json!({
        "frames_written": total,
        "frames_requested": count,
        "files": files,
        "video": rep.video.as_deref().map(Path::display).map(|d| d.to_string()),
        "preset": req.preset.name(),
        "width": req.width,
        "height": req.height,
        "source": if p.from_results { "results" } else { "model" },
        "seconds": (rep.seconds.max(t0.elapsed().as_secs_f64()) * 100.0).round() / 100.0,
        "warnings": warnings,
    }))
    .unwrap_or_default())
}

/// `export_results` with `format = "usda"` (or a `.usda` path): the 3D scene of one case as an animated OpenUSD file for Omniverse,
/// Blender or Houdini ([`crate::usd_export`]). Works from the stored results of `case` (default 0), or from the initial state of
/// the model when there are none. Arguments: `frames` ('all' default, 'last', an index or {first, last, step}), `camera`, `width` /
/// `height` (aspect of the camera), `fps` (time codes per second; default from the frame times), `lights` (default true).
pub(super) fn export_usda(c: &Ctx, path: &Path, a: &Json) -> Result<String, String> {
    let req = request(a)?;
    let case = u_arg(a, "case")?;
    let name = c.path.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| c.project.name.clone());
    let have = |r: &crate::run::CaseResult| !r.frames.is_empty() || r.cfd.is_some() || r.mag_3d.is_some();
    let model_dir = c.path.as_ref().and_then(|p| crate::render::export::model_dir(p));
    let mat_root = crate::subassembly::rooted(c.project).into_owned();
    let (src, from_results) = match case {
        Some(i) => match c.results.iter().find(|r| r.case == i) {
            Some(r) if have(r) => (StillSource::from_result(&name, r)?, true),
            Some(_) => return Err(format!("result of case {i} has no frames to draw")),
            None => return Err(format!("no results for case {i}: run_study first, or leave 'case' out to export the initial state of the model")),
        },
        None => match c.results.iter().find(|r| have(r)) {
            Some(r) => (StillSource::from_result(&name, r)?, true),
            None => {
                let root = crate::subassembly::rooted(c.project).into_owned();
                (StillSource::from_preview(&name, &root), false)
            }
        },
    };
    let src = src.with_materials(&mat_root, model_dir.as_deref());
    if src.visuals.is_empty() && !src.has_cfd() {
        return Err("nothing to export: the model has no 3D geometry (bodies, parts, geometries) and no CFD domain".into());
    }
    let sel = parse_frames(a, src.frame_count())?;
    let n = frame_count(&sel, src.frame_count());
    if n > 5000 {
        return Err(format!("{n} frames is too many for one file (max 5000): use frames: {{first, last, step}} with a step"));
    }
    let opts = crate::usd_export::UsdOptions {
        fps: f_arg(a, "fps")?,
        appearances: crate::materials::component_appearances(c.project),
        texture_dir: c.path.as_ref().and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()).map(|d| d.to_path_buf()),
        confine_textures: true,
        lights: b_arg(a, "lights")?.unwrap_or(true),
        ..Default::default()
    };
    let t0 = Instant::now();
    let rep = crate::usd_export::export_usda_with(&src, &sel, &req, path, &opts, &mut |_, _| true)?;
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut warnings = src.warnings.clone();
    warnings.extend(rep.warnings.iter().cloned());
    warnings.dedup();
    Ok(serde_json::to_string_pretty(&json!({
        "path": path.display().to_string(),
        "bytes": bytes,
        "frames": n,
        "source": if from_results { "results" } else { "model" },
        "prims": rep.prims,
        "time_samples": rep.time_samples,
        "texture_files": rep.files.len().saturating_sub(1),
        "seconds": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "note": "OpenUSD text file (.usda, Z up, meters): meshes with time-sampled points and vertex colors, UsdPreviewSurface materials, camera and lights",
        "warnings": warnings,
    }))
    .unwrap_or_default())
}
