//! Figures for the assistant: `render_view` (one image of the model or of its last results) and `render_animation` (a frame
//! sequence along a camera path, optionally encoded to mp4 / gif) on the headless renderer of [`crate::render::export`].
//!
//! Both follow the `calibrate_model` pattern: the scene is extracted inside a brief `acc.edit` (the model, or the stored result,
//! becomes a [`StillSource`]), and the image work runs outside it, so the live model is not blocked. They need no window or GPU
//! for `preset = raster` (software z-buffer); the path tracer presets need a compute device and say so when there is none.

use super::tools::{Access, Ctx, Effect, ToolEntry, arg, b_arg, bo, f_arg, int, nu, obj, s_arg, st, u_arg};
use crate::model::{Project, Value};
use crate::render::export::{
    self, CameraParams, CameraPath, CameraSpec, ExportJob, ExportProgress, FrameSel, ImageFormat, Preset, StillRequest,
    StillSource, VideoFormat, VolumeSetting,
};
use crate::render::project::Cam;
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
    json!({"type": ["string", "object"], "description": "lighting environment of the path tracer presets: 'default', 'studio', 'vacuum,el=25,az=35,irradiance=1361', 'sky,el=35,az=35,turbidity=2.5', 'hdri:<id|path>[,intensity=k,rot=deg,sun=off,ground=plane|catcher|none]' (bundled ids: studio, overcast, sunny, industrial; a path is a .hdr or .exr file), or an object EnvSettings JSON (omp-cli render --env)"})
}

fn common_props() -> serde_json::Map<String, Json> {
    let p = json!({
        "preset": st("raster (default; software rasterizer, works without a GPU) | enhanced | pt | offline | pbr (spectral + ISO 12232:2019 physical camera sensor)"),
        "width": int("image width [px] (default 1600, max 4096)"),
        "height": int("image height [px] (default 900, max 4096)"),
        "spp": int("samples per pixel of the path tracer presets (default: 16 enhanced, 64 pt/pbr, 256 offline; ignored by raster; max 8192)"),
        "camera": camera_schema(),
        "color_mode": st("path tracer color pipeline: data | flat | cinematic | physical (ISO 12232:2019 radiometric camera sensor)"),
        "spectral": bo("enable 4-wavelength stratified hero spectral transport across 380-780 nm (default true for preset=pbr, false otherwise)"),
        "aperture_f_stop": nu("physical camera f-number N (default 8.0)"),
        "shutter_s": nu("physical camera shutter speed [s] (default 0.004 = 1/250 s)"),
        "iso": nu("physical camera ISO sensitivity (default 100)"),
        "sensor_noise": bo("enable shot + read noise in physical sensor mode (default false)"),
        "show_hud": bo("render exposure badge pill (e.g. 'f/8 | 1/250 s | ISO 100') in physical sensor exports (default true)"),
        "env": env_schema(),
        "volume": st("path tracer: scalar volume of CFD / 3D magnetics results as omp-cli render --volume: a quantity name, 'none', or inline JSON {field, opacity, tf, liquid, ...}"),
        "source": st("what to draw: 'auto' (default: the stored result of 'case' when there is one, else the model's initial state), 'model' (initial state, ignores results) or 'results'"),
        "case": int("result index when drawing results (default 0)"),
        "include_assemblies": bo("also render unconverted CAD assemblies (project.assemblies) and unbound geometries (project.geometries); default true when the model has no components, else false")
    });
    p.as_object().cloned().unwrap_or_default()
}

/// Tool registrations contributed to [`super::tools::tool_defs`].
pub(super) fn entries() -> Vec<ToolEntry> {
    let mut view = common_props();
    view.insert("frame".into(), json!({"type": ["integer", "string"], "description": "result frame: an index or 'last' (default; a model without results has one frame)"}));
    view.insert("format".into(), st("png (default, 8 bit) | png16 | exr"));
    view.insert("annotate_faces".into(), bo("project B-rep face IDs (F0, F1, ...) onto face centroids on the rendered PNG so face IDs can be visually verified (default false; applies to 8-bit png)"));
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
    anim.insert("hud".into(), json!({"type": "object", "description": "optional synchronized telemetry HUD configuration (title, show_title_bar, time_series, plc, lidar_map, camera_inset, opacity)"}));
    anim.insert("audio_impact".into(), json!({"type": ["boolean", "object"], "description": "synthesize event-triggered modal impact WAV from contact-force channels and mux into MP4 output (true for defaults, or an ImpactSynthConfig object)"}));
    vec![
        ToolEntry::direct(
            "render_view",
            Effect::Files,
            "Render the open model, or its stored results (field coloring), to an image file and return its path, so a figure can be put in a report or looked at. The raster preset works headless (no GPU); enhanced / pt / offline are path-traced and need a GPU compute device. Writes the image and <image>.json (preset, backend, size, camera, timings). 3D geometry only: models without visuals or CFD domains give an error.",
            obj(Json::Object(view), &[]),
            render_view,
        ),
        ToolEntry::direct(
            "render_animation",
            Effect::Files,
            "Render the frames of the stored results (or a camera orbit around the initial model) to numbered image files and optionally an mp4 / gif video. Bounded: at most 200000 frames x spp and max_seconds of wall time (default 600 s); a job stopped by the limit returns the files written so far. Raster works headless; path-traced presets need a GPU. Returns the first and last files, the video path, time and warnings.",
            obj(Json::Object(anim), &[]),
            render_animation,
        ),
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
            other => Err(format!(
                "unknown camera '{other}': use 'fit', 'baseline0', 'baseline1' or an object {{eye, target, up, fov}}"
            )),
        },
        Some(o @ Json::Object(_)) => serde_json::from_value::<CameraParams>(o.clone())
            .map(CameraSpec::Custom)
            .map_err(|e| format!("bad 'camera': {e} (keys: eye, target, up, fov, ortho, yaw, pitch, dist)")),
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
    let spectral = b_arg(a, "spectral")?.unwrap_or(preset == Preset::Pbr);
    let mut phys_cam = crate::render::pt::PhysicalCameraSettings::default();
    if let Some(v) = f_arg(a, "aperture_f_stop")? {
        phys_cam.aperture_f_stop = (v as f32).clamp(0.5, 64.0);
    }
    if let Some(v) = f_arg(a, "shutter_s")? {
        phys_cam.shutter_s = (v as f32).clamp(1.0e-6, 60.0);
    }
    if let Some(v) = f_arg(a, "iso")? {
        phys_cam.iso = (v as f32).clamp(1.0, 102_400.0);
    }
    if let Some(v) = b_arg(a, "sensor_noise")? {
        phys_cam.sensor_noise = v;
    }
    if let Some(v) = b_arg(a, "show_hud")? {
        phys_cam.show_hud = v;
    }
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
        Some(_) => {
            return Err("'env' must be a string ('default', 'studio', 'vacuum,...', 'sky,...', 'hdri:<id|path>[,...]') or an object".into());
        }
    };
    Ok(StillRequest {
        preset,
        width,
        height,
        spp,
        camera: parse_camera(a)?,
        color_mode,
        spectral,
        phys_cam,
        volume,
        env,
        ..Default::default()
    })
}

/// Hint appended to a failure of a path tracer preset.
fn gpu_hint(preset: Preset, e: String) -> String {
    if preset == Preset::Raster {
        e
    } else {
        format!(
            "{e}. The {} preset needs a GPU compute device; use preset=raster (software rasterizer, works headless)",
            preset.name()
        )
    }
}

/// A 3D B-rep face centroid + normal queued for optional 2D label projection on `render_view`.
#[derive(Clone, Debug)]
struct FaceLabel3D {
    face_id: u32,
    label: String,
    source: String,
    centroid: [f64; 3],
    normal: [f64; 3],
}

/// What the brief edit hands back besides the source.
struct Prepared {
    src: StillSource,
    stem: String,
    dir: PathBuf,
    from_results: bool,
    face_labels: Vec<FaceLabel3D>,
    case_result: Option<crate::run::CaseResult>,
}

fn collect_face_labels(p: &Project, include_assemblies: bool) -> Vec<FaceLabel3D> {
    let mut out = Vec::new();
    let env = crate::geom::eval::case_env(&p.cases, 0);

    // 1. Bound component geometries (apply body pos/rot for rigid bodies).
    let mut bound_ids = std::collections::HashSet::new();
    for comp in &p.components {
        let Some(ref gr) = comp.geom else { continue };
        bound_ids.insert(gr.asset_id);
        let Some(asset) = p.geometry(gr.asset_id) else { continue };
        let Ok(prev) = crate::geom::eval::eval_preview(asset, &env, Some(&p.geometries)) else { continue };
        let (faces, _) = super::geom_tools::extract_preview_topology(&prev);
        let xform = if comp.kind == "body" {
            let pos = match comp.params.get("pos") {
                Some(Value::Vec3(v)) => *v,
                _ => [0.0; 3],
            };
            let rot_deg = match comp.params.get("rot") {
                Some(Value::Vec3(v)) => *v,
                _ => [0.0; 3],
            };
            omp_cad::Transform3D::from_pos_rpy(
                pos,
                [rot_deg[0].to_radians(), rot_deg[1].to_radians(), rot_deg[2].to_radians()],
            )
        } else {
            omp_cad::Transform3D::identity()
        };
        for f in faces {
            out.push(FaceLabel3D {
                face_id: f.face_id,
                label: format!("F{}", f.face_id),
                source: comp.name.clone(),
                centroid: xform.transform_point(f.centroid),
                normal: xform.rotate_dir(f.normal),
            });
        }
    }

    if include_assemblies {
        // 2. Unconverted CAD assemblies.
        for asm in &p.assemblies {
            let mut solids = std::collections::HashMap::new();
            for part in &asm.parts {
                if let Ok(s) = omp_cad::evaluate_part_solid(part) {
                    solids.insert(part.id.clone(), s);
                }
            }
            for inst in &asm.instances {
                if inst.physics_role == omp_cad::PhysicsRole::Ignore {
                    continue;
                }
                let Some(solid) = solids.get(&inst.part_id) else { continue };
                for (fi, face) in solid.faces.iter().enumerate() {
                    out.push(FaceLabel3D {
                        face_id: fi as u32,
                        label: format!("F{fi}"),
                        source: format!("{}/{}", asm.name, inst.name),
                        centroid: inst.transform.transform_point(face.centroid),
                        normal: inst.transform.rotate_dir(face.normal),
                    });
                }
            }
        }
        // 3. Unbound project.geometries.
        for asset in &p.geometries {
            if bound_ids.contains(&asset.id) {
                continue;
            }
            let Ok(prev) = crate::geom::eval::eval_preview(asset, &env, Some(&p.geometries)) else { continue };
            let (faces, _) = super::geom_tools::extract_preview_topology(&prev);
            for f in faces {
                out.push(FaceLabel3D {
                    face_id: f.face_id,
                    label: format!("F{}", f.face_id),
                    source: asset.name.clone(),
                    centroid: f.centroid,
                    normal: f.normal,
                });
            }
        }
    }
    out
}

/// Builds the [`StillSource`] inside `acc.edit` and moves it out through a side channel.
fn prepare(acc: &dyn Access, label: &str, a: &Json) -> Result<Prepared, String> {
    let source = s_arg(a, "source").unwrap_or("auto").to_ascii_lowercase();
    if !["auto", "model", "results"].contains(&source.as_str()) {
        return Err(format!("unknown source '{source}' (auto | model | results)"));
    }
    let case = u_arg(a, "case")?.unwrap_or(0);
    let include_asm_opt = b_arg(a, "include_assemblies")?;
    let annotate_faces = b_arg(a, "annotate_faces")?.unwrap_or(false);
    let slot: Arc<Mutex<Option<Result<Prepared, String>>>> = Arc::default();
    let put = slot.clone();
    acc.edit(
        label,
        Box::new(move |c| {
            let path = c.path.clone();
            let stem = path
                .as_ref()
                .and_then(|p| p.file_stem())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into());
            let dir = match path.as_ref().and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()) {
                Some(d) => d.join("renders"),
                None => std::env::temp_dir().join("omp_renders"),
            };
            let have =
                c.results.get(case).is_some_and(|r| r.frame_count() > 0 || r.cfd.is_some() || r.mag_3d.is_some());
            let model_dir = path.as_ref().and_then(|p| crate::render::export::model_dir(p));
            let r = if source != "model" && have {
                let root = crate::subassembly::rooted(c.project).into_owned();
                let face_labels = if annotate_faces { collect_face_labels(&root, false) } else { Vec::new() };
                StillSource::from_result(&stem, &c.results[case]).map(|src| Prepared {
                    src: src.with_materials(&root, model_dir.as_deref()),
                    stem,
                    dir,
                    from_results: true,
                    face_labels,
                    case_result: Some(c.results[case].clone()),
                })
            } else if source == "results" {
                Err(if c.results.is_empty() {
                    "no stored results: run_study first, or use source=model".to_string()
                } else {
                    format!("result {case} has no frames to draw (results: {})", c.results.len())
                })
            } else {
                let root = crate::subassembly::rooted(c.project).into_owned();
                let include_assemblies = include_asm_opt.unwrap_or(root.components.is_empty());
                let face_labels =
                    if annotate_faces { collect_face_labels(&root, include_assemblies) } else { Vec::new() };
                Ok(Prepared {
                    src: StillSource::from_project_with_cad(&stem, &root, include_assemblies)
                        .with_materials(&root, model_dir.as_deref()),
                    stem,
                    dir,
                    from_results: false,
                    face_labels,
                    case_result: None,
                })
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
        return Err(
            "nothing to draw: the model has no 3D geometry (bodies, parts, geometries) and no CFD domain".into()
        );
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
        Some(v) => Some(
            v.as_u64()
                .map(|n| n as usize)
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                .ok_or("'frame' must be an index or 'last'")?,
        ),
    };
    if let Some(f) = req.frame
        && f >= p.src.frame_count()
    {
        return Err(format!(
            "frame {f} out of range: the source has {} frame(s) (0..{})",
            p.src.frame_count(),
            p.src.frame_count().saturating_sub(1)
        ));
    }
    let ext = match fmt {
        ImageFormat::Exr => "exr",
        _ => "png",
    };
    let out = out_path(a, &p, "view", ext)?;
    let t0 = Instant::now();
    // one frame through the export job, so the format (png16 / exr) and the file naming are those of the animation
    let job = ExportJob {
        frames: req.frame.map_or(FrameSel::Last, FrameSel::One),
        request: req.clone(),
        format: fmt,
        aovs: Default::default(),
        camera_path: CameraPath::Fixed(req.camera.clone()),
        out: out.clone(),
        video: VideoFormat::None,
        oidn: false,
    };
    let rep = export::run_export(&p.src, &job, &mut |_| true).map_err(|e| gpu_hint(req.preset, e))?;
    let file = rep.files.first().cloned().ok_or("the renderer wrote no file")?;
    let mut side = file.as_os_str().to_owned();
    side.push(".json");
    let side = PathBuf::from(side);
    let sc: Json =
        std::fs::read_to_string(&side).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Json::Null);
    let mut warnings: Vec<String> = p.src.warnings.clone();
    warnings.extend(rep.warnings.iter().cloned());
    let annotate_faces = b_arg(a, "annotate_faces")?.unwrap_or(false);
    let mut annotated: Vec<Json> = Vec::new();
    if annotate_faces {
        if fmt != ImageFormat::Png8 {
            warnings.push("annotate_faces overlay applies only to 8-bit PNG output (format='png')".into());
        } else if !p.face_labels.is_empty() {
            let cam = export::resolve_still_camera(&p.src, &req)?;
            let mut img = image::open(&file)
                .map_err(|e| format!("annotate_faces: cannot reopen {}: {e}", file.display()))?
                .to_rgba8();
            let (w, h) = (img.width() as usize, img.height() as usize);
            annotated = draw_face_annotations(img.as_mut(), w, h, &cam, &p.face_labels);
            export::write_png(&file, w as u32, h as u32, img.as_raw())?;
        }
    }
    warnings.dedup();
    let mut out_obj = json!({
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
    });
    if annotate_faces {
        out_obj["annotated_faces"] = Json::Array(annotated);
    }
    Ok(serde_json::to_string_pretty(&out_obj).unwrap_or_default())
}

/// 5x7 bitmap glyphs for crisp face-ID annotations (`0-9`, `F`, `-`, `:`).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'F' | 'f' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        _ => [0b00000; 7],
    }
}

fn blend_px(rgba: &mut [u8], w: usize, h: usize, x: i32, y: i32, col: [u8; 4]) {
    if x < 0 || y < 0 || (x as usize) >= w || (y as usize) >= h {
        return;
    }
    let idx = ((y as usize) * w + (x as usize)) * 4;
    let a = col[3] as u32;
    let inv = 255 - a;
    for c in 0..3 {
        rgba[idx + c] = ((col[c] as u32 * a + rgba[idx + c] as u32 * inv) / 255) as u8;
    }
    rgba[idx + 3] = 255;
}

/// Projects visible front-facing B-rep face centroids into image pixels, sorts front-to-back with
/// box-overlap avoidance, and paints high-contrast bitmap badges onto `rgba`.
fn draw_face_annotations(rgba: &mut [u8], w: usize, h: usize, cam: &Cam, labels: &[FaceLabel3D]) -> Vec<Json> {
    let scale = if w >= 1200 { 2i32 } else { 1i32 };
    let pad_x = 4 * scale;
    let pad_y = 3 * scale;
    let char_w = 6 * scale;
    let char_h = 7 * scale;

    struct Cand<'a> {
        lbl: &'a FaceLabel3D,
        px: i32,
        py: i32,
        depth: f64,
    }
    let mut cands: Vec<Cand<'_>> = Vec::new();
    for lbl in labels {
        // Cull strongly back-facing faces relative to camera view direction.
        let to_cam = if cam.ortho {
            [-cam.f[0], -cam.f[1], -cam.f[2]]
        } else {
            let d = [cam.eye[0] - lbl.centroid[0], cam.eye[1] - lbl.centroid[1], cam.eye[2] - lbl.centroid[2]];
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
            [d[0] / l, d[1] / l, d[2] / l]
        };
        let n_dot = lbl.normal[0] * to_cam[0] + lbl.normal[1] * to_cam[1] + lbl.normal[2] * to_cam[2];
        if n_dot < -0.05 {
            continue;
        }
        let Some((pos, depth)) = cam.p(lbl.centroid) else { continue };
        let px = pos.x.round() as i32;
        let py = pos.y.round() as i32;
        if px < 4 || py < 4 || px + 4 >= w as i32 || py + 4 >= h as i32 {
            continue;
        }
        cands.push(Cand { lbl, px, py, depth });
    }
    cands.sort_by(|a, b| a.depth.partial_cmp(&b.depth).unwrap_or(std::cmp::Ordering::Equal));

    let mut placed: Vec<(i32, i32, i32, i32)> = Vec::new();
    let mut out = Vec::new();
    for c in cands {
        let text_w = (c.lbl.label.len() as i32) * char_w - scale;
        let bw = text_w + 2 * pad_x;
        let bh = char_h + 2 * pad_y;
        let x0 = (c.px - bw / 2).clamp(2, (w as i32 - bw - 2).max(2));
        let y0 = (c.py - bh / 2).clamp(2, (h as i32 - bh - 2).max(2));
        let x1 = x0 + bw;
        let y1 = y0 + bh;
        if placed.iter().any(|&(ax0, ay0, ax1, ay1)| x0 <= ax1 + 2 && x1 + 2 >= ax0 && y0 <= ay1 + 2 && y1 + 2 >= ay0) {
            continue;
        }
        placed.push((x0, y0, x1, y1));

        // Semi-transparent dark pill background + cyan-white border.
        for y in y0..y1 {
            for x in x0..x1 {
                let border = x == x0 || x + 1 == x1 || y == y0 || y + 1 == y1;
                let col = if border { [110, 210, 255, 235] } else { [18, 26, 42, 210] };
                blend_px(rgba, w, h, x, y, col);
            }
        }
        // Crisp 5x7 glyph characters.
        let mut cx = x0 + pad_x;
        let cy = y0 + pad_y;
        for ch in c.lbl.label.chars() {
            let rows = glyph_5x7(ch);
            for (ry, bits) in rows.iter().enumerate() {
                for rx in 0..5 {
                    if (bits >> (4 - rx)) & 1 != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                blend_px(
                                    rgba,
                                    w,
                                    h,
                                    cx + (rx as i32) * scale + sx,
                                    cy + (ry as i32) * scale + sy,
                                    [255, 255, 255, 255],
                                );
                            }
                        }
                    }
                }
            }
            cx += char_w;
        }
        out.push(json!({
            "face_id": c.lbl.face_id,
            "label": c.lbl.label,
            "source": c.lbl.source,
            "px": [c.px, c.py],
            "centroid": c.lbl.centroid,
            "normal": c.lbl.normal,
        }));
    }
    out
}

fn parse_frames(a: &Json, n: usize) -> Result<FrameSel, String> {
    let check =
        |i: usize| if i < n { Ok(i) } else { Err(format!("frame {i} out of range: the source has {n} frame(s)")) };
    match arg(a, "frames") {
        None => Ok(FrameSel::All),
        Some(Json::String(s)) => match s.to_ascii_lowercase().as_str() {
            "all" => Ok(FrameSel::All),
            "last" => Ok(FrameSel::Last),
            o => o
                .parse::<usize>()
                .map_err(|_| format!("bad 'frames' '{s}': use 'all', 'last', an index or {{first, last, step}}"))
                .and_then(check)
                .map(FrameSel::One),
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
        return Ok(CameraPath::Orbit {
            turns: f_arg(o, "turns")?.unwrap_or(1.0),
            elevation_deg: f_arg(o, "elevation_deg")?,
        });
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
        let k = o.get("frames").map_or(Ok(72), |v| {
            v.as_u64()
                .filter(|k| (2..=3600).contains(k))
                .ok_or_else(|| "'orbit.frames' must be an integer within 2 and 3600".to_string())
        })? as usize;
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
        return Err(format!(
            "{count} frames x {} spp = {cost} exceeds the limit {MAX_FRAME_SPP}: lower spp, or pick fewer frames (frames: {{first, last, step}})",
            req.spp
        ));
    }
    if count > 5000 {
        return Err(format!(
            "{count} frames is too many for one call (max 5000): use frames: {{first, last, step}} with a step"
        ));
    }
    let out = out_path(a, &p, "anim", if fmt == ImageFormat::Exr { "exr" } else { "png" })?;
    let hud: Option<crate::render::hud::HudConfig> = match arg(a, "hud") {
        None | Some(Json::Null) => None,
        Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| format!("bad 'hud': {e}"))?),
    };
    let mut audio_wav: Option<PathBuf> = None;
    if let Some(ai) = arg(a, "audio_impact")
        && !matches!(ai, Json::Null | Json::Bool(false))
        && let Some(res) = p.case_result.as_ref()
    {
        let cfg: crate::audio::ImpactSynthConfig = match ai {
            Json::Bool(true) => Default::default(),
            v => serde_json::from_value(v.clone()).map_err(|e| format!("bad 'audio_impact': {e}"))?,
        };
        let wav = out.with_extension("wav");
        crate::audio::synthesize_case_impact_wav(res, &wav, &cfg)?;
        audio_wav = Some(wav);
    }
    let job = ExportJob {
        frames: sel,
        request: req.clone(),
        format: fmt,
        aovs: Default::default(),
        camera_path,
        out,
        video,
        oidn: false,
    };
    let anim_opts = export::AnimationOptions { hud, audio_wav, ..Default::default() };
    let t0 = Instant::now();
    let stopped = Arc::new(AtomicBool::new(false));
    let flag = stopped.clone();
    let rep = export::run_export_with_options(
        &p.src,
        &job,
        &anim_opts,
        p.case_result.as_ref(),
        Some(cancel.clone()),
        &mut |_: &ExportProgress| {
            if cancel.load(Ordering::Relaxed) {
                flag.store(true, Ordering::Relaxed);
                return false;
            }
            if t0.elapsed().as_secs_f64() > max_seconds {
                flag.store(true, Ordering::Relaxed);
                return false;
            }
            true
        },
    )
    .map_err(|e| gpu_hint(req.preset, e))?;
    let mut warnings: Vec<String> = p.src.warnings.clone();
    warnings.extend(rep.warnings.iter().cloned());
    if stopped.load(Ordering::Relaxed) {
        warnings.push(if cancel.load(Ordering::Relaxed) {
            "cancelled: the files written so far are listed".into()
        } else {
            format!(
                "stopped after the {max_seconds:.0} s budget (max_seconds): {} of {count} frames written",
                rep.files.len()
            )
        });
    }
    let total = rep.files.len();
    let list = |f: &[PathBuf]| f.iter().map(|x| Json::String(x.display().to_string())).collect::<Vec<_>>();
    let files: Vec<Json> = if total <= 2 * LIST_EDGE {
        list(&rep.files)
    } else {
        list(&rep.files[..LIST_EDGE])
            .into_iter()
            .chain(std::iter::once(json!(format!("... {} more ...", total - 2 * LIST_EDGE))))
            .chain(list(&rep.files[total - LIST_EDGE..]))
            .collect()
    };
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
    let name = c
        .path
        .as_ref()
        .and_then(|p| p.file_stem())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| c.project.name.clone());
    let have = |r: &crate::run::CaseResult| r.frame_count() > 0 || r.cfd.is_some() || r.mag_3d.is_some();
    let model_dir = c.path.as_ref().and_then(|p| crate::render::export::model_dir(p));
    let mat_root = crate::subassembly::rooted(c.project).into_owned();
    let (src, from_results) = match case {
        Some(i) => match c.results.iter().find(|r| r.case == i) {
            Some(r) if have(r) => (StillSource::from_result(&name, r)?, true),
            Some(_) => return Err(format!("result of case {i} has no frames to draw")),
            None => {
                return Err(format!(
                    "no results for case {i}: run_study first, or leave 'case' out to export the initial state of the model"
                ));
            }
        },
        None => match c.results.iter().find(|r| have(r)) {
            Some(r) => (StillSource::from_result(&name, r)?, true),
            None => {
                let root = crate::subassembly::rooted(c.project).into_owned();
                let include_asm = b_arg(a, "include_assemblies")?.unwrap_or(root.components.is_empty());
                (StillSource::from_project_with_cad(&name, &root, include_asm), false)
            }
        },
    };
    let src = src.with_materials(&mat_root, model_dir.as_deref());
    if src.visuals.is_empty() && !src.has_cfd() {
        return Err(
            "nothing to export: the model has no 3D geometry (bodies, parts, geometries) and no CFD domain".into()
        );
    }
    let sel = parse_frames(a, src.frame_count())?;
    let n = frame_count(&sel, src.frame_count());
    if n > 5000 {
        return Err(format!(
            "{n} frames is too many for one file (max 5000): use frames: {{first, last, step}} with a step"
        ));
    }
    let opts = crate::usd_export::UsdOptions {
        fps: f_arg(a, "fps")?,
        appearances: crate::materials::component_appearances(c.project),
        texture_dir: c
            .path
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|d| !d.as_os_str().is_empty())
            .map(|d| d.to_path_buf()),
        confine_textures: !c.local_user,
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
