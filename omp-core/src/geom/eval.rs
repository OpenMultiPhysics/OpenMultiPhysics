//! Evaluates a parametric [`GeometryAsset`] for a parameter environment (`CaseSetup` case):
//! checks expressions, runs OpenCASCADE (`crate::chrono::cad`) when available for 3D B-rep
//! shapes, and provides pure-Rust 1D / 2D / 3D CSG, marching-tetrahedra surface extraction,
//! crease edge detection, and divergence-theorem mass/inertia fallback.

use super::{
    BoolOpOrMod, ExternalCadFormat, ExternalScriptSource, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeomSelector,
    GeometryAsset, ImportSource, MeshSpec, ParamEnv, ParamNum, PreviewMesh, Sha256, UnresolvedInterface, eval_v2,
    eval_v3, sha256_hex,
};
use crate::chrono::cad::{CadBoolOp, CadMassProps, CadShape};
use crate::chrono::cad_available;
use crate::expr::Severity;
use crate::fe::cache::KeyedOnce;
use crate::fe::geom::{
    Region, Solid, V3, add, cross, dist, dot, frame_z, mat_t_vec, mat_vec, matmul, norm, rot_matrix, scale, sub, unit,
};
use crate::fe::io::{is_cad, read_points, read_surface_patches, read_volume_mesh};
use crate::fe::patch::{MIN_PATCH_AREA_FRACTION, segment_triangles};
use crate::fe::select::DEFAULT_CREASE_ANGLE;
use crate::fe::{BoolOp as FeBoolOp, Feature as FeFeature, Shape as FeShape};
use crate::geom2d::{BoolOp as G2BoolOp, Feature as G2Feature, Geom2D, P, Seg, Shape as G2Shape, ring_area};
use crate::model::CaseSetup;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub type V2 = [f64; 2];

const MAX_CURVE_SAMPLES: usize = 100_000;
const MAX_GEOM_CACHE_BYTES: u64 = 256 * 1024 * 1024;

static ALLOW_CAD_SCRIPTS: AtomicBool = AtomicBool::new(false);

/// Explicitly enable or disable opt-in execution of [`ExternalScriptSource`] generators.
///
/// External CAD scripts are disabled by default; pass `--allow-cad-scripts` to `omp-cli`
/// or set `OMP_ALLOW_CAD_SCRIPTS=1` in the environment to opt in.
pub fn set_allow_cad_scripts(allow: bool) {
    ALLOW_CAD_SCRIPTS.store(allow, Ordering::Relaxed);
}

/// Returns `true` when external CAD script execution has been explicitly opted into via
/// [`set_allow_cad_scripts`] or `OMP_ALLOW_CAD_SCRIPTS=1|true|yes`.
pub fn cad_scripts_allowed() -> bool {
    if ALLOW_CAD_SCRIPTS.load(Ordering::Relaxed) {
        return true;
    }
    std::env::var("OMP_ALLOW_CAD_SCRIPTS")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Evaluates `src.params` against `env` and either runs the external script file on disk
/// (only when [`cad_scripts_allowed`] is `true`) or falls back cleanly to `cached_bytes_b64`.
///
/// Security invariants:
/// - Inline code strings from JSON are never executed (`script_path` must be an existing file).
/// - No shell (`sh -c` / `cmd /C`) is ever invoked; arguments are passed directly via `Command`.
pub fn resolve_external_script_source(
    src: &ExternalScriptSource,
    env: &ParamEnv,
) -> Result<(Vec<u8>, &'static str, Vec<String>), String> {
    let ext = match src.format {
        ExternalCadFormat::Step => "step",
        ExternalCadFormat::Usda => "usda",
    };

    let decode_cache = || -> Result<Option<Vec<u8>>, String> {
        let Some(ref b64) = src.cached_bytes_b64 else {
            return Ok(None);
        };
        let bytes = crate::model::base64_decode(b64).ok_or_else(|| {
            format!("invalid base64 payload in cached_bytes_b64 for external CAD script '{}'", src.script_path)
        })?;
        Ok(Some(bytes))
    };

    if !cad_scripts_allowed() {
        if let Some(bytes) = decode_cache()? {
            return Ok((
                bytes,
                ext,
                vec![format!(
                    "external CAD script '{}' skipped (disabled; pass --allow-cad-scripts or set OMP_ALLOW_CAD_SCRIPTS=1); using cached_bytes_b64",
                    src.script_path
                )],
            ));
        }
        return Err(format!(
            "external CAD script '{}' is disabled (pass --allow-cad-scripts or set OMP_ALLOW_CAD_SCRIPTS=1) and no cached_bytes_b64 fallback is present",
            src.script_path
        ));
    }

    let script_path = src.script_path.trim();
    if script_path.is_empty() || script_path.contains('\n') || script_path.contains('\r') {
        return Err("external CAD script_path must be a single-line file path on disk".into());
    }
    let path = Path::new(script_path);
    if !path.is_file() {
        if let Some(bytes) = decode_cache()? {
            return Ok((
                bytes,
                ext,
                vec![format!(
                    "external CAD script '{}' not found on disk; falling back to cached_bytes_b64",
                    script_path
                )],
            ));
        }
        return Err(format!("external CAD script '{}' does not exist on disk", script_path));
    }

    // Resolve parameter map expressions against active CaseSetup environment.
    let mut resolved_params: BTreeMap<String, String> = BTreeMap::new();
    for (k, raw_v) in &src.params {
        let pnum = ParamNum::from(raw_v.as_str());
        match pnum.eval(env) {
            Ok(v) if v.is_finite() => {
                resolved_params.insert(k.clone(), format!("{v:.15e}"));
            }
            _ => {
                resolved_params.insert(k.clone(), raw_v.clone());
            }
        }
    }

    let params_json =
        serde_json::to_string(&resolved_params).map_err(|e| format!("serialize external CAD script params: {e}"))?;
    let mut hasher = Sha256::new();
    hasher.update(script_path.as_bytes());
    hasher.update(ext.as_bytes());
    hasher.update(params_json.as_bytes());
    if let Ok(meta) = std::fs::metadata(path) {
        hasher.update(&meta.len().to_le_bytes());
        if let Ok(mod_t) = meta.modified()
            && let Ok(dur) = mod_t.duration_since(std::time::UNIX_EPOCH)
        {
            hasher.update(&dur.as_secs().to_le_bytes());
            hasher.update(&dur.subsec_nanos().to_le_bytes());
        }
    }
    let key = hasher.finish_hex();
    let out_path = geom_cache_dir()?.join(format!("ext_cad_{}.{}", &key[..24], ext));
    if out_path.is_file()
        && let Ok(bytes) = std::fs::read(&out_path)
        && !bytes.is_empty()
    {
        return Ok((bytes, ext, Vec::new()));
    }

    let out_str = out_path.to_string_lossy().to_string();
    let file_ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();

    let run_cmd = |program: &str, args: &[String]| -> Result<std::process::Output, String> {
        let mut cmd = std::process::Command::new(program);
        // a script may start omp tools itself: a multi-call mode of this process must not reach them
        cmd.env_remove("OMP_MULTICALL");
        cmd.args(args).env("OMP_CAD_OUT", &out_str).env("OMP_CAD_FORMAT", ext).env("OMP_CAD_PARAMS_JSON", &params_json);
        for (k, v) in &resolved_params {
            if k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                cmd.env(format!("OMP_CAD_PARAM_{k}"), v);
            }
        }
        cmd.output().map_err(|e| format!("failed to launch '{program}' for '{script_path}': {e}"))
    };

    let output_res = match file_ext.as_str() {
        "py" => {
            let py_args = vec![
                script_path.to_string(),
                "--out".to_string(),
                out_str.clone(),
                "--params-json".to_string(),
                params_json.clone(),
            ];
            run_cmd("python3", &py_args).or_else(|_| run_cmd("python", &py_args))
        }
        "scad" => {
            let mut scad_args = vec!["-o".to_string(), out_str.clone()];
            for (k, v) in &resolved_params {
                scad_args.push("-D".to_string());
                scad_args.push(format!("{k}={v}"));
            }
            scad_args.push(script_path.to_string());
            run_cmd("openscad", &scad_args)
        }
        _ => {
            let direct_args =
                vec!["--out".to_string(), out_str.clone(), "--params-json".to_string(), params_json.clone()];
            run_cmd(script_path, &direct_args)
        }
    };

    match output_res {
        Ok(out) if out.status.success() && out_path.is_file() => {
            let bytes = std::fs::read(&out_path)
                .map_err(|e| format!("read external CAD script output '{}': {e}", out_path.display()))?;
            if bytes.is_empty() {
                if let Some(cached) = decode_cache()? {
                    return Ok((
                        cached,
                        ext,
                        vec![format!(
                            "external CAD script '{script_path}' produced empty output; falling back to cached_bytes_b64"
                        )],
                    ));
                }
                return Err(format!("external CAD script '{script_path}' produced empty output file"));
            }
            Ok((bytes, ext, Vec::new()))
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let err_msg = format!(
                "external CAD script '{script_path}' failed (status {}){}",
                out.status,
                if stderr.is_empty() { String::new() } else { format!(": {stderr}") }
            );
            if let Some(cached) = decode_cache()? {
                return Ok((cached, ext, vec![format!("{err_msg}; falling back to cached_bytes_b64")]));
            }
            Err(err_msg)
        }
        Err(err_msg) => {
            if let Some(cached) = decode_cache()? {
                return Ok((cached, ext, vec![format!("{err_msg}; falling back to cached_bytes_b64")]));
            }
            Err(err_msg)
        }
    }
}

/// Single evaluated geometric primitive extracted without running full CSG / OCCT evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum EvaluatedPrimitive {
    Box { center: V3, size: V3, rot_deg: V3 },
    Sphere { center: V3, radius: f64 },
    Cylinder { a: V3, b: V3, radius: f64 },
    Ellipsoid { center: V3, semi: V3, rot_deg: V3 },
    Rect { center: V2, size: V2, angle_deg: f64 },
    Circle { center: V2, radius: f64 },
    PointsCsv { path: String },
}

/// Full evaluation bundle used by viewport preview (`PreviewMesh`) and mesh generation (`mesh.rs`).
#[derive(Default)]
pub struct EvalOutcome {
    pub preview: PreviewMesh,
    pub warnings: Vec<String>,
    pub used_occt: bool,
    pub brep_obj_path: Option<String>,
    pub brep_path: Option<String>,
    pub regions_2d: Vec<(u32, Region)>,
    pub regions_3d: Vec<(u32, Solid)>,
    pub curves_1d: Vec<Vec<[f64; 3]>>,
    pub curve_regions_1d: Vec<u32>,
    pub geom2d: Option<Geom2D>,
    pub imported_volume_mesh: Option<ImportSource>,
    pub imported_shell_mesh: Option<ImportSource>,
}

impl std::fmt::Debug for EvalOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvalOutcome")
            .field("used_occt", &self.used_occt)
            .field("n_regions_2d", &self.regions_2d.len())
            .field("n_regions_3d", &self.regions_3d.len())
            .field("n_curves_1d", &self.curves_1d.len())
            .field("brep_obj_path", &self.brep_obj_path)
            .field("brep_path", &self.brep_path)
            .field("warnings", &self.warnings)
            .finish()
    }
}

/// Builds a parameter environment map `(value, unit)` for `case` from [`CaseSetup`].
pub fn case_env(cs: &CaseSetup, case: usize) -> ParamEnv {
    let mut env = ParamEnv::new();
    for p in &cs.params {
        if let Some(&v) = p.values.get(case) {
            env.insert(p.name.clone(), (v, p.unit.clone()));
        }
    }
    env
}

pub fn empty_env() -> ParamEnv {
    ParamEnv::new()
}

// ------------------------------------------------------------------ expression validation

/// Lists every case-setup parameter identifier referenced anywhere inside `asset`
/// (including recursively referenced `ExtrudeTarget::Profile` assets when `all_assets` is given).
pub fn referenced_params_with_assets(asset: &GeometryAsset, all_assets: Option<&[GeometryAsset]>) -> Vec<String> {
    let mut out = Vec::new();
    let mut visited = HashSet::new();
    visited.insert(asset.id);
    collect_params_in_features(&asset.features, all_assets, &mut visited, &mut out);
    if let Some(ref ext) = asset.external_script {
        for raw_v in ext.params.values() {
            out.extend(ParamNum::from(raw_v.as_str()).param_names());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Lists every case-setup parameter identifier referenced directly inside `asset`.
pub fn referenced_params(asset: &GeometryAsset) -> Vec<String> {
    referenced_params_with_assets(asset, None)
}

fn collect_params_in_features(
    feats: &[GeomFeature],
    all_assets: Option<&[GeometryAsset]>,
    visited: &mut HashSet<u32>,
    out: &mut Vec<String>,
) {
    for f in feats {
        if !f.enabled {
            continue;
        }
        visit_op_params(&f.shape, &mut |p, _| out.extend(p.param_names()));
        match &f.shape {
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => match profile.as_ref() {
                ExtrudeTarget::Inline { features } => {
                    collect_params_in_features(features, all_assets, visited, out);
                }
                ExtrudeTarget::Profile { asset_id, .. } => {
                    if let Some(assets) = all_assets
                        && visited.insert(*asset_id)
                        && let Some(target_asset) = assets.iter().find(|a| a.id == *asset_id)
                    {
                        collect_params_in_features(&target_asset.features, all_assets, visited, out);
                    }
                }
            },
            _ => {}
        }
    }
}

/// Validates all parametric expressions in `asset` against `env` (for model validation).
pub fn eval_geom_expressions(asset: &GeometryAsset, env: &ParamEnv) -> Vec<String> {
    let mut msgs = Vec::new();
    check_features_exprs(&asset.name, &asset.features, env, &mut msgs);
    msgs
}

fn feature_ctx(f: &GeomFeature) -> String {
    if f.name.trim().is_empty() {
        format!("feature #{}", f.id)
    } else {
        format!("feature #{} ('{}')", f.id, f.name.trim())
    }
}

fn check_features_exprs(asset_name: &str, feats: &[GeomFeature], env: &ParamEnv, msgs: &mut Vec<String>) {
    for f in feats {
        if !f.enabled {
            continue;
        }
        let ctx = feature_ctx(f);
        visit_op_params(&f.shape, &mut |p, unit| {
            let chk = p.check(env, unit);
            if matches!(chk.severity(), Severity::Warning | Severity::Error) {
                msgs.push(format!("{asset_name} / {ctx}: {}", chk.message));
            }
            if let Some(w) = p.inverse_trig_deg_warning(unit) {
                msgs.push(format!("{asset_name} / {ctx}: {w}"));
            }
        });
        match &f.shape {
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                if let ExtrudeTarget::Inline { features } = profile.as_ref() {
                    check_features_exprs(asset_name, features, env, msgs);
                }
            }
            _ => {}
        }
    }
}

fn visit_v2<'a>(p: &'a [ParamNum; 2], u: &'static str, f: &mut impl FnMut(&'a ParamNum, &'static str)) {
    f(&p[0], u);
    f(&p[1], u);
}

fn visit_v3<'a>(p: &'a [ParamNum; 3], u: &'static str, f: &mut impl FnMut(&'a ParamNum, &'static str)) {
    f(&p[0], u);
    f(&p[1], u);
    f(&p[2], u);
}

fn visit_op_params<'a>(op: &'a GeomOp, f: &mut impl FnMut(&'a ParamNum, &'static str)) {
    match op {
        GeomOp::Line { a, b } => {
            visit_v3(a, "m", f);
            visit_v3(b, "m", f);
        }
        GeomOp::Arc { center, start, axis, angle_deg } => {
            visit_v3(center, "m", f);
            visit_v3(start, "m", f);
            visit_v3(axis, "", f);
            f(angle_deg, "deg");
        }
        GeomOp::Polyline { pts, .. } => {
            for p in pts {
                visit_v3(p, "m", f);
            }
        }
        GeomOp::Helix { center, axis, radius, pitch, turns } => {
            visit_v3(center, "m", f);
            visit_v3(axis, "", f);
            f(radius, "m");
            f(pitch, "m");
            f(turns, "");
        }
        GeomOp::Spline { ctrl, .. } => {
            for p in ctrl {
                visit_v3(p, "m", f);
            }
        }
        GeomOp::Rect { center, size, angle_deg } => {
            visit_v2(center, "m", f);
            visit_v2(size, "m", f);
            f(angle_deg, "deg");
        }
        GeomOp::Circle { center, radius } => {
            visit_v2(center, "m", f);
            f(radius, "m");
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            visit_v2(center, "m", f);
            visit_v2(semi, "m", f);
            f(angle_deg, "deg");
        }
        GeomOp::Polygon { pts } => {
            for p in pts {
                visit_v2(p, "m", f);
            }
        }
        GeomOp::RegularPolygon { center, radius, angle_deg, .. } => {
            visit_v2(center, "m", f);
            f(radius, "m");
            f(angle_deg, "deg");
        }
        GeomOp::AirfoilNaca { chord, origin, angle_deg, .. } => {
            f(chord, "m");
            visit_v2(origin, "m", f);
            f(angle_deg, "deg");
        }
        GeomOp::Sketch { start, .. } => visit_v2(start, "m", f),
        GeomOp::Box { center, size, rot_deg } => {
            visit_v3(center, "m", f);
            visit_v3(size, "m", f);
            visit_v3(rot_deg, "deg", f);
        }
        GeomOp::Sphere { center, radius } => {
            visit_v3(center, "m", f);
            f(radius, "m");
        }
        GeomOp::Cylinder { a, b, radius } => {
            visit_v3(a, "m", f);
            visit_v3(b, "m", f);
            f(radius, "m");
        }
        GeomOp::Cone { a, b, ra, rb } => {
            visit_v3(a, "m", f);
            visit_v3(b, "m", f);
            f(ra, "m");
            f(rb, "m");
        }
        GeomOp::Torus { center, axis, major, minor } => {
            visit_v3(center, "m", f);
            visit_v3(axis, "", f);
            f(major, "m");
            f(minor, "m");
        }
        GeomOp::Ellipsoid { center, semi } => {
            visit_v3(center, "m", f);
            visit_v3(semi, "m", f);
        }
        GeomOp::Gear {
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            shaft_angle_deg,
            face_width_m,
            profile_shift,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m,
            tip_relief_m,
            tip_relief_len_frac,
            tip_relief_exp,
            root_relief_m,
            profile_crowning_m,
            lead_crowning_m,
            end_relief_m,
            helix_slope_mod_m,
            tip_chamfer_m,
            edge_chamfer_m,
            bore_radius_m,
            rim_thickness_m,
            hub_radius_m,
            hub_length_m,
            web_thickness_m,
            lightening_hole_radius_m,
            center,
            rot_deg,
            phase_deg,
            ..
        } => {
            f(module_m, "m");
            f(pressure_angle_deg, "deg");
            f(helix_angle_deg, "deg");
            f(shaft_angle_deg, "deg");
            f(face_width_m, "m");
            f(profile_shift, "");
            f(ha_star, "");
            f(hf_star, "");
            f(rho_fp_star, "");
            f(backlash_m, "m");
            f(tip_relief_m, "m");
            f(tip_relief_len_frac, "");
            f(tip_relief_exp, "");
            f(root_relief_m, "m");
            f(profile_crowning_m, "m");
            f(lead_crowning_m, "m");
            f(end_relief_m, "m");
            f(helix_slope_mod_m, "m");
            f(tip_chamfer_m, "m");
            f(edge_chamfer_m, "m");
            f(bore_radius_m, "m");
            f(rim_thickness_m, "m");
            f(hub_radius_m, "m");
            f(hub_length_m, "m");
            f(web_thickness_m, "m");
            f(lightening_hole_radius_m, "m");
            visit_v3(center, "m", f);
            visit_v3(rot_deg, "deg", f);
            f(phase_deg, "deg");
        }
        GeomOp::GearRack {
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            face_width_m,
            backing_height_m,
            ha_star,
            hf_star,
            backlash_m,
            tip_relief_m,
            lead_crowning_m,
            edge_chamfer_m,
            center,
            rot_deg,
            ..
        } => {
            f(module_m, "m");
            f(pressure_angle_deg, "deg");
            f(helix_angle_deg, "deg");
            f(face_width_m, "m");
            f(backing_height_m, "m");
            f(ha_star, "");
            f(hf_star, "");
            f(backlash_m, "m");
            f(tip_relief_m, "m");
            f(lead_crowning_m, "m");
            f(edge_chamfer_m, "m");
            visit_v3(center, "m", f);
            visit_v3(rot_deg, "deg", f);
        }
        GeomOp::Extrude2D { origin, rot_deg, dir, .. } => {
            visit_v3(origin, "m", f);
            visit_v3(rot_deg, "deg", f);
            visit_v3(dir, "m", f);
        }
        GeomOp::Revolve2D { origin, rot_deg, axis_origin, axis_dir, angle_deg, .. } => {
            visit_v3(origin, "m", f);
            visit_v3(rot_deg, "deg", f);
            visit_v3(axis_origin, "m", f);
            visit_v3(axis_dir, "", f);
            f(angle_deg, "deg");
        }
        GeomOp::Transform { translate, rot_deg, scale: sc } => {
            visit_v3(translate, "m", f);
            visit_v3(rot_deg, "deg", f);
            f(sc, "");
        }
        GeomOp::Fillet { radius, .. } => f(radius, "m"),
        GeomOp::Chamfer { dist, .. } => f(dist, "m"),
        GeomOp::PointsCsv { .. }
        | GeomOp::ShellMeshImport { .. }
        | GeomOp::SurfaceImport { .. }
        | GeomOp::VolumeImport { .. }
        | GeomOp::CompoundPartition { .. }
        | GeomOp::Unknown => {}
    }
}

// ------------------------------------------------------------------ lowered op representation

/// Evaluated, unit-converted, range-validated [`GeomOp`] ready for 1D, 2D, 3D, OCCT, and FePart backends.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum EvaluatedOp {
    Line { a: V3, b: V3 },
    Arc { center: V3, start: V3, axis: V3, angle_deg: f64 },
    Polyline { pts: Vec<V3>, closed: bool },
    Helix { center: V3, axis: V3, radius: f64, pitch: f64, turns: f64 },
    Spline { ctrl: Vec<V3>, closed: bool, samples: usize },
    PointsCsv { src: ImportSource },

    Rect { center: V2, size: V2, angle_deg: f64 },
    Circle { center: V2, radius: f64 },
    Ellipse { center: V2, semi: V2, angle_deg: f64 },
    Polygon { pts: Vec<V2> },
    RegularPolygon { center: V2, radius: f64, sides: usize, angle_deg: f64 },
    AirfoilNaca { code: String, chord: f64, origin: V2, angle_deg: f64, n_pts: usize },
    Sketch { start: V2, segs: Vec<Seg>, closed: bool },
    ShellMeshImport { src: ImportSource },

    Box { center: V3, size: V3, rot_deg: V3 },
    Sphere { center: V3, radius: f64 },
    Cylinder { a: V3, b: V3, radius: f64 },
    Cone { a: V3, b: V3, ra: f64, rb: f64 },
    Torus { center: V3, axis: V3, major: f64, minor: f64 },
    Ellipsoid { center: V3, semi: V3 },
    Gear {
        gear_kind: String,
        tooth_form: String,
        teeth: u32,
        mate_teeth: u32,
        module_m: f64,
        pressure_angle_deg: f64,
        helix_angle_deg: f64,
        shaft_angle_deg: f64,
        face_width_m: f64,
        profile_shift: f64,
        ha_star: f64,
        hf_star: f64,
        rho_fp_star: f64,
        backlash_m: f64,
        tip_relief_m: f64,
        tip_relief_len_frac: f64,
        tip_relief_exp: f64,
        root_relief_m: f64,
        profile_crowning_m: f64,
        lead_crowning_m: f64,
        end_relief_m: f64,
        helix_slope_mod_m: f64,
        tip_chamfer_m: f64,
        edge_chamfer_m: f64,
        bore_radius_m: f64,
        rim_thickness_m: f64,
        hub_radius_m: f64,
        hub_length_m: f64,
        web_thickness_m: f64,
        lightening_holes: u32,
        lightening_hole_radius_m: f64,
        center: V3,
        rot_deg: V3,
        phase_deg: f64,
    },
    GearRack {
        n_teeth: u32,
        module_m: f64,
        pressure_angle_deg: f64,
        helix_angle_deg: f64,
        face_width_m: f64,
        backing_height_m: f64,
        ha_star: f64,
        hf_star: f64,
        backlash_m: f64,
        tip_relief_m: f64,
        lead_crowning_m: f64,
        edge_chamfer_m: f64,
        center: V3,
        rot_deg: V3,
    },
    Extrude2D { profile: ExtrudeTarget, origin: V3, rot_deg: V3, dir: V3 },
    Revolve2D { profile: ExtrudeTarget, origin: V3, rot_deg: V3, axis_origin: V3, axis_dir: V3, angle_deg: f64 },
    SurfaceImport { src: ImportSource },
    VolumeImport { src: ImportSource },

    Transform { translate: V3, rot_deg: V3, scale: f64 },
    Fillet { edge_ids: Vec<u32>, radius: f64 },
    Chamfer { edge_ids: Vec<u32>, dist: f64 },
    CompoundPartition { targets: Vec<u32> },
}

fn eval_deg(ctx: &str, p: &ParamNum, env: &ParamEnv, warnings: &mut Vec<String>) -> Result<f64, String> {
    if let Some(w) = p.inverse_trig_deg_warning("deg") {
        warnings.push(format!("{ctx}: {w}"));
    }
    p.eval_unit(env, "deg")
}

fn eval_deg_v3(ctx: &str, p: &[ParamNum; 3], env: &ParamEnv, warnings: &mut Vec<String>) -> Result<V3, String> {
    Ok([
        eval_deg(ctx, &p[0], env, warnings)?,
        eval_deg(ctx, &p[1], env, warnings)?,
        eval_deg(ctx, &p[2], env, warnings)?,
    ])
}

fn check_pos(ctx: &str, label: &str, v: f64) -> Result<(), String> {
    if !(v.is_finite() && v > 0.0) {
        return Err(format!("{ctx}: {label} must be positive (got {v})"));
    }
    Ok(())
}

fn check_non_neg(ctx: &str, label: &str, v: f64) -> Result<(), String> {
    if !(v.is_finite() && v >= 0.0) {
        return Err(format!("{ctx}: {label} must be non-negative (got {v})"));
    }
    Ok(())
}

fn check_nonzero_vec(ctx: &str, label: &str, v: V3) -> Result<(), String> {
    if !v.iter().all(|x| x.is_finite()) || norm(v) <= 1e-12 {
        return Err(format!("{ctx}: {label} vector has zero length"));
    }
    Ok(())
}

pub(crate) fn lower_geom_op(
    ctx: &str,
    op: &GeomOp,
    env: &ParamEnv,
    warnings: &mut Vec<String>,
) -> Result<EvaluatedOp, String> {
    match op {
        GeomOp::Line { a, b } => Ok(EvaluatedOp::Line { a: eval_v3(a, env, "m")?, b: eval_v3(b, env, "m")? }),
        GeomOp::Arc { center, start, axis, angle_deg } => {
            let c = eval_v3(center, env, "m")?;
            let s = eval_v3(start, env, "m")?;
            let ax = eval_v3(axis, env, "")?;
            let ang = eval_deg(ctx, angle_deg, env, warnings)?;
            check_nonzero_vec(ctx, "Arc axis", ax)?;
            if dist(c, s) <= 1e-12 {
                return Err(format!("{ctx}: Arc start point coincides with center"));
            }
            let n = (ang.abs() / 2.0).ceil();
            if !n.is_finite() || n > MAX_CURVE_SAMPLES as f64 {
                return Err(format!("{ctx}: Arc angle {ang} deg exceeds sample limit ({MAX_CURVE_SAMPLES})"));
            }
            Ok(EvaluatedOp::Arc { center: c, start: s, axis: ax, angle_deg: ang })
        }
        GeomOp::Polyline { pts, closed } => {
            let out: Vec<V3> = pts.iter().map(|p| eval_v3(p, env, "m")).collect::<Result<_, _>>()?;
            if out.len() < 2 {
                return Err(format!("{ctx}: polyline requires at least 2 points"));
            }
            Ok(EvaluatedOp::Polyline { pts: out, closed: *closed })
        }
        GeomOp::Helix { center, axis, radius, pitch, turns } => {
            let c = eval_v3(center, env, "m")?;
            let ax = eval_v3(axis, env, "")?;
            let r = radius.eval_unit(env, "m")?;
            let p = pitch.eval_unit(env, "m")?;
            let t = turns.eval(env)?;
            check_nonzero_vec(ctx, "Helix axis", ax)?;
            check_pos(ctx, "Helix radius", r)?;
            if !p.is_finite() || !t.is_finite() {
                return Err(format!("{ctx}: Helix pitch/turns must be finite"));
            }
            let n = (t.abs() * 72.0).ceil();
            if !n.is_finite() || n > MAX_CURVE_SAMPLES as f64 {
                return Err(format!("{ctx}: Helix turns {t} exceeds sample limit ({MAX_CURVE_SAMPLES})"));
            }
            Ok(EvaluatedOp::Helix { center: c, axis: ax, radius: r, pitch: p, turns: t })
        }
        GeomOp::Spline { ctrl, closed, samples } => {
            let c: Vec<V3> = ctrl.iter().map(|p| eval_v3(p, env, "m")).collect::<Result<_, _>>()?;
            if c.len() < 2 {
                return Err(format!("{ctx}: spline requires at least 2 control points"));
            }
            if *samples > MAX_CURVE_SAMPLES {
                return Err(format!("{ctx}: spline samples ({samples}) exceeds limit ({MAX_CURVE_SAMPLES})"));
            }
            Ok(EvaluatedOp::Spline { ctrl: c, closed: *closed, samples: *samples })
        }
        GeomOp::PointsCsv { src } => {
            check_pos(ctx, "import scale", src.scale)?;
            Ok(EvaluatedOp::PointsCsv { src: src.clone() })
        }
        GeomOp::Rect { center, size, angle_deg } => {
            let c = eval_v2(center, env, "m")?;
            let s = eval_v2(size, env, "m")?;
            let a = eval_deg(ctx, angle_deg, env, warnings)?;
            check_pos(ctx, "Rect width", s[0])?;
            check_pos(ctx, "Rect height", s[1])?;
            Ok(EvaluatedOp::Rect { center: c, size: s, angle_deg: a })
        }
        GeomOp::Circle { center, radius } => {
            let c = eval_v2(center, env, "m")?;
            let r = radius.eval_unit(env, "m")?;
            check_pos(ctx, "Circle radius", r)?;
            Ok(EvaluatedOp::Circle { center: c, radius: r })
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            let c = eval_v2(center, env, "m")?;
            let s = eval_v2(semi, env, "m")?;
            let a = eval_deg(ctx, angle_deg, env, warnings)?;
            check_pos(ctx, "Ellipse semi-axis x", s[0])?;
            check_pos(ctx, "Ellipse semi-axis y", s[1])?;
            Ok(EvaluatedOp::Ellipse { center: c, semi: s, angle_deg: a })
        }
        GeomOp::Polygon { pts } => {
            let p: Vec<V2> = pts.iter().map(|q| eval_v2(q, env, "m")).collect::<Result<_, _>>()?;
            if p.len() < 3 {
                return Err(format!("{ctx}: Polygon requires at least 3 points"));
            }
            Ok(EvaluatedOp::Polygon { pts: p })
        }
        GeomOp::RegularPolygon { center, radius, sides, angle_deg } => {
            let c = eval_v2(center, env, "m")?;
            let r = radius.eval_unit(env, "m")?;
            let a = eval_deg(ctx, angle_deg, env, warnings)?;
            check_pos(ctx, "RegularPolygon radius", r)?;
            if *sides < 3 || *sides > MAX_CURVE_SAMPLES {
                return Err(format!("{ctx}: RegularPolygon sides ({sides}) must be in 3..={MAX_CURVE_SAMPLES}"));
            }
            Ok(EvaluatedOp::RegularPolygon { center: c, radius: r, sides: *sides, angle_deg: a })
        }
        GeomOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => {
            let ch = chord.eval_unit(env, "m")?;
            let org = eval_v2(origin, env, "m")?;
            let ang = eval_deg(ctx, angle_deg, env, warnings)?;
            check_pos(ctx, "Airfoil chord", ch)?;
            if *n_pts > MAX_CURVE_SAMPLES {
                return Err(format!("{ctx}: Airfoil n_pts ({n_pts}) exceeds limit ({MAX_CURVE_SAMPLES})"));
            }
            Ok(EvaluatedOp::AirfoilNaca {
                code: code.clone(),
                chord: ch,
                origin: org,
                angle_deg: ang,
                n_pts: (*n_pts).max(16),
            })
        }
        GeomOp::Sketch { start, segs, closed } => {
            Ok(EvaluatedOp::Sketch { start: eval_v2(start, env, "m")?, segs: segs.clone(), closed: *closed })
        }
        GeomOp::ShellMeshImport { src } => {
            check_pos(ctx, "import scale", src.scale)?;
            Ok(EvaluatedOp::ShellMeshImport { src: src.clone() })
        }
        GeomOp::Box { center, size, rot_deg } => {
            let c = eval_v3(center, env, "m")?;
            let s = eval_v3(size, env, "m")?;
            let r = eval_deg_v3(ctx, rot_deg, env, warnings)?;
            check_pos(ctx, "Box size x", s[0])?;
            check_pos(ctx, "Box size y", s[1])?;
            check_pos(ctx, "Box size z", s[2])?;
            Ok(EvaluatedOp::Box { center: c, size: s, rot_deg: r })
        }
        GeomOp::Sphere { center, radius } => {
            let c = eval_v3(center, env, "m")?;
            let r = radius.eval_unit(env, "m")?;
            check_pos(ctx, "Sphere radius", r)?;
            Ok(EvaluatedOp::Sphere { center: c, radius: r })
        }
        GeomOp::Cylinder { a, b, radius } => {
            let pa = eval_v3(a, env, "m")?;
            let pb = eval_v3(b, env, "m")?;
            let r = radius.eval_unit(env, "m")?;
            check_pos(ctx, "Cylinder radius", r)?;
            if dist(pa, pb) <= 1e-12 {
                return Err(format!("{ctx}: Cylinder axis endpoints coincide"));
            }
            Ok(EvaluatedOp::Cylinder { a: pa, b: pb, radius: r })
        }
        GeomOp::Cone { a, b, ra, rb } => {
            let pa = eval_v3(a, env, "m")?;
            let pb = eval_v3(b, env, "m")?;
            let r0 = ra.eval_unit(env, "m")?;
            let r1 = rb.eval_unit(env, "m")?;
            check_non_neg(ctx, "Cone radius a", r0)?;
            check_non_neg(ctx, "Cone radius b", r1)?;
            if r0 <= 0.0 && r1 <= 0.0 {
                return Err(format!("{ctx}: Cone must have at least one positive radius"));
            }
            if dist(pa, pb) <= 1e-12 {
                return Err(format!("{ctx}: Cone axis endpoints coincide"));
            }
            Ok(EvaluatedOp::Cone { a: pa, b: pb, ra: r0, rb: r1 })
        }
        GeomOp::Torus { center, axis, major, minor } => {
            let c = eval_v3(center, env, "m")?;
            let ax = eval_v3(axis, env, "")?;
            let maj = major.eval_unit(env, "m")?;
            let min = minor.eval_unit(env, "m")?;
            check_nonzero_vec(ctx, "Torus axis", ax)?;
            check_pos(ctx, "Torus major radius", maj)?;
            check_pos(ctx, "Torus minor radius", min)?;
            Ok(EvaluatedOp::Torus { center: c, axis: ax, major: maj, minor: min })
        }
        GeomOp::Ellipsoid { center, semi } => {
            let c = eval_v3(center, env, "m")?;
            let s = eval_v3(semi, env, "m")?;
            check_pos(ctx, "Ellipsoid semi-axis x", s[0])?;
            check_pos(ctx, "Ellipsoid semi-axis y", s[1])?;
            check_pos(ctx, "Ellipsoid semi-axis z", s[2])?;
            Ok(EvaluatedOp::Ellipsoid { center: c, semi: s })
        }
        GeomOp::Gear {
            gear_kind,
            tooth_form,
            teeth,
            mate_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            shaft_angle_deg,
            face_width_m,
            profile_shift,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m,
            tip_relief_m,
            tip_relief_len_frac,
            tip_relief_exp,
            root_relief_m,
            profile_crowning_m,
            lead_crowning_m,
            end_relief_m,
            helix_slope_mod_m,
            tip_chamfer_m,
            edge_chamfer_m,
            bore_radius_m,
            rim_thickness_m,
            hub_radius_m,
            hub_length_m,
            web_thickness_m,
            lightening_holes,
            lightening_hole_radius_m,
            center,
            rot_deg,
            phase_deg,
        } => {
            let gear_kind_canon = match gear_kind.trim().to_ascii_lowercase().as_str() {
                "external" => "External",
                "internal" => "Internal",
                "bevel" => "Bevel",
                _ => {
                    return Err(format!(
                        "{ctx}: Gear gear_kind must be 'External', 'Internal', or 'Bevel' (got '{gear_kind}')"
                    ));
                }
            };
            let tooth_form_canon = match tooth_form.trim().to_ascii_lowercase().as_str() {
                "spur" | "straight" => "Spur",
                "helical" | "spiral" => "Helical",
                "herringbone" | "double_helical" | "double-helical" => "Herringbone",
                _ => {
                    return Err(format!(
                        "{ctx}: Gear tooth_form must be 'Spur', 'Helical', or 'Herringbone' (got '{tooth_form}')"
                    ));
                }
            };
            let m = module_m.eval_unit(env, "m")?;
            let pa = eval_deg(ctx, pressure_angle_deg, env, warnings)?;
            let ha_ang = eval_deg(ctx, helix_angle_deg, env, warnings)?;
            let sa = eval_deg(ctx, shaft_angle_deg, env, warnings)?;
            let fw = face_width_m.eval_unit(env, "m")?;
            let ps = profile_shift.eval(env)?;
            let has = ha_star.eval(env)?;
            let hfs = hf_star.eval(env)?;
            let rfp = rho_fp_star.eval(env)?;
            let bl = backlash_m.eval_unit(env, "m")?;
            let tr = tip_relief_m.eval_unit(env, "m")?;
            let tr_frac = tip_relief_len_frac.eval(env)?;
            let tr_exp = tip_relief_exp.eval(env)?;
            let rr = root_relief_m.eval_unit(env, "m")?;
            let pc = profile_crowning_m.eval_unit(env, "m")?;
            let lc = lead_crowning_m.eval_unit(env, "m")?;
            let er = end_relief_m.eval_unit(env, "m")?;
            let hsm = helix_slope_mod_m.eval_unit(env, "m")?;
            let tc = tip_chamfer_m.eval_unit(env, "m")?;
            let ec = edge_chamfer_m.eval_unit(env, "m")?;
            let br = bore_radius_m.eval_unit(env, "m")?;
            let rt = rim_thickness_m.eval_unit(env, "m")?;
            let hr = hub_radius_m.eval_unit(env, "m")?;
            let hl = hub_length_m.eval_unit(env, "m")?;
            let wt = web_thickness_m.eval_unit(env, "m")?;
            let lhr = lightening_hole_radius_m.eval_unit(env, "m")?;
            let c = eval_v3(center, env, "m")?;
            let r = eval_deg_v3(ctx, rot_deg, env, warnings)?;
            let ph = eval_deg(ctx, phase_deg, env, warnings)?;

            check_pos(ctx, "Gear module_m", m)?;
            check_pos(ctx, "Gear face_width_m", fw)?;
            check_pos(ctx, "Gear ha_star", has)?;
            check_pos(ctx, "Gear hf_star", hfs)?;
            check_non_neg(ctx, "Gear rho_fp_star", rfp)?;
            check_non_neg(ctx, "Gear backlash_m", bl)?;
            check_non_neg(ctx, "Gear tip_relief_m", tr)?;
            check_non_neg(ctx, "Gear tip_relief_len_frac", tr_frac)?;
            check_non_neg(ctx, "Gear tip_relief_exp", tr_exp)?;
            check_non_neg(ctx, "Gear root_relief_m", rr)?;
            check_non_neg(ctx, "Gear profile_crowning_m", pc)?;
            check_non_neg(ctx, "Gear lead_crowning_m", lc)?;
            check_non_neg(ctx, "Gear end_relief_m", er)?;
            check_non_neg(ctx, "Gear tip_chamfer_m", tc)?;
            check_non_neg(ctx, "Gear edge_chamfer_m", ec)?;
            check_non_neg(ctx, "Gear bore_radius_m", br)?;
            check_non_neg(ctx, "Gear rim_thickness_m", rt)?;
            check_non_neg(ctx, "Gear hub_radius_m", hr)?;
            check_non_neg(ctx, "Gear hub_length_m", hl)?;
            check_non_neg(ctx, "Gear web_thickness_m", wt)?;
            check_non_neg(ctx, "Gear lightening_hole_radius_m", lhr)?;

            Ok(EvaluatedOp::Gear {
                gear_kind: gear_kind_canon.to_string(),
                tooth_form: tooth_form_canon.to_string(),
                teeth: *teeth,
                mate_teeth: *mate_teeth,
                module_m: m,
                pressure_angle_deg: pa,
                helix_angle_deg: ha_ang,
                shaft_angle_deg: sa,
                face_width_m: fw,
                profile_shift: ps,
                ha_star: has,
                hf_star: hfs,
                rho_fp_star: rfp,
                backlash_m: bl,
                tip_relief_m: tr,
                tip_relief_len_frac: tr_frac,
                tip_relief_exp: tr_exp,
                root_relief_m: rr,
                profile_crowning_m: pc,
                lead_crowning_m: lc,
                end_relief_m: er,
                helix_slope_mod_m: hsm,
                tip_chamfer_m: tc,
                edge_chamfer_m: ec,
                bore_radius_m: br,
                rim_thickness_m: rt,
                hub_radius_m: hr,
                hub_length_m: hl,
                web_thickness_m: wt,
                lightening_holes: *lightening_holes,
                lightening_hole_radius_m: lhr,
                center: c,
                rot_deg: r,
                phase_deg: ph,
            })
        }
        GeomOp::GearRack {
            n_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            face_width_m,
            backing_height_m,
            ha_star,
            hf_star,
            backlash_m,
            tip_relief_m,
            lead_crowning_m,
            edge_chamfer_m,
            center,
            rot_deg,
        } => {
            if *n_teeth == 0 {
                return Err(format!("{ctx}: GearRack n_teeth must be >= 1"));
            }
            let m = module_m.eval_unit(env, "m")?;
            let pa = eval_deg(ctx, pressure_angle_deg, env, warnings)?;
            let ha_ang = eval_deg(ctx, helix_angle_deg, env, warnings)?;
            let fw = face_width_m.eval_unit(env, "m")?;
            let bh = backing_height_m.eval_unit(env, "m")?;
            let has = ha_star.eval(env)?;
            let hfs = hf_star.eval(env)?;
            let bl = backlash_m.eval_unit(env, "m")?;
            let tr = tip_relief_m.eval_unit(env, "m")?;
            let lc = lead_crowning_m.eval_unit(env, "m")?;
            let ec = edge_chamfer_m.eval_unit(env, "m")?;
            let c = eval_v3(center, env, "m")?;
            let r = eval_deg_v3(ctx, rot_deg, env, warnings)?;

            check_pos(ctx, "GearRack module_m", m)?;
            check_pos(ctx, "GearRack face_width_m", fw)?;
            check_pos(ctx, "GearRack backing_height_m", bh)?;
            check_pos(ctx, "GearRack ha_star", has)?;
            check_pos(ctx, "GearRack hf_star", hfs)?;
            check_non_neg(ctx, "GearRack backlash_m", bl)?;
            check_non_neg(ctx, "GearRack tip_relief_m", tr)?;
            check_non_neg(ctx, "GearRack lead_crowning_m", lc)?;
            check_non_neg(ctx, "GearRack edge_chamfer_m", ec)?;

            Ok(EvaluatedOp::GearRack {
                n_teeth: *n_teeth,
                module_m: m,
                pressure_angle_deg: pa,
                helix_angle_deg: ha_ang,
                face_width_m: fw,
                backing_height_m: bh,
                ha_star: has,
                hf_star: hfs,
                backlash_m: bl,
                tip_relief_m: tr,
                lead_crowning_m: lc,
                edge_chamfer_m: ec,
                center: c,
                rot_deg: r,
            })
        }
        GeomOp::Extrude2D { profile, origin, rot_deg, dir } => {
            let o = eval_v3(origin, env, "m")?;
            let r = eval_deg_v3(ctx, rot_deg, env, warnings)?;
            let d = eval_v3(dir, env, "m")?;
            check_nonzero_vec(ctx, "Extrude2D direction", d)?;
            Ok(EvaluatedOp::Extrude2D { profile: (**profile).clone(), origin: o, rot_deg: r, dir: d })
        }
        GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
            let o = eval_v3(origin, env, "m")?;
            let r = eval_deg_v3(ctx, rot_deg, env, warnings)?;
            let ao = eval_v3(axis_origin, env, "m")?;
            let ad = eval_v3(axis_dir, env, "")?;
            let ang = eval_deg(ctx, angle_deg, env, warnings)?;
            check_nonzero_vec(ctx, "Revolve2D axis", ad)?;
            if !ang.is_finite() || ang.abs() <= 1e-9 {
                return Err(format!("{ctx}: Revolve2D angle must be non-zero"));
            }
            Ok(EvaluatedOp::Revolve2D {
                profile: (**profile).clone(),
                origin: o,
                rot_deg: r,
                axis_origin: ao,
                axis_dir: ad,
                angle_deg: ang,
            })
        }
        GeomOp::SurfaceImport { src } => {
            check_pos(ctx, "import scale", src.scale)?;
            Ok(EvaluatedOp::SurfaceImport { src: src.clone() })
        }
        GeomOp::VolumeImport { src } => {
            check_pos(ctx, "import scale", src.scale)?;
            Ok(EvaluatedOp::VolumeImport { src: src.clone() })
        }
        GeomOp::Transform { translate, rot_deg, scale: sc } => {
            let tr = eval_v3(translate, env, "m")?;
            let rt = eval_deg_v3(ctx, rot_deg, env, warnings)?;
            let s = sc.eval(env)?;
            check_pos(ctx, "Transform scale", s)?;
            Ok(EvaluatedOp::Transform { translate: tr, rot_deg: rt, scale: s })
        }
        GeomOp::Fillet { edge_ids, radius } => {
            let r = radius.eval_unit(env, "m")?;
            check_pos(ctx, "Fillet radius", r)?;
            Ok(EvaluatedOp::Fillet { edge_ids: edge_ids.clone(), radius: r })
        }
        GeomOp::Chamfer { edge_ids, dist } => {
            let d = dist.eval_unit(env, "m")?;
            check_pos(ctx, "Chamfer distance", d)?;
            Ok(EvaluatedOp::Chamfer { edge_ids: edge_ids.clone(), dist: d })
        }
        GeomOp::CompoundPartition { targets } => Ok(EvaluatedOp::CompoundPartition { targets: targets.clone() }),
        GeomOp::Unknown => {
            Err(format!("{ctx}: unknown geometry operation (file may have been saved by a newer version)"))
        }
    }
}

// ------------------------------------------------------------------ cache key & public evaluation API

fn eval_outcome_cache() -> &'static KeyedOnce<Arc<EvalOutcome>> {
    static CACHE: OnceLock<KeyedOnce<Arc<EvalOutcome>>> = OnceLock::new();
    CACHE.get_or_init(|| KeyedOnce::new(64))
}

fn preview_cache() -> &'static KeyedOnce<Arc<PreviewMesh>> {
    static CACHE: OnceLock<KeyedOnce<Arc<PreviewMesh>>> = OnceLock::new();
    CACHE.get_or_init(|| KeyedOnce::new(64))
}

fn collect_import_file_stamps(
    feats: &[GeomFeature],
    all_assets: Option<&[GeometryAsset]>,
    visited: &mut HashSet<u32>,
    out: &mut Vec<(String, u64, u64, u32)>,
) {
    let stamp = |src: &ImportSource, out: &mut Vec<(String, u64, u64, u32)>| {
        if src.embedded_b64.is_none() && !src.path.is_empty() {
            let (len, secs, nanos) = match std::fs::metadata(&src.path) {
                Ok(m) => {
                    let (s, ns) = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| (d.as_secs(), d.subsec_nanos()))
                        .unwrap_or((0, 0));
                    (m.len(), s, ns)
                }
                Err(_) => (u64::MAX, 0, 0),
            };
            out.push((src.path.clone(), len, secs, nanos));
        }
    };
    for f in feats {
        if !f.enabled {
            continue;
        }
        match &f.shape {
            GeomOp::PointsCsv { src }
            | GeomOp::ShellMeshImport { src }
            | GeomOp::SurfaceImport { src }
            | GeomOp::VolumeImport { src } => stamp(src, out),
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => match profile.as_ref() {
                ExtrudeTarget::Inline { features } => {
                    collect_import_file_stamps(features, all_assets, visited, out);
                }
                ExtrudeTarget::Profile { asset_id, .. } => {
                    if let Some(assets) = all_assets
                        && visited.insert(*asset_id)
                        && let Some(target) = assets.iter().find(|a| a.id == *asset_id)
                    {
                        collect_import_file_stamps(&target.features, all_assets, visited, out);
                    }
                }
            },
            _ => {}
        }
    }
}

fn collect_profile_assets<'a>(
    feats: &'a [GeomFeature],
    all_assets: Option<&'a [GeometryAsset]>,
    visited: &mut HashSet<u32>,
    out: &mut Vec<(u32, &'a GeometryAsset)>,
) {
    let Some(assets) = all_assets else { return };
    for f in feats {
        if !f.enabled {
            continue;
        }
        match &f.shape {
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => match profile.as_ref() {
                ExtrudeTarget::Inline { features } => {
                    collect_profile_assets(features, all_assets, visited, out);
                }
                ExtrudeTarget::Profile { asset_id, .. } => {
                    if visited.insert(*asset_id)
                        && let Some(target) = assets.iter().find(|a| a.id == *asset_id)
                    {
                        out.push((*asset_id, target));
                        collect_profile_assets(&target.features, all_assets, visited, out);
                    }
                }
            },
            _ => {}
        }
    }
}

/// Computes a deterministic SHA-256 fingerprint of all inputs affecting evaluation (or meshing when
/// `mesh_spec` is provided).
pub(crate) fn asset_eval_fingerprint(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    mesh_spec: Option<&MeshSpec>,
) -> Result<String, String> {
    let params = referenced_params_with_assets(asset, all_assets);
    let mut resolved = Vec::with_capacity(params.len());
    for p in params {
        resolved.push((p.clone(), env.get(&p).cloned()));
    }

    let mut visited_profiles = HashSet::new();
    visited_profiles.insert(asset.id);
    let mut prof_assets = Vec::new();
    collect_profile_assets(&asset.features, all_assets, &mut visited_profiles, &mut prof_assets);
    let prof_payload: Vec<_> =
        prof_assets.into_iter().map(|(id, a)| (id, a.dim, a.plane, &a.features, &a.regions)).collect();

    let mut visited_stamps = HashSet::new();
    visited_stamps.insert(asset.id);
    let mut file_stamps = Vec::new();
    collect_import_file_stamps(&asset.features, all_assets, &mut visited_stamps, &mut file_stamps);

    let ext_script_stamp = asset.external_script.as_ref().map(|es| {
        let mtime = std::fs::metadata(&es.script_path).ok().and_then(|m| {
            let (s, ns) = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| (d.as_secs(), d.subsec_nanos()))
                .unwrap_or((0, 0));
            Some((m.len(), s, ns))
        });
        (es, cad_scripts_allowed(), mtime)
    });

    let payload = serde_json::to_string(&(
        asset.dim,
        asset.plane,
        &asset.features,
        &asset.regions,
        &asset.persistent_face_names,
        mesh_spec,
        &resolved,
        &prof_payload,
        &file_stamps,
        &ext_script_stamp,
    ))
    .map_err(|e| format!("failed to serialize geometry cache key: {e}"))?;
    Ok(sha256_hex(payload.as_bytes()))
}

pub fn eval_preview(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<PreviewMesh, String> {
    let key = asset_eval_fingerprint(asset, env, all_assets, asset.mesh_spec.as_ref())?;
    if let Some(outcome) = eval_outcome_cache().peek(&key) {
        return Ok(outcome.preview.clone());
    }
    let arc = preview_cache()
        .try_get(&key, || eval_asset_mode(asset, env, all_assets, false).map(|o| Arc::new(o.preview)))?;
    Ok((*arc).clone())
}

pub fn eval_asset_cached(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<Arc<EvalOutcome>, String> {
    let key = asset_eval_fingerprint(asset, env, all_assets, asset.mesh_spec.as_ref())?;
    let arc = eval_outcome_cache().try_get(&key, || eval_asset_mode(asset, env, all_assets, true).map(Arc::new))?;
    if let Some(ref obj_path) = arc.brep_obj_path
        && !std::path::Path::new(obj_path).exists()
    {
        if !arc.preview.tris.is_empty() {
            let regenerated = write_cached_obj(&arc.preview.verts, &arc.preview.tris, &arc.preview.face_ids)?;
            if regenerated == *obj_path {
                return Ok(arc);
            }
        }
        eval_outcome_cache().remove(&key);
        return eval_outcome_cache().try_get(&key, || eval_asset_mode(asset, env, all_assets, true).map(Arc::new));
    }
    Ok(arc)
}

pub fn eval_asset(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<EvalOutcome, String> {
    eval_asset_mode(asset, env, all_assets, true)
}

fn eval_asset_mode(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    need_solids: bool,
) -> Result<EvalOutcome, String> {
    if let Some(ref ext_src) = asset.external_script {
        let (bytes, ext, mut ext_warnings) = resolve_external_script_source(ext_src, env)?;
        let mut synth = asset.clone();
        synth.external_script = None;
        match ext_src.format {
            ExternalCadFormat::Step => {
                let hint = format!("external_script.{ext}");
                let step_src = ImportSource::from_embedded(hint, &bytes);
                let step_path = materialize_import_file(&step_src)?;
                let import_src = if cad_available() {
                    step_src
                } else {
                    // Fallback through SolidCraft STEP reader when OCCT is not available.
                    let asm = crate::geom::solidcraft_bridge::import_step_to_assembly(&step_path, &asset.name, None)?;
                    let first_part = asm.parts.first().ok_or_else(|| {
                        format!("external STEP script '{}' produced no solid bodies", ext_src.script_path)
                    })?;
                    let solid = omp_cad::evaluate_part_solid(first_part)?;
                    let ga = crate::geom::cad_bridge::solid_to_geometry_asset(first_part, &solid, None);
                    match ga.features.into_iter().next().map(|f| f.shape) {
                        Some(GeomOp::SurfaceImport { src }) => src,
                        _ => step_src,
                    }
                };
                let fid = synth.alloc_feature_id();
                synth.features.insert(
                    0,
                    GeomFeature {
                        id: fid,
                        name: "external_script".into(),
                        enabled: true,
                        op: BoolOpOrMod::Union,
                        region: None,
                        shape: GeomOp::SurfaceImport { src: import_src },
                    },
                );
                let mut outcome = match synth.dim {
                    GeomDim::D1 => eval_1d(&synth, env)?,
                    GeomDim::D2 => eval_2d(&synth, env)?,
                    GeomDim::D3 => eval_3d(&synth, env, all_assets, need_solids)?,
                };
                outcome.warnings.append(&mut ext_warnings);
                return Ok(outcome);
            }
            ExternalCadFormat::Usda => {
                let usda_text = std::str::from_utf8(&bytes).map_err(|e| {
                    format!("external USDA script '{}' output is not valid UTF-8: {e}", ext_src.script_path)
                })?;
                let usd_proj = crate::usd_import::import_usd_physics_str(usda_text)?;
                let mut usd_asset = usd_proj.geometries.into_iter().next().ok_or_else(|| {
                    format!("external USDA script '{}' produced no geometry assets", ext_src.script_path)
                })?;
                usd_asset.external_script = None;
                // Preserve any user-authored modifiers/regions/interfaces on the host asset.
                if !asset.features.is_empty() {
                    usd_asset.features.extend(asset.features.clone());
                }
                let mut outcome = match usd_asset.dim {
                    GeomDim::D1 => eval_1d(&usd_asset, env)?,
                    GeomDim::D2 => eval_2d(&usd_asset, env)?,
                    GeomDim::D3 => eval_3d(&usd_asset, env, all_assets, need_solids)?,
                };
                outcome.warnings.append(&mut ext_warnings);
                return Ok(outcome);
            }
        }
    }
    let mut outcome = match asset.dim {
        GeomDim::D1 => eval_1d(asset, env)?,
        GeomDim::D2 => eval_2d(asset, env)?,
        GeomDim::D3 => eval_3d(asset, env, all_assets, need_solids)?,
    };
    if outcome.preview.face_names.is_empty() && !asset.persistent_face_names.is_empty() {
        outcome.preview.face_names = asset.persistent_face_names.clone();
    }
    Ok(outcome)
}

/// Resolves a [`GeomSelector::FaceName`] strictly by exact match in `mesh.face_names`.
///
/// Returns every `face_id` where `mesh.face_names[face_id] == face_name` (and, when `mesh.tris` is
/// non-empty, where at least one triangle carries that `face_id`). Never falls back by spatial
/// proximity or index.
pub fn resolve_face_name_ids(mesh: &PreviewMesh, face_name: &str) -> Vec<u32> {
    if face_name.is_empty() || mesh.face_names.is_empty() {
        return Vec::new();
    }
    let present_ids: Option<HashSet<u32>> = if !mesh.tris.is_empty() && mesh.face_ids.len() == mesh.tris.len() {
        Some(mesh.face_ids.iter().copied().collect())
    } else {
        None
    };
    mesh.face_names
        .iter()
        .enumerate()
        .filter_map(|(idx, n)| {
            let fid = idx as u32;
            if n == face_name && present_ids.as_ref().is_none_or(|set| set.contains(&fid)) {
                Some(fid)
            } else {
                None
            }
        })
        .collect()
}

/// Inspects every [`GeomSelector::FaceName`] selector on `asset` against `mesh` and returns an
/// [`UnresolvedInterface`] entry for each persistent face name that resolves to zero faces.
///
/// When a missing selector carries a `hint_point`, computes `suggested_face_id` and
/// `suggested_face_name` from the face whose area-weighted centroid is nearest `hint_point`.
/// Suggestions are advisory hints for explicit user repair in UI only and are never auto-applied.
pub fn check_unresolved_interfaces(asset: &GeometryAsset, mesh: &PreviewMesh) -> Vec<UnresolvedInterface> {
    let mut unresolved = Vec::new();
    let mut face_centroids: Option<BTreeMap<u32, V3>> = None;

    for iface in &asset.interfaces {
        for sel in &iface.selectors {
            let GeomSelector::FaceName { name, hint_point, .. } = sel else {
                continue;
            };
            if !resolve_face_name_ids(mesh, name).is_empty() {
                continue;
            }
            let (suggested_face_id, suggested_face_name) = if let Some(hp) = hint_point {
                let centroids = face_centroids.get_or_insert_with(|| compute_face_centroids(mesh));
                let best = centroids
                    .iter()
                    .map(|(&fid, &c)| (fid, dist(c, *hp)))
                    .filter(|(_, d)| d.is_finite())
                    .min_by(|(fa, da), (fb, db)| da.total_cmp(db).then_with(|| fa.cmp(fb)));
                match best {
                    Some((fid, _)) => {
                        let fname = mesh.face_names.get(fid as usize).filter(|s| !s.is_empty()).cloned();
                        (Some(fid), fname)
                    }
                    None => (None, None),
                }
            } else {
                (None, None)
            };
            unresolved.push(UnresolvedInterface {
                interface_name: iface.name.clone(),
                missing_face_name: name.clone(),
                suggested_face_id,
                suggested_face_name,
            });
        }
    }
    unresolved
}

fn compute_face_centroids(mesh: &PreviewMesh) -> BTreeMap<u32, V3> {
    let mut accum: BTreeMap<u32, (V3, f64, V3, usize)> = BTreeMap::new();
    if mesh.tris.is_empty() || mesh.face_ids.len() != mesh.tris.len() {
        return BTreeMap::new();
    }
    for (tri, &fid) in mesh.tris.iter().zip(mesh.face_ids.iter()) {
        let (Some(&a), Some(&b), Some(&c)) = (
            mesh.verts.get(tri[0] as usize),
            mesh.verts.get(tri[1] as usize),
            mesh.verts.get(tri[2] as usize),
        ) else {
            continue;
        };
        let tc = scale(add(add(a, b), c), 1.0 / 3.0);
        let area = 0.5 * norm(cross(sub(b, a), sub(c, a)));
        let entry = accum.entry(fid).or_insert(([0.0; 3], 0.0, [0.0; 3], 0));
        if area.is_finite() && area > 0.0 {
            entry.0 = add(entry.0, scale(tc, area));
            entry.1 += area;
        }
        entry.2 = add(entry.2, tc);
        entry.3 += 1;
    }
    accum
        .into_iter()
        .filter_map(|(fid, (wsum, area, psum, cnt))| {
            if area > 1e-24 {
                Some((fid, scale(wsum, 1.0 / area)))
            } else if cnt > 0 {
                Some((fid, scale(psum, 1.0 / cnt as f64)))
            } else {
                None
            }
        })
        .collect()
}

impl GeometryAsset {
    /// Fast path extracting a single primitive (with optional trailing `Transform`s) without running
    /// CSG / OCCT tessellation. Returns `Ok(None)` for multi-shape / complex assets.
    pub fn single_primitive(&self, env: &ParamEnv) -> Result<Option<EvaluatedPrimitive>, String> {
        let enabled: Vec<&GeomFeature> = self.features.iter().filter(|f| f.enabled).collect();
        if enabled.is_empty() {
            return Ok(None);
        }
        let mut warnings = Vec::new();
        let first_ctx = feature_ctx(enabled[0]);
        let first = lower_geom_op(&first_ctx, &enabled[0].shape, env, &mut warnings)?;
        let mut prim = match first {
            EvaluatedOp::Box { center, size, rot_deg } => EvaluatedPrimitive::Box { center, size, rot_deg },
            EvaluatedOp::Sphere { center, radius } => EvaluatedPrimitive::Sphere { center, radius },
            EvaluatedOp::Cylinder { a, b, radius } => EvaluatedPrimitive::Cylinder { a, b, radius },
            EvaluatedOp::Ellipsoid { center, semi } => {
                EvaluatedPrimitive::Ellipsoid { center, semi, rot_deg: [0.0; 3] }
            }
            EvaluatedOp::Rect { center, size, angle_deg } => EvaluatedPrimitive::Rect { center, size, angle_deg },
            EvaluatedOp::Circle { center, radius } => EvaluatedPrimitive::Circle { center, radius },
            EvaluatedOp::PointsCsv { src } => {
                if enabled.len() > 1 || (src.scale - 1.0).abs() > 1e-12 || norm(src.offset) > 1e-12 {
                    return Ok(None);
                }
                let path = materialize_import_file(&src)?;
                return Ok(Some(EvaluatedPrimitive::PointsCsv { path }));
            }
            _ => return Ok(None),
        };
        for feat in enabled.iter().skip(1) {
            let ctx = feature_ctx(feat);
            let EvaluatedOp::Transform { translate, rot_deg, scale: sc } =
                lower_geom_op(&ctx, &feat.shape, env, &mut warnings)?
            else {
                return Ok(None);
            };
            let rm = rot_matrix(rot_deg);
            let xform_pt = |p: V3| add(mat_vec(rm, scale(p, sc)), translate);
            match &mut prim {
                EvaluatedPrimitive::Box { center, size, rot_deg: r } => {
                    *center = xform_pt(*center);
                    *size = scale(*size, sc);
                    *r = euler_from_matrix(matmul(rm, rot_matrix(*r)));
                }
                EvaluatedPrimitive::Sphere { center, radius } => {
                    *center = xform_pt(*center);
                    *radius *= sc;
                }
                EvaluatedPrimitive::Cylinder { a, b, radius } => {
                    *a = xform_pt(*a);
                    *b = xform_pt(*b);
                    *radius *= sc;
                }
                EvaluatedPrimitive::Ellipsoid { center, semi, rot_deg: r } => {
                    *center = xform_pt(*center);
                    *semi = scale(*semi, sc);
                    *r = euler_from_matrix(matmul(rm, rot_matrix(*r)));
                }
                EvaluatedPrimitive::Rect { center, size, angle_deg } => {
                    let (s, c) = rot_deg[2].to_radians().sin_cos();
                    let sp = [center[0] * sc, center[1] * sc];
                    *center = [sp[0] * c - sp[1] * s + translate[0], sp[0] * s + sp[1] * c + translate[1]];
                    *size = [size[0] * sc, size[1] * sc];
                    *angle_deg += rot_deg[2];
                }
                EvaluatedPrimitive::Circle { center, radius } => {
                    let (s, c) = rot_deg[2].to_radians().sin_cos();
                    let sp = [center[0] * sc, center[1] * sc];
                    *center = [sp[0] * c - sp[1] * s + translate[0], sp[0] * s + sp[1] * c + translate[1]];
                    *radius *= sc;
                }
                EvaluatedPrimitive::PointsCsv { .. } => return Ok(None),
            }
        }
        Ok(Some(prim))
    }
}

// ------------------------------------------------------------------ 1D curve evaluation

fn sample_arc_3d(center: V3, start: V3, axis: V3, angle_deg: f64) -> Result<Vec<V3>, String> {
    if norm(axis) <= 1e-12 {
        return Err("Arc axis vector has zero length".into());
    }
    let ax = unit(axis);
    let r0 = sub(start, center);
    if norm(r0) <= 1e-12 {
        return Err("Arc start point coincides with center".into());
    }
    let raw_n = (angle_deg.abs() / 2.0).ceil();
    if !raw_n.is_finite() || raw_n > MAX_CURVE_SAMPLES as f64 {
        return Err(format!("Arc angle {angle_deg} deg exceeds sample limit ({MAX_CURVE_SAMPLES})"));
    }
    let n = (raw_n as usize).max(8);
    Ok((0..=n)
        .map(|i| {
            let th = angle_deg.to_radians() * i as f64 / n as f64;
            let (s, c) = th.sin_cos();
            let v = add(add(scale(r0, c), scale(cross(ax, r0), s)), scale(ax, dot(ax, r0) * (1.0 - c)));
            add(center, v)
        })
        .collect())
}

fn sample_helix_3d(center: V3, axis: V3, radius: f64, pitch: f64, turns: f64) -> Result<Vec<V3>, String> {
    if norm(axis) <= 1e-12 {
        return Err("Helix axis vector has zero length".into());
    }
    if !(radius.is_finite() && radius > 0.0) {
        return Err("Helix radius must be positive".into());
    }
    let raw_n = (turns.abs() * 72.0).ceil();
    if !raw_n.is_finite() || raw_n > MAX_CURVE_SAMPLES as f64 {
        return Err(format!("Helix turns {turns} exceeds sample limit ({MAX_CURVE_SAMPLES})"));
    }
    let fr = frame_z(axis);
    let n = (raw_n as usize).max(8);
    Ok((0..=n)
        .map(|i| {
            let u = i as f64 / n as f64;
            let th = 2.0 * std::f64::consts::PI * turns * u;
            let local = [radius * th.cos(), radius * th.sin(), pitch * turns * u];
            add(center, mat_t_vec(fr, local))
        })
        .collect())
}

fn sample_catmull_rom_3d(ctrl: &[V3], closed: bool, samples: usize) -> Result<Vec<V3>, String> {
    if ctrl.len() < 2 {
        return Err("spline requires at least 2 control points".into());
    }
    if samples > MAX_CURVE_SAMPLES {
        return Err(format!("spline samples ({samples}) exceeds limit ({MAX_CURVE_SAMPLES})"));
    }
    let samples = samples.max(8);
    if ctrl.len() == 2 && !closed {
        return Ok((0..=samples)
            .map(|i| {
                let t = i as f64 / samples as f64;
                add(ctrl[0], scale(sub(ctrl[1], ctrl[0]), t))
            })
            .collect());
    }
    let mut out = Vec::new();
    let n = ctrl.len();
    let segs = if closed { n } else { n - 1 };
    let per_seg = (samples / segs).max(4);
    let get = |idx: isize| -> V3 {
        if closed { ctrl[(idx.rem_euclid(n as isize)) as usize] } else { ctrl[idx.clamp(0, (n - 1) as isize) as usize] }
    };
    for s in 0..segs {
        let p0 = get(s as isize - 1);
        let p1 = get(s as isize);
        let p2 = get(s as isize + 1);
        let p3 = get(s as isize + 2);
        let steps = if !closed && s + 1 == segs { per_seg + 1 } else { per_seg };
        for k in 0..steps {
            let t = k as f64 / per_seg as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let mut pt = [0.0; 3];
            for ax in 0..3 {
                pt[ax] = 0.5
                    * ((2.0 * p1[ax])
                        + (-p0[ax] + p2[ax]) * t
                        + (2.0 * p0[ax] - 5.0 * p1[ax] + 4.0 * p2[ax] - p3[ax]) * t2
                        + (-p0[ax] + 3.0 * p1[ax] - 3.0 * p2[ax] + p3[ax]) * t3);
            }
            out.push(pt);
        }
    }
    if closed && !out.is_empty() {
        out.push(out[0]);
    }
    Ok(out)
}

fn read_points_source(src: &ImportSource) -> Result<Vec<V3>, String> {
    let path = materialize_import_file(src)?;
    if path.is_empty() {
        return Err("choose a points file (CSV x, y, z)".into());
    }
    let pts = read_points(&path)?;
    Ok(pts.into_iter().map(|p| add(scale(p, src.scale), src.offset)).collect())
}

fn transform_points(pts: &mut [V3], translate: V3, rot_deg: V3, sc: f64) {
    let r = rot_matrix(rot_deg);
    for p in pts.iter_mut() {
        *p = add(mat_vec(r, scale(*p, sc)), translate);
    }
}

fn eval_1d(asset: &GeometryAsset, env: &ParamEnv) -> Result<EvalOutcome, String> {
    let mut curves = Vec::new();
    let mut curve_regs = Vec::new();
    let mut warnings = Vec::new();
    for feat in &asset.features {
        if !feat.enabled {
            continue;
        }
        let ctx = feature_ctx(feat);
        let reg_id = asset.region_index(feat.region.as_deref()).unwrap_or(0);
        match lower_geom_op(&ctx, &feat.shape, env, &mut warnings)? {
            EvaluatedOp::Line { a, b } => {
                curves.push(vec![a, b]);
                curve_regs.push(reg_id);
            }
            EvaluatedOp::Arc { center, start, axis, angle_deg } => {
                curves.push(sample_arc_3d(center, start, axis, angle_deg)?);
                curve_regs.push(reg_id);
            }
            EvaluatedOp::Polyline { mut pts, closed } => {
                if closed && dist(*pts.first().unwrap(), *pts.last().unwrap()) > 1e-12 {
                    pts.push(pts[0]);
                }
                curves.push(pts);
                curve_regs.push(reg_id);
            }
            EvaluatedOp::Helix { center, axis, radius, pitch, turns } => {
                curves.push(sample_helix_3d(center, axis, radius, pitch, turns)?);
                curve_regs.push(reg_id);
            }
            EvaluatedOp::Spline { ctrl, closed, samples } => {
                curves.push(sample_catmull_rom_3d(&ctrl, closed, samples)?);
                curve_regs.push(reg_id);
            }
            EvaluatedOp::PointsCsv { src } => {
                curves.push(read_points_source(&src)?);
                curve_regs.push(reg_id);
            }
            EvaluatedOp::Transform { translate, rot_deg, scale: s } => {
                for c in &mut curves {
                    transform_points(c, translate, rot_deg, s);
                }
            }
            _ => return Err(format!("{ctx}: unsupported feature operation inside a 1D GeometryAsset")),
        }
    }

    let mut edge_pts = Vec::new();
    let mut edge_segs = Vec::new();
    let mut edge_ids = Vec::new();
    let mut vertices = Vec::new();
    let mut open_profiles = BTreeMap::new();
    for (ci, pts) in curves.iter().enumerate() {
        let base = edge_pts.len() as u32;
        edge_pts.extend_from_slice(pts);
        for k in 0..pts.len().saturating_sub(1) {
            edge_segs.push([base + k as u32, base + k as u32 + 1]);
            edge_ids.push(ci as u32);
        }
        if let Some(&first) = pts.first() {
            vertices.push(first);
        }
        if let Some(&last) = pts.last() {
            vertices.push(last);
        }
        open_profiles.insert(format!("curve_{ci}"), pts.to_vec());
    }
    let preview = PreviewMesh { edge_pts, edge_segs, edge_ids, vertices, open_profiles, ..Default::default() };
    Ok(EvalOutcome { preview, warnings, curves_1d: curves, curve_regions_1d: curve_regs, ..Default::default() })
}

// ------------------------------------------------------------------ 2D profile & shell evaluation

fn sample_ellipse_pts(center: P, semi: P, angle_deg: f64, n: usize) -> Vec<P> {
    let (s, c) = angle_deg.to_radians().sin_cos();
    (0..n)
        .map(|i| {
            let th = 2.0 * std::f64::consts::PI * (i as f64 / n as f64);
            let lx = semi[0] * th.cos();
            let ly = semi[1] * th.sin();
            [center[0] + c * lx - s * ly, center[1] + s * lx + c * ly]
        })
        .collect()
}

fn orient_2d_pt(p: P, origin: P, angle_deg: f64) -> P {
    let (s, c) = angle_deg.to_radians().sin_cos();
    [origin[0] + c * p[0] - s * p[1], origin[1] + s * p[0] + c * p[1]]
}

fn transform_g2_shape(shape: &mut G2Shape, tr: [f64; 2], rot_deg: f64, sc: f64) {
    let xform = |p: P| -> P {
        let (s, c) = rot_deg.to_radians().sin_cos();
        let sp = [p[0] * sc, p[1] * sc];
        [sp[0] * c - sp[1] * s + tr[0], sp[0] * s + sp[1] * c + tr[1]]
    };
    match shape {
        G2Shape::Rect { center, size, angle_deg } => {
            *center = xform(*center);
            *size = [size[0] * sc, size[1] * sc];
            *angle_deg += rot_deg;
        }
        G2Shape::Circle { center, radius } => {
            *center = xform(*center);
            *radius *= sc;
        }
        G2Shape::Polygon { pts } | G2Shape::Polyline { pts, .. } | G2Shape::TriMesh { pts, .. } => {
            for p in pts.iter_mut() {
                *p = xform(*p);
            }
        }
        G2Shape::RegularPolygon { center, radius, angle_deg, .. } => {
            *center = xform(*center);
            *radius *= sc;
            *angle_deg += rot_deg;
        }
        G2Shape::Sketch { start, segs, .. } => {
            *start = xform(*start);
            for seg in segs.iter_mut() {
                match seg {
                    crate::geom2d::Seg::Line { to } => *to = xform(*to),
                    crate::geom2d::Seg::Arc { mid, to } => {
                        *mid = xform(*mid);
                        *to = xform(*to);
                    }
                    crate::geom2d::Seg::Quad { c, to } => {
                        *c = xform(*c);
                        *to = xform(*to);
                    }
                    crate::geom2d::Seg::Cubic { c1, c2, to } => {
                        *c1 = xform(*c1);
                        *c2 = xform(*c2);
                        *to = xform(*to);
                    }
                    crate::geom2d::Seg::Spline { through } => {
                        for p in through.iter_mut() {
                            *p = xform(*p);
                        }
                    }
                }
            }
        }
    }
}

type Eval2dResult = (Geom2D, Vec<(u32, Region)>, Option<ImportSource>, Vec<String>);
type ExtrudeTargetMesh = (Vec<Vec<P>>, Vec<P>, Vec<[u32; 3]>);
type IndexedSurface = (Vec<V3>, Vec<[u32; 3]>, Vec<u32>);

#[derive(Clone, Copy)]
struct RevolveSpec {
    origin: V3,
    rot_deg: V3,
    axis_origin: V3,
    axis_dir: V3,
    angle_deg: f64,
}

fn sketch_auto_tol(start: P, segs: &[Seg]) -> f64 {
    let mut lo = start;
    let mut hi = start;
    let mut visit = |p: P| {
        lo[0] = lo[0].min(p[0]);
        lo[1] = lo[1].min(p[1]);
        hi[0] = hi[0].max(p[0]);
        hi[1] = hi[1].max(p[1]);
    };
    for s in segs {
        match s {
            Seg::Line { to } => visit(*to),
            Seg::Arc { mid, to } => {
                visit(*mid);
                visit(*to);
            }
            Seg::Quad { c, to } => {
                visit(*c);
                visit(*to);
            }
            Seg::Cubic { c1, c2, to } => {
                visit(*c1);
                visit(*c2);
                visit(*to);
            }
            Seg::Spline { through } => {
                for &p in through {
                    visit(p);
                }
            }
        }
    }
    let diag = (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
    (diag * 1e-4).clamp(1e-9, 1e-3)
}

/// Evaluates a sequence of 2D [`GeomFeature`]s into a [`Geom2D`] (preserving named open profiles),
/// per-region `Vec<(u32, Region)>` in ascending region ID order, optional `ShellMeshImport`, and
/// evaluation warnings.
pub(crate) fn eval_2d_features(asset: &GeometryAsset, env: &ParamEnv) -> Result<Eval2dResult, String> {
    let mut g2_feats: Vec<G2Feature> = Vec::new();
    let mut reg_map: BTreeMap<u32, Vec<FeFeature>> = BTreeMap::new();
    let mut shell_import: Option<ImportSource> = None;
    let mut warnings: Vec<String> = Vec::new();

    for feat in &asset.features {
        if !feat.enabled {
            continue;
        }
        let ctx = feature_ctx(feat);
        let reg_id = asset.region_index(feat.region.as_deref()).unwrap_or(0);
        let lowered = lower_geom_op(&ctx, &feat.shape, env, &mut warnings)?;

        let is_first_closed = match &lowered {
            EvaluatedOp::Rect { .. }
            | EvaluatedOp::Circle { .. }
            | EvaluatedOp::Ellipse { .. }
            | EvaluatedOp::Polygon { .. }
            | EvaluatedOp::RegularPolygon { .. }
            | EvaluatedOp::AirfoilNaca { .. } => reg_map.get(&reg_id).is_none_or(Vec::is_empty),
            EvaluatedOp::Sketch { closed, .. } | EvaluatedOp::Polyline { closed, .. } => {
                *closed && reg_map.get(&reg_id).is_none_or(Vec::is_empty)
            }
            _ => false,
        };
        let eff_op = if is_first_closed && matches!(feat.op, BoolOpOrMod::Subtract | BoolOpOrMod::Intersect) {
            warnings.push(format!("{ctx}: first feature in region starts with {}; treating as Union", feat.op.name()));
            BoolOpOrMod::Union
        } else {
            feat.op
        };
        let gop = match eff_op {
            BoolOpOrMod::Union | BoolOpOrMod::Partition | BoolOpOrMod::Modify => G2BoolOp::Add,
            BoolOpOrMod::Subtract => G2BoolOp::Subtract,
            BoolOpOrMod::Intersect => G2BoolOp::Intersect,
        };
        let fe_op = match eff_op {
            BoolOpOrMod::Subtract => FeBoolOp::Subtract,
            BoolOpOrMod::Intersect => FeBoolOp::Intersect,
            _ => FeBoolOp::Union,
        };

        match lowered {
            EvaluatedOp::Rect { center, size, angle_deg } => {
                g2_feats.push(G2Feature {
                    name: feat.name.clone(),
                    enabled: true,
                    op: gop,
                    shape: G2Shape::Rect { center, size, angle_deg },
                });
                reg_map
                    .entry(reg_id)
                    .or_default()
                    .push(FeFeature { op: fe_op, shape: FeShape::Rect { center, size, angle: angle_deg } });
            }
            EvaluatedOp::Circle { center, radius } => {
                g2_feats.push(G2Feature {
                    name: feat.name.clone(),
                    enabled: true,
                    op: gop,
                    shape: G2Shape::Circle { center, radius },
                });
                reg_map
                    .entry(reg_id)
                    .or_default()
                    .push(FeFeature { op: fe_op, shape: FeShape::Circle { center, r: radius } });
            }
            EvaluatedOp::Ellipse { center, semi, angle_deg } => {
                let poly = sample_ellipse_pts(center, semi, angle_deg, 64);
                g2_feats.push(G2Feature {
                    name: feat.name.clone(),
                    enabled: true,
                    op: gop,
                    shape: G2Shape::Polygon { pts: poly },
                });
                reg_map
                    .entry(reg_id)
                    .or_default()
                    .push(FeFeature { op: fe_op, shape: FeShape::Ellipse { center, semi, angle: angle_deg } });
            }
            EvaluatedOp::Polygon { pts } => {
                g2_feats.push(G2Feature {
                    name: feat.name.clone(),
                    enabled: true,
                    op: gop,
                    shape: G2Shape::Polygon { pts: pts.clone() },
                });
                reg_map.entry(reg_id).or_default().push(FeFeature { op: fe_op, shape: FeShape::Polygon { pts } });
            }
            EvaluatedOp::RegularPolygon { center, radius, sides, angle_deg } => {
                let g2s = G2Shape::RegularPolygon { center, radius, sides, angle_deg };
                let sampled = g2s.sample(radius * 1e-3);
                let poly = sampled.into_iter().next().map(|(pts, _)| pts).unwrap_or_default();
                g2_feats.push(G2Feature { name: feat.name.clone(), enabled: true, op: gop, shape: g2s });
                reg_map.entry(reg_id).or_default().push(FeFeature { op: fe_op, shape: FeShape::Polygon { pts: poly } });
            }
            EvaluatedOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => {
                let pts_raw = super::naca4(&code, chord, n_pts)?;
                let pts: Vec<P> = pts_raw.into_iter().map(|p| orient_2d_pt(p, origin, angle_deg)).collect();
                g2_feats.push(G2Feature {
                    name: feat.name.clone(),
                    enabled: true,
                    op: gop,
                    shape: G2Shape::Polygon { pts: pts.clone() },
                });
                reg_map.entry(reg_id).or_default().push(FeFeature { op: fe_op, shape: FeShape::Polygon { pts } });
            }
            EvaluatedOp::Sketch { start, segs, closed } => {
                let tol = sketch_auto_tol(start, &segs);
                let g2s = G2Shape::Sketch { start, segs, closed };
                let sampled = g2s.sample(tol);
                g2_feats.push(G2Feature { name: feat.name.clone(), enabled: true, op: gop, shape: g2s });
                if closed
                    && let Some((pts, _)) = sampled.into_iter().next()
                    && pts.len() >= 3
                {
                    reg_map.entry(reg_id).or_default().push(FeFeature { op: fe_op, shape: FeShape::Polygon { pts } });
                }
            }
            EvaluatedOp::Polyline { pts, closed } => {
                if pts.iter().any(|q| q[2].abs() > 1e-9) {
                    warnings.push(format!("{ctx}: 2D Polyline ignores non-zero z coordinate(s)"));
                }
                let p2: Vec<P> = pts.iter().map(|q| [q[0], q[1]]).collect();
                g2_feats.push(G2Feature {
                    name: feat.name.clone(),
                    enabled: true,
                    op: gop,
                    shape: G2Shape::Polyline { pts: p2.clone(), closed },
                });
                if closed && p2.len() >= 3 {
                    reg_map
                        .entry(reg_id)
                        .or_default()
                        .push(FeFeature { op: fe_op, shape: FeShape::Polygon { pts: p2 } });
                }
            }
            EvaluatedOp::ShellMeshImport { src } => {
                shell_import = Some(src);
            }
            EvaluatedOp::Transform { translate, rot_deg, scale: s } => {
                let tr = [translate[0], translate[1]];
                let rz = rot_deg[2];
                for gf in &mut g2_feats {
                    transform_g2_shape(&mut gf.shape, tr, rz, s);
                }
                for feats in reg_map.values_mut() {
                    apply_transform_2d_fe_features(feats, tr, rz, s);
                }
            }
            _ => return Err(format!("{ctx}: unsupported feature operation inside a 2D GeometryAsset")),
        }
    }

    let g2 = Geom2D { features: g2_feats };
    let mut regions_2d = Vec::new();
    for (rid, feats) in reg_map {
        if feats.is_empty() {
            continue;
        }
        regions_2d.push((rid, Region::new(&feats)?));
    }
    Ok((g2, regions_2d, shell_import, warnings))
}

pub(crate) fn apply_transform_2d_fe_features(feats: &mut [FeFeature], tr: P, rot_deg: f64, sc: f64) {
    let xform = |p: P| orient_2d_pt([p[0] * sc, p[1] * sc], tr, rot_deg);
    for f in feats.iter_mut() {
        match &mut f.shape {
            FeShape::Rect { center, size, angle } => {
                *center = xform(*center);
                *size = [size[0] * sc, size[1] * sc];
                *angle += rot_deg;
            }
            FeShape::Circle { center, r } => {
                *center = xform(*center);
                *r *= sc;
            }
            FeShape::Ellipse { center, semi, angle } => {
                *center = xform(*center);
                *semi = [semi[0] * sc, semi[1] * sc];
                *angle += rot_deg;
            }
            FeShape::Polygon { pts } => {
                for p in pts.iter_mut() {
                    *p = xform(*p);
                }
            }
            _ => {}
        }
    }
}

fn eval_2d(asset: &GeometryAsset, env: &ParamEnv) -> Result<EvalOutcome, String> {
    let (g2, regions_2d, shell_import, warnings) = eval_2d_features(asset, env)?;
    let mut preview = PreviewMesh::default();
    if let Some(ref src) = shell_import
        && (!src.path.is_empty() || src.embedded_b64.is_some())
    {
        let path = materialize_import_file(src)?;
        let (v, t) = crate::fe::io::read_surface(&path)?;
        preview.verts = v.into_iter().map(|p| add(scale(p, src.scale), src.offset)).collect();
        preview.tris = t;
        preview.face_ids = vec![0; preview.tris.len()];
        preview.props.area = tri_surface_area(&preview.verts, &preview.tris);
        return Ok(EvalOutcome {
            preview,
            warnings,
            regions_2d,
            geom2d: Some(g2),
            imported_shell_mesh: Some(src.clone()),
            ..Default::default()
        });
    }

    // Collect open profiles in world 3D coordinates
    let tol = g2.auto_tol();
    for feat in &g2.features {
        if !feat.enabled || !feat.shape.is_open() {
            continue;
        }
        let sampled = feat.shape.sample(tol);
        if let Some((pts2, _)) = sampled.into_iter().next() {
            let pts3: Vec<V3> = pts2.into_iter().map(|p| asset.plane.to_world(p)).collect();
            preview.open_profiles.insert(feat.name.clone(), pts3.clone());
            let base = preview.edge_pts.len() as u32;
            preview.edge_pts.extend_from_slice(&pts3);
            for k in 0..pts3.len().saturating_sub(1) {
                preview.edge_segs.push([base + k as u32, base + k as u32 + 1]);
                preview.edge_ids.push(preview.open_profiles.len() as u32);
            }
        }
    }

    // Triangulate closed 2D region for preview & area/centroid
    let (lo, hi) = g2.bounds();
    let diag = (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
    let h = asset.mesh_spec.as_ref().map(|m| m.size).filter(|&s| s > 0.0).unwrap_or_else(|| (diag / 16.0).max(1e-6));
    let (pts2, tris2) = g2.triangulate(h);
    let verts3: Vec<V3> = pts2.iter().map(|&p| asset.plane.to_world(p)).collect();
    let tris_u32: Vec<[u32; 3]> = tris2.iter().map(|t| [t[0] as u32, t[1] as u32, t[2] as u32]).collect();
    let area = tri_surface_area(&verts3, &tris_u32);
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    if area > 0.0 {
        for t in &tris_u32 {
            let (a, b, c) = (verts3[t[0] as usize], verts3[t[1] as usize], verts3[t[2] as usize]);
            let ta = 0.5 * norm(cross(sub(b, a), sub(c, a)));
            cx += ta * (a[0] + b[0] + c[0]) / 3.0;
            cy += ta * (a[1] + b[1] + c[1]) / 3.0;
            cz += ta * (a[2] + b[2] + c[2]) / 3.0;
        }
        cx /= area;
        cy /= area;
        cz /= area;
    }
    for (ring, is_closed) in g2.outlines_tagged(tol) {
        if ring.len() < 2 {
            continue;
        }
        let base = preview.edge_pts.len() as u32;
        for p in &ring {
            preview.edge_pts.push(asset.plane.to_world(*p));
        }
        let n = ring.len();
        for k in 0..(n - 1) {
            preview.edge_segs.push([base + k as u32, base + k as u32 + 1]);
            preview.edge_ids.push(0);
        }
        if is_closed {
            preview.edge_segs.push([base + (n - 1) as u32, base]);
            preview.edge_ids.push(0);
        }
    }
    preview.verts = verts3;
    preview.face_ids = vec![0; tris_u32.len()];
    preview.tris = tris_u32;
    preview.props = CadMassProps { volume: 0.0, area, centroid: [cx, cy, cz], inertia: [0.0; 6] };
    Ok(EvalOutcome {
        preview,
        warnings,
        regions_2d,
        geom2d: Some(g2),
        imported_shell_mesh: shell_import,
        ..Default::default()
    })
}

fn tri_surface_area(verts: &[V3], tris: &[[u32; 3]]) -> f64 {
    tris.iter()
        .map(|t| {
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let c = verts[t[2] as usize];
            0.5 * norm(cross(sub(b, a), sub(c, a)))
        })
        .sum()
}

// ------------------------------------------------------------------ 3D solid evaluation

/// Resolves an [`ExtrudeTarget`] once into a [`Geom2D`] (filtering by optional profile name if needed).
fn resolve_extrude_g2(
    target: &ExtrudeTarget,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<Geom2D, String> {
    match target {
        ExtrudeTarget::Inline { features } => {
            let dummy = GeometryAsset {
                id: 0,
                name: "inline_sketch".into(),
                dim: GeomDim::D2,
                features: features.clone(),
                ..Default::default()
            };
            let (g2, _, _, _) = eval_2d_features(&dummy, env)?;
            Ok(g2)
        }
        ExtrudeTarget::Profile { asset_id, profile } => {
            let assets =
                all_assets.ok_or_else(|| format!("profile asset #{asset_id} referenced without asset list"))?;
            let found = assets
                .iter()
                .find(|a| a.id == *asset_id)
                .ok_or_else(|| format!("referenced 2D GeometryAsset #{asset_id} not found"))?;
            let (g2, _, _, _) = eval_2d_features(found, env)?;
            if let Some(pname) = profile {
                if let Some(pts) = g2.profile(pname) {
                    let ring = if ring_area(&pts) < 0.0 { pts.into_iter().rev().collect() } else { pts };
                    return Ok(Geom2D {
                        features: vec![G2Feature {
                            name: pname.clone(),
                            enabled: true,
                            op: G2BoolOp::Add,
                            shape: G2Shape::Polygon { pts: ring },
                        }],
                    });
                }
                let mut filtered = g2;
                filtered.features.retain(|f| f.name == *pname);
                return Ok(filtered);
            }
            Ok(g2)
        }
    }
}

/// Resolves an [`ExtrudeTarget`] to oriented closed 2D rings (CCW outer, CW holes) without triangulating.
fn resolve_extrude_rings(
    target: &ExtrudeTarget,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<(Geom2D, Vec<Vec<P>>), String> {
    let g2 = resolve_extrude_g2(target, env, all_assets)?;
    let tol = g2.auto_tol();
    let rings = g2.region(tol);
    if rings.is_empty() {
        return Err("2D profile for Extrude2D/Revolve2D produced no closed area".into());
    }
    Ok((g2, rings))
}

/// Resolves an [`ExtrudeTarget`] to oriented closed 2D rings AND a 2D triangulation (for Rust fallback).
fn resolve_extrude_mesh(
    target: &ExtrudeTarget,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<ExtrudeTargetMesh, String> {
    let (g2, rings) = resolve_extrude_rings(target, env, all_assets)?;
    let (lo, hi) = g2.bounds();
    let h = ((hi[0] - lo[0]).hypot(hi[1] - lo[1]) / 16.0).max(1e-6);
    let (v, t) = g2.triangulate(h);
    Ok((rings, v, t.into_iter().map(|x| [x[0] as u32, x[1] as u32, x[2] as u32]).collect()))
}

fn point_in_ring(p: P, r: &[P]) -> bool {
    let n = r.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (r[i], r[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn ring_test_point(r: &[P]) -> P {
    let n = r.len();
    if n < 3 {
        return r.first().copied().unwrap_or([0.0, 0.0]);
    }
    let cen = [r.iter().map(|p| p[0]).sum::<f64>() / n as f64, r.iter().map(|p| p[1]).sum::<f64>() / n as f64];
    if point_in_ring(cen, r) {
        return cen;
    }
    r[0]
}

/// Builds an extruded or revolved OCCT `CadShape` from nested 2D rings, processing rings in
/// ascending nesting depth so islands inside holes are fused back cleanly (`depth % 2 == 0` ->
/// `Fuse`, `depth % 2 == 1` -> `Cut`).
fn build_cad_from_profile(
    target: &ExtrudeTarget,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    op_name: &str,
    make_ring: impl Fn(&[P], bool) -> Result<CadShape, String>,
) -> Result<CadShape, String> {
    let (_, rings) = resolve_extrude_rings(target, env, all_assets)?;
    if rings.is_empty() {
        return Err(format!("{op_name} profile has no outer boundary ring"));
    }
    let mut ccw_rings: Vec<(f64, P, Vec<P>)> = rings
        .into_iter()
        .filter(|r| r.len() >= 3)
        .map(|mut r| {
            let a = ring_area(&r);
            if a < 0.0 {
                r.reverse();
            }
            let pt = ring_test_point(&r);
            (a.abs(), pt, r)
        })
        .collect();
    if ccw_rings.is_empty() {
        return Err(format!("{op_name} profile has no valid boundary ring"));
    }

    let n = ccw_rings.len();
    let mut depth_rings: Vec<(usize, f64, Vec<P>)> = Vec::with_capacity(n);
    for i in 0..n {
        let (ai, pt, _) = &ccw_rings[i];
        let mut depth = 0usize;
        for (j, (aj, _, rj)) in ccw_rings.iter().enumerate() {
            if i != j && *aj > *ai + 1e-18 && point_in_ring(*pt, rj) {
                depth += 1;
            }
        }
        depth_rings.push((depth, *ai, std::mem::take(&mut ccw_rings[i].2)));
    }
    depth_rings.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)));

    if depth_rings[0].0 != 0 {
        return Err(format!("{op_name} profile has no outer boundary ring"));
    }
    let mut shape = make_ring(&depth_rings[0].2, false)?;
    for (depth, _, ring) in depth_rings.into_iter().skip(1) {
        let is_cut = !depth.is_multiple_of(2);
        let s = make_ring(&ring, is_cut)?;
        let bop = if is_cut { CadBoolOp::Cut } else { CadBoolOp::Fuse };
        shape = shape.boolean(&s, bop)?;
    }
    Ok(shape)
}

fn build_cad_extrude(
    target: &ExtrudeTarget,
    origin: V3,
    rot_deg: V3,
    dir: V3,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<CadShape, String> {
    build_cad_from_profile(target, env, all_assets, "Extrude2D", |ring, is_cut| {
        if is_cut {
            // Over-extrude cutting prisms slightly past both caps to avoid coplanar OCCT Boolean
            // face degeneracies that leave non-manifold seam edges on thin hollow frames.
            let pad = 0.05;
            let cut_origin = [origin[0] - pad * dir[0], origin[1] - pad * dir[1], origin[2] - pad * dir[2]];
            let cut_dir = [(1.0 + 2.0 * pad) * dir[0], (1.0 + 2.0 * pad) * dir[1], (1.0 + 2.0 * pad) * dir[2]];
            CadShape::make_prism(ring, cut_origin, rot_deg, cut_dir)
        } else {
            CadShape::make_prism(ring, origin, rot_deg, dir)
        }
    })
}

fn build_cad_revol(
    target: &ExtrudeTarget,
    spec: RevolveSpec,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<CadShape, String> {
    build_cad_from_profile(target, env, all_assets, "Revolve2D", |ring, _is_cut| {
        CadShape::make_revol(ring, spec.origin, spec.rot_deg, spec.axis_origin, spec.axis_dir, spec.angle_deg)
    })
}

/// Pure-Rust watertight prism triangle mesh from triangulated 2D cross section + extrusion `dir`.
fn fallback_extrude_mesh(
    pts2: &[P],
    tris2: &[[u32; 3]],
    origin: V3,
    rot_deg: V3,
    dir: V3,
) -> Result<IndexedSurface, String> {
    if pts2.is_empty() || tris2.is_empty() {
        return Err("cannot extrude empty 2D triangulation".into());
    }
    if norm(dir) < 1e-12 {
        return Err("extrusion direction vector has zero length".into());
    }
    let r = rot_matrix(rot_deg);
    let to_world = |p2: P, shift: V3| -> V3 { add(add(origin, mat_vec(r, [p2[0], p2[1], 0.0])), shift) };
    // Determine whether dir in local coords points along +Z or -Z to orient bottom/top faces outward
    let local_dir = crate::fe::geom::mat_t_vec(r, dir);
    let flip = local_dir[2] < 0.0;
    let n = pts2.len() as u32;
    let mut verts = Vec::with_capacity(2 * pts2.len());
    for &p in pts2 {
        verts.push(to_world(p, [0.0; 3]));
    }
    for &p in pts2 {
        verts.push(to_world(p, dir));
    }
    let mut tris = Vec::new();
    let mut face_ids = Vec::new();
    let mut edge_cnt: HashMap<(u32, u32), (u32, u32, u32)> = HashMap::new();
    for t in tris2 {
        let [a, mut b, mut c] = *t;
        // Ensure CCW in 2D
        let area2 = (pts2[b as usize][0] - pts2[a as usize][0]) * (pts2[c as usize][1] - pts2[a as usize][1])
            - (pts2[b as usize][1] - pts2[a as usize][1]) * (pts2[c as usize][0] - pts2[a as usize][0]);
        if area2 < 0.0 {
            std::mem::swap(&mut b, &mut c);
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = (u.min(v), u.max(v));
            let ent = edge_cnt.entry(key).or_insert((0, u, v));
            ent.0 += 1;
            ent.1 = u;
            ent.2 = v;
        }
        if !flip {
            tris.push([a, c, b]);
            face_ids.push(0);
            tris.push([a + n, b + n, c + n]);
            face_ids.push(1);
        } else {
            tris.push([a, b, c]);
            face_ids.push(0);
            tris.push([a + n, c + n, b + n]);
            face_ids.push(1);
        }
    }
    for &(cnt, u, v) in edge_cnt.values() {
        if cnt != 1 {
            continue;
        }
        if !flip {
            tris.push([u, v, v + n]);
            tris.push([u, v + n, u + n]);
        } else {
            tris.push([u, v + n, v]);
            tris.push([u, u + n, v + n]);
        }
        face_ids.push(2);
        face_ids.push(2);
    }
    Ok((verts, tris, face_ids))
}

/// Pure-Rust watertight revolution mesh from 2D rings & triangulation around `axis_origin + t * axis_dir`.
fn fallback_revol_mesh(
    rings: &[Vec<P>],
    pts2: &[P],
    tris2: &[[u32; 3]],
    spec: RevolveSpec,
) -> Result<IndexedSurface, String> {
    let RevolveSpec { origin, rot_deg, axis_origin, axis_dir, angle_deg } = spec;
    if angle_deg.abs() < 1e-9 {
        return Err("Revolve2D angle must be non-zero".into());
    }
    let ax = unit(axis_dir);
    let r0 = rot_matrix(rot_deg);
    let to_w = |p2: P| add(origin, mat_vec(r0, [p2[0], p2[1], 0.0]));
    let rodrigues = |p: V3, th: f64| -> V3 {
        let d = sub(p, axis_origin);
        let (s, c) = th.sin_cos();
        let rot_d = add(add(scale(d, c), scale(cross(ax, d), s)), scale(ax, dot(ax, d) * (1.0 - c)));
        add(axis_origin, rot_d)
    };
    let full = (angle_deg.abs() - 360.0).abs() < 1e-4;
    let steps = ((angle_deg.abs() / 10.0).ceil() as usize).clamp(8, 72);
    let total_rad = if full { angle_deg.signum() * 2.0 * std::f64::consts::PI } else { angle_deg.to_radians() };
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut face_ids = Vec::new();
    let n_slices = if full { steps } else { steps + 1 };

    for (ri, ring) in rings.iter().enumerate() {
        if ring.len() < 2 {
            continue;
        }
        let m = ring.len();
        let base = verts.len() as u32;
        for si in 0..n_slices {
            let th = total_rad * (si as f64 / steps as f64);
            for &p2 in ring {
                verts.push(rodrigues(to_w(p2), th));
            }
        }
        for si in 0..steps {
            let s0 = base + (si * m) as u32;
            let s1 = base + (((si + 1) % n_slices) * m) as u32;
            for k in 0..m {
                let k1 = (k + 1) % m;
                let (a, b, c, d) = (s0 + k as u32, s0 + k1 as u32, s1 + k1 as u32, s1 + k as u32);
                if angle_deg > 0.0 {
                    tris.push([a, b, c]);
                    tris.push([a, c, d]);
                } else {
                    tris.push([a, c, b]);
                    tris.push([a, d, c]);
                }
                face_ids.push(ri as u32);
                face_ids.push(ri as u32);
            }
        }
    }
    if !full && !tris2.is_empty() {
        let base0 = verts.len() as u32;
        for &p2 in pts2 {
            verts.push(to_w(p2));
        }
        let base1 = verts.len() as u32;
        for &p2 in pts2 {
            verts.push(rodrigues(to_w(p2), total_rad));
        }
        for t in tris2 {
            let (a, b, c) = (t[0], t[1], t[2]);
            if angle_deg > 0.0 {
                tris.push([base0 + a, base0 + c, base0 + b]);
                tris.push([base1 + a, base1 + b, base1 + c]);
            } else {
                tris.push([base0 + a, base0 + b, base0 + c]);
                tris.push([base1 + a, base1 + c, base1 + b]);
            }
            face_ids.push(100);
            face_ids.push(101);
        }
    }
    Ok((verts, tris, face_ids))
}

fn eval_3d_shape_occt(
    op: &EvaluatedOp,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<CadShape, String> {
    match op {
        EvaluatedOp::Box { center, size, rot_deg } => CadShape::make_box(*center, *size, *rot_deg),
        EvaluatedOp::Sphere { center, radius } => CadShape::make_sphere(*center, *radius),
        EvaluatedOp::Cylinder { a, b, radius } => CadShape::make_cylinder(*a, *b, *radius),
        EvaluatedOp::Cone { a, b, ra, rb } => CadShape::make_cone(*a, *b, *ra, *rb),
        EvaluatedOp::Torus { center, axis, major, minor } => CadShape::make_torus(*center, *axis, *major, *minor),
        EvaluatedOp::Extrude2D { profile, origin, rot_deg, dir } => {
            build_cad_extrude(profile, *origin, *rot_deg, *dir, env, all_assets)
        }
        EvaluatedOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => build_cad_revol(
            profile,
            RevolveSpec {
                origin: *origin,
                rot_deg: *rot_deg,
                axis_origin: *axis_origin,
                axis_dir: *axis_dir,
                angle_deg: *angle_deg,
            },
            env,
            all_assets,
        ),
        EvaluatedOp::SurfaceImport { src } => {
            if src.embedded_b64.is_some() {
                let path_lower = src.path.to_lowercase();
                if path_lower.ends_with(".brep") || path_lower.ends_with(".brp") {
                    let bytes = src.embedded_bytes()?.ok_or("missing embedded BREP bytes")?;
                    let mut shape = CadShape::from_brep_bytes(&bytes)?;
                    if (src.scale - 1.0).abs() > 1e-12 || norm(src.offset) > 1e-12 {
                        shape = shape.transformed(src.offset, [0.0; 3], src.scale)?;
                    }
                    return Ok(shape);
                } else if is_cad(&src.path) {
                    let fpath = materialize_import_file(src)?;
                    let mut shape = CadShape::from_file(&fpath)?;
                    if (src.scale - 1.0).abs() > 1e-12 || norm(src.offset) > 1e-12 {
                        shape = shape.transformed(src.offset, [0.0; 3], src.scale)?;
                    }
                    return Ok(shape);
                } else {
                    return Err("STL/OBJ import".into());
                }
            } else if !src.path.is_empty() && is_cad(&src.path) {
                let mut shape = CadShape::from_file(&src.path)?;
                if (src.scale - 1.0).abs() > 1e-12 || norm(src.offset) > 1e-12 {
                    shape = shape.transformed(src.offset, [0.0; 3], src.scale)?;
                }
                Ok(shape)
            } else {
                Err("STL/OBJ import".into())
            }
        }
        _ => Err("operation requires pure-Rust fallback".into()),
    }
}

fn build_evaluated_gear_mesh(op: &EvaluatedOp) -> Result<crate::gears::mesh3d::GearMesh3D, String> {
    use crate::gears::mesh3d::{
        BevelGearSolidSpec, GearSolidSpec, RackSolidSpec, build_bevel_gear_mesh, build_gear_mesh, build_rack_mesh,
    };
    match op {
        EvaluatedOp::Gear {
            gear_kind,
            tooth_form,
            teeth,
            mate_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            shaft_angle_deg,
            face_width_m,
            profile_shift,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m,
            tip_relief_m,
            tip_relief_len_frac,
            tip_relief_exp,
            root_relief_m,
            profile_crowning_m,
            lead_crowning_m,
            end_relief_m,
            helix_slope_mod_m,
            tip_chamfer_m,
            edge_chamfer_m,
            bore_radius_m,
            rim_thickness_m,
            hub_radius_m,
            hub_length_m,
            web_thickness_m,
            lightening_holes,
            lightening_hole_radius_m,
            center,
            rot_deg,
            phase_deg,
        } => {
            let mut mesh = if gear_kind == "Bevel" {
                let spec = BevelGearSolidSpec {
                    z: *teeth,
                    z_mate: *mate_teeth,
                    module_m: *module_m,
                    shaft_angle_rad: shaft_angle_deg.to_radians(),
                    pressure_angle_rad: pressure_angle_deg.to_radians(),
                    spiral_angle_rad: if tooth_form == "Spur" { 0.0 } else { helix_angle_deg.to_radians() },
                    face_width_m: *face_width_m,
                    profile_shift: *profile_shift,
                    ha_star: *ha_star,
                    hf_star: *hf_star,
                    backlash_m: *backlash_m,
                    tip_relief_m: *tip_relief_m,
                    lead_crowning_m: *lead_crowning_m,
                    bore_radius_m: *bore_radius_m,
                    phase_rad: phase_deg.to_radians(),
                };
                build_bevel_gear_mesh(&spec)?
            } else {
                let spec = GearSolidSpec {
                    z: *teeth,
                    module_n_m: *module_m,
                    pressure_angle_n_rad: pressure_angle_deg.to_radians(),
                    helix_angle_rad: if tooth_form == "Spur" { 0.0 } else { helix_angle_deg.to_radians() },
                    herringbone: tooth_form == "Herringbone",
                    is_internal: gear_kind == "Internal",
                    face_width_m: *face_width_m,
                    profile_shift: *profile_shift,
                    ha_star: *ha_star,
                    hf_star: *hf_star,
                    rho_fp_star: *rho_fp_star,
                    backlash_m: *backlash_m,
                    tip_relief_m: *tip_relief_m,
                    tip_relief_length_frac: *tip_relief_len_frac,
                    tip_relief_exponent: *tip_relief_exp,
                    root_relief_m: *root_relief_m,
                    profile_crowning_m: *profile_crowning_m,
                    lead_crowning_m: *lead_crowning_m,
                    end_relief_m: *end_relief_m,
                    helix_slope_mod_m: *helix_slope_mod_m,
                    tip_chamfer_m: *tip_chamfer_m,
                    edge_chamfer_m: *edge_chamfer_m,
                    bore_radius_m: *bore_radius_m,
                    rim_thickness_m: if *rim_thickness_m > 0.0 { *rim_thickness_m } else { 3.0 * *module_m },
                    hub_radius_m: *hub_radius_m,
                    hub_length_m: *hub_length_m,
                    web_thickness_m: *web_thickness_m,
                    lightening_holes: *lightening_holes,
                    lightening_hole_radius_m: *lightening_hole_radius_m,
                    phase_rad: phase_deg.to_radians(),
                    profile_samples: 6,
                    axial_slices: 0,
                };
                build_gear_mesh(&spec)?
            };
            if rot_deg.iter().any(|a| a.abs() > 1e-12) || center.iter().any(|c| c.abs() > 1e-12) {
                transform_points(&mut mesh.verts, *center, *rot_deg, 1.0);
            }
            Ok(mesh)
        }
        EvaluatedOp::GearRack {
            n_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            face_width_m,
            backing_height_m,
            ha_star,
            hf_star,
            backlash_m,
            tip_relief_m,
            lead_crowning_m,
            edge_chamfer_m,
            center,
            rot_deg,
        } => {
            let spec = RackSolidSpec {
                module_n_m: *module_m,
                pressure_angle_n_rad: pressure_angle_deg.to_radians(),
                helix_angle_rad: helix_angle_deg.to_radians(),
                n_teeth: *n_teeth,
                face_width_m: *face_width_m,
                backing_height_m: *backing_height_m,
                ha_star: *ha_star,
                hf_star: *hf_star,
                backlash_m: *backlash_m,
                tip_relief_m: *tip_relief_m,
                lead_crowning_m: *lead_crowning_m,
                edge_chamfer_m: *edge_chamfer_m,
            };
            let mut mesh = build_rack_mesh(&spec)?;
            if rot_deg.iter().any(|a| a.abs() > 1e-12) || center.iter().any(|c| c.abs() > 1e-12) {
                transform_points(&mut mesh.verts, *center, *rot_deg, 1.0);
            }
            Ok(mesh)
        }
        _ => Err("not a gear or rack operation".into()),
    }
}

fn eval_3d_fe_shape(op: &EvaluatedOp, env: &ParamEnv, all_assets: Option<&[GeometryAsset]>) -> Result<FeShape, String> {
    match op {
        EvaluatedOp::Box { center, size, rot_deg } => Ok(FeShape::Box { center: *center, size: *size, rot: *rot_deg }),
        EvaluatedOp::Sphere { center, radius } => Ok(FeShape::Sphere { center: *center, r: *radius }),
        EvaluatedOp::Cylinder { a, b, radius } => Ok(FeShape::Cylinder { a: *a, b: *b, r: *radius }),
        EvaluatedOp::Cone { a, b, ra, rb } => Ok(FeShape::Cone { a: *a, b: *b, ra: *ra, rb: *rb }),
        EvaluatedOp::Torus { center, axis, major, minor } => {
            Ok(FeShape::Torus { center: *center, axis: *axis, major: *major, minor: *minor })
        }
        EvaluatedOp::Ellipsoid { center, semi } => Ok(FeShape::Ellipsoid { center: *center, semi: *semi }),
        EvaluatedOp::Gear { .. } | EvaluatedOp::GearRack { .. } => {
            let mesh = build_evaluated_gear_mesh(op)?;
            let obj = write_cached_obj(&mesh.verts, &mesh.tris, &mesh.face_ids)?;
            Ok(FeShape::SurfaceMesh { path: obj, scale: 1.0, offset: [0.0; 3], crease: DEFAULT_CREASE_ANGLE })
        }
        EvaluatedOp::Extrude2D { profile, origin, rot_deg, dir } => {
            let (_, pts2, tris2) = resolve_extrude_mesh(profile, env, all_assets)?;
            let (v, t, fids) = fallback_extrude_mesh(&pts2, &tris2, *origin, *rot_deg, *dir)?;
            let obj = write_cached_obj(&v, &t, &fids)?;
            Ok(FeShape::SurfaceMesh { path: obj, scale: 1.0, offset: [0.0; 3], crease: DEFAULT_CREASE_ANGLE })
        }
        EvaluatedOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
            let (rings, pts2, tris2) = resolve_extrude_mesh(profile, env, all_assets)?;
            let (v, t, fids) = fallback_revol_mesh(
                &rings,
                &pts2,
                &tris2,
                RevolveSpec {
                    origin: *origin,
                    rot_deg: *rot_deg,
                    axis_origin: *axis_origin,
                    axis_dir: *axis_dir,
                    angle_deg: *angle_deg,
                },
            )?;
            let obj = write_cached_obj(&v, &t, &fids)?;
            Ok(FeShape::SurfaceMesh { path: obj, scale: 1.0, offset: [0.0; 3], crease: DEFAULT_CREASE_ANGLE })
        }
        EvaluatedOp::PointsCsv { src } => {
            let pts = read_points_source(src)?;
            let (v, t) = convex_hull_3d(&pts)?;
            let fids = vec![0u32; t.len()];
            let obj = write_cached_obj(&v, &t, &fids)?;
            Ok(FeShape::SurfaceMesh { path: obj, scale: 1.0, offset: [0.0; 3], crease: src.crease })
        }
        EvaluatedOp::SurfaceImport { src } => {
            let path = materialize_import_file(src)?;
            Ok(FeShape::SurfaceMesh { path, scale: src.scale, offset: src.offset, crease: src.crease })
        }
        EvaluatedOp::VolumeImport { src } => {
            let path = materialize_import_file(src)?;
            Ok(FeShape::VolumeMesh { path, scale: src.scale, offset: src.offset })
        }
        _ => Err("unsupported operation for pure-Rust solid".into()),
    }
}

/// Extracts Euler angles `[rx, ry, rz]` (degrees, intrinsic ZYX / extrinsic XYZ: `Rz * Ry * Rx`)
/// matching [`crate::fe::geom::rot_matrix`].
fn euler_from_matrix(r: [[f64; 3]; 3]) -> V3 {
    let cy = r[0][0].hypot(r[1][0]);
    let (rx, ry, rz) = if cy > 1e-9 {
        (r[2][1].atan2(r[2][2]), (-r[2][0]).atan2(cy), r[1][0].atan2(r[0][0]))
    } else {
        ((-r[1][2]).atan2(r[1][1]), (-r[2][0]).atan2(cy), 0.0)
    };
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

/// Computes an outward-oriented 3D convex hull triangle mesh from a point cloud using an
/// incremental horizon-edge algorithm.
fn convex_hull_3d(pts: &[V3]) -> Result<(Vec<V3>, Vec<[u32; 3]>), String> {
    if pts.len() < 4 {
        return Err("3D convex hull requires at least 4 points".into());
    }
    let mut lo = pts[0];
    let mut hi = pts[0];
    for &p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let diag = norm(sub(hi, lo));
    if diag <= 1e-12 {
        return Err("3D convex hull points are coincident".into());
    }
    let eps = 1e-11 * diag;

    let i0 = 0usize;
    let i1 = (1..pts.len()).max_by(|&a, &b| dist(pts[i0], pts[a]).total_cmp(&dist(pts[i0], pts[b]))).unwrap();
    if dist(pts[i0], pts[i1]) <= eps {
        return Err("3D convex hull points are coincident".into());
    }
    let e01 = sub(pts[i1], pts[i0]);
    let i2 = (0..pts.len())
        .filter(|&i| i != i0 && i != i1)
        .max_by(|&a, &b| {
            let ca = norm(cross(e01, sub(pts[a], pts[i0])));
            let cb = norm(cross(e01, sub(pts[b], pts[i0])));
            ca.total_cmp(&cb)
        })
        .unwrap();
    let n0 = cross(e01, sub(pts[i2], pts[i0]));
    if norm(n0) <= eps * diag {
        return Err("3D convex hull points are collinear".into());
    }
    let unit_n0 = unit(n0);
    let i3 = (0..pts.len())
        .filter(|&i| i != i0 && i != i1 && i != i2)
        .max_by(|&a, &b| {
            let va = dot(sub(pts[a], pts[i0]), unit_n0).abs();
            let vb = dot(sub(pts[b], pts[i0]), unit_n0).abs();
            va.total_cmp(&vb)
        })
        .unwrap();
    if dot(sub(pts[i3], pts[i0]), unit_n0).abs() <= eps {
        return Err("3D convex hull points are coplanar".into());
    }

    let cen = scale(add(add(pts[i0], pts[i1]), add(pts[i2], pts[i3])), 0.25);
    let orient = |a: usize, b: usize, c: usize| -> [usize; 3] {
        let n = cross(sub(pts[b], pts[a]), sub(pts[c], pts[a]));
        if dot(n, sub(pts[a], cen)) >= 0.0 { [a, b, c] } else { [a, c, b] }
    };
    let mut faces: Vec<[usize; 3]> =
        vec![orient(i0, i1, i2), orient(i0, i1, i3), orient(i1, i2, i3), orient(i2, i0, i3)];

    for pi in 0..pts.len() {
        if pi == i0 || pi == i1 || pi == i2 || pi == i3 {
            continue;
        }
        let p = pts[pi];
        let mut visible = vec![false; faces.len()];
        let mut any_vis = false;
        for (fi, &[a, b, c]) in faces.iter().enumerate() {
            let n = cross(sub(pts[b], pts[a]), sub(pts[c], pts[a]));
            let nl = norm(n);
            if nl > 0.0 && dot(n, sub(p, pts[a])) > eps * nl {
                visible[fi] = true;
                any_vis = true;
            }
        }
        if !any_vis {
            continue;
        }
        let mut non_vis_edges: HashSet<(usize, usize)> = HashSet::new();
        for (fi, &f) in faces.iter().enumerate() {
            if !visible[fi] {
                for k in 0..3 {
                    non_vis_edges.insert((f[k], f[(k + 1) % 3]));
                }
            }
        }
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for (fi, &f) in faces.iter().enumerate() {
            if visible[fi] {
                for k in 0..3 {
                    let (u, v) = (f[k], f[(k + 1) % 3]);
                    if non_vis_edges.contains(&(v, u)) {
                        horizon.push((u, v));
                    }
                }
            }
        }
        let mut idx = 0usize;
        faces.retain(|_| {
            let keep = !visible[idx];
            idx += 1;
            keep
        });
        for (u, v) in horizon {
            faces.push([u, v, pi]);
        }
    }

    let mut map: HashMap<usize, u32> = HashMap::new();
    let mut out_verts: Vec<V3> = Vec::new();
    let mut out_tris: Vec<[u32; 3]> = Vec::with_capacity(faces.len());
    for [a, b, c] in faces {
        let mut map_v = |vi: usize| -> u32 {
            *map.entry(vi).or_insert_with(|| {
                let id = out_verts.len() as u32;
                out_verts.push(pts[vi]);
                id
            })
        };
        out_tris.push([map_v(a), map_v(b), map_v(c)]);
    }
    Ok((out_verts, out_tris))
}

fn rotate_inertia_tensor(i_diag: [f64; 3], rm: [[f64; 3]; 3]) -> [f64; 6] {
    // J = R * diag(I1, I2, I3) * R^T; J_ij = sum_k I_k R_ik R_jk (already Chrono/OCCT negative-product sign)
    let mut j = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            j[r][c] = (0..3).map(|k| i_diag[k] * rm[r][k] * rm[c][k]).sum();
        }
    }
    [j[0][0], j[1][1], j[2][2], j[0][1], j[0][2], j[1][2]]
}

fn axis_inertia_tensor(i_perp: f64, i_axis: f64, dir: V3) -> [f64; 6] {
    let d = unit(dir);
    let diff = i_axis - i_perp;
    [
        i_perp + diff * d[0] * d[0],
        i_perp + diff * d[1] * d[1],
        i_perp + diff * d[2] * d[2],
        diff * d[0] * d[1],
        diff * d[0] * d[2],
        diff * d[1] * d[2],
    ]
}

fn single_3d_primitive_mass_props(feats: &[(u32, String, u32, BoolOpOrMod, EvaluatedOp)]) -> Option<CadMassProps> {
    use std::f64::consts::PI;
    if feats.is_empty() {
        return None;
    }
    enum PrimMass {
        Box { center: V3, size: V3, rot_deg: V3 },
        Sphere { center: V3, radius: f64 },
        Cylinder { a: V3, b: V3, radius: f64 },
        Cone { a: V3, b: V3, ra: f64, rb: f64 },
        Torus { center: V3, axis: V3, major: f64, minor: f64 },
        Ellipsoid { center: V3, semi: V3, rot_deg: V3 },
    }
    let mut prim = match &feats[0].4 {
        EvaluatedOp::Box { center, size, rot_deg } => PrimMass::Box { center: *center, size: *size, rot_deg: *rot_deg },
        EvaluatedOp::Sphere { center, radius } => PrimMass::Sphere { center: *center, radius: *radius },
        EvaluatedOp::Cylinder { a, b, radius } => PrimMass::Cylinder { a: *a, b: *b, radius: *radius },
        EvaluatedOp::Cone { a, b, ra, rb } => PrimMass::Cone { a: *a, b: *b, ra: *ra, rb: *rb },
        EvaluatedOp::Torus { center, axis, major, minor } => {
            PrimMass::Torus { center: *center, axis: *axis, major: *major, minor: *minor }
        }
        EvaluatedOp::Ellipsoid { center, semi } => {
            PrimMass::Ellipsoid { center: *center, semi: *semi, rot_deg: [0.0; 3] }
        }
        _ => return None,
    };
    for (_, _, _, _, op) in feats.iter().skip(1) {
        let EvaluatedOp::Transform { translate, rot_deg, scale: sc } = op else {
            return None;
        };
        let rm = rot_matrix(*rot_deg);
        let xform_pt = |p: V3| add(mat_vec(rm, scale(p, *sc)), *translate);
        match &mut prim {
            PrimMass::Box { center, size, rot_deg: r } => {
                *center = xform_pt(*center);
                *size = scale(*size, *sc);
                *r = euler_from_matrix(matmul(rm, rot_matrix(*r)));
            }
            PrimMass::Sphere { center, radius } => {
                *center = xform_pt(*center);
                *radius *= *sc;
            }
            PrimMass::Cylinder { a, b, radius } => {
                *a = xform_pt(*a);
                *b = xform_pt(*b);
                *radius *= *sc;
            }
            PrimMass::Cone { a, b, ra, rb } => {
                *a = xform_pt(*a);
                *b = xform_pt(*b);
                *ra *= *sc;
                *rb *= *sc;
            }
            PrimMass::Torus { center, axis, major, minor } => {
                *center = xform_pt(*center);
                *axis = unit(mat_vec(rm, *axis));
                *major *= *sc;
                *minor *= *sc;
            }
            PrimMass::Ellipsoid { center, semi, rot_deg: r } => {
                *center = xform_pt(*center);
                *semi = scale(*semi, *sc);
                *r = euler_from_matrix(matmul(rm, rot_matrix(*r)));
            }
        }
    }

    Some(match prim {
        PrimMass::Box { center, size: [sx, sy, sz], rot_deg } => {
            let v = sx * sy * sz;
            let area = 2.0 * (sx * sy + sy * sz + sz * sx);
            let i_loc =
                [v / 12.0 * (sy * sy + sz * sz), v / 12.0 * (sx * sx + sz * sz), v / 12.0 * (sx * sx + sy * sy)];
            CadMassProps {
                volume: v,
                area,
                centroid: center,
                inertia: rotate_inertia_tensor(i_loc, rot_matrix(rot_deg)),
            }
        }
        PrimMass::Sphere { center, radius: r } => {
            let v = (4.0 / 3.0) * PI * r * r * r;
            let area = 4.0 * PI * r * r;
            let i = 0.4 * v * r * r;
            CadMassProps { volume: v, area, centroid: center, inertia: [i, i, i, 0.0, 0.0, 0.0] }
        }
        PrimMass::Cylinder { a, b, radius: r } => {
            let d = sub(b, a);
            let l = norm(d);
            let v = PI * r * r * l;
            let area = 2.0 * PI * r * (r + l);
            let i_axis = 0.5 * v * r * r;
            let i_perp = v * (0.25 * r * r + l * l / 12.0);
            CadMassProps {
                volume: v,
                area,
                centroid: scale(add(a, b), 0.5),
                inertia: axis_inertia_tensor(i_perp, i_axis, d),
            }
        }
        PrimMass::Cone { a, b, ra, rb } => {
            let d = sub(b, a);
            let l = norm(d);
            let dir = unit(d);
            let r2 = ra * ra + ra * rb + rb * rb;
            let v = (PI * l / 3.0) * r2;
            let slant = l.hypot(ra - rb);
            let area = PI * (ra * ra + rb * rb + (ra + rb) * slant);
            let zc = l * (ra * ra + 2.0 * ra * rb + 3.0 * rb * rb) / (4.0 * r2);
            let i_axis =
                (PI * l / 10.0) * (ra.powi(4) + ra.powi(3) * rb + ra * ra * rb * rb + ra * rb.powi(3) + rb.powi(4));
            let i_perp_a = 0.5 * i_axis + PI * l.powi(3) * (ra * ra / 30.0 + ra * rb / 10.0 + rb * rb / 5.0);
            let i_perp = i_perp_a - v * zc * zc;
            CadMassProps {
                volume: v,
                area,
                centroid: add(a, scale(dir, zc)),
                inertia: axis_inertia_tensor(i_perp, i_axis, dir),
            }
        }
        PrimMass::Torus { center, axis, major, minor } => {
            if major < minor {
                return None;
            }
            let v = 2.0 * PI * PI * major * minor * minor;
            let area = 4.0 * PI * PI * major * minor;
            let i_axis = v * (major * major + 0.75 * minor * minor);
            let i_perp = v * (0.5 * major * major + 0.625 * minor * minor);
            CadMassProps { volume: v, area, centroid: center, inertia: axis_inertia_tensor(i_perp, i_axis, axis) }
        }
        PrimMass::Ellipsoid { center, semi: [a, b, c], rot_deg } => {
            let v = (4.0 / 3.0) * PI * a * b * c;
            let p = 1.6075;
            let area = 4.0
                * PI
                * (((a.powf(p) * b.powf(p) + b.powf(p) * c.powf(p) + c.powf(p) * a.powf(p)) / 3.0).powf(1.0 / p));
            let i_loc = [0.2 * v * (b * b + c * c), 0.2 * v * (a * a + c * c), 0.2 * v * (a * a + b * b)];
            CadMassProps {
                volume: v,
                area,
                centroid: center,
                inertia: rotate_inertia_tensor(i_loc, rot_matrix(rot_deg)),
            }
        }
    })
}

pub(crate) fn apply_transform_3d_fe_features(
    feats: &mut [FeFeature],
    tr: V3,
    rot_deg: V3,
    sc: f64,
) -> Result<(), String> {
    let rm = rot_matrix(rot_deg);
    let xform_pt = |p: V3| add(mat_vec(rm, scale(p, sc)), tr);
    for f in feats.iter_mut() {
        match &mut f.shape {
            FeShape::Box { center, size, rot } => {
                *center = xform_pt(*center);
                *size = scale(*size, sc);
                let combined = matmul(rm, rot_matrix(*rot));
                *rot = euler_from_matrix(combined);
            }
            FeShape::Sphere { center, r } => {
                *center = xform_pt(*center);
                *r *= sc;
            }
            FeShape::Cylinder { a, b, r } => {
                *a = xform_pt(*a);
                *b = xform_pt(*b);
                *r *= sc;
            }
            FeShape::Cone { a, b, ra, rb } => {
                *a = xform_pt(*a);
                *b = xform_pt(*b);
                *ra *= sc;
                *rb *= sc;
            }
            FeShape::Torus { center, axis, major, minor } => {
                *center = xform_pt(*center);
                *axis = unit(mat_vec(rm, *axis));
                *major *= sc;
                *minor *= sc;
            }
            FeShape::Ellipsoid { center, semi } => {
                if rot_deg.iter().any(|&a| a.abs() > 1e-8) {
                    return Err("rotated Ellipsoid fallback requires uniform or axis-aligned Transform".into());
                }
                *center = xform_pt(*center);
                *semi = scale(*semi, sc);
            }
            FeShape::SurfaceMesh { path, scale: s0, offset, crease } => {
                if rot_deg.iter().any(|&a| a.abs() > 1e-8) {
                    let surf = read_surface_patches(path, *crease)?;
                    let verts: Vec<V3> = surf.verts.iter().map(|&v| xform_pt(add(scale(v, *s0), *offset))).collect();
                    *path = write_cached_obj(&verts, &surf.tris, &surf.patch_of)?;
                    *s0 = 1.0;
                    *offset = [0.0; 3];
                } else {
                    *offset = xform_pt(*offset);
                    *s0 *= sc;
                }
            }
            FeShape::VolumeMesh { scale: s0, offset, .. } => {
                if rot_deg.iter().any(|&a| a.abs() > 1e-8) {
                    return Err("rotated VolumeMesh fallback requires unrotated Transform".into());
                }
                *offset = xform_pt(*offset);
                *s0 *= sc;
            }
            _ => {}
        }
    }
    Ok(())
}

fn build_rust_3d_regions(
    lowered_feats: &[(u32, String, u32, BoolOpOrMod, EvaluatedOp)],
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    warnings: &mut Vec<String>,
) -> Result<(Vec<(u32, Solid)>, Vec<(u32, Vec<FeFeature>)>, Vec<FeFeature>), String> {
    let mut reg_map: BTreeMap<u32, Vec<FeFeature>> = BTreeMap::new();
    for (_, ctx, rid, eff_op, lowered) in lowered_feats {
        match lowered {
            EvaluatedOp::Transform { translate, rot_deg, scale: s } => {
                if reg_map.is_empty() {
                    return Err(format!("{ctx}: Transform before any solid"));
                }
                for feats in reg_map.values_mut() {
                    apply_transform_3d_fe_features(feats, *translate, *rot_deg, *s)?;
                }
            }
            EvaluatedOp::Fillet { .. } | EvaluatedOp::Chamfer { .. } | EvaluatedOp::CompoundPartition { .. } => {}
            other => {
                let op = match eff_op {
                    BoolOpOrMod::Subtract => FeBoolOp::Subtract,
                    BoolOpOrMod::Intersect => FeBoolOp::Intersect,
                    _ => FeBoolOp::Union,
                };
                let shape = eval_3d_fe_shape(other, env, all_assets).map_err(|e| format!("{ctx}: {e}"))?;
                reg_map.entry(*rid).or_default().push(FeFeature { op, shape });
            }
        }
    }
    let mut regions_3d = Vec::new();
    let mut reg_feats_saved = Vec::new();
    let mut all_feats = Vec::new();
    for (rid, feats) in reg_map {
        if feats.is_empty() {
            continue;
        }
        all_feats.extend(feats.iter().cloned());
        regions_3d.push((rid, Solid::new(&feats)?));
        reg_feats_saved.push((rid, feats));
    }
    let _ = warnings;
    Ok((regions_3d, reg_feats_saved, all_feats))
}

fn is_stl_obj_import(op: &EvaluatedOp) -> bool {
    matches!(
        op,
        EvaluatedOp::SurfaceImport { src }
            if !is_cad(&src.path) && !(src.path.to_lowercase().ends_with(".brep") || src.path.to_lowercase().ends_with(".brp"))
    )
}

fn eval_3d(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    need_solids: bool,
) -> Result<EvalOutcome, String> {
    let mut warnings = Vec::new();
    let enabled: Vec<&GeomFeature> = asset.features.iter().filter(|f| f.enabled).collect();
    if enabled.is_empty() {
        return Err(format!("3D GeometryAsset '{}' has no enabled features", asset.name));
    }

    let mut lowered_feats: Vec<(u32, String, u32, BoolOpOrMod, EvaluatedOp)> = Vec::with_capacity(enabled.len());
    let mut seen_solid_in_reg: HashSet<u32> = HashSet::new();
    let mut distinct_rids: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    for feat in &enabled {
        let ctx = feature_ctx(feat);
        let rid = asset.region_index(feat.region.as_deref()).unwrap_or(0);
        let lowered = lower_geom_op(&ctx, &feat.shape, env, &mut warnings)?;
        let is_solid_op = !matches!(
            lowered,
            EvaluatedOp::Transform { .. }
                | EvaluatedOp::Fillet { .. }
                | EvaluatedOp::Chamfer { .. }
                | EvaluatedOp::CompoundPartition { .. }
        );
        let eff_op = if is_solid_op && seen_solid_in_reg.insert(rid) {
            distinct_rids.insert(rid);
            if matches!(feat.op, BoolOpOrMod::Subtract | BoolOpOrMod::Intersect) {
                warnings
                    .push(format!("{ctx}: first feature in region starts with {}; treating as Union", feat.op.name()));
                BoolOpOrMod::Union
            } else {
                feat.op
            }
        } else {
            if is_solid_op {
                distinct_rids.insert(rid);
            }
            feat.op
        };
        lowered_feats.push((feat.id, ctx, rid, eff_op, lowered));
    }

    // Handle VolumeImport directly when present
    if let Some((_, _, _, _, EvaluatedOp::VolumeImport { src })) =
        lowered_feats.iter().find(|(_, _, _, _, op)| matches!(op, EvaluatedOp::VolumeImport { .. }))
    {
        let mut preview = PreviewMesh::default();
        if !src.path.is_empty() || src.embedded_b64.is_some() {
            let path = materialize_import_file(src)?;
            let mut m = read_volume_mesh(&path)?;
            for n in m.nodes.iter_mut() {
                *n = add(scale(*n, src.scale), src.offset);
            }
            m.finalize();
            preview.verts = m.nodes;
            preview.tris = m.tris;
            preview.face_ids = vec![0; preview.tris.len()];
            preview.props = mass_props_from_tris(&preview.verts, &preview.tris);
        }
        return Ok(EvalOutcome { preview, warnings, imported_volume_mesh: Some(src.clone()), ..Default::default() });
    }

    let is_multi_reg = distinct_rids.len() > 1;
    let has_compound = lowered_feats.iter().any(|(_, _, _, _, op)| matches!(op, EvaluatedOp::CompoundPartition { .. }));
    let has_topo_mod = lowered_feats
        .iter()
        .any(|(_, _, _, _, op)| matches!(op, EvaluatedOp::Fillet { .. } | EvaluatedOp::Chamfer { .. }));
    let only_stl_obj = lowered_feats.iter().all(|(_, _, _, _, op)| is_stl_obj_import(op));
    let has_gear_op = lowered_feats
        .iter()
        .any(|(_, _, _, _, op)| matches!(op, EvaluatedOp::Gear { .. } | EvaluatedOp::GearRack { .. }));

    // Fast exact direct path for standalone procedural Gear / GearRack (+ optional Transforms):
    // preserves exact involute flank vertices and semantic face_ids without OBJ round-trip or OCCT fallback.
    let single_gear_only = !lowered_feats.is_empty()
        && matches!(lowered_feats[0].4, EvaluatedOp::Gear { .. } | EvaluatedOp::GearRack { .. })
        && lowered_feats.iter().skip(1).all(|(_, _, _, _, op)| matches!(op, EvaluatedOp::Transform { .. }));
    if single_gear_only {
        let mut gmesh = build_evaluated_gear_mesh(&lowered_feats[0].4).map_err(|e| format!("{}: {e}", lowered_feats[0].1))?;
        for (_, _, _, _, op) in lowered_feats.iter().skip(1) {
            if let EvaluatedOp::Transform { translate, rot_deg, scale: s } = op {
                transform_points(&mut gmesh.verts, *translate, *rot_deg, *s);
            }
        }
        let crease = asset.mesh_spec.as_ref().map_or(DEFAULT_CREASE_ANGLE, |m| m.crease_angle);
        let (edge_pts, edge_segs, edge_ids, vertices) = extract_crease_edges(&gmesh.verts, &gmesh.tris, crease);
        let props = mass_props_from_tris(&gmesh.verts, &gmesh.tris);
        let (regions_3d, brep_obj_path) = if need_solids {
            let obj_path = write_cached_obj(&gmesh.verts, &gmesh.tris, &gmesh.face_ids)?;
            let solid = Solid::new(&[FeFeature {
                op: FeBoolOp::Union,
                shape: FeShape::SurfaceMesh { path: obj_path.clone(), scale: 1.0, offset: [0.0; 3], crease },
            }])?;
            (vec![(lowered_feats[0].2, solid)], Some(obj_path))
        } else {
            (Vec::new(), None)
        };
        let preview = PreviewMesh {
            verts: gmesh.verts,
            tris: gmesh.tris,
            face_ids: gmesh.face_ids,
            face_names: asset.persistent_face_names.clone(),
            edge_pts,
            edge_segs,
            edge_ids,
            vertices,
            open_profiles: BTreeMap::new(),
            props,
            used_occt: false,
        };
        return Ok(EvalOutcome {
            preview,
            warnings,
            used_occt: false,
            brep_obj_path,
            regions_3d,
            ..Default::default()
        });
    }

    // Attempt OCCT B-rep evaluation for 3D features when available (skip for pure STL/OBJ import or Gear ops)
    if cad_available() && !only_stl_obj && !has_gear_op {
        let occt_res: Result<(CadShape, CadMassProps, crate::chrono::cad::CadTessellation), String> = (|| {
            let mut acc: Option<CadShape> = None;
            let mut occt_by_reg: BTreeMap<u32, CadShape> = BTreeMap::new();
            let mut shapes_by_id: HashMap<u32, CadShape> = HashMap::new();

            let combine_regions = |map: &mut BTreeMap<u32, CadShape>| -> Result<Option<CadShape>, String> {
                let mut iter = std::mem::take(map).into_values();
                let Some(mut combined) = iter.next() else {
                    return Ok(None);
                };
                for extra in iter {
                    combined = match combined.boolean(&extra, CadBoolOp::Partition) {
                        Ok(p) => p,
                        Err(_) => combined.boolean(&extra, CadBoolOp::Fuse)?,
                    };
                }
                Ok(Some(combined))
            };

            for (fid, ctx, rid, eff_op, op) in &lowered_feats {
                match op {
                    EvaluatedOp::Transform { translate, rot_deg, scale: s } => {
                        if is_multi_reg && !has_compound && acc.is_none() {
                            if occt_by_reg.is_empty() {
                                return Err(format!("{ctx}: Transform before any solid"));
                            }
                            let mut next = BTreeMap::new();
                            for (r, sh) in occt_by_reg {
                                next.insert(r, sh.transformed(*translate, *rot_deg, *s)?);
                            }
                            occt_by_reg = next;
                        } else {
                            let cur = acc.take().ok_or_else(|| format!("{ctx}: Transform before any solid"))?;
                            acc = Some(cur.transformed(*translate, *rot_deg, *s)?);
                        }
                        if has_compound {
                            let mut transformed_map = HashMap::with_capacity(shapes_by_id.len());
                            for (tid, shape) in shapes_by_id.drain() {
                                transformed_map.insert(tid, shape.transformed(*translate, *rot_deg, *s)?);
                            }
                            shapes_by_id = transformed_map;
                        }
                    }
                    EvaluatedOp::Fillet { edge_ids, radius } => {
                        if is_multi_reg && !has_compound && acc.is_none() {
                            acc = combine_regions(&mut occt_by_reg)?;
                        }
                        let cur = acc.take().ok_or_else(|| format!("{ctx}: Fillet before any solid"))?;
                        acc = Some(cur.fillet(edge_ids, *radius)?);
                    }
                    EvaluatedOp::Chamfer { edge_ids, dist } => {
                        if is_multi_reg && !has_compound && acc.is_none() {
                            acc = combine_regions(&mut occt_by_reg)?;
                        }
                        let cur = acc.take().ok_or_else(|| format!("{ctx}: Chamfer before any solid"))?;
                        acc = Some(cur.chamfer(edge_ids, *dist)?);
                    }
                    EvaluatedOp::CompoundPartition { targets } => {
                        let mut parts = Vec::new();
                        for tid in targets {
                            if let Some(s) = shapes_by_id.get(tid) {
                                parts.push(s);
                            }
                        }
                        if parts.len() >= 2 {
                            let mut p = parts[0].boolean(parts[1], CadBoolOp::Partition)?;
                            for extra in parts.iter().skip(2) {
                                p = p.boolean(extra, CadBoolOp::Partition)?;
                            }
                            acc = Some(p);
                        }
                    }
                    other => {
                        let s = eval_3d_shape_occt(other, env, all_assets).map_err(|e| format!("{ctx}: {e}"))?;
                        if has_compound {
                            let pr = eval_3d_shape_occt(other, env, all_assets).map_err(|e| format!("{ctx}: {e}"))?;
                            shapes_by_id.insert(*fid, pr);
                        }
                        if is_multi_reg && !has_compound && acc.is_none() {
                            let entry = occt_by_reg.remove(rid);
                            let combined = match entry {
                                None => s,
                                Some(prev) => {
                                    let cop = match eff_op {
                                        BoolOpOrMod::Union | BoolOpOrMod::Modify => CadBoolOp::Fuse,
                                        BoolOpOrMod::Subtract => CadBoolOp::Cut,
                                        BoolOpOrMod::Intersect => CadBoolOp::Common,
                                        BoolOpOrMod::Partition => CadBoolOp::Partition,
                                    };
                                    prev.boolean(&s, cop)?
                                }
                            };
                            occt_by_reg.insert(*rid, combined);
                        } else {
                            acc = Some(match acc.take() {
                                None => s,
                                Some(prev) => {
                                    let cop = match eff_op {
                                        BoolOpOrMod::Union | BoolOpOrMod::Modify => CadBoolOp::Fuse,
                                        BoolOpOrMod::Subtract => CadBoolOp::Cut,
                                        BoolOpOrMod::Intersect => CadBoolOp::Common,
                                        BoolOpOrMod::Partition => CadBoolOp::Partition,
                                    };
                                    prev.boolean(&s, cop)?
                                }
                            });
                        }
                    }
                }
            }
            if acc.is_none() && !occt_by_reg.is_empty() {
                acc = combine_regions(&mut occt_by_reg)?;
            }
            let shape = acc.ok_or_else(|| "OCCT evaluation produced no solid".to_string())?;
            let props = shape.mass_props()?;
            let trace_i = props.inertia[0] + props.inertia[1] + props.inertia[2];
            let diag = if props.volume > 1e-30 && trace_i > 0.0 {
                (6.0 * trace_i / props.volume).sqrt()
            } else {
                props.area.max(0.0).sqrt().max(props.volume.max(0.0).cbrt()).max(1e-6)
            };
            let defl = (diag * 0.002).max(1e-9);
            let tess = shape.tessellate(defl)?;
            Ok((shape, props, tess))
        })();

        match occt_res {
            Ok((shape, props, tess)) => {
                let crease = asset.mesh_spec.as_ref().map_or(DEFAULT_CREASE_ANGLE, |m| m.crease_angle);
                let mut regions_3d = Vec::new();
                let mut brep_obj_path = None;
                let mut brep_path = None;
                if is_multi_reg || need_solids {
                    if let Ok(bytes) = shape.to_brep_bytes()
                        && !bytes.is_empty()
                        && let Ok(p) = write_cached_brep(&bytes)
                    {
                        brep_path = Some(p);
                    }
                    let (mut built_regs, reg_feats_saved) =
                        match build_rust_3d_regions(&lowered_feats, env, all_assets, &mut warnings) {
                            Ok((r, saved, _)) => (r, saved),
                            Err(e) => {
                                warnings.push(e);
                                (Vec::new(), Vec::new())
                            }
                        };
                    if built_regs.is_empty() || has_topo_mod {
                        let obj_path = write_cached_obj(&tess.verts, &tess.tris, &tess.face_ids)?;
                        let occt_feat = FeFeature {
                            op: FeBoolOp::Intersect,
                            shape: FeShape::SurfaceMesh {
                                path: obj_path.clone(),
                                scale: 1.0,
                                offset: [0.0; 3],
                                crease,
                            },
                        };
                        if built_regs.is_empty() {
                            if distinct_rids.len() > 1 {
                                warnings.push(format!(
                                    "multi-region 3D Rust fallback could not build {} separate region solids and collapsed into a single region",
                                    distinct_rids.len()
                                ));
                            }
                            let mut uf = occt_feat;
                            uf.op = FeBoolOp::Union;
                            let rid = distinct_rids.iter().next().copied().unwrap_or(0);
                            built_regs = vec![(rid, Solid::new(&[uf])?)];
                        } else if reg_feats_saved.len() <= 1 {
                            let rid = reg_feats_saved.first().map(|(id, _)| *id).unwrap_or(0);
                            let mut uf = occt_feat;
                            uf.op = FeBoolOp::Union;
                            built_regs = vec![(rid, Solid::new(&[uf])?)];
                        } else {
                            let mut clipped = Vec::with_capacity(reg_feats_saved.len());
                            for (rid, mut rfeats) in reg_feats_saved {
                                rfeats.push(occt_feat.clone());
                                clipped.push((rid, Solid::new(&rfeats)?));
                            }
                            built_regs = clipped;
                        }
                        brep_obj_path = Some(obj_path);
                    }
                    regions_3d = built_regs;
                }

                let preview = PreviewMesh {
                    verts: tess.verts,
                    tris: tess.tris,
                    face_ids: tess.face_ids,
                    face_names: asset.persistent_face_names.clone(),
                    edge_pts: tess.edge_pts,
                    edge_segs: tess.edge_segs,
                    edge_ids: tess.edge_ids,
                    vertices: tess.vertices,
                    open_profiles: BTreeMap::new(),
                    props,
                    used_occt: true,
                };
                return Ok(EvalOutcome {
                    preview,
                    warnings,
                    used_occt: true,
                    brep_obj_path,
                    brep_path,
                    regions_3d,
                    ..Default::default()
                });
            }
            Err(err) => {
                if !only_stl_obj && !lowered_feats.iter().any(|(_, _, _, _, op)| is_stl_obj_import(op)) {
                    warnings.push(format!("OCCT evaluation fell back to Rust CSG: {err}"));
                }
            }
        }
    } else if !only_stl_obj && has_topo_mod {
        if has_gear_op {
            warnings.push("Fillet/Chamfer modifiers are not supported on procedural Gear/GearRack meshes".into());
        } else {
            warnings.push("Fillet/Chamfer modifiers skipped because OCCT CAD kernel is unavailable".into());
        }
    }

    // Pure-Rust fallback preview & mass properties
    let (regions_3d, _, all_feats) = build_rust_3d_regions(&lowered_feats, env, all_assets, &mut warnings)?;
    if regions_3d.is_empty() {
        return Err(warnings
            .first()
            .cloned()
            .unwrap_or_else(|| format!("failed to evaluate 3D GeometryAsset '{}'", asset.name)));
    }
    let crease = asset.mesh_spec.as_ref().map_or(DEFAULT_CREASE_ANGLE, |m| m.crease_angle);

    let mut is_imported_surf = false;
    let (verts, tris, face_ids) = if all_feats.len() == 1
        && let FeShape::SurfaceMesh { path, scale: sc, offset, crease: cr } = &all_feats[0].shape
    {
        is_imported_surf = true;
        let use_crease = if asset.mesh_spec.is_some() { crease } else { *cr };
        let surf = read_surface_patches(path, use_crease)?;
        let v: Vec<V3> = surf.verts.iter().map(|&p| add(scale(p, *sc), *offset)).collect();
        (v, surf.tris, surf.patch_of)
    } else {
        let union_solid = Solid::new(&all_feats)?;
        marching_tets_preview(&union_solid, crease)?
    };

    let (edge_pts, edge_segs, edge_ids, vertices) = extract_crease_edges(&verts, &tris, crease);
    let props = if let Some(analytic) = single_3d_primitive_mass_props(&lowered_feats) {
        analytic
    } else {
        let open_edges = mesh_open_edge_count(&tris);
        if is_imported_surf && open_edges > 0 {
            warnings.push(format!(
                "imported surface mesh is not watertight ({open_edges} open/non-manifold edge(s)); mass properties may be inaccurate"
            ));
        }
        mass_props_from_tris(&verts, &tris)
    };
    let preview = PreviewMesh {
        verts,
        tris,
        face_ids,
        face_names: asset.persistent_face_names.clone(),
        edge_pts,
        edge_segs,
        edge_ids,
        vertices,
        open_profiles: BTreeMap::new(),
        props,
        used_occt: false,
    };
    Ok(EvalOutcome { preview, warnings, used_occt: false, brep_obj_path: None, regions_3d, ..Default::default() })
}

// ------------------------------------------------------------------ Marching-tetrahedra preview & mass properties

/// Extracts a closed manifold surface triangle mesh from `solid` on a background Kuhn 6-tet grid.
fn marching_tets_preview(solid: &Solid, crease_deg: f64) -> Result<IndexedSurface, String> {
    let bb = solid.bbox();
    if !bb.is_valid() {
        return Err("empty 3D solid bounding box".into());
    }
    let diag = bb.diag().max(1e-6);
    let pad = 0.08 * diag;
    let lo = sub(bb.lo, [pad; 3]);
    let hi = add(bb.hi, [pad; 3]);
    let target_h = (diag / 26.0).max(1e-6);
    let nx = ((hi[0] - lo[0]) / target_h).ceil().clamp(6.0, 28.0) as usize;
    let ny = ((hi[1] - lo[1]) / target_h).ceil().clamp(6.0, 28.0) as usize;
    let nz = ((hi[2] - lo[2]) / target_h).ceil().clamp(6.0, 28.0) as usize;
    let dx = (hi[0] - lo[0]) / nx as f64;
    let dy = (hi[1] - lo[1]) / ny as f64;
    let dz = (hi[2] - lo[2]) / nz as f64;

    let vid = |i: usize, j: usize, k: usize| ((i * (ny + 1) + j) * (nz + 1) + k) as u32;
    let total = (nx + 1) * (ny + 1) * (nz + 1);
    let mut gpos = vec![[0.0; 3]; total];
    let mut gsdf = vec![0.0f64; total];
    for i in 0..=nx {
        for j in 0..=ny {
            for k in 0..=nz {
                let id = vid(i, j, k) as usize;
                let p = [lo[0] + i as f64 * dx, lo[1] + j as f64 * dy, lo[2] + k as f64 * dz];
                gpos[id] = p;
                gsdf[id] = solid.sdf(p);
            }
        }
    }

    let mut verts: Vec<V3> = Vec::new();
    let mut edge_map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let emit_oriented = |a: u32, b: u32, c: u32, out_ref: V3, verts: &[V3], tris: &mut Vec<[u32; 3]>| {
        let pa = verts[a as usize];
        let pb = verts[b as usize];
        let pc = verts[c as usize];
        let n = cross(sub(pb, pa), sub(pc, pa));
        let cen = scale(add(add(pa, pb), pc), 1.0 / 3.0);
        if dot(n, sub(out_ref, cen)) >= 0.0 {
            tris.push([a, b, c]);
        } else {
            tris.push([a, c, b]);
        }
    };

    let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                for pm in perms {
                    let mut cur = [i, j, k];
                    let mut t = [vid(i, j, k), 0, 0, 0];
                    for s in 0..3 {
                        cur[pm[s]] += 1;
                        t[s + 1] = vid(cur[0], cur[1], cur[2]);
                    }
                    let mut ins = Vec::with_capacity(4);
                    let mut outs = Vec::with_capacity(4);
                    for v in t {
                        if gsdf[v as usize] <= 0.0 {
                            ins.push(v);
                        } else {
                            outs.push(v);
                        }
                    }
                    match (ins.len(), outs.len()) {
                        (1, 3) => {
                            let u = ins[0];
                            let c0 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, u, outs[0]);
                            let c1 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, u, outs[1]);
                            let c2 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, u, outs[2]);
                            let out_ref = scale(
                                add(add(gpos[outs[0] as usize], gpos[outs[1] as usize]), gpos[outs[2] as usize]),
                                1.0 / 3.0,
                            );
                            emit_oriented(c0, c1, c2, out_ref, &verts, &mut tris);
                        }
                        (3, 1) => {
                            let v = outs[0];
                            let c0 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, ins[0], v);
                            let c1 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, ins[1], v);
                            let c2 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, ins[2], v);
                            emit_oriented(c0, c1, c2, gpos[v as usize], &verts, &mut tris);
                        }
                        (2, 2) => {
                            let (i0, i1) = (ins[0], ins[1]);
                            let (o0, o1) = (outs[0], outs[1]);
                            let c00 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, i0, o0);
                            let c01 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, i0, o1);
                            let c10 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, i1, o0);
                            let c11 = marching_cut(solid, &gpos, &gsdf, &mut verts, &mut edge_map, i1, o1);
                            let out_ref = scale(add(gpos[o0 as usize], gpos[o1 as usize]), 0.5);
                            emit_oriented(c00, c01, c11, out_ref, &verts, &mut tris);
                            emit_oriented(c00, c11, c10, out_ref, &verts, &mut tris);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if tris.is_empty() {
        return Err("3D preview surface extraction produced no triangles".into());
    }
    let face_ids = segment_triangles(&verts, &tris, crease_deg, MIN_PATCH_AREA_FRACTION);
    Ok((verts, tris, face_ids))
}

fn marching_cut(
    solid: &Solid,
    gpos: &[V3],
    gsdf: &[f64],
    verts: &mut Vec<V3>,
    edge_map: &mut HashMap<(u32, u32), u32>,
    u: u32,
    v: u32,
) -> u32 {
    let key = (u.min(v), u.max(v));
    if let Some(&id) = edge_map.get(&key) {
        return id;
    }
    let (a, b) = (gpos[key.0 as usize], gpos[key.1 as usize]);
    let (fa, fb) = (gsdf[key.0 as usize], gsdf[key.1 as usize]);
    let denom = fa - fb;
    let t = if denom.abs() > 1e-30 { (fa / denom).clamp(1e-4, 1.0 - 1e-4) } else { 0.5 };
    let mut p = add(a, scale(sub(b, a), t));
    p = solid.project(p, dist(a, b));
    let id = verts.len() as u32;
    verts.push(p);
    edge_map.insert(key, id);
    id
}

fn extract_crease_edges(
    verts: &[V3],
    tris: &[[u32; 3]],
    crease_deg: f64,
) -> (Vec<V3>, Vec<[u32; 2]>, Vec<u32>, Vec<V3>) {
    let cos_thr = crease_deg.clamp(1.0, 179.0).to_radians().cos();
    let normals: Vec<V3> = tris
        .iter()
        .map(|t| {
            let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
            unit(cross(sub(b, a), sub(c, a)))
        })
        .collect();
    let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            edge_tris.entry((a.min(b), a.max(b))).or_default().push(ti);
        }
    }
    let mut edge_pts = Vec::new();
    let mut edge_segs = Vec::new();
    let mut edge_ids = Vec::new();
    let mut pt_map: HashMap<u32, u32> = HashMap::new();
    let mut adj: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
    let mut raw_segs: Vec<(u32, u32)> = Vec::new();
    let mut sorted_edges: Vec<_> = edge_tris.into_iter().collect();
    sorted_edges.sort_unstable_by_key(|(k, _)| *k);
    for ((u, v), list) in sorted_edges {
        let sharp = list.len() == 1 || (list.len() == 2 && dot(normals[list[0]], normals[list[1]]) < cos_thr);
        if sharp {
            let iu = *pt_map.entry(u).or_insert_with(|| {
                let id = edge_pts.len() as u32;
                edge_pts.push(verts[u as usize]);
                id
            });
            let iv = *pt_map.entry(v).or_insert_with(|| {
                let id = edge_pts.len() as u32;
                edge_pts.push(verts[v as usize]);
                id
            });
            let si = raw_segs.len();
            raw_segs.push((u, v));
            edge_segs.push([iu, iv]);
            adj.entry(u).or_default().push((v, si));
            adj.entry(v).or_default().push((u, si));
        }
    }

    // Chain contiguous degree-2 sharp segments into continuous `edge_ids` between corners.
    edge_ids.resize(raw_segs.len(), 0);
    let mut visited_seg = vec![false; raw_segs.len()];
    let mut next_eid = 0u32;
    let corners: Vec<u32> = adj.iter().filter(|(_, nbrs)| nbrs.len() != 2).map(|(&v, _)| v).collect();

    for &start_v in &corners {
        let Some(nbrs) = adj.get(&start_v) else { continue };
        for &(mut cur_v, mut seg_i) in nbrs {
            if visited_seg[seg_i] {
                continue;
            }
            let eid = next_eid;
            next_eid += 1;
            let mut prev_v = start_v;
            loop {
                visited_seg[seg_i] = true;
                edge_ids[seg_i] = eid;
                let Some(cur_nbrs) = adj.get(&cur_v) else { break };
                if cur_nbrs.len() != 2 {
                    break;
                }
                let next = cur_nbrs
                    .iter()
                    .find(|&&(nv, si)| !visited_seg[si] && nv != prev_v)
                    .or_else(|| cur_nbrs.iter().find(|&&(_, si)| !visited_seg[si]));
                match next {
                    Some(&(nv, nsi)) => {
                        prev_v = cur_v;
                        cur_v = nv;
                        seg_i = nsi;
                    }
                    None => break,
                }
            }
        }
    }
    // Any remaining unvisited sharp segments belong to closed degree-2 loops
    for start_si in 0..raw_segs.len() {
        if visited_seg[start_si] {
            continue;
        }
        let eid = next_eid;
        next_eid += 1;
        let (mut prev_v, mut cur_v) = raw_segs[start_si];
        let mut seg_i = start_si;
        loop {
            visited_seg[seg_i] = true;
            edge_ids[seg_i] = eid;
            let Some(cur_nbrs) = adj.get(&cur_v) else { break };
            let next = cur_nbrs
                .iter()
                .find(|&&(nv, si)| !visited_seg[si] && nv != prev_v)
                .or_else(|| cur_nbrs.iter().find(|&&(_, si)| !visited_seg[si]));
            match next {
                Some(&(nv, nsi)) => {
                    prev_v = cur_v;
                    cur_v = nv;
                    seg_i = nsi;
                }
                None => break,
            }
        }
    }

    let vertices: Vec<V3> = corners.into_iter().map(|v| verts[v as usize]).collect();
    (edge_pts, edge_segs, edge_ids, vertices)
}

/// Counts edges in `tris` that do not appear exactly twice with opposite orientation.
pub fn mesh_open_edge_count(tris: &[[u32; 3]]) -> usize {
    let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *counts.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    counts.values().filter(|&&c| c != 2).count()
}

/// Computes exact divergence-theorem volume, surface area, centroid, and centroid-centered inertia
/// tensor (`[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`, unit density, Chrono/OCCT negative-product convention:
/// `Ixy = -∫ x y dV`) for a closed oriented triangle mesh (Mirtich 1996 / Tonon 2004).
pub fn mass_props_from_tris(verts: &[V3], tris: &[[u32; 3]]) -> CadMassProps {
    let mut area = 0.0;
    let mut vol6 = 0.0;
    let mut m1 = [0.0; 3];
    for t in tris {
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let n = cross(sub(b, a), sub(c, a));
        area += 0.5 * norm(n);
        let dv6 = dot(a, n);
        vol6 += dv6;
        let s = add(add(a, b), c);
        m1 = add(m1, scale(s, dv6));
    }
    let vol = vol6 / 6.0;
    if vol.abs() < 1e-30 {
        return CadMassProps { volume: 0.0, area, centroid: [0.0; 3], inertia: [0.0; 6] };
    }
    let centroid = scale(m1, 1.0 / (4.0 * vol6));
    // Shift origin to centroid before second-moment accumulation to eliminate cancellation error
    let (mut p_xx, mut p_yy, mut p_zz, mut p_xy, mut p_xz, mut p_yz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for t in tris {
        let a = sub(verts[t[0] as usize], centroid);
        let b = sub(verts[t[1] as usize], centroid);
        let c = sub(verts[t[2] as usize], centroid);
        let vk = dot(a, cross(sub(b, a), sub(c, a))) / 6.0;
        let f = vk / 20.0;
        let s = add(add(a, b), c);
        p_xx += f * (a[0] * a[0] + b[0] * b[0] + c[0] * c[0] + s[0] * s[0]);
        p_yy += f * (a[1] * a[1] + b[1] * b[1] + c[1] * c[1] + s[1] * s[1]);
        p_zz += f * (a[2] * a[2] + b[2] * b[2] + c[2] * c[2] + s[2] * s[2]);
        p_xy += f * (a[0] * a[1] + b[0] * b[1] + c[0] * c[1] + s[0] * s[1]);
        p_xz += f * (a[0] * a[2] + b[0] * b[2] + c[0] * c[2] + s[0] * s[2]);
        p_yz += f * (a[1] * a[2] + b[1] * b[2] + c[1] * c[2] + s[1] * s[2]);
    }
    let sign = if vol < 0.0 { -1.0 } else { 1.0 };
    CadMassProps {
        volume: vol.abs(),
        area,
        centroid,
        inertia: [
            sign * (p_yy + p_zz),
            sign * (p_xx + p_zz),
            sign * (p_xx + p_yy),
            -sign * p_xy,
            -sign * p_xz,
            -sign * p_yz,
        ],
    }
}

// ------------------------------------------------------------------ temp file materialization

fn cache_user_tag() -> String {
    let raw = std::env::var("USER").or_else(|_| std::env::var("USERNAME")).unwrap_or_else(|_| "default".into());
    let clean: String =
        raw.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    if clean.is_empty() { "default".into() } else { clean }
}

fn geom_cache_dir() -> Result<std::path::PathBuf, String> {
    let dir = std::env::temp_dir().join(format!("omp_geom_cache_{}", cache_user_tag()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("failed to create geometry cache dir: {e}"))?;
    Ok(dir)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if path.exists() {
        return Ok(());
    }
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = path.parent().ok_or_else(|| "cache path missing parent dir".to_string())?;
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("cache");
    let tid =
        format!("{:?}", std::thread::current().id()).chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>();
    let tmp = dir.join(format!("{fname}.tmp.{}.{tid}.{seq}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("failed to write temp cache file: {e}"))?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => {
            prune_cache_dir(dir, MAX_GEOM_CACHE_BYTES);
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if e.kind() == std::io::ErrorKind::AlreadyExists || path.exists() {
                Ok(())
            } else {
                Err(format!("failed to commit cached file: {e}"))
            }
        }
    }
}

fn prune_cache_dir(dir: &Path, max_bytes: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.contains(".tmp.")
        {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        total = total.saturating_add(len);
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        files.push((mtime, len, p));
    }
    if total <= max_bytes {
        return;
    }
    files.sort_by_key(|(t, _, _)| *t);
    let target = (max_bytes * 3) / 4;
    for (_, len, p) in files {
        if total <= target {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

/// Formats an indexed triangle mesh with optional `g face_<id>` groups as a Wavefront OBJ string.
pub(crate) fn format_obj_string(verts: &[V3], tris: &[[u32; 3]], face_ids: &[u32]) -> String {
    use std::fmt::Write;
    let mut obj = String::with_capacity(verts.len() * 44 + tris.len() * 28);
    for v in verts {
        let _ = writeln!(&mut obj, "v {:.15e} {:.15e} {:.15e}", v[0], v[1], v[2]);
    }
    let mut cur_face = u32::MAX;
    for (ti, t) in tris.iter().enumerate() {
        let fid = face_ids.get(ti).copied().unwrap_or(0);
        if fid != cur_face {
            cur_face = fid;
            let _ = writeln!(&mut obj, "g face_{fid}");
        }
        let _ = writeln!(&mut obj, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    obj
}

fn hash_tri_mesh_binary(verts: &[V3], tris: &[[u32; 3]], face_ids: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(&(verts.len() as u64).to_le_bytes());
    for v in verts {
        for c in v {
            h.update(&c.to_le_bytes());
        }
    }
    h.update(&(tris.len() as u64).to_le_bytes());
    for t in tris {
        for i in t {
            h.update(&i.to_le_bytes());
        }
    }
    h.update(&(face_ids.len() as u64).to_le_bytes());
    for &f in face_ids {
        h.update(&f.to_le_bytes());
    }
    h.finish_hex()
}

/// Writes an indexed triangle mesh with `g face_<id>` groups to a content-hashed `.obj` file,
/// hashing binary mesh data before formatting and writing atomically only on cache miss.
pub fn write_cached_obj(verts: &[V3], tris: &[[u32; 3]], face_ids: &[u32]) -> Result<String, String> {
    let hash = hash_tri_mesh_binary(verts, tris, face_ids);
    let path = geom_cache_dir()?.join(format!("mesh_{}.obj", &hash[..24]));
    if !path.exists() {
        let obj = format_obj_string(verts, tris, face_ids);
        write_atomic(&path, obj.as_bytes())?;
    }
    Ok(path.to_string_lossy().to_string())
}

/// Writes OpenCASCADE B-rep bytes to a content-hashed `.brep` file in the geometry cache.
pub fn write_cached_brep(bytes: &[u8]) -> Result<String, String> {
    let hash = sha256_hex(bytes);
    let path = geom_cache_dir()?.join(format!("shape_{}.brep", &hash[..24]));
    if !path.exists() {
        write_atomic(&path, bytes)?;
    }
    Ok(path.to_string_lossy().to_string())
}

/// Returns a readable filesystem path for an [`ImportSource`] (materializing embedded base64 payload if set).
pub fn materialize_import_file(src: &ImportSource) -> Result<String, String> {
    if src.embedded_b64.is_some() {
        let ext = Path::new(&src.path).extension().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or("bin");
        if let Some(ref expected) = src.sha256
            && expected.len() >= 24
        {
            let fast_path = geom_cache_dir()?.join(format!("import_{}.{}", &expected[..24], ext));
            if fast_path.exists() {
                return Ok(fast_path.to_string_lossy().to_string());
            }
        }
        if let Some((bytes, hash)) = src.embedded_bytes_with_hash()? {
            let path = geom_cache_dir()?.join(format!("import_{}.{}", &hash[..24], ext));
            write_atomic(&path, &bytes)?;
            return Ok(path.to_string_lossy().to_string());
        }
    }
    if src.path.is_empty() {
        return Err("import source has neither file path nor embedded bytes".into());
    }
    Ok(src.path.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_mat_diff(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> f64 {
        let mut m = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                m = m.max((a[i][j] - b[i][j]).abs());
            }
        }
        m
    }

    #[test]
    fn euler_from_matrix_round_trips() {
        let fixed = [
            [0.0, 0.0, 35.0],
            [0.0, 0.0, -125.0],
            [0.0, 30.0, 0.0],
            [0.0, 90.0, 0.0],
            [0.0, -90.0, 0.0],
            [25.0, 90.0, 40.0],
            [-17.0, -90.0, 63.0],
            [42.0, 0.0, 0.0],
            [-73.0, 0.0, 0.0],
            [15.0, -40.0, 110.0],
        ];
        for deg in fixed {
            let r = rot_matrix(deg);
            let e = euler_from_matrix(r);
            let r2 = rot_matrix(e);
            assert!(max_mat_diff(r, r2) < 1e-12, "round-trip failed for {deg:?} -> {e:?}");
        }
        // 50 deterministic random angle triples
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || -> f64 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let u = (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / ((1u64 << 53) as f64);
            (u - 0.5) * 360.0
        };
        for _ in 0..50 {
            let deg = [next_f(), 0.5 * next_f(), next_f()];
            let r = rot_matrix(deg);
            let e = euler_from_matrix(r);
            let r2 = rot_matrix(e);
            assert!(max_mat_diff(r, r2) < 1e-12, "random round-trip failed for {deg:?} -> {e:?}");
        }
    }

    #[test]
    fn eval_gear_and_rack_watertight_and_transformed() {
        let env = empty_env();
        let cases = [
            r#"{"type":"Gear","gear_kind":"External","tooth_form":"Helical","teeth":20,"module_m":0.004,"helix_angle_deg":15.0,"face_width_m":0.02,"bore_radius_m":0.01,"center":[0.1,-0.2,0.05],"rot_deg":[0.0,0.0,30.0]}"#,
            r#"{"type":"Gear","gear_kind":"Internal","tooth_form":"Spur","teeth":48,"module_m":0.003,"face_width_m":0.018,"ha_star":0.8,"rim_thickness_m":0.0}"#,
            r#"{"type":"Gear","gear_kind":"Bevel","tooth_form":"Spur","teeth":18,"mate_teeth":36,"module_m":0.004,"shaft_angle_deg":90.0,"face_width_m":0.015}"#,
            r#"{"type":"GearRack","n_teeth":10,"module_m":0.004,"face_width_m":0.02,"backing_height_m":0.012,"center":[0.0,0.05,0.0]}"#,
        ];
        for (idx, json) in cases.iter().enumerate() {
            let op: GeomOp = serde_json::from_str(json).unwrap();
            let asset = GeometryAsset {
                id: idx as u32 + 1,
                name: format!("gear_case_{idx}"),
                dim: GeomDim::D3,
                features: vec![GeomFeature {
                    id: 1,
                    name: "primary".into(),
                    enabled: true,
                    op: BoolOpOrMod::Union,
                    region: None,
                    shape: op,
                }],
                ..Default::default()
            };
            let out = eval_asset(&asset, &env, None).unwrap();
            assert!(!out.preview.verts.is_empty());
            assert!(!out.preview.tris.is_empty());
            assert_eq!(out.preview.face_ids.len(), out.preview.tris.len());
            assert_eq!(mesh_open_edge_count(&out.preview.tris), 0);
            assert!(out.preview.props.volume > 0.0);
            assert!(out.preview.props.inertia[2] > 0.0);
            assert_eq!(out.regions_3d.len(), 1);
            assert!(out.brep_obj_path.is_some());
        }
    }
}
