//! Cached single- and multi-region FE meshing for [`GeometryAsset`], element quality checks,
//! and topological / geometric interface node & facet resolution with [`NodeOverride`] persistence.

use super::convert::to_fe_part_env;
use super::eval::{EvalOutcome, asset_eval_fingerprint, eval_asset_cached, materialize_import_file, write_cached_obj};
use super::{
    BoolOpOrMod, GeomDim, GeomEntityKind, GeomInterfaceDef, GeomOp, GeomSelector, GeometryAsset, MeshPreset,
    MeshQuality, MeshSpec, NodeOverride, ParamEnv, PreviewMesh, eval_v3,
};
use crate::fe::cache::KeyedOnce;
use crate::fe::geom::{V3, add, cross, dist, dot, norm, scale, sub, unit};
use crate::fe::mesh2d::mesh_multiregion_2d;
use crate::fe::mesh3d::{hex_gauss_jacobian, hex_scaled_jacobian, mesh_multiregion_3d, tet_quality};
use crate::fe::{
    self, Area, BFace, BoolOp as FeBoolOp, ElemShape, FePart, Feature as FeFeature, Mesh, MeshParams,
    Selector as FeSelector, Shape as FeShape,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

fn geom_mesh_cache() -> &'static KeyedOnce<Arc<Mesh>> {
    static CACHE: OnceLock<KeyedOnce<Arc<Mesh>>> = OnceLock::new();
    CACHE.get_or_init(|| KeyedOnce::new(64))
}

/// Converts a [`GeometryAsset`]'s `MeshSpec` (or sensible default) into `fe::MeshParams`.
pub fn asset_mesh_params(asset: &GeometryAsset) -> MeshParams {
    spec_to_params(asset.dim, &asset.effective_mesh_spec())
}

fn round_sig(x: f64, sig: u32) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return x;
    }
    let exp = x.log10().floor() as i32;
    let scale = 10f64.powi(sig as i32 - 1 - exp);
    (x * scale).round() / scale
}

/// Extracts `(char_diag, min_extent, feature_thickness)` from an evaluated geometry outcome.
fn outcome_geom_scales(dim: GeomDim, outcome: &EvalOutcome) -> (f64, f64, f64) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut n_pts = 0usize;
    let mut visit = |p: [f64; 3]| {
        if p.iter().all(|v| v.is_finite()) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
            n_pts += 1;
        }
    };
    for &p in &outcome.preview.verts {
        visit(p);
    }
    for &p in &outcome.preview.edge_pts {
        visit(p);
    }
    for &p in &outcome.preview.vertices {
        visit(p);
    }
    for c in &outcome.curves_1d {
        for &p in c {
            visit(p);
        }
    }
    if n_pts == 0 {
        return (1.0, 0.2, 0.2);
    }
    let ext = [(hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0), (hi[2] - lo[2]).max(0.0)];
    let diag = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt().max(1e-6);

    match dim {
        GeomDim::D1 => {
            let mut total_len = 0.0f64;
            let mut min_seg = f64::INFINITY;
            if !outcome.curves_1d.is_empty() {
                for pts in &outcome.curves_1d {
                    let mut c_len = 0.0;
                    for w in pts.windows(2) {
                        let d = dist(w[0], w[1]);
                        if d.is_finite() && d > 1e-12 {
                            c_len += d;
                        }
                    }
                    if c_len > 1e-12 {
                        total_len += c_len;
                        min_seg = min_seg.min(c_len);
                    }
                }
            } else {
                for &[a, b] in &outcome.preview.edge_segs {
                    if let (Some(&pa), Some(&pb)) =
                        (outcome.preview.edge_pts.get(a as usize), outcome.preview.edge_pts.get(b as usize))
                    {
                        let d = dist(pa, pb);
                        if d.is_finite() && d > 1e-12 {
                            total_len += d;
                        }
                    }
                }
            }
            let char_len = total_len.max(diag).max(1e-6);
            let t_feat = if min_seg.is_finite() { min_seg.clamp(char_len / 40.0, char_len) } else { char_len };
            (char_len, t_feat, t_feat)
        }
        GeomDim::D2 => {
            let min_ext = ext.iter().copied().filter(|&e| e > diag * 1e-5).fold(diag, f64::min);
            let mut perim = 0.0f64;
            for &[a, b] in &outcome.preview.edge_segs {
                if let (Some(&pa), Some(&pb)) =
                    (outcome.preview.edge_pts.get(a as usize), outcome.preview.edge_pts.get(b as usize))
                {
                    let d = dist(pa, pb);
                    if d.is_finite() {
                        perim += d;
                    }
                }
            }
            let area = outcome.preview.props.area;
            let t_hyd =
                if area.is_finite() && area > 1e-18 && perim > 1e-12 { (2.0 * area / perim) * 1.4 } else { min_ext };
            let t_feat = min_ext.min(t_hyd).clamp(diag / 80.0, diag);
            (diag, min_ext, t_feat)
        }
        GeomDim::D3 => {
            let min_ext = ext.iter().copied().filter(|&e| e > diag * 1e-5).fold(diag, f64::min);
            let vol = outcome.preview.props.volume;
            let area = outcome.preview.props.area;
            // Hydraulic thickness `2 * V / A` equals wall thickness `t` for thin plates/shells
            // and `L / 3` for a cube, capturing hollow/thin walls hidden inside the outer AABB.
            let t_hyd = if vol.is_finite() && vol > 1e-18 && area.is_finite() && area > 1e-18 {
                (2.0 * vol / area) * 1.35
            } else {
                min_ext
            };
            let t_feat = min_ext.min(t_hyd).clamp(diag / 80.0, diag);
            (diag, min_ext, t_feat)
        }
    }
}

/// Thin-wall thickness estimate for uniform hexahedral meshing: uses raw hydraulic thickness
/// `2 * V / A` (without the 1.35 inflation used for tetrahedra) and the minimum additive primitive
/// thickness from `outcome.regions_3d` when available.
fn outcome_hex_thickness(outcome: &EvalOutcome, diag: f64, min_ext: f64) -> f64 {
    let vol = outcome.preview.props.volume;
    let area = outcome.preview.props.area;
    let t_hyd_raw = if vol.is_finite() && vol > 1e-18 && area.is_finite() && area > 1e-18 {
        2.0 * vol / area
    } else {
        min_ext
    };
    let t_solid = outcome
        .regions_3d
        .iter()
        .filter_map(|(_, s)| s.min_union_thickness())
        .fold(f64::INFINITY, f64::min);
    min_ext.min(t_hyd_raw).min(t_solid).clamp(diag / 80.0, diag)
}

/// Inspects enabled additive (`Union` / `Partition`) 3D primitives in `asset.features` to detect
/// the thinnest structural wall or boss (e.g., a 14 mm crankshaft web attached to 50 mm journals)
/// that volume-averaged hydraulic thickness `2 * V / A` would overestimate.
fn asset_min_feature_thickness(asset: &GeometryAsset, env: &ParamEnv, diag: f64) -> Option<f64> {
    if asset.dim != GeomDim::D3 {
        return None;
    }
    let min_valid = (diag * 1e-4).max(1e-9);
    let mut best = f64::INFINITY;
    for f in &asset.features {
        if !f.enabled {
            continue;
        }
        if let GeomOp::Transform { scale, .. } = &f.shape {
            if let Ok(sc) = scale.eval(env)
                && sc.is_finite()
                && sc.abs() > 1e-9
                && best.is_finite()
            {
                best *= sc.abs();
            }
            continue;
        }
        if !matches!(f.op, BoolOpOrMod::Union | BoolOpOrMod::Partition) {
            continue;
        }
        let t = match &f.shape {
            GeomOp::Box { size, .. } => {
                let Ok(s) = eval_v3(size, env, "m") else { continue };
                s[0].abs().min(s[1].abs()).min(s[2].abs())
            }
            GeomOp::Cylinder { a, b, radius } => {
                let (Ok(pa), Ok(pb), Ok(r)) = (eval_v3(a, env, "m"), eval_v3(b, env, "m"), radius.eval_unit(env, "m"))
                else {
                    continue;
                };
                dist(pa, pb).min(2.0 * r.abs())
            }
            GeomOp::Cone { a, b, ra, rb } => {
                let (Ok(pa), Ok(pb), Ok(r0), Ok(r1)) =
                    (eval_v3(a, env, "m"), eval_v3(b, env, "m"), ra.eval_unit(env, "m"), rb.eval_unit(env, "m"))
                else {
                    continue;
                };
                dist(pa, pb).min(r0.abs() + r1.abs())
            }
            GeomOp::Sphere { radius, .. } => {
                let Ok(r) = radius.eval_unit(env, "m") else { continue };
                2.0 * r.abs()
            }
            GeomOp::Torus { minor, .. } => {
                let Ok(r) = minor.eval_unit(env, "m") else { continue };
                2.0 * r.abs()
            }
            GeomOp::Ellipsoid { semi, .. } => {
                let Ok(s) = eval_v3(semi, env, "m") else { continue };
                2.0 * s[0].abs().min(s[1].abs()).min(s[2].abs())
            }
            GeomOp::Extrude2D { dir, .. } => {
                let Ok(d) = eval_v3(dir, env, "m") else { continue };
                norm(d)
            }
            GeomOp::Gear { module_m, .. } | GeomOp::GearRack { module_m, .. } => {
                let Ok(m) = module_m.eval_unit(env, "m") else { continue };
                1.5 * m.abs()
            }
            _ => continue,
        };
        if t.is_finite() && t > min_valid {
            best = best.min(t);
        }
    }
    best.is_finite().then_some(best)
}

fn auto_mesh_params_inner(
    dim: GeomDim,
    outcome: &EvalOutcome,
    shape: ElemShape,
    preset: MeshPreset,
    extra_min_thickness: Option<f64>,
) -> (f64, f64, f64) {
    let (diag, min_ext, t_feat) = outcome_geom_scales(dim, outcome);

    // (div_3d, div_2d, div_1d, growth_2d3d, growth_1d, min_frac, thin_frac, thin_frac_hex, hex_budget, floor_div)
    let (div_3d, div_2d, div_1d, growth_2d3d, growth_1d, min_frac, thin_frac, thin_frac_hex, hex_budget, floor_div) =
        match preset {
            MeshPreset::VeryCoarse => (7.0, 8.0, 8.0, 2.00, 1.80, 0.70, 0.85, 0.42, 12_000.0, 45.0),
            MeshPreset::Coarse => (10.5, 13.0, 16.0, 1.85, 1.65, 0.60, 0.65, 0.36, 25_000.0, 65.0),
            MeshPreset::Medium => (15.5, 20.0, 28.0, 1.70, 1.55, 0.50, 0.50, 0.36, 30_000.0, 90.0),
            MeshPreset::Fine => (22.5, 32.0, 48.0, 1.55, 1.45, 0.42, 0.38, 0.32, 60_000.0, 120.0),
            MeshPreset::VeryFine => (31.0, 48.0, 80.0, 1.40, 1.30, 0.35, 0.28, 0.26, 120_000.0, 160.0),
        };

    let is_quadratic =
        matches!(shape, ElemShape::Seg3 | ElemShape::Tri6 | ElemShape::Quad8 | ElemShape::Tet10 | ElemShape::Hex20);
    let quad_scale = if is_quadratic { 1.35 } else { 1.0 };

    let (mut size, mut min_size, growth) = match dim {
        GeomDim::D1 => {
            let s = (diag / div_1d) * quad_scale;
            let ms = (s * min_frac).min(t_feat * thin_frac);
            (s, ms, growth_1d)
        }
        GeomDim::D2 => {
            let s = (diag / div_2d) * quad_scale;
            let ms = (s * min_frac).min(t_feat * thin_frac);
            (s, ms, growth_2d3d)
        }
        GeomDim::D3 => {
            let mut s = (diag / div_3d) * quad_scale;
            if shape.linear() == ElemShape::Hex8 {
                // Hex mesher uses `size` uniformly and requires core cells deeper than 0.4h on
                // both faces (`h <= t / 2.8 = 0.357 t` guarantees core cells under any lattice
                // shift). Bound `size` by the thin-section thickness while capping total element
                // count via `vol / hex_budget` so large thin sheets do not explode.
                let mut t_hex = outcome_hex_thickness(outcome, diag, min_ext);
                if let Some(ta) = extra_min_thickness {
                    t_hex = t_hex.min(ta.clamp(diag / 120.0, diag));
                }
                let vol = outcome.preview.props.volume;
                let vol_floor = if vol.is_finite() && vol > 1e-18 { (vol / hex_budget).cbrt() } else { 0.0 };
                let hex_floor = (diag / floor_div).max(vol_floor).max(1e-6);
                let hex_cap = (t_hex * thin_frac_hex * quad_scale).max(hex_floor);
                s = s.min(hex_cap);
            }
            let ms = (s * min_frac).min(t_feat * thin_frac * quad_scale);
            (s, ms, growth_2d3d)
        }
    };

    // Slightly tighten `min_size` for multi-region assets to resolve curved inter-region interfaces.
    if outcome.regions_3d.len() > 1 || outcome.regions_2d.len() > 1 {
        min_size *= 0.85;
    }

    let min_floor = (diag / floor_div).max(1e-7);
    size = round_sig(size.max(1e-6), 4);
    min_size = round_sig(min_size.max(min_floor).min(size), 4).min(size);
    (size, min_size, growth)
}

/// Automatically computes geometry-aware `(size, min_size, growth)` for a [`MeshPreset`] level
/// from the evaluated geometry's bounding box, hydraulic thin-wall thickness, dimension, and
/// element shape.
pub fn auto_mesh_params(dim: GeomDim, outcome: &EvalOutcome, shape: ElemShape, preset: MeshPreset) -> (f64, f64, f64) {
    auto_mesh_params_inner(dim, outcome, shape, preset, None)
}

/// Resolves effective [`MeshParams`] for `spec`, computing geometry-aware sizing whenever
/// `spec.preset` is `Some(preset)`.
pub fn resolve_mesh_params(dim: GeomDim, outcome: &EvalOutcome, spec: &MeshSpec) -> MeshParams {
    let mut p = spec_to_params(dim, spec);
    if let Some(preset) = spec.preset {
        let (size, min_size, growth) = auto_mesh_params(dim, outcome, p.shape, preset);
        p.size = size.max(1e-6);
        p.min_size = min_size.max(1e-7).min(p.size);
        p.growth = growth.max(1.0);
    }
    p
}

fn resolve_mesh_params_for_asset(
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    spec: &MeshSpec,
    env: &ParamEnv,
) -> MeshParams {
    let mut p = spec_to_params(asset.dim, spec);
    if let Some(preset) = spec.preset {
        let extra = if asset.dim == GeomDim::D3 && p.shape.linear() == ElemShape::Hex8 {
            let (diag, _, _) = outcome_geom_scales(asset.dim, outcome);
            asset_min_feature_thickness(asset, env, diag)
        } else {
            None
        };
        let (size, min_size, growth) = auto_mesh_params_inner(asset.dim, outcome, p.shape, preset, extra);
        p.size = size.max(1e-6);
        p.min_size = min_size.max(1e-7).min(p.size);
        p.growth = growth.max(1.0);
    }
    p
}

fn spec_to_params(dim: GeomDim, spec: &MeshSpec) -> MeshParams {
    let default_shape = match dim {
        GeomDim::D1 => ElemShape::Seg2,
        GeomDim::D2 => ElemShape::Tri3,
        GeomDim::D3 => ElemShape::Tet4,
    };
    let expected_dim = match dim {
        GeomDim::D1 => 1,
        GeomDim::D2 => 2,
        GeomDim::D3 => 3,
    };
    let size = spec.size.max(1e-6);
    let min_size = spec.min_size.max(1e-7).min(size);
    MeshParams {
        shape: if spec.shape.dim() == expected_dim { spec.shape } else { default_shape },
        size,
        min_size,
        growth: spec.growth.max(1.0),
    }
}

fn cache_key(
    asset: &GeometryAsset,
    spec: &MeshSpec,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Result<String, String> {
    let base = asset_eval_fingerprint(asset, env, all_assets, Some(spec))?;
    let ext_fp = crate::fe::external::settings_fingerprint(spec.backend);
    Ok(format!("{base}:ext={ext_fp:016x}"))
}

pub fn mesh_asset(asset: &GeometryAsset, env: &ParamEnv) -> Result<Arc<Mesh>, String> {
    let spec = asset.effective_mesh_spec();
    mesh_asset_with_spec(asset, &spec, env, None, None)
}

pub fn mesh_asset_cancellable(
    asset: &GeometryAsset,
    env: &ParamEnv,
    cancel: &Arc<AtomicBool>,
) -> Result<Arc<Mesh>, String> {
    let spec = asset.effective_mesh_spec();
    mesh_asset_with_spec(asset, &spec, env, None, Some(cancel))
}

pub fn mesh_asset_ready_with_assets(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) -> Option<Arc<Mesh>> {
    let spec = asset.effective_mesh_spec();
    let key = cache_key(asset, &spec, env, all_assets).ok()?;
    geom_mesh_cache().peek(&key)
}

pub fn mesh_asset_ready(asset: &GeometryAsset, env: &ParamEnv) -> Option<Arc<Mesh>> {
    mesh_asset_ready_with_assets(asset, env, None)
}

pub fn invalidate_mesh_cache(
    asset: &GeometryAsset,
    spec: &MeshSpec,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
) {
    if let Ok(key) = cache_key(asset, spec, env, all_assets) {
        geom_mesh_cache().remove(&key);
    }
}

pub fn mesh_asset_with_assets(
    asset: &GeometryAsset,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Arc<Mesh>, String> {
    let spec = asset.effective_mesh_spec();
    mesh_asset_with_spec(asset, &spec, env, all_assets, cancel)
}

/// Finds the triangles of the faces that have an element size of their own. Returns a warning for each face that no
/// longer exists.
fn locate_refined_faces(
    mesh: &Mesh,
    asset: &GeometryAsset,
    preview: &PreviewMesh,
    ext: &mut crate::fe::meshops::MeshExt,
) -> Vec<String> {
    let Some(sizing) = ext.sizing.as_mut().filter(|s| !s.faces.is_empty()) else { return Vec::new() };
    let probe = GeometryAsset {
        interfaces: sizing
            .faces
            .iter()
            .enumerate()
            .map(|(i, f)| GeomInterfaceDef {
                name: i.to_string(),
                entity_kind: GeomEntityKind::Face,
                selectors: vec![f.face.clone()],
                surface_only: true,
                frame_axis: None,
                default_domain: None,
            })
            .collect(),
        node_overrides: Vec::new(),
        ..asset.clone()
    };
    let resolved = resolve_interfaces(mesh, &probe, Some(preview)).unwrap_or_default();
    let facets = mesh.region_boundary_facets();
    let nc = mesh.facet_corners().max(1);
    let mut warnings = Vec::new();
    for (i, f) in sizing.faces.iter_mut().enumerate() {
        let picked = resolved.get(i).map(|r| r.facets.as_slice()).unwrap_or_default();
        f.tris = picked
            .iter()
            .filter_map(|&k| facets.get(k))
            .flat_map(|b| {
                let p: Vec<V3> = b.nodes[..nc.min(b.nodes.len())].iter().map(|&n| mesh.nodes[n as usize]).collect();
                let last = p.len().saturating_sub(1);
                // a 2D boundary edge is a triangle without area
                (1..last.max(2)).filter_map(move |k| Some([*p.first()?, *p.get(k)?, *p.get(k + 1).or(p.last())?]))
            })
            .collect();
        if f.tris.is_empty() {
            let name = match &f.face {
                GeomSelector::FaceName { name, .. } => name.clone(),
                other => format!("{other:?}"),
            };
            warnings.push(format!("sizing: face '{name}' is not on this geometry any more, so it is not refined"));
        }
    }
    warnings
}

pub fn mesh_asset_with_spec(
    asset: &GeometryAsset,
    spec: &MeshSpec,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Arc<Mesh>, String> {
    mesh_asset_with_spec_cancel(asset, spec, env, all_assets, cancel.map(|c| c.as_ref()))
}

pub fn mesh_asset_with_spec_cancel(
    asset: &GeometryAsset,
    spec: &MeshSpec,
    env: &ParamEnv,
    all_assets: Option<&[GeometryAsset]>,
    cancel: Option<&AtomicBool>,
) -> Result<Arc<Mesh>, String> {
    let key = cache_key(asset, spec, env, all_assets)?;
    for attempt in 0..8 {
        let res = geom_mesh_cache().try_get(&key, || {
            if !spec.enabled {
                return Err(format!("meshing is disabled on GeometryAsset '{}'", asset.name));
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(fe::CANCELLED.into());
            }
            if let Some(sw) = &spec.ext.sweep {
                if sw.profile_asset == asset.id {
                    return Err("sweep: a geometry cannot be swept from itself".into());
                }
                let profile = all_assets
                    .and_then(|a| a.iter().find(|x| x.id == sw.profile_asset))
                    .ok_or_else(|| format!("sweep: profile geometry #{} not found", sw.profile_asset))?;
                let pspec = profile.mesh_spec.clone().unwrap_or_else(|| MeshSpec::default_for(profile.dim));
                let pm = mesh_asset_with_spec_cancel(profile, &pspec, env, all_assets, cancel)?;
                return crate::fe::meshops::apply_sweep(&pm, sw).map(Arc::new);
            }
            let outcome = eval_asset_cached(asset, env, all_assets)?;
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(fe::CANCELLED.into());
            }
            let params = resolve_mesh_params_for_asset(asset, &outcome, spec, env);
            let m = build_mesh_from_outcome(asset, &outcome, &params, env, spec, cancel)?;
            if !spec.ext.is_active() {
                return Ok(m);
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(fe::CANCELLED.into());
            }
            let mut ext = spec.ext.clone();
            let lost = locate_refined_faces(&m, asset, &outcome.preview, &mut ext);
            let mut out = crate::fe::meshops::apply_ext((*m).clone(), &ext, params.size)?;
            out.warnings.extend(lost);
            Ok(Arc::new(out))
        });
        match res {
            Err(ref e)
                if e == fe::CANCELLED && !cancel.is_some_and(|c| c.load(Ordering::Relaxed)) && attempt + 1 < 8 =>
            {
                std::thread::yield_now();
                continue;
            }
            other => return other,
        }
    }
    Err(fe::CANCELLED.into())
}

fn count_invalid_hex(m: &Mesh) -> usize {
    if m.shape.linear() != ElemShape::Hex8 {
        return 0;
    }
    m.elems
        .iter()
        .filter(|e| {
            if e.len() < 8 {
                return true;
            }
            let pts = [
                m.nodes[e[0] as usize],
                m.nodes[e[1] as usize],
                m.nodes[e[2] as usize],
                m.nodes[e[3] as usize],
                m.nodes[e[4] as usize],
                m.nodes[e[5] as usize],
                m.nodes[e[6] as usize],
                m.nodes[e[7] as usize],
            ];
            hex_gauss_jacobian(&pts) <= 0.0
        })
        .count()
}

fn count_dropped_hex_cells(m: &Mesh) -> usize {
    if m.shape.linear() != ElemShape::Hex8 {
        return 0;
    }
    m.warnings
        .iter()
        .filter(|w| w.contains("too thin for the hexahedral core"))
        .map(|w| w.split_whitespace().next().and_then(|tok| tok.parse::<usize>().ok()).unwrap_or(1))
        .sum()
}

fn is_retryable_mesh_err(e: &str) -> bool {
    e.contains("too thin for hexahedra")
        || e.contains("too thin for the hexahedral core")
        || e.contains("produced no elements")
        || e.contains("produced no interior elements")
        || e.contains("zero elements")
        || e.contains("inverted hexahedral")
}

fn build_mesh_from_outcome(
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    env: &ParamEnv,
    spec: &MeshSpec,
    cancel: Option<&AtomicBool>,
) -> Result<Arc<Mesh>, String> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(fe::CANCELLED.into());
    }
    let first = build_mesh_once(asset, outcome, params, env, spec, cancel);
    let mut best_fallback: Option<((usize, usize), Arc<Mesh>)> = None;
    let first_err: String;

    match first {
        Ok(m) => {
            let (n_inv, n_drop) =
                if spec.auto_refine { (count_invalid_hex(&m), count_dropped_hex_cells(&m)) } else { (0, 0) };
            if !m.elems.is_empty() && n_inv == 0 && n_drop == 0 {
                return Ok(m);
            }
            if !spec.auto_refine {
                return if m.elems.is_empty() { Err("mesher produced zero elements".into()) } else { Ok(m) };
            }
            if !m.elems.is_empty() {
                best_fallback = Some(((n_inv, n_drop), m));
                first_err = if n_drop > 0 {
                    format!("{n_drop} grid cells of the part are too thin for the hexahedral core")
                } else {
                    "mesh contained inverted hexahedral element(s)".into()
                };
            } else {
                first_err = "mesher produced zero elements".into();
            }
        }
        Err(e) => {
            if !spec.auto_refine || e == fe::CANCELLED || !is_retryable_mesh_err(&e) {
                return Err(e);
            }
            first_err = e;
        }
    }

    // Progressive adaptive retry ladder: tighten size, min_size, and growth rate up to 3 times
    // when initial meshing fails with a size/thinness error, inverted hexahedra, or unmeshed
    // thin-core regions. For thin-walled solids (e.g., L-brackets or multi-thickness parts like
    // crankshaft webs), use the tightest thin-section thickness `t_hex` so a single retry lands
    // directly on a size that fits an interior hexahedral core (`h <= 0.35 * t_hex` guarantees
    // `t - 0.8h >= 2h` under any lattice shift) without wasting retries or exploding element counts.
    let (diag, min_ext, t_feat) = outcome_geom_scales(asset.dim, outcome);
    let t_hex = if asset.dim == GeomDim::D3 {
        let mut th = outcome_hex_thickness(outcome, diag, min_ext);
        if let Some(ta) = asset_min_feature_thickness(asset, env, diag) {
            th = th.min(ta.clamp(diag / 120.0, diag));
        }
        th
    } else {
        t_feat
    };
    let vol = outcome.preview.props.volume;
    let is_hex = params.shape.linear() == ElemShape::Hex8;
    let max_auto_hex_elems: f64 = if params.shape == ElemShape::Hex20 { 20_000.0 } else { 80_000.0 };
    let growth_floor = 1.30_f64.min(params.growth.max(1.0));

    let mut last_err = first_err.clone();
    let mut trial = *params;
    for attempt in 1..=3 {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(fe::CANCELLED.into());
        }
        let is_thin_hex =
            last_err.contains("too thin for hexahedra") || last_err.contains("too thin for the hexahedral core");
        let scale = if is_hex && !last_err.contains("too thin for hexahedra") { 0.65 } else { 0.5 };
        trial.size = (trial.size * scale).max(1e-6);
        if is_thin_hex {
            let thin_cap = (0.35 * t_hex).max(1e-6);
            trial.size = trial.size.min(thin_cap);
            if params.min_size > 0.0 && params.min_size < params.size {
                trial.size = trial.size.min(params.min_size);
            }
        }
        trial.min_size = (trial.min_size * scale).max(1e-7).min(trial.size);
        trial.growth = (trial.growth - 0.08).max(growth_floor);

        if is_hex
            && best_fallback.is_some()
            && vol.is_finite()
            && vol > 0.0
            && vol / (trial.size * trial.size * trial.size) > max_auto_hex_elems
        {
            break;
        }

        match build_mesh_once(asset, outcome, &trial, env, spec, cancel) {
            Ok(mut m_arc) => {
                let n_inv = count_invalid_hex(&m_arc);
                let n_drop = count_dropped_hex_cells(&m_arc);
                if !m_arc.elems.is_empty() && n_inv == 0 && n_drop == 0 {
                    Arc::make_mut(&mut m_arc).warnings.push(format!(
                        "auto-mesher refined element size {:.4} -> {:.4} m (attempt {attempt}) to recover a valid mesh",
                        params.size, trial.size
                    ));
                    return Ok(m_arc);
                }
                if !m_arc.elems.is_empty()
                    && best_fallback.as_ref().is_none_or(|(prev, _)| (n_inv, n_drop) < *prev)
                {
                    best_fallback = Some(((n_inv, n_drop), m_arc));
                }
                last_err = if n_drop > 0 {
                    format!("{n_drop} grid cells of the part are too thin for the hexahedral core")
                } else if best_fallback.is_some() {
                    "mesh contained inverted hexahedral element(s)".into()
                } else {
                    "mesher produced zero elements".into()
                };
            }
            Err(e) => {
                if e == fe::CANCELLED || !is_retryable_mesh_err(&e) {
                    return Err(e);
                }
                last_err = e;
            }
        }
    }

    if let Some(((best_inv, best_drop), mut m_arc)) = best_fallback {
        let msg = match (best_inv > 0, best_drop > 0) {
            (true, true) => {
                "auto-mesher retries could not eliminate all inverted or unmeshed thin-core hexahedra; try a finer preset or tetrahedral elements"
            }
            (true, false) => {
                "auto-mesher retries could not eliminate all inverted hexahedra; try a finer preset or tetrahedral elements"
            }
            (false, true) => {
                "auto-mesher retries could not mesh all thin regions with hexahedra; try a finer preset or tetrahedral elements"
            }
            (false, false) => unreachable!(),
        };
        Arc::make_mut(&mut m_arc).warnings.push(msg.into());
        return Ok(m_arc);
    }
    Err(first_err)
}

fn attach_region_and_warnings(mut m_arc: Arc<Mesh>, rid: u32, warnings: &[String]) -> Arc<Mesh> {
    let need_region =
        rid != 0 && (m_arc.elem_region.len() != m_arc.elems.len() || m_arc.elem_region.iter().any(|&r| r != rid));
    if need_region || !warnings.is_empty() {
        let m = Arc::make_mut(&mut m_arc);
        if need_region {
            m.elem_region = vec![rid; m.elems.len()];
        }
        if !warnings.is_empty() {
            m.warnings.extend(warnings.iter().cloned());
        }
    }
    m_arc
}

fn build_mesh_once(
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    env: &ParamEnv,
    spec: &MeshSpec,
    cancel: Option<&AtomicBool>,
) -> Result<Arc<Mesh>, String> {
    let is_premeshed_import = match asset.dim {
        GeomDim::D2 => outcome.imported_shell_mesh.is_some(),
        GeomDim::D3 => outcome.imported_volume_mesh.is_some(),
        GeomDim::D1 => false,
    };

    let mut fallback_warning: Option<String> = None;
    if !is_premeshed_import {
        match crate::fe::external::active_external_backend(spec.backend) {
            Ok(Some(_)) => match crate::fe::external::run_external_mesher(asset, outcome, params, spec, cancel) {
                Ok(mut m) => {
                    m.warnings.extend(outcome.warnings.iter().cloned());
                    return Ok(Arc::new(m));
                }
                Err(e) if e == fe::CANCELLED => return Err(e),
                Err(e) => {
                    if crate::fe::external::effective_mesher_settings().fallback_to_builtin {
                        fallback_warning = Some(format!(
                            "external mesher failed ({e}); falling back to built-in mesher"
                        ));
                    } else {
                        return Err(e);
                    }
                }
            },
            Ok(None) => {}
            Err(e) => {
                if crate::fe::external::effective_mesher_settings().fallback_to_builtin {
                    fallback_warning = Some(format!(
                        "external mesher unavailable ({e}); falling back to built-in mesher"
                    ));
                } else {
                    return Err(e);
                }
            }
        }
    }

    let mut mesh_arc = build_mesh_builtin_once(asset, outcome, params, env, spec, cancel)?;
    if let Some(warn) = fallback_warning {
        Arc::make_mut(&mut mesh_arc).warnings.push(warn);
    }
    Ok(mesh_arc)
}

fn build_mesh_builtin_once(
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    params: &MeshParams,
    env: &ParamEnv,
    spec: &MeshSpec,
    cancel: Option<&AtomicBool>,
) -> Result<Arc<Mesh>, String> {
    let run_fe = |part: &FePart| -> Result<Arc<Mesh>, String> {
        for attempt in 0..8 {
            let res = fe::mesh_with_cancel(part, params, cancel);
            match res {
                Err(ref e)
                    if e == fe::CANCELLED && !cancel.is_some_and(|c| c.load(Ordering::Relaxed)) && attempt + 1 < 8 =>
                {
                    std::thread::yield_now();
                    continue;
                }
                other => return other,
            }
        }
        Err(fe::CANCELLED.into())
    };

    match asset.dim {
        GeomDim::D1 => {
            if let Some(part) = to_fe_part_env(asset, env)
                && asset.effective_regions().len() <= 1
            {
                let rid = asset.effective_regions().first().map(|r| r.0).unwrap_or(0);
                return Ok(attach_region_and_warnings(run_fe(&part)?, rid, &outcome.warnings));
            }
            if outcome.curves_1d.is_empty() {
                return Err(format!("1D GeometryAsset '{}' produced no curves", asset.name));
            }
            // Mesh each curve region via `mesh1d` (stitched cleanly) and preserve region IDs
            let features: Vec<FeFeature> = outcome
                .curves_1d
                .iter()
                .map(|pts| FeFeature { op: FeBoolOp::Union, shape: FeShape::Polyline { pts: pts.clone() } })
                .collect();
            let part = FePart { dim: fe::PartDim::Line, features, plane: asset.plane, areas: Vec::new() };
            let mut m_arc = run_fe(&part)?;
            let m = Arc::make_mut(&mut m_arc);
            // Assign each 1D element to nearest source curve region
            let n_e = m.elems.len();
            let mut elem_reg = vec![0u32; n_e];
            for (ei, e) in m.elems.iter().enumerate() {
                let mid = scale(add(m.nodes[e[0] as usize], m.nodes[e[1] as usize]), 0.5);
                let mut best_r = 0u32;
                let mut best_d = f64::INFINITY;
                for (ci, pts) in outcome.curves_1d.iter().enumerate() {
                    let r = outcome.curve_regions_1d.get(ci).copied().unwrap_or(0);
                    for w in pts.windows(2) {
                        let d = point_seg_dist(mid, w[0], w[1]);
                        if d < best_d {
                            best_d = d;
                            best_r = r;
                        }
                    }
                }
                elem_reg[ei] = best_r;
            }
            m.elem_region = elem_reg;
            m.warnings.extend(outcome.warnings.clone());
            Ok(m_arc)
        }
        GeomDim::D2 => {
            if let Some(ref src) = outcome.imported_shell_mesh {
                let path = materialize_import_file(src)?;
                let part = FePart {
                    dim: fe::PartDim::Shell,
                    features: vec![FeFeature {
                        op: FeBoolOp::Union,
                        shape: FeShape::ShellMesh { path, scale: src.scale, offset: src.offset },
                    }],
                    plane: asset.plane,
                    areas: Vec::new(),
                };
                return Ok(attach_region_and_warnings(run_fe(&part)?, 0, &outcome.warnings));
            }
            if outcome.regions_2d.len() <= 1
                && let Some(part) = to_fe_part_env(asset, env)
            {
                let rid = outcome.regions_2d.first().map(|r| r.0).unwrap_or(0);
                return Ok(attach_region_and_warnings(run_fe(&part)?, rid, &outcome.warnings));
            }
            let mut m = mesh_multiregion_2d(&outcome.regions_2d, params, cancel)?;
            for n in m.nodes.iter_mut() {
                *n = asset.plane.to_world([n[0], n[1]]);
            }
            m.finalize();
            m.warnings.extend(outcome.warnings.clone());
            Ok(Arc::new(m))
        }
        GeomDim::D3 => {
            if let Some(ref src) = outcome.imported_volume_mesh {
                let path = materialize_import_file(src)?;
                let part = FePart {
                    dim: fe::PartDim::Solid,
                    features: vec![FeFeature {
                        op: FeBoolOp::Union,
                        shape: FeShape::VolumeMesh { path, scale: src.scale, offset: src.offset },
                    }],
                    plane: asset.plane,
                    areas: Vec::new(),
                };
                return Ok(attach_region_and_warnings(run_fe(&part)?, 0, &outcome.warnings));
            }
            if outcome.regions_3d.len() > 1 {
                let mut m = mesh_multiregion_3d(&outcome.regions_3d, params, cancel)?;
                m.warnings.extend(outcome.warnings.clone());
                return Ok(Arc::new(m));
            }
            // Single-region 3D: prefer exact analytic `FePart` meshing whenever `to_fe_part_env`
            // accepts all operations; OCCT-only operations fall back to cached surface OBJ.
            if let Some(part) = to_fe_part_env(asset, env) {
                let rid = outcome.regions_3d.first().map(|r| r.0).unwrap_or(0);
                return Ok(attach_region_and_warnings(run_fe(&part)?, rid, &outcome.warnings));
            }
            let obj_path = if let Some(ref p) = outcome.brep_obj_path {
                p.clone()
            } else if !outcome.preview.tris.is_empty() {
                write_cached_obj(&outcome.preview.verts, &outcome.preview.tris, &outcome.preview.face_ids)?
            } else {
                return Err("missing surface representation for 3D meshing".into());
            };
            let part = FePart {
                dim: fe::PartDim::Solid,
                features: vec![FeFeature {
                    op: FeBoolOp::Union,
                    shape: FeShape::SurfaceMesh {
                        path: obj_path,
                        scale: 1.0,
                        offset: [0.0; 3],
                        crease: spec.crease_angle,
                    },
                }],
                plane: asset.plane,
                areas: Vec::new(),
            };
            let rid = outcome.regions_3d.first().map(|r| r.0).unwrap_or(0);
            Ok(attach_region_and_warnings(run_fe(&part)?, rid, &outcome.warnings))
        }
    }
}

// ------------------------------------------------------------------ mesh quality evaluation

fn point_seg_dist(p: V3, a: V3, b: V3) -> f64 {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    if len2 < 1e-30 {
        return dist(p, a);
    }
    let t = (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0);
    dist(p, add(a, scale(ab, t)))
}

const POOR_QUALITY_THRESHOLD: f64 = 0.05;

fn tri_scaled_quality(a: V3, b: V3, c: V3, plane_n: Option<V3>) -> f64 {
    let e0 = sub(b, a);
    let e1 = sub(c, b);
    let e2 = sub(a, c);
    let s = dot(e0, e0) + dot(e1, e1) + dot(e2, e2);
    if s <= 1e-30 {
        0.0
    } else {
        let cr = cross(e0, sub(c, a));
        let area = match plane_n {
            Some(n) => 0.5 * dot(cr, n),
            None => 0.5 * norm(cr),
        };
        4.0 * 3.0f64.sqrt() * area / s
    }
}

fn quad_scaled_quality_3d(pts: &[V3], plane_n: Option<V3>) -> f64 {
    let ref_n = plane_n.unwrap_or_else(|| unit(cross(sub(pts[2], pts[0]), sub(pts[3], pts[1]))));
    let mut min_j = f64::INFINITY;
    for k in 0..4 {
        let cur = pts[k];
        let next = pts[(k + 1) % 4];
        let prev = pts[(k + 3) % 4];
        let u = sub(next, cur);
        let w = sub(prev, cur);
        let l = norm(u) * norm(w);
        if l <= 1e-30 {
            return 0.0;
        }
        let j = dot(ref_n, cross(u, w)) / l;
        min_j = min_j.min(j);
    }
    min_j
}

fn dominant_planar_shell_normal(mesh: &Mesh) -> Option<V3> {
    let lin = mesh.shape.linear();
    if lin.dim() != 2 || mesh.elems.is_empty() {
        return None;
    }
    let mut sum_n = [0.0; 3];
    for e in &mesh.elems {
        let cr = match lin {
            ElemShape::Tri3 if e.len() >= 3 => {
                let a = mesh.nodes[e[0] as usize];
                let b = mesh.nodes[e[1] as usize];
                let c = mesh.nodes[e[2] as usize];
                cross(sub(b, a), sub(c, a))
            }
            ElemShape::Quad4 if e.len() >= 4 => {
                let p0 = mesh.nodes[e[0] as usize];
                let p1 = mesh.nodes[e[1] as usize];
                let p2 = mesh.nodes[e[2] as usize];
                let p3 = mesh.nodes[e[3] as usize];
                cross(sub(p2, p0), sub(p3, p1))
            }
            _ => continue,
        };
        sum_n = add(sum_n, cr);
    }
    let len = norm(sum_n);
    if len <= 1e-24 {
        return None;
    }
    let n = scale(sum_n, 1.0 / len);
    // Treat as a planar 2D shell when every non-degenerate element lies in the same plane.
    for e in &mesh.elems {
        let cr = match lin {
            ElemShape::Tri3 if e.len() >= 3 => cross(
                sub(mesh.nodes[e[1] as usize], mesh.nodes[e[0] as usize]),
                sub(mesh.nodes[e[2] as usize], mesh.nodes[e[0] as usize]),
            ),
            ElemShape::Quad4 if e.len() >= 4 => cross(
                sub(mesh.nodes[e[2] as usize], mesh.nodes[e[0] as usize]),
                sub(mesh.nodes[e[3] as usize], mesh.nodes[e[1] as usize]),
            ),
            _ => continue,
        };
        let cn = norm(cr);
        if cn > 1e-24 && dot(scale(cr, 1.0 / cn), n).abs() < 0.985 {
            return None;
        }
    }
    Some(n)
}

fn tet_min_dihedral_deg(p: &[V3; 4]) -> f64 {
    let faces = [[1, 2, 3, 0], [0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]];
    let mut normals = [[0.0; 3]; 4];
    for (i, &[a, b, c, opp]) in faces.iter().enumerate() {
        let mut n = unit(cross(sub(p[b], p[a]), sub(p[c], p[a])));
        if dot(n, sub(p[opp], p[a])) > 0.0 {
            n = scale(n, -1.0);
        }
        normals[i] = n;
    }
    let mut min_deg = 180.0f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let d = (std::f64::consts::PI - dot(normals[i], normals[j]).clamp(-1.0, 1.0).acos()).to_degrees();
            min_deg = min_deg.min(d);
        }
    }
    min_deg
}

fn hex_min_dihedral_deg(p: &[V3]) -> f64 {
    let faces: [[usize; 4]; 6] = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
    let cen = scale(p[..8].iter().copied().fold([0.0; 3], add), 0.125);
    let mut normals = [[0.0; 3]; 6];
    for (i, f) in faces.iter().enumerate() {
        let mut n = unit(cross(sub(p[f[2]], p[f[0]]), sub(p[f[3]], p[f[1]])));
        if dot(n, sub(p[f[0]], cen)) < 0.0 {
            n = scale(n, -1.0);
        }
        normals[i] = n;
    }
    let adj_pairs = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (3, 4), (4, 5), (5, 2)];
    let mut min_deg = 180.0f64;
    for (i, j) in adj_pairs {
        let d = (std::f64::consts::PI - dot(normals[i], normals[j]).clamp(-1.0, 1.0).acos()).to_degrees();
        min_deg = min_deg.min(d);
    }
    min_deg
}

/// Evaluates minimum/mean scaled Jacobian and minimum dihedral angle (for 3D elements) on `mesh`.
pub fn compute_mesh_quality(mesh: &Mesh) -> MeshQuality {
    if mesh.elems.is_empty() {
        return MeshQuality {
            n_nodes: mesh.nodes.len(),
            n_elems: 0,
            min_jacobian: 0.0,
            mean_jacobian: 0.0,
            min_dihedral_deg: 0.0,
            warnings: vec!["mesh contains zero elements".into()],
        };
    }
    let lin = mesh.shape.linear();
    let plane_n = dominant_planar_shell_normal(mesh);
    let mut min_j = f64::INFINITY;
    let mut sum_j = 0.0;
    let mut min_dih = 180.0f64;
    let mut n_inv = 0usize;
    let mut n_poor = 0usize;

    for e in &mesh.elems {
        let j = match mesh.shape {
            ElemShape::Seg2 => {
                if dist(mesh.nodes[e[0] as usize], mesh.nodes[e[1] as usize]) > 1e-15 {
                    1.0
                } else {
                    0.0
                }
            }
            ElemShape::Seg3 => {
                let p0 = mesh.nodes[e[0] as usize];
                let p1 = mesh.nodes[e[1] as usize];
                if e.len() >= 3 {
                    let p2 = mesh.nodes[e[2] as usize];
                    if dist(p0, p2) > 1e-15 && dist(p2, p1) > 1e-15 && dot(sub(p2, p0), sub(p1, p2)) > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else if dist(p0, p1) > 1e-15 {
                    1.0
                } else {
                    0.0
                }
            }
            ElemShape::Tri3 => tri_scaled_quality(
                mesh.nodes[e[0] as usize],
                mesh.nodes[e[1] as usize],
                mesh.nodes[e[2] as usize],
                plane_n,
            ),
            ElemShape::Tri6 => {
                let p = |i: usize| mesh.nodes[e[i] as usize];
                let q_lin = tri_scaled_quality(p(0), p(1), p(2), plane_n);
                if e.len() >= 6 {
                    let sub_tris = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]];
                    sub_tris
                        .iter()
                        .fold(q_lin, |acc, &[a, b, c]| acc.min(tri_scaled_quality(p(a), p(b), p(c), plane_n)))
                } else {
                    q_lin
                }
            }
            ElemShape::Quad4 => {
                let pts = [
                    mesh.nodes[e[0] as usize],
                    mesh.nodes[e[1] as usize],
                    mesh.nodes[e[2] as usize],
                    mesh.nodes[e[3] as usize],
                ];
                quad_scaled_quality_3d(&pts, plane_n)
            }
            ElemShape::Quad8 => {
                let corners = [
                    mesh.nodes[e[0] as usize],
                    mesh.nodes[e[1] as usize],
                    mesh.nodes[e[2] as usize],
                    mesh.nodes[e[3] as usize],
                ];
                let mut q = quad_scaled_quality_3d(&corners, plane_n);
                if e.len() >= 8 {
                    let ref_n = plane_n
                        .unwrap_or_else(|| unit(cross(sub(corners[2], corners[0]), sub(corners[3], corners[1]))));
                    // Check corner tangent Jacobian against the adjacent mid-side nodes
                    let mid_pairs = [(4usize, 7usize), (5, 4), (6, 5), (7, 6)];
                    for (k, &(m_next, m_prev)) in mid_pairs.iter().enumerate() {
                        let cur = corners[k];
                        let u = sub(mesh.nodes[e[m_next] as usize], cur);
                        let w = sub(mesh.nodes[e[m_prev] as usize], cur);
                        let l = norm(u) * norm(w);
                        if l <= 1e-30 {
                            q = 0.0;
                            break;
                        }
                        q = q.min(dot(ref_n, cross(u, w)) / l);
                    }
                }
                q
            }
            ElemShape::Tet4 => {
                let pts = [
                    mesh.nodes[e[0] as usize],
                    mesh.nodes[e[1] as usize],
                    mesh.nodes[e[2] as usize],
                    mesh.nodes[e[3] as usize],
                ];
                min_dih = min_dih.min(tet_min_dihedral_deg(&pts));
                tet_quality(pts[0], pts[1], pts[2], pts[3])
            }
            ElemShape::Tet10 => {
                let p = |i: usize| mesh.nodes[e[i] as usize];
                let corners = [p(0), p(1), p(2), p(3)];
                min_dih = min_dih.min(tet_min_dihedral_deg(&corners));
                let mut q = tet_quality(corners[0], corners[1], corners[2], corners[3]);
                if e.len() >= 10 {
                    for &[a, b, c, d] in &[[0usize, 4, 6, 7], [4, 1, 5, 8], [6, 5, 2, 9], [7, 8, 9, 3]] {
                        q = q.min(tet_quality(p(a), p(b), p(c), p(d)));
                    }
                }
                q
            }
            ElemShape::Hex8 => {
                let pts: Vec<V3> = e[..8].iter().map(|&k| mesh.nodes[k as usize]).collect();
                min_dih = min_dih.min(hex_min_dihedral_deg(&pts));
                hex_scaled_jacobian(&pts).min(hex_gauss_jacobian(&pts))
            }
            ElemShape::Hex20 => {
                let pts: Vec<V3> = e[..8].iter().map(|&k| mesh.nodes[k as usize]).collect();
                min_dih = min_dih.min(hex_min_dihedral_deg(&pts));
                let mut q = hex_scaled_jacobian(&pts).min(hex_gauss_jacobian(&pts));
                if e.len() >= 20 {
                    let mid_corners = [
                        [0usize, 8, 11, 16],
                        [1, 9, 8, 17],
                        [2, 10, 9, 18],
                        [3, 11, 10, 19],
                        [4, 15, 12, 16],
                        [5, 12, 13, 17],
                        [6, 13, 14, 18],
                        [7, 14, 15, 19],
                    ];
                    for &[c, a, b, d] in &mid_corners {
                        let pc = mesh.nodes[e[c] as usize];
                        let e1 = sub(mesh.nodes[e[a] as usize], pc);
                        let e2 = sub(mesh.nodes[e[b] as usize], pc);
                        let e3 = sub(mesh.nodes[e[d] as usize], pc);
                        let l = norm(e1) * norm(e2) * norm(e3);
                        let jc = if l <= 0.0 { -1.0 } else { dot(e1, cross(e2, e3)) / l };
                        q = q.min(jc);
                    }
                }
                q
            }
        };
        min_j = min_j.min(j);
        sum_j += j;
        if j <= 0.0 {
            n_inv += 1;
        } else if j < POOR_QUALITY_THRESHOLD {
            n_poor += 1;
        }
    }

    let mut warnings = mesh.warnings.clone();
    if n_inv > 0 {
        warnings.push(format!("{n_inv} inverted or degenerate elements (min scaled Jacobian = {min_j:.3})"));
    } else if n_poor > 0 {
        warnings.push(format!(
            "{n_poor} poorly shaped elements (min scaled Jacobian = {min_j:.3} < {POOR_QUALITY_THRESHOLD})"
        ));
    }
    if lin.dim() == 3 && min_dih < 5.0 {
        warnings.push(format!("minimum dihedral angle is very small ({min_dih:.2} deg)"));
    }
    if lin.dim() < 3 {
        min_dih = 0.0;
    }

    MeshQuality {
        n_nodes: mesh.nodes.len(),
        n_elems: mesh.elems.len(),
        min_jacobian: if min_j.is_finite() { min_j } else { 0.0 },
        mean_jacobian: sum_j / mesh.elems.len() as f64,
        min_dihedral_deg: min_dih,
        warnings,
    }
}

// ------------------------------------------------------------------ topological hash & interface resolution

/// Deterministic FNV-1a 64-bit hash of mesh connectivity and region assignments (excludes float jitter).
pub fn mesh_topology_hash(mesh: &Mesh) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    };
    feed(mesh.nodes.len() as u64);
    feed(mesh.elems.len() as u64);
    feed(mesh.shape as u64);
    for (ei, e) in mesh.elems.iter().enumerate() {
        feed(e.len() as u64);
        for &n in e {
            feed(n as u64);
        }
        feed(mesh.elem_region_of(ei) as u64);
    }
    h
}

/// Captures exact node IDs AND positions so manual edits survive identical topology or remeshing.
pub fn record_node_override(
    mesh: &Mesh,
    iface_name: &str,
    add_nodes: Vec<u32>,
    remove_nodes: Vec<u32>,
) -> NodeOverride {
    let add_positions = add_nodes.iter().filter_map(|&n| mesh.nodes.get(n as usize).copied()).collect();
    let remove_positions = remove_nodes.iter().filter_map(|&n| mesh.nodes.get(n as usize).copied()).collect();
    NodeOverride {
        interface_name: iface_name.to_string(),
        topology_hash: Some(mesh_topology_hash(mesh)),
        add_nodes,
        remove_nodes,
        add_positions,
        remove_positions,
    }
}

/// Resolved node and boundary/interface facet set for one [`GeomInterfaceDef`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedInterface {
    pub name: String,
    pub nodes: Vec<u32>,
    pub auto_nodes: Vec<u32>,
    pub facets: Vec<usize>,
    pub unmapped_overrides: Vec<String>,
}

fn facet_corner_key(f: &BFace, nc: usize) -> [u32; 4] {
    let mut k = [u32::MAX; 4];
    let m = nc.min(4).min(f.nodes.len());
    k[..m].copy_from_slice(&f.nodes[..m]);
    k[..m].sort_unstable();
    k
}

fn dedup_facets_preserving(
    mesh: &Mesh,
    rb_facets: &[BFace],
    fs: Vec<usize>,
    nc: usize,
    auto_facet_by_key: &HashMap<[u32; 4], usize>,
    pref_regions: &HashSet<u32>,
    pref_normals: &[V3],
) -> Vec<usize> {
    let mut by_key: HashMap<[u32; 4], (u8, u8, u8, u32, u32, usize)> = HashMap::with_capacity(fs.len());
    for fi in fs {
        let Some(f) = rb_facets.get(fi) else {
            continue;
        };
        let key = facet_corner_key(f, nc);
        let reg = mesh.elem_region_of(f.elem as usize);
        let rank_auto = u8::from(auto_facet_by_key.get(&key).copied() != Some(fi));
        let rank_reg = if !pref_regions.is_empty() { u8::from(!pref_regions.contains(&reg)) } else { 1 };
        let rank_norm = if !pref_normals.is_empty() {
            let area = mesh.facet_area(f);
            u8::from(!pref_normals.iter().any(|&n| dot(area, unit(n)) >= 0.0))
        } else {
            1
        };
        let cand = (rank_auto, rank_reg, rank_norm, reg, f.elem, fi);
        by_key
            .entry(key)
            .and_modify(|best| {
                if cand < *best {
                    *best = cand;
                }
            })
            .or_insert(cand);
    }
    let mut out: Vec<usize> = by_key.into_values().map(|(_, _, _, _, _, fi)| fi).collect();
    out.sort_unstable();
    out
}

fn dedup_facets(mesh: &Mesh, rb_facets: &[BFace], fs: Vec<usize>, nc: usize) -> Vec<usize> {
    let mut by_key: HashMap<[u32; 4], (u32, u32, usize)> = HashMap::with_capacity(fs.len());
    for fi in fs {
        let Some(f) = rb_facets.get(fi) else {
            continue;
        };
        let key = facet_corner_key(f, nc);
        let cand = (mesh.elem_region_of(f.elem as usize), f.elem, fi);
        by_key
            .entry(key)
            .and_modify(|best| {
                if cand < *best {
                    *best = cand;
                }
            })
            .or_insert(cand);
    }
    let mut out: Vec<usize> = by_key.into_values().map(|(_, _, fi)| fi).collect();
    out.sort_unstable();
    out
}

fn dedup_facets_plane(mesh: &Mesh, rb_facets: &[BFace], fs: Vec<usize>, nc: usize, normal: V3) -> Vec<usize> {
    let n = unit(normal);
    let mut by_key: HashMap<[u32; 4], (f64, u32, u32, usize)> = HashMap::with_capacity(fs.len());
    for fi in fs {
        let Some(f) = rb_facets.get(fi) else {
            continue;
        };
        let key = facet_corner_key(f, nc);
        let align = dot(mesh.facet_area(f), n);
        let cand = (align, mesh.elem_region_of(f.elem as usize), f.elem, fi);
        by_key
            .entry(key)
            .and_modify(|best| {
                // Pick side most aligned with `normal`; break ties deterministically by lower region/elem.
                if cand.0 > best.0 + 1e-15
                    || ((cand.0 - best.0).abs() <= 1e-15 && (cand.1, cand.2, cand.3) < (best.1, best.2, best.3))
                {
                    *best = cand;
                }
            })
            .or_insert(cand);
    }
    let mut out: Vec<usize> = by_key.into_values().map(|(_, _, _, fi)| fi).collect();
    out.sort_unstable();
    out
}

/// BVH-backed triangle proximity accelerator (handles elongated CAD cylinder strip triangles in
/// `O(log N)` without spilling them into a brute-force fallback list).
struct SpatialTriGrid<'a> {
    verts: &'a [V3],
    tris: Vec<[u32; 3]>,
    bvh: fe::geom::Bvh,
}

impl<'a> SpatialTriGrid<'a> {
    fn new(verts: &'a [V3], tris: Vec<[u32; 3]>, pad: f64) -> Self {
        let mut bb = fe::geom::Aabb::empty();
        for t in &tris {
            for &k in t {
                if let Some(&p) = verts.get(k as usize) {
                    bb.add(p);
                }
            }
        }
        let diag = if bb.is_valid() { bb.diag() } else { pad.max(1e-6) };
        let ids: Vec<u32> = (0..tris.len() as u32).collect();
        let bvh = fe::geom::Bvh::build(verts, &tris, ids, diag);
        Self { verts, tris, bvh }
    }

    fn within_tol(&self, p: V3, tol: f64) -> bool {
        let mut hit = false;
        self.bvh.near(self.verts, &self.tris, p, tol, &mut |_ti| {
            hit = true;
        });
        hit
    }

    fn within_tol_with_normal(&self, p: V3, facet_n: Option<V3>, tol: f64, min_abs_dot: f64) -> bool {
        let mut hit = false;
        self.bvh.near(self.verts, &self.tris, p, tol, &mut |ti| {
            if hit {
                return;
            }
            if let Some(fnm) = facet_n {
                let t = self.tris[ti];
                let a = self.verts[t[0] as usize];
                let b = self.verts[t[1] as usize];
                let d = self.verts[t[2] as usize];
                let tn = cross(sub(b, a), sub(d, a));
                let tlen = norm(tn);
                if tlen > 1e-18 && (dot(fnm, tn) / tlen).abs() < min_abs_dot {
                    return;
                }
            }
            hit = true;
        });
        hit
    }
}

fn eval_geom_selectors_on_region_facets(
    mesh: &Mesh,
    asset: &GeometryAsset,
    sel: &GeomSelector,
    surface_only: bool,
    preview: Option<&PreviewMesh>,
    rb_facets: &[fe::BFace],
    bface_to_rb: &[usize],
) -> (Vec<u32>, Vec<usize>) {
    let remap_bf = |fs: Vec<usize>| -> Vec<usize> {
        fs.into_iter().filter_map(|fi| bface_to_rb.get(fi).copied()).filter(|&i| i != usize::MAX).collect()
    };
    let nc = mesh.facet_corners().max(1);
    let pdim = asset.dim.to_part_dim();
    let mesh_edge = mesh.mean_edge().max(1e-6);
    let diag = {
        let bb = mesh.bbox();
        norm(sub(bb.hi, bb.lo)).max(mesh_edge)
    };

    match sel {
        GeomSelector::Region { name } => {
            let Some(rid) = asset.region_index(Some(name)) else {
                return (Vec::new(), Vec::new());
            };
            let mut picked_nodes = HashSet::new();
            let mut picked_facets = Vec::new();
            if surface_only && pdim == fe::PartDim::Solid {
                for (fi, f) in rb_facets.iter().enumerate() {
                    if mesh.elem_region_of(f.elem as usize) == rid {
                        picked_facets.push(fi);
                        for &n in &f.nodes {
                            picked_nodes.insert(n);
                        }
                    }
                }
            } else {
                for &n in &mesh.nodes_in_region(rid) {
                    picked_nodes.insert(n);
                }
                for (fi, f) in rb_facets.iter().enumerate() {
                    if mesh.elem_region_of(f.elem as usize) == rid {
                        picked_facets.push(fi);
                    }
                }
            }
            let mut ns: Vec<u32> = picked_nodes.into_iter().collect();
            ns.sort_unstable();
            (ns, picked_facets)
        }
        GeomSelector::FaceName { name, .. } => {
            // Strict exact persistent-name resolution: NEVER silently fall back to hint_point or another face.
            let matched_fids: HashSet<u32> = if let Some(prev) = preview {
                super::eval::resolve_face_name_ids(prev, name).into_iter().collect()
            } else {
                asset
                    .persistent_face_names
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, n)| (n == name && !name.is_empty()).then_some(idx as u32))
                    .collect()
            };
            if matched_fids.is_empty() {
                return (Vec::new(), Vec::new());
            }
            if let Some(prev) = preview {
                let face_tris: Vec<[u32; 3]> = prev
                    .tris
                    .iter()
                    .zip(&prev.face_ids)
                    .filter(|(_, fid)| matched_fids.contains(fid))
                    .map(|(t, _)| *t)
                    .collect();
                if !face_tris.is_empty() {
                    let facet_h = |f: &BFace| -> f64 {
                        let mut mh = 0.0f64;
                        for k in 0..nc {
                            let a = mesh.nodes[f.nodes[k] as usize];
                            let b = mesh.nodes[f.nodes[(k + 1) % nc] as usize];
                            mh = mh.max(dist(a, b));
                        }
                        mh
                    };
                    let max_h = rb_facets.iter().map(&facet_h).fold(mesh_edge, f64::max);
                    let max_tol = (0.35 * max_h).max(0.25 * mesh_edge).max(1e-6 * diag);
                    let grid = SpatialTriGrid::new(&prev.verts, face_tris, max_tol);
                    let mut ns = HashSet::new();
                    let mut fs = Vec::new();
                    for (fi, f) in rb_facets.iter().enumerate() {
                        let fh = facet_h(f);
                        let tol = (0.35 * fh).max(0.25 * mesh_edge).max(1e-6 * diag);
                        let cen = scale(
                            f.nodes[..nc].iter().fold([0.0; 3], |a, &k| add(a, mesh.nodes[k as usize])),
                            1.0 / nc as f64,
                        );
                        let facet_n = if nc >= 3 {
                            let n = cross(
                                sub(mesh.nodes[f.nodes[1] as usize], mesh.nodes[f.nodes[0] as usize]),
                                sub(mesh.nodes[f.nodes[2] as usize], mesh.nodes[f.nodes[0] as usize]),
                            );
                            let l = norm(n);
                            (l > 1e-18).then(|| scale(n, 1.0 / l))
                        } else {
                            None
                        };
                        if grid.within_tol_with_normal(cen, facet_n, tol, 0.6)
                            && f.nodes[..nc].iter().all(|&n| grid.within_tol(mesh.nodes[n as usize], tol))
                        {
                            fs.push(fi);
                            for &n in &f.nodes {
                                ns.insert(n);
                            }
                        }
                    }
                    let fs = dedup_facets(mesh, rb_facets, fs, nc);
                    let mut out: Vec<u32> = ns.into_iter().collect();
                    out.sort_unstable();
                    return (out, fs);
                }
            }
            let sel_vec: Vec<FeSelector> =
                matched_fids.into_iter().map(|face| FeSelector::CadFace { feature: 0, face }).collect();
            let area = Area { name: String::new(), sel: sel_vec, surface_only };
            let (ns, fs) = mesh.select_area(&area, pdim);
            (ns, dedup_facets(mesh, rb_facets, remap_bf(fs), nc))
        }
        GeomSelector::CadFace { feature, face } => {
            // Try preview OCCT face match first if mesh lacks imported cad_face tags
            if mesh.cad_face.is_empty()
                && let Some(prev) = preview
            {
                let face_tris: Vec<[u32; 3]> =
                    prev.tris.iter().zip(&prev.face_ids).filter(|(_, fid)| **fid == *face).map(|(t, _)| *t).collect();
                if !face_tris.is_empty() {
                    let facet_h = |f: &BFace| -> f64 {
                        let mut mh = 0.0f64;
                        for k in 0..nc {
                            let a = mesh.nodes[f.nodes[k] as usize];
                            let b = mesh.nodes[f.nodes[(k + 1) % nc] as usize];
                            mh = mh.max(dist(a, b));
                        }
                        mh
                    };
                    let max_h = rb_facets.iter().map(&facet_h).fold(mesh_edge, f64::max);
                    let max_tol = (0.35 * max_h).max(0.25 * mesh_edge).max(1e-6 * diag);
                    let grid = SpatialTriGrid::new(&prev.verts, face_tris, max_tol);
                    let mut ns = HashSet::new();
                    let mut fs = Vec::new();
                    for (fi, f) in rb_facets.iter().enumerate() {
                        let fh = facet_h(f);
                        let tol = (0.35 * fh).max(0.25 * mesh_edge).max(1e-6 * diag);
                        let cen = scale(
                            f.nodes[..nc].iter().fold([0.0; 3], |a, &k| add(a, mesh.nodes[k as usize])),
                            1.0 / nc as f64,
                        );
                        let facet_n = if nc >= 3 {
                            let n = cross(
                                sub(mesh.nodes[f.nodes[1] as usize], mesh.nodes[f.nodes[0] as usize]),
                                sub(mesh.nodes[f.nodes[2] as usize], mesh.nodes[f.nodes[0] as usize]),
                            );
                            let l = norm(n);
                            (l > 1e-18).then(|| scale(n, 1.0 / l))
                        } else {
                            None
                        };
                        if grid.within_tol_with_normal(cen, facet_n, tol, 0.6)
                            && f.nodes[..nc].iter().all(|&n| grid.within_tol(mesh.nodes[n as usize], tol))
                        {
                            fs.push(fi);
                            for &n in &f.nodes {
                                ns.insert(n);
                            }
                        }
                    }
                    let fs = dedup_facets(mesh, rb_facets, fs, nc);
                    let mut out: Vec<u32> = ns.into_iter().collect();
                    out.sort_unstable();
                    return (out, fs);
                }
            }
            let area = Area {
                name: String::new(),
                sel: vec![FeSelector::CadFace { feature: *feature, face: *face }],
                surface_only,
            };
            let (ns, fs) = mesh.select_area(&area, pdim);
            (ns, dedup_facets(mesh, rb_facets, remap_bf(fs), nc))
        }
        GeomSelector::CadEdge { feature: _, edge } => {
            if let Some(prev) = preview {
                let segs: Vec<[u32; 2]> = prev
                    .edge_segs
                    .iter()
                    .zip(&prev.edge_ids)
                    .filter(|(_, eid)| **eid == *edge)
                    .map(|(s, _)| *s)
                    .collect();
                if !segs.is_empty() {
                    let tol = 0.5 * mesh_edge;
                    let boundary_only: HashSet<u32> = if surface_only && pdim == fe::PartDim::Solid {
                        rb_facets.iter().flat_map(|f| f.nodes.iter().copied()).collect()
                    } else {
                        HashSet::new()
                    };
                    let mut ns = Vec::new();
                    for (ni, &p) in mesh.nodes.iter().enumerate() {
                        if surface_only && pdim == fe::PartDim::Solid && !boundary_only.contains(&(ni as u32)) {
                            continue;
                        }
                        if segs.iter().any(|s| {
                            point_seg_dist(p, prev.edge_pts[s[0] as usize], prev.edge_pts[s[1] as usize]) <= tol
                        }) {
                            ns.push(ni as u32);
                        }
                    }
                    return (ns, Vec::new());
                }
            }
            (Vec::new(), Vec::new())
        }
        GeomSelector::CadVertex { feature: _, vertex } => {
            if let Some(prev) = preview
                && let Some(&target) = prev.vertices.get(*vertex as usize)
            {
                let area = Area { name: String::new(), sel: vec![FeSelector::Nearest { point: target }], surface_only };
                let (ns, fs) = mesh.select_area(&area, pdim);
                return (ns, dedup_facets(mesh, rb_facets, remap_bf(fs), nc));
            }
            (Vec::new(), Vec::new())
        }
        other => {
            // Plane / Box / Sphere / Nearest / All / Tangent / TangentEdge: map to `FeSelector`
            let plane_tol = |tol: f64| tol.max(1e-9 * (1.0 + diag));
            let fe_sel = match other {
                GeomSelector::Tangent { seed, angle_deg } => FeSelector::Tangent { seed: *seed, angle: *angle_deg },
                GeomSelector::TangentEdge { seed, angle_deg, crease } => {
                    FeSelector::TangentEdge { seed: *seed, angle: *angle_deg, crease: *crease }
                }
                GeomSelector::Plane { point, normal, tol } => {
                    FeSelector::Plane { point: *point, normal: *normal, tol: plane_tol(*tol) }
                }
                GeomSelector::Box { min, max } => FeSelector::Box { min: *min, max: *max },
                GeomSelector::Sphere { center, radius } => FeSelector::Sphere { center: *center, r: *radius },
                GeomSelector::Paint { pts, radius } => FeSelector::Paint { pts: pts.clone(), radius: *radius },
                GeomSelector::Nearest { point } => FeSelector::Nearest { point: *point },
                GeomSelector::All => FeSelector::All,
                _ => unreachable!(),
            };
            let area = Area { name: String::new(), sel: vec![fe_sel], surface_only };
            let (base_ns, base_fs) = mesh.select_area(&area, pdim);
            let mut picked_nodes: HashSet<u32> = base_ns.into_iter().collect();
            let mut fs: Vec<usize> = remap_bf(base_fs);

            // On multi-region meshes where `rb_facets` includes internal interfaces, also catch
            // internal interface nodes and facets lying inside geometric selectors.
            let multi_reg = rb_facets.len() != mesh.bfaces.len();
            if multi_reg
                && matches!(other, GeomSelector::Plane { .. } | GeomSelector::Box { .. } | GeomSelector::Sphere { .. })
            {
                let mut hit_nodes = HashSet::new();
                for f in rb_facets {
                    for &ni in &f.nodes {
                        let p = mesh.nodes[ni as usize];
                        let hit = match other {
                            GeomSelector::Plane { point, normal, tol } => {
                                let n = unit(*normal);
                                dot(sub(p, *point), n).abs() <= plane_tol(*tol)
                            }
                            GeomSelector::Box { min, max } => {
                                (0..3).all(|k| p[k] >= min[k] - 1e-12 && p[k] <= max[k] + 1e-12)
                            }
                            GeomSelector::Sphere { center, radius } => dist(p, *center) <= *radius,
                            _ => false,
                        };
                        if hit {
                            hit_nodes.insert(ni);
                            picked_nodes.insert(ni);
                        }
                    }
                }
                for (fi, f) in rb_facets.iter().enumerate() {
                    if f.nodes[..nc].iter().all(|n| hit_nodes.contains(n)) {
                        fs.push(fi);
                    }
                }
            }
            let fs = match other {
                GeomSelector::Plane { normal, .. } => dedup_facets_plane(mesh, rb_facets, fs, nc, *normal),
                _ => dedup_facets(mesh, rb_facets, fs, nc),
            };
            let mut ns: Vec<u32> = if matches!(other, GeomSelector::Plane { .. })
                && surface_only
                && pdim == fe::PartDim::Solid
                && !fs.is_empty()
            {
                let mut facet_nodes = HashSet::new();
                for &fi in &fs {
                    facet_nodes.extend(rb_facets[fi].nodes.iter().copied());
                }
                facet_nodes.into_iter().collect()
            } else {
                picked_nodes.into_iter().collect()
            };
            ns.sort_unstable();
            (ns, fs)
        }
    }
}

/// Resolves all [`GeomInterfaceDef`] selectors and [`NodeOverride`] adjustments on `mesh`.
pub fn resolve_interfaces(
    mesh: &Mesh,
    asset: &GeometryAsset,
    preview: Option<&PreviewMesh>,
) -> Result<Vec<ResolvedInterface>, String> {
    let rb_facets = mesh.region_boundary_facets();
    let nc = mesh.facet_corners().max(1);
    let pdim = asset.dim.to_part_dim();
    let bface_to_rb: Vec<usize> = if rb_facets.len() == mesh.bfaces.len() {
        (0..mesh.bfaces.len()).collect()
    } else {
        let mut rb_map: HashMap<[u32; 4], usize> = HashMap::with_capacity(rb_facets.len());
        for (ri, f) in rb_facets.iter().enumerate() {
            let key = facet_corner_key(f, nc);
            rb_map.entry(key).or_insert(ri);
        }
        mesh.bfaces
            .iter()
            .map(|f| {
                let key = facet_corner_key(f, nc);
                rb_map.get(&key).copied().unwrap_or(usize::MAX)
            })
            .collect()
    };
    let snap_tol = 0.25 * mesh.mean_edge().max(1e-6);
    let topo_hash = mesh_topology_hash(mesh);

    let mut out = Vec::with_capacity(asset.interfaces.len());
    for iface in &asset.interfaces {
        let mut auto_set: HashSet<u32> = HashSet::new();
        let mut facet_set: HashSet<usize> = HashSet::new();
        let mut auto_facet_by_key: HashMap<[u32; 4], usize> = HashMap::new();
        let mut pref_regions: HashSet<u32> = HashSet::new();
        let mut pref_normals: Vec<V3> = Vec::new();
        for sel in &iface.selectors {
            match sel {
                GeomSelector::Region { name } => {
                    if let Some(rid) = asset.region_index(Some(name)) {
                        pref_regions.insert(rid);
                    }
                }
                GeomSelector::Plane { normal, .. } => {
                    pref_normals.push(unit(*normal));
                }
                _ => {}
            }
            let (ns, fs) = eval_geom_selectors_on_region_facets(
                mesh,
                asset,
                sel,
                iface.surface_only,
                preview,
                &rb_facets,
                &bface_to_rb,
            );
            auto_set.extend(ns);
            for fi in fs {
                facet_set.insert(fi);
                if let Some(f) = rb_facets.get(fi) {
                    auto_facet_by_key.entry(facet_corner_key(f, nc)).or_insert(fi);
                }
            }
        }
        let mut auto_nodes: Vec<u32> = auto_set.iter().copied().collect();
        auto_nodes.sort_unstable();
        let mut final_set = auto_set;
        let mut unmapped = Vec::new();

        if let Some(ov) = asset.node_overrides.iter().find(|o| o.interface_name == iface.name) {
            let exact_topo = ov.topology_hash == Some(topo_hash);
            if exact_topo {
                for &rm in &ov.remove_nodes {
                    if (rm as usize) < mesh.nodes.len() {
                        final_set.remove(&rm);
                    } else {
                        unmapped.push(format!("override remove node {rm} out of range"));
                    }
                }
                for &ad in &ov.add_nodes {
                    if (ad as usize) < mesh.nodes.len() {
                        final_set.insert(ad);
                    } else {
                        unmapped.push(format!("override add node {ad} out of range"));
                    }
                }
            } else {
                // Topology changed: re-snap overrides spatially via a grid within `0.25 * mean_edge`.
                let cell = snap_tol.max(1e-9);
                let cell_of = |p: V3| -> [i32; 3] {
                    [
                        (p[0] / cell).floor().clamp(-1_000_000.0, 1_000_000.0) as i32,
                        (p[1] / cell).floor().clamp(-1_000_000.0, 1_000_000.0) as i32,
                        (p[2] / cell).floor().clamp(-1_000_000.0, 1_000_000.0) as i32,
                    ]
                };
                let mut node_grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
                if iface.surface_only && pdim == fe::PartDim::Solid {
                    let mut seen = HashSet::new();
                    for f in &rb_facets {
                        for &ni in &f.nodes {
                            if seen.insert(ni) {
                                node_grid.entry(cell_of(mesh.nodes[ni as usize])).or_default().push(ni);
                            }
                        }
                    }
                } else {
                    for (ni, &p) in mesh.nodes.iter().enumerate() {
                        node_grid.entry(cell_of(p)).or_default().push(ni as u32);
                    }
                }
                let find_nearest = |pos: V3| -> Option<(u32, f64)> {
                    let c = cell_of(pos);
                    let mut best: Option<(u32, f64)> = None;
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                if let Some(cand) = node_grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                                    for &ni in cand {
                                        let d = dist(mesh.nodes[ni as usize], pos);
                                        if d <= snap_tol && best.is_none_or(|(bn, bd)| (d, ni) < (bd, bn)) {
                                            best = Some((ni, d));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    best
                };
                if !ov.remove_positions.is_empty() {
                    for &pos in &ov.remove_positions {
                        if let Some((nid, _)) = find_nearest(pos) {
                            final_set.remove(&nid);
                        } else {
                            unmapped.push(format!(
                                "remove override near ({:.4}, {:.4}, {:.4}) exceeded snap tolerance {:.4}",
                                pos[0], pos[1], pos[2], snap_tol
                            ));
                        }
                    }
                } else {
                    for &rm in &ov.remove_nodes {
                        unmapped.push(format!("topology changed: remove node {rm} had no stored position"));
                    }
                }
                if !ov.add_positions.is_empty() {
                    for &pos in &ov.add_positions {
                        if let Some((nid, _)) = find_nearest(pos) {
                            final_set.insert(nid);
                        } else {
                            unmapped.push(format!(
                                "add override near ({:.4}, {:.4}, {:.4}) exceeded snap tolerance {:.4}",
                                pos[0], pos[1], pos[2], snap_tol
                            ));
                        }
                    }
                } else {
                    for &ad in &ov.add_nodes {
                        unmapped.push(format!("topology changed: add node {ad} had no stored position"));
                    }
                }
            }
        }

        let mut nodes: Vec<u32> = final_set.into_iter().collect();
        nodes.sort_unstable();

        // Update facet membership only if overrides actually changed node membership
        if nodes != auto_nodes {
            facet_set.clear();
            let final_lookup: HashSet<u32> = nodes.iter().copied().collect();
            let mut raw_fs = Vec::new();
            for (fi, f) in rb_facets.iter().enumerate() {
                if f.nodes[..nc].iter().all(|n| final_lookup.contains(n)) {
                    raw_fs.push(fi);
                }
            }
            facet_set.extend(dedup_facets_preserving(
                mesh,
                &rb_facets,
                raw_fs,
                nc,
                &auto_facet_by_key,
                &pref_regions,
                &pref_normals,
            ));
        }
        let mut facets: Vec<usize> = facet_set.into_iter().collect();
        facets.sort_unstable();

        out.push(ResolvedInterface {
            name: iface.name.clone(),
            nodes,
            auto_nodes,
            facets,
            unmapped_overrides: unmapped,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::convert::{box3d, line1d, rect2d};

    #[test]
    fn auto_mesh_presets_scale_and_refine_monotonically() {
        let env = ParamEnv::new();
        // Test across 3 orders of magnitude (5 mm, 0.2 m, 10 m) plus a thin plate
        let cases = [
            box3d("small_5mm", [0.0; 3], [0.005, 0.005, 0.005], [0.0; 3]),
            box3d("med_20cm", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]),
            box3d("large_10m", [0.0; 3], [10.0, 10.0, 10.0], [0.0; 3]),
            box3d("thin_plate", [0.0; 3], [1.0, 0.5, 0.02], [0.0; 3]),
        ];
        for asset in &cases {
            let outcome = eval_asset_cached(asset, &env, None).unwrap();
            let mut prev_size = f64::INFINITY;
            let mut prev_min = f64::INFINITY;
            let mut prev_growth = f64::INFINITY;
            for preset in MeshPreset::ALL {
                let (sz, msz, gr) = auto_mesh_params(asset.dim, &outcome, ElemShape::Tet4, preset);
                assert!(sz > 0.0 && msz > 0.0 && msz <= sz, "invalid sizes for {}: ({sz}, {msz})", asset.name);
                assert!(sz < prev_size, "size must strictly decrease across presets on {}", asset.name);
                assert!(msz <= prev_min, "min_size must not increase across presets on {}", asset.name);
                assert!(gr < prev_growth, "growth must strictly decrease across presets on {}", asset.name);
                prev_size = sz;
                prev_min = msz;
                prev_growth = gr;
            }
        }
        // Thin plate Medium min_size should adapt to the 0.02 m thickness (<= 0.015 m)
        let plate = box3d("thin_plate", [0.0; 3], [1.0, 0.5, 0.02], [0.0; 3]);
        let plate_out = eval_asset_cached(&plate, &env, None).unwrap();
        let (p_sz, p_msz, _) = auto_mesh_params(GeomDim::D3, &plate_out, ElemShape::Tet4, MeshPreset::Medium);
        assert!(p_msz <= 0.015 && p_msz < p_sz, "thin plate min_size should resolve thickness: ({p_sz}, {p_msz})");

        // Verify 1D, 2D, and 3D Medium preset actually produce valid positive-Jacobian meshes
        for (mut asset, shape) in [
            (line1d("beam", [0.0; 3], [2.0, 0.0, 0.0]), ElemShape::Seg2),
            (rect2d("shell", [0.0, 0.0], [1.0, 0.4], 0.0), ElemShape::Tri3),
            (box3d("block", [1.5, -0.5, 0.25], [0.005, 0.005, 0.005], [0.0; 3]), ElemShape::Tet4),
        ] {
            asset.mesh_spec = Some(MeshSpec { shape, preset: Some(MeshPreset::Medium), ..Default::default() });
            let mesh = mesh_asset(&asset, &env).unwrap();
            let qual = compute_mesh_quality(&mesh);
            assert!(qual.n_elems > 0, "expected elements for {}", asset.name);
            assert!(
                qual.min_jacobian > 0.0,
                "expected positive Jacobian for {}, got {}",
                asset.name,
                qual.min_jacobian
            );
        }
    }

    #[test]
    fn custom_spec_without_preset_honors_explicit_sizes() {
        let env = ParamEnv::new();
        let asset = box3d("explicit", [0.0; 3], [0.4, 0.2, 0.2], [0.0; 3]);
        let outcome = eval_asset_cached(&asset, &env, None).unwrap();
        let spec = MeshSpec {
            shape: ElemShape::Tet4,
            preset: None,
            size: 0.08,
            min_size: 0.04,
            growth: 1.45,
            ..Default::default()
        };
        let eff = resolve_mesh_params(GeomDim::D3, &outcome, &spec);
        assert!((eff.size - 0.08).abs() < 1e-12);
        assert!((eff.min_size - 0.04).abs() < 1e-12);
        assert!((eff.growth - 1.45).abs() < 1e-12);
    }

    #[test]
    fn adaptive_retry_recovers_from_overly_coarse_size() {
        let env = ParamEnv::new();
        let mut asset = box3d("retry_cyl", [0.0; 3], [0.2, 0.2, 0.04], [0.0; 3]);
        asset.features[0].shape = crate::geom::GeomOp::Cylinder {
            a: crate::geom::v3_num([0.0, 0.0, -0.02]),
            b: crate::geom::v3_num([0.0, 0.0, 0.02]),
            radius: crate::geom::ParamNum::Num(0.05),
        };
        // Overly coarse size relative to radius=0.05, height=0.04; adaptive retry with auto_refine recovers
        let spec = MeshSpec {
            shape: ElemShape::Hex8,
            preset: None,
            size: 0.12,
            min_size: 0.12,
            growth: 1.5,
            auto_refine: true,
            ..Default::default()
        };
        let mesh = mesh_asset_with_spec(&asset, &spec, &env, None, None).unwrap();
        assert!(!mesh.elems.is_empty(), "adaptive retry should produce non-empty mesh");
        assert!(
            mesh.warnings.iter().any(|w| w.contains("refined")),
            "expected adaptive retry warning in mesh.warnings, got: {:?}",
            mesh.warnings
        );
    }

    #[test]
    fn preset_growth_rates_and_hex_thin_wall_sizing() {
        let env = ParamEnv::new();
        assert!((MeshSpec::default().growth - 1.65).abs() < 1e-12);

        let plate = box3d("plate", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]);
        let plate_out = eval_asset_cached(&plate, &env, None).unwrap();
        let expected_3d = [2.00, 1.85, 1.70, 1.55, 1.40];
        for (preset, exp_g) in MeshPreset::ALL.into_iter().zip(expected_3d) {
            let (_, _, gr) = auto_mesh_params(GeomDim::D3, &plate_out, ElemShape::Tet4, preset);
            assert!((gr - exp_g).abs() < 1e-12, "3D {preset:?}: got {gr}, expected {exp_g}");
        }

        let beam = line1d("beam", [0.0; 3], [1.0, 0.0, 0.0]);
        let beam_out = eval_asset_cached(&beam, &env, None).unwrap();
        let expected_1d = [1.80, 1.65, 1.55, 1.45, 1.30];
        for (preset, exp_g) in MeshPreset::ALL.into_iter().zip(expected_1d) {
            let (_, _, gr) = auto_mesh_params(GeomDim::D1, &beam_out, ElemShape::Seg2, preset);
            assert!((gr - exp_g).abs() < 1e-12, "1D {preset:?}: got {gr}, expected {exp_g}");
        }

        // Crankshaft-like multi-thickness solid: two 14 mm webs joined by 50 mm journals.
        let mut crank = box3d("crank_thin_webs", [0.0, 0.0, 0.022], [0.2, 0.05, 0.014], [0.0; 3]);
        let id2 = crank.alloc_feature_id();
        crank.features.push(crate::geom::GeomFeature {
            id: id2,
            name: "Web rear".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Box {
                center: crate::geom::v3_num([0.0, 0.0, -0.022]),
                size: crate::geom::v3_num([0.2, 0.05, 0.014]),
                rot_deg: crate::geom::v3_num([0.0; 3]),
            },
        });
        let id3 = crank.alloc_feature_id();
        crank.features.push(crate::geom::GeomFeature {
            id: id3,
            name: "Main journal".into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape: GeomOp::Cylinder {
                a: crate::geom::v3_num([-0.1, 0.0, -0.07]),
                b: crate::geom::v3_num([-0.1, 0.0, 0.07]),
                radius: crate::geom::ParamNum::Num(0.025),
            },
        });
        let crank_out = eval_asset_cached(&crank, &env, None).unwrap();
        let (diag, _, _) = outcome_geom_scales(GeomDim::D3, &crank_out);
        let t_min = asset_min_feature_thickness(&crank, &env, diag).unwrap();
        assert!((t_min - 0.014).abs() < 1e-12, "expected 0.014 m web thickness, got {t_min}");

        let spec = MeshSpec { shape: ElemShape::Hex8, preset: Some(MeshPreset::Medium), ..Default::default() };
        let mp = resolve_mesh_params_for_asset(&crank, &crank_out, &spec, &env);
        assert!(
            mp.size <= 0.0055,
            "Hex8 Medium on 14 mm web crank should choose core-fitting size <= 0.0055 m, got {}",
            mp.size
        );

        let mut dummy = Mesh { shape: ElemShape::Hex8, ..Default::default() };
        dummy.warnings.push(
            "198 grid cells of the part (near (0, 0, 0.022)) are too thin for the hexahedral core and are not meshed"
                .into(),
        );
        assert_eq!(count_dropped_hex_cells(&dummy), 198);
    }
}
