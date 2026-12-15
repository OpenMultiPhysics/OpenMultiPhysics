//! File-system watch-mode live sync for external CAD, mesh, and point-cloud geometry sources.
//!
//! Polls external files referenced by [`GeometryAsset`] import features (`SurfaceImport`,
//! `ShellMeshImport`, `VolumeImport`, `PointsCsv`, including inline 2D profiles inside
//! `Extrude2D` / `Revolve2D`) using pure `std::fs::metadata` mtime + byte-size stamps with
//! interval-based debouncing and zero external dependencies.
//!
//! When an external file changes on disk (e.g., saved from FreeCAD, SolidWorks STEP, Onshape
//! export, STL, Gmsh, or CSV), the affected asset's caches are invalidated, embedded payloads (if
//! present) are refreshed from disk, the geometry is re-evaluated, and all persistent
//! [`GeomSelector`] interfaces on the asset are re-resolved and reported.

use super::eval::{EvalOutcome, case_env, eval_asset_cached};
use super::mesh::{invalidate_mesh_cache, mesh_asset_with_assets, resolve_interfaces};
use super::sync::sync_geometries;
use super::{ExtrudeTarget, GeomFeature, GeomOp, GeomSelector, GeometryAsset, PreviewMesh};
use crate::fe::geom::{dist, dot, sub, unit};
use crate::model::Project;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

/// Lightweight filesystem metadata stamp (`mtime` + byte size) for detecting external edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub modified: Option<SystemTime>,
    pub len: u64,
}

impl FileStamp {
    /// Reads the current modification time and byte length of `path`.
    pub fn from_path(path: &str) -> std::io::Result<Self> {
        let meta = std::fs::metadata(path)?;
        Ok(Self {
            modified: meta.modified().ok(),
            len: meta.len(),
        })
    }

    fn missing() -> Self {
        Self { modified: None, len: 0 }
    }
}

/// Result of reloading one watched external geometry file after an on-disk edit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WatchReloadEvent {
    pub asset_id: u32,
    pub asset_name: String,
    pub path: String,
    pub interfaces_total: usize,
    pub interfaces_resolved: usize,
    pub error: Option<String>,
}

impl WatchReloadEvent {
    /// Formats a compact status message for UI badges, toasts, and logs.
    pub fn summary(&self) -> String {
        let fname = Path::new(&self.path)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.path);
        if let Some(ref err) = self.error {
            format!("Reload failed for {fname}: {err}")
        } else if self.interfaces_total > 0 {
            format!(
                "Reloaded {fname} ({}/{} interfaces preserved)",
                self.interfaces_resolved, self.interfaces_total
            )
        } else {
            format!("Reloaded {fname}")
        }
    }
}

/// Per-document state for live external-geometry file watching.
#[derive(Clone, Debug)]
pub struct GeomWatchState {
    pub enabled: bool,
    pub poll_interval: Duration,
    last_poll: Option<Instant>,
    stamps: HashMap<(u32, String), FileStamp>,
    pub last_events: Vec<WatchReloadEvent>,
    pub watched_count: usize,
}

impl Default for GeomWatchState {
    fn default() -> Self {
        Self {
            enabled: false,
            poll_interval: Duration::from_millis(500),
            last_poll: None,
            stamps: HashMap::new(),
            last_events: Vec::new(),
            watched_count: 0,
        }
    }
}

impl GeomWatchState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears the poll throttle timestamp so the next call to [`poll_watched_geometries`] checks
    /// the filesystem immediately.
    pub fn reset_throttle(&mut self) {
        self.last_poll = None;
    }
}

/// Scans enabled features of `asset` (including inline 2D profiles inside `Extrude2D` /
/// `Revolve2D`) and returns all unique, non-empty external file paths in stable order.
pub fn collect_external_paths(asset: &GeometryAsset) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    collect_paths_in_features(&asset.features, &mut seen, &mut out);
    out
}

fn collect_paths_in_features(
    feats: &[GeomFeature],
    seen: &mut HashSet<String>,
    out: &mut Vec<String>,
) {
    for f in feats {
        if !f.enabled {
            continue;
        }
        match &f.shape {
            GeomOp::PointsCsv { src }
            | GeomOp::ShellMeshImport { src }
            | GeomOp::SurfaceImport { src }
            | GeomOp::VolumeImport { src } => {
                let p = src.path.trim();
                if !p.is_empty() && seen.insert(p.to_string()) {
                    out.push(p.to_string());
                }
            }
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                if let ExtrudeTarget::Inline { features } = profile.as_ref() {
                    collect_paths_in_features(features, seen, out);
                }
            }
            _ => {}
        }
    }
}

/// Counts total `(asset_id, external_path)` references across all [`GeometryAsset`]s in `project`.
pub fn count_watched_files(project: &Project) -> usize {
    project
        .geometries
        .iter()
        .map(|a| collect_external_paths(a).len())
        .sum()
}

/// Initializes baseline file stamps for all external geometry sources in `project` without
/// triggering reloads. Call when enabling watch mode or opening a model.
pub fn sync_stamps(project: &Project, state: &mut GeomWatchState) {
    state.stamps.clear();
    for asset in &project.geometries {
        for path in collect_external_paths(asset) {
            let stamp = FileStamp::from_path(&path).unwrap_or_else(|_| FileStamp::missing());
            state.stamps.insert((asset.id, path), stamp);
        }
    }
    state.watched_count = state.stamps.len();
    state.last_poll = None;
}

fn refresh_embedded_in_features(feats: &mut [GeomFeature], path: &str, bytes: &[u8]) -> bool {
    let mut updated = false;
    for f in feats {
        if !f.enabled {
            continue;
        }
        match &mut f.shape {
            GeomOp::PointsCsv { src }
            | GeomOp::ShellMeshImport { src }
            | GeomOp::SurfaceImport { src }
            | GeomOp::VolumeImport { src } => {
                if src.path.trim() == path && src.embedded_b64.is_some() {
                    src.embed_bytes(bytes);
                    updated = true;
                }
            }
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                if let ExtrudeTarget::Inline { features } = profile.as_mut() {
                    updated |= refresh_embedded_in_features(features, path, bytes);
                }
            }
            _ => {}
        }
    }
    updated
}

fn has_embedded_ref_in_features(feats: &[GeomFeature], path: &str) -> bool {
    for f in feats {
        if !f.enabled {
            continue;
        }
        match &f.shape {
            GeomOp::PointsCsv { src }
            | GeomOp::ShellMeshImport { src }
            | GeomOp::SurfaceImport { src }
            | GeomOp::VolumeImport { src } => {
                if src.path.trim() == path && src.embedded_b64.is_some() {
                    return true;
                }
            }
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                if let ExtrudeTarget::Inline { features } = profile.as_ref()
                    && has_embedded_ref_in_features(features, path)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn preview_diag(preview: &PreviewMesh) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in preview
        .verts
        .iter()
        .chain(&preview.edge_pts)
        .chain(&preview.vertices)
    {
        if p.iter().all(|v| v.is_finite()) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if lo[0].is_finite() {
        dist(lo, hi).max(1e-6)
    } else {
        1.0
    }
}

fn selector_matches_preview(
    sel: &GeomSelector,
    preview: &PreviewMesh,
    asset: &GeometryAsset,
    diag: f64,
) -> bool {
    let has_any_pt = !preview.verts.is_empty()
        || !preview.edge_pts.is_empty()
        || !preview.vertices.is_empty();
    let any_pt_matches = |pred: &dyn Fn([f64; 3]) -> bool| -> bool {
        preview
            .verts
            .iter()
            .chain(&preview.edge_pts)
            .chain(&preview.vertices)
            .any(|&p| pred(p))
    };
    match sel {
        GeomSelector::CadFace { face, .. } => preview.face_ids.contains(face),
        GeomSelector::CadEdge { edge, .. } => preview.edge_ids.contains(edge),
        GeomSelector::CadVertex { vertex, .. } => (*vertex as usize) < preview.vertices.len(),
        GeomSelector::Tangent { .. } => !preview.tris.is_empty(),
        GeomSelector::TangentEdge { .. } => !preview.edge_segs.is_empty(),
        GeomSelector::Plane { point, normal, tol } => {
            let n = unit(*normal);
            let eff_tol = tol.max(1e-9 * (1.0 + diag));
            any_pt_matches(&|p| dot(sub(p, *point), n).abs() <= eff_tol)
        }
        GeomSelector::Box { min, max } => {
            any_pt_matches(&|p| (0..3).all(|k| p[k] >= min[k] - 1e-12 && p[k] <= max[k] + 1e-12))
        }
        GeomSelector::Sphere { center, radius } => {
            any_pt_matches(&|p| dist(p, *center) <= *radius)
        }
        GeomSelector::Paint { pts, radius } => {
            any_pt_matches(&|p| pts.iter().any(|&q| dist(p, q) <= *radius))
        }
        GeomSelector::Nearest { .. } | GeomSelector::All => has_any_pt,
        GeomSelector::Region { name } => asset.region_index(Some(name)).is_some() && has_any_pt,
    }
}

fn count_resolved_on_preview(preview: &PreviewMesh, asset: &GeometryAsset) -> usize {
    let diag = preview_diag(preview);
    asset
        .interfaces
        .iter()
        .filter(|iface| {
            iface
                .selectors
                .iter()
                .any(|sel| selector_matches_preview(sel, preview, asset, diag))
        })
        .count()
}

fn resolve_asset_interface_counts(
    asset: &GeometryAsset,
    outcome: &EvalOutcome,
    env: &super::ParamEnv,
    all_assets: &[GeometryAsset],
) -> (usize, usize, Option<String>) {
    let total = asset.interfaces.len();
    if total == 0 {
        return (0, 0, None);
    }
    let spec = asset.effective_mesh_spec();
    if spec.enabled
        && let Ok(mesh) = mesh_asset_with_assets(asset, env, Some(all_assets), None)
    {
        return match resolve_interfaces(&mesh, asset, Some(&outcome.preview)) {
            Ok(resolved) => {
                let n_ok = resolved.iter().filter(|r| !r.nodes.is_empty()).count();
                (total, n_ok, None)
            }
            Err(e) => (total, 0, Some(e)),
        };
    }
    let n_ok = count_resolved_on_preview(&outcome.preview, asset);
    (total, n_ok, None)
}

/// Polls watched external geometry files across `project.geometries` when `state.enabled` is true
/// and `state.poll_interval` has elapsed since the previous check.
///
/// For every modified file, invalidates cached mesh/eval state for the owning [`GeometryAsset`],
/// refreshes embedded bytes if the import was embedded, re-evaluates the geometry, re-resolves
/// all persistent [`GeomSelector`] interfaces, syncs component references, and returns the list
/// of [`WatchReloadEvent`]s.
pub fn poll_watched_geometries(
    project: &mut Project,
    state: &mut GeomWatchState,
) -> Vec<WatchReloadEvent> {
    let mut active_keys: HashSet<(u32, String)> = HashSet::new();
    let mut asset_paths: Vec<(u32, Vec<String>)> = Vec::with_capacity(project.geometries.len());
    for asset in &project.geometries {
        let paths = collect_external_paths(asset);
        for p in &paths {
            active_keys.insert((asset.id, p.clone()));
        }
        if !paths.is_empty() {
            asset_paths.push((asset.id, paths));
        }
    }
    state.watched_count = active_keys.len();

    if !state.enabled {
        return Vec::new();
    }

    let now = Instant::now();
    if let Some(last) = state.last_poll
        && now.duration_since(last) < state.poll_interval
    {
        return Vec::new();
    }
    state.last_poll = Some(now);

    // Prune removed assets or unlinked paths.
    state.stamps.retain(|k, _| active_keys.contains(k));

    // Detect modified files (preserving baseline across transient atomic-save gaps / 0-byte truncates).
    let mut changed_by_asset: Vec<(u32, Vec<String>)> = Vec::new();
    for (asset_id, paths) in asset_paths {
        let mut changed_paths = Vec::new();
        for path in paths {
            let key = (asset_id, path.clone());
            let Ok(new_stamp) = FileStamp::from_path(&path) else {
                continue;
            };
            if new_stamp.len == 0 {
                continue;
            }
            match state.stamps.get(&key) {
                None => {
                    // Newly added external path while watch was already enabled: baseline without reload.
                    state.stamps.insert(key, new_stamp);
                }
                Some(prev) if *prev == new_stamp => {}
                Some(_) => {
                    state.stamps.insert(key, new_stamp);
                    changed_paths.push(path);
                }
            }
        }
        if !changed_paths.is_empty() {
            changed_by_asset.push((asset_id, changed_paths));
        }
    }

    if changed_by_asset.is_empty() {
        return Vec::new();
    }

    let active_case = project.cases.cases.iter().position(|c| c.active).unwrap_or(0);
    let env = case_env(&project.cases, active_case);
    let mut events = Vec::new();

    for (asset_id, paths) in changed_by_asset {
        // Invalidate existing mesh cache entry before mutating embedded payload.
        let old_snapshot = project.geometries.clone();
        if let Some(old_asset) = old_snapshot.iter().find(|a| a.id == asset_id) {
            let spec = old_asset.effective_mesh_spec();
            invalidate_mesh_cache(old_asset, &spec, &env, Some(&old_snapshot));
        }

        // Refresh embedded bytes from disk when an import feature holds an embedded copy.
        let mut read_errors: HashMap<String, String> = HashMap::new();
        if let Some(asset) = project.geometry_mut(asset_id) {
            for path in &paths {
                if has_embedded_ref_in_features(&asset.features, path) {
                    match std::fs::read(path) {
                        Ok(bytes) => {
                            refresh_embedded_in_features(&mut asset.features, path, &bytes);
                        }
                        Err(e) => {
                            read_errors.insert(path.clone(), format!("failed to read '{path}': {e}"));
                        }
                    }
                }
            }
        }

        let all_assets = project.geometries.clone();
        let Some(asset) = all_assets.iter().find(|a| a.id == asset_id) else {
            continue;
        };
        let spec = asset.effective_mesh_spec();
        invalidate_mesh_cache(asset, &spec, &env, Some(&all_assets));

        let eval_res = eval_asset_cached(asset, &env, Some(&all_assets));
        match eval_res {
            Ok(outcome) => {
                let (total, resolved, res_err) =
                    resolve_asset_interface_counts(asset, &outcome, &env, &all_assets);
                for path in paths {
                    let error = read_errors.remove(&path).or_else(|| res_err.clone());
                    events.push(WatchReloadEvent {
                        asset_id,
                        asset_name: asset.name.clone(),
                        path,
                        interfaces_total: total,
                        interfaces_resolved: if error.is_some() { 0 } else { resolved },
                        error,
                    });
                }
            }
            Err(e) => {
                let total = asset.interfaces.len();
                for path in paths {
                    let error = read_errors.remove(&path).unwrap_or_else(|| e.clone());
                    events.push(WatchReloadEvent {
                        asset_id,
                        asset_name: asset.name.clone(),
                        path,
                        interfaces_total: total,
                        interfaces_resolved: 0,
                        error: Some(error),
                    });
                }
            }
        }
    }

    sync_geometries(project);
    state.last_events = events.clone();
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fe::ElemShape;
    use crate::geom::{
        BoolOpOrMod, GeomDim, GeomEntityKind, GeomInterfaceDef, ImportSource, MeshSpec, v3_num,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_path(stem: &str, ext: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "omp_watch_test_{}_{}_{}.{}",
            stem,
            std::process::id(),
            id,
            ext
        ))
    }

    fn ascii_stl_box(lx: f64, ly: f64, lz: f64) -> String {
        let v = [
            [0.0, 0.0, 0.0],
            [lx, 0.0, 0.0],
            [lx, ly, 0.0],
            [0.0, ly, 0.0],
            [0.0, 0.0, lz],
            [lx, 0.0, lz],
            [lx, ly, lz],
            [0.0, ly, lz],
        ];
        let tris: [([f64; 3], [usize; 3]); 12] = [
            ([0.0, 0.0, -1.0], [0, 3, 2]),
            ([0.0, 0.0, -1.0], [0, 2, 1]),
            ([0.0, 0.0, 1.0], [4, 5, 6]),
            ([0.0, 0.0, 1.0], [4, 6, 7]),
            ([0.0, -1.0, 0.0], [0, 1, 5]),
            ([0.0, -1.0, 0.0], [0, 5, 4]),
            ([0.0, 1.0, 0.0], [3, 7, 6]),
            ([0.0, 1.0, 0.0], [3, 6, 2]),
            ([-1.0, 0.0, 0.0], [0, 4, 7]),
            ([-1.0, 0.0, 0.0], [0, 7, 3]),
            ([1.0, 0.0, 0.0], [1, 2, 6]),
            ([1.0, 0.0, 0.0], [1, 6, 5]),
        ];
        let mut s = String::from("solid box\n");
        for (n, t) in tris {
            s.push_str(&format!(
                "  facet normal {} {} {}\n    outer loop\n",
                n[0], n[1], n[2]
            ));
            for idx in t {
                let p = v[idx];
                s.push_str(&format!("      vertex {:.6} {:.6} {:.6}\n", p[0], p[1], p[2]));
            }
            s.push_str("    endloop\n  endfacet\n");
        }
        s.push_str("endsolid box\n");
        s
    }

    #[test]
    fn collect_external_paths_scans_enabled_and_inline_features() {
        let asset = GeometryAsset {
            id: 1,
            name: "Mixed".into(),
            dim: GeomDim::D3,
            features: vec![
                GeomFeature {
                    id: 1,
                    name: "surf".into(),
                    enabled: true,
                    op: BoolOpOrMod::Union,
                    region: None,
                    shape: GeomOp::SurfaceImport {
                        src: ImportSource::from_path("/tmp/part.step"),
                    },
                },
                GeomFeature {
                    id: 2,
                    name: "disabled".into(),
                    enabled: false,
                    op: BoolOpOrMod::Union,
                    region: None,
                    shape: GeomOp::VolumeImport {
                        src: ImportSource::from_path("/tmp/ignored.msh"),
                    },
                },
                GeomFeature {
                    id: 3,
                    name: "extrude".into(),
                    enabled: true,
                    op: BoolOpOrMod::Union,
                    region: None,
                    shape: GeomOp::Extrude2D {
                        profile: Box::new(ExtrudeTarget::Inline {
                            features: vec![
                                GeomFeature {
                                    id: 1,
                                    name: "shell".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::ShellMeshImport {
                                        src: ImportSource::from_path("/tmp/profile.msh"),
                                    },
                                },
                                GeomFeature {
                                    id: 2,
                                    name: "dup".into(),
                                    enabled: true,
                                    op: BoolOpOrMod::Union,
                                    region: None,
                                    shape: GeomOp::SurfaceImport {
                                        src: ImportSource::from_path("/tmp/part.step"),
                                    },
                                },
                            ],
                        }),
                        origin: v3_num([0.0; 3]),
                        rot_deg: v3_num([0.0; 3]),
                        dir: v3_num([0.0, 0.0, 0.1]),
                    },
                },
            ],
            ..GeometryAsset::default()
        };
        assert_eq!(
            collect_external_paths(&asset),
            vec!["/tmp/part.step".to_string(), "/tmp/profile.msh".to_string()]
        );
    }

    #[test]
    fn watch_reloads_modified_csv_points_and_preserves_interfaces() {
        let path = unique_temp_path("curve", "csv");
        let path_str = path.to_string_lossy().to_string();
        std::fs::write(&path, "x,y,z\n0.0,0.0,0.0\n0.5,0.0,0.0\n1.0,0.0,0.0\n").unwrap();

        let asset = GeometryAsset {
            id: 1,
            name: "BeamCurve".into(),
            dim: GeomDim::D1,
            features: vec![GeomFeature {
                id: 1,
                name: "pts".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::PointsCsv {
                    src: ImportSource::from_path(&path_str),
                },
            }],
            interfaces: vec![
                GeomInterfaceDef {
                    name: "root".into(),
                    entity_kind: GeomEntityKind::Point,
                    selectors: vec![GeomSelector::Nearest { point: [0.0, 0.0, 0.0] }],
                    surface_only: false,
                    frame_axis: None,
                    default_domain: None,
                },
                GeomInterfaceDef {
                    name: "tip".into(),
                    entity_kind: GeomEntityKind::Point,
                    selectors: vec![GeomSelector::Plane {
                        point: [1.0, 0.0, 0.0],
                        normal: [1.0, 0.0, 0.0],
                        tol: 1e-3,
                    }],
                    surface_only: false,
                    frame_axis: None,
                    default_domain: None,
                },
            ],
            mesh_spec: Some(MeshSpec {
                enabled: true,
                shape: ElemShape::Seg2,
                preset: None,
                size: 0.25,
                min_size: 0.1,
                growth: 1.2,
                ..Default::default()
            }),
            next_feature_id: 2,
            ..GeometryAsset::default()
        };

        let mut project = Project::default();
        let asset_id = project.add_geometry(asset);

        let mut state = GeomWatchState {
            enabled: true,
            poll_interval: Duration::ZERO,
            ..GeomWatchState::default()
        };
        sync_stamps(&project, &mut state);
        assert_eq!(state.watched_count, 1);

        // Baseline poll before edit produces no spurious reload.
        assert!(poll_watched_geometries(&mut project, &mut state).is_empty());

        // Modify CSV on disk (additional intermediate control point -> different size + updated geometry).
        std::fs::write(
            &path,
            "x,y,z\n0.0,0.0,0.0\n0.33,0.05,0.0\n0.67,0.05,0.0\n1.0,0.0,0.0\n",
        )
        .unwrap();

        let events = poll_watched_geometries(&mut project, &mut state);
        assert_eq!(events.len(), 1);
        let ev = &events[0];
        assert_eq!(ev.asset_id, asset_id);
        assert_eq!(ev.asset_name, "BeamCurve");
        assert_eq!(ev.path, path_str);
        assert!(ev.error.is_none(), "unexpected watch error: {:?}", ev.error);
        assert_eq!(ev.interfaces_total, 2);
        assert_eq!(ev.interfaces_resolved, 2);
        assert!(ev.summary().contains("(2/2 interfaces preserved)"));

        // Verify re-evaluation picked up the modified 4-point curve.
        let env = case_env(&project.cases, 0);
        let outcome = eval_asset_cached(
            project.geometry(asset_id).unwrap(),
            &env,
            Some(&project.geometries),
        )
        .unwrap();
        assert_eq!(outcome.curves_1d.len(), 1);
        assert_eq!(outcome.curves_1d[0].len(), 4);

        // Subsequent poll with no further disk edits produces no reload.
        assert!(poll_watched_geometries(&mut project, &mut state).is_empty());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn watch_reloads_modified_stl_and_preserves_plane_selectors() {
        let path = unique_temp_path("bracket", "stl");
        let path_str = path.to_string_lossy().to_string();
        let stl_v1 = ascii_stl_box(1.0, 1.0, 1.0);
        std::fs::write(&path, &stl_v1).unwrap();

        let mut src = ImportSource::from_path(&path_str);
        src.embed_bytes(stl_v1.as_bytes());

        let asset = GeometryAsset {
            id: 1,
            name: "Bracket".into(),
            dim: GeomDim::D3,
            features: vec![GeomFeature {
                id: 1,
                name: "cad".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::SurfaceImport { src },
            }],
            interfaces: vec![
                GeomInterfaceDef {
                    name: "bottom".into(),
                    entity_kind: GeomEntityKind::Face,
                    selectors: vec![GeomSelector::Plane {
                        point: [0.0, 0.0, 0.0],
                        normal: [0.0, 0.0, -1.0],
                        tol: 1e-3,
                    }],
                    surface_only: true,
                    frame_axis: None,
                    default_domain: None,
                },
                GeomInterfaceDef {
                    name: "top".into(),
                    entity_kind: GeomEntityKind::Face,
                    selectors: vec![GeomSelector::Plane {
                        point: [0.0, 0.0, 1.0],
                        normal: [0.0, 0.0, 1.0],
                        tol: 1e-3,
                    }],
                    surface_only: true,
                    frame_axis: None,
                    default_domain: None,
                },
            ],
            mesh_spec: Some(MeshSpec {
                enabled: true,
                shape: ElemShape::Tet4,
                preset: None,
                size: 0.5,
                min_size: 0.25,
                growth: 1.4,
                ..Default::default()
            }),
            next_feature_id: 2,
            ..GeometryAsset::default()
        };

        let mut project = Project::default();
        let asset_id = project.add_geometry(asset);

        let mut state = GeomWatchState {
            enabled: true,
            poll_interval: Duration::ZERO,
            ..GeomWatchState::default()
        };
        sync_stamps(&project, &mut state);

        // Extend X dimension from 1.0 to 1.25 m (changes length & volume while keeping z=0 and z=1 planes).
        let stl_v2 = format!("{}\n", ascii_stl_box(1.25, 1.0, 1.0));
        std::fs::write(&path, &stl_v2).unwrap();

        let events = poll_watched_geometries(&mut project, &mut state);
        assert_eq!(events.len(), 1);
        let ev = &events[0];
        assert_eq!(ev.asset_id, asset_id);
        assert!(ev.error.is_none(), "unexpected STL reload error: {:?}", ev.error);
        assert_eq!(ev.interfaces_total, 2);
        assert_eq!(ev.interfaces_resolved, 2);

        let env = case_env(&project.cases, 0);
        let outcome = eval_asset_cached(
            project.geometry(asset_id).unwrap(),
            &env,
            Some(&project.geometries),
        )
        .unwrap();
        assert!(
            (outcome.preview.props.volume - 1.25).abs() < 1e-3,
            "expected reloaded volume ~1.25, got {}",
            outcome.preview.props.volume
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn watch_respects_disabled_flag_and_poll_interval() {
        let path = unique_temp_path("throttle", "csv");
        let path_str = path.to_string_lossy().to_string();
        std::fs::write(&path, "x,y,z\n0.0,0.0,0.0\n1.0,0.0,0.0\n").unwrap();

        let asset = GeometryAsset {
            id: 1,
            name: "Line".into(),
            dim: GeomDim::D1,
            features: vec![GeomFeature {
                id: 1,
                name: "pts".into(),
                enabled: true,
                op: BoolOpOrMod::Union,
                region: None,
                shape: GeomOp::PointsCsv {
                    src: ImportSource::from_path(&path_str),
                },
            }],
            ..GeometryAsset::default()
        };

        let mut project = Project::default();
        project.add_geometry(asset);

        let mut state = GeomWatchState::default(); // disabled, 500 ms interval
        sync_stamps(&project, &mut state);

        std::fs::write(&path, "x,y,z\n0.0,0.0,0.0\n0.5,0.0,0.0\n1.0,0.0,0.0\n").unwrap();
        // Disabled: no reload emitted.
        assert!(poll_watched_geometries(&mut project, &mut state).is_empty());

        // Enable: first poll detects the pending change.
        state.enabled = true;
        let first = poll_watched_geometries(&mut project, &mut state);
        assert_eq!(first.len(), 1);

        // Immediate second edit within 500 ms interval is throttled until interval elapses.
        std::fs::write(
            &path,
            "x,y,z\n0.0,0.0,0.0\n0.25,0.0,0.0\n0.75,0.0,0.0\n1.0,0.0,0.0\n",
        )
        .unwrap();
        assert!(poll_watched_geometries(&mut project, &mut state).is_empty());

        state.reset_throttle();
        let second = poll_watched_geometries(&mut project, &mut state);
        assert_eq!(second.len(), 1);

        let _ = std::fs::remove_file(&path);
    }
}
