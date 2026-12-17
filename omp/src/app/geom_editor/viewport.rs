//! Geometry Editor right viewport: 3D/1D View3D preview & mesh, and embedded 2D orthographic sketch/mesh canvas.

use super::state::*;
use crate::app::geom2d_editor::{draw_grid_axes, draw_sketch_guides, fit_bounds, s2w, snap_pt, w2s};
use crate::app::icons::{self, ui as ic};
use crate::app::theme;
use crate::app::view3d::{CadPreview, DrawOpts, PickEntityKind, PickSubId};
use eframe::egui::{self, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use omp::assemble::{NodeSrc, Visual};
use omp::fe::Mesh;
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::geom::eval::EvalOutcome;
use omp::geom::{GeomDim, GeomOp, GeomSelector, GeometryAsset, ParamEnv, v2_num, v3_num};
use omp::geom2d::{P, Seg, Shape as G2Shape};
use omp::run::Snapshot;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

// ============================================================================
// Viewport (Right panel): 3D/1D View3D or 2D orthographic sketch/mesh canvas
// ============================================================================

pub(crate) fn sync_model_preview_ghost(
    st: &mut GeomEditorState,
    preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) {
    sync_model_preview_mode(st, preview, preview_rev, false);
}

pub(crate) fn sync_model_preview_mode(
    st: &mut GeomEditorState,
    preview: Option<&omp::run::Preview>,
    preview_rev: u64,
    full_opacity: bool,
) {
    let want = full_opacity || st.show_model_preview;
    if !want {
        if st.preview_ghost_rev.is_some() || !st.view3d.comp_appearances.is_empty() {
            st.view3d.comp_appearances.clear();
            st.preview_ghost_rev = None;
            st.preview_ghost_full = false;
            st.preview_bounds = None;
        }
        return;
    }
    let Some(p) = preview else {
        if st.preview_ghost_rev.is_some() || !st.view3d.comp_appearances.is_empty() {
            st.view3d.comp_appearances.clear();
            st.preview_ghost_rev = None;
            st.preview_ghost_full = false;
            st.preview_bounds = None;
        }
        return;
    };
    if st.preview_ghost_rev == Some(preview_rev) && st.preview_ghost_full == full_opacity {
        return;
    }
    st.view3d.comp_appearances.clear();
    if !full_opacity {
        for v in &p.visuals {
            match v {
                Visual::Body { comp, color, .. } | Visual::Mesh { comp, color, .. } => {
                    st.view3d.comp_appearances.entry(*comp).or_insert_with(|| omp::materials::MaterialAppearance {
                        color: [color[0], color[1], color[2], 255],
                        metallic: 0.0,
                        roughness: 0.75,
                        opacity: MODEL_PREVIEW_OPACITY,
                        ..Default::default()
                    });
                }
                _ => {}
            }
        }
    }
    st.preview_bounds = omp::render::scene::bbox_with(&p.visuals, &p.snap, p.cfd.bounds, None, None);
    st.preview_ghost_rev = Some(preview_rev);
    st.preview_ghost_full = full_opacity;
}

pub(crate) fn union_bounds(
    a: Option<([f64; 3], [f64; 3])>,
    b: Option<([f64; 3], [f64; 3])>,
) -> Option<([f64; 3], [f64; 3])> {
    match (a, b) {
        (Some((al, ah)), Some((bl, bh))) => Some((
            [al[0].min(bl[0]), al[1].min(bl[1]), al[2].min(bl[2])],
            [ah[0].max(bh[0]), ah[1].max(bh[1]), ah[2].max(bh[2])],
        )),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

pub(crate) fn append_model_preview_cfd(
    p: &omp::run::Preview,
    dark: bool,
    lines3d: &mut Vec<([f64; 3], [f64; 3], Color32)>,
    surfaces: &mut Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
) {
    let fade = |c: [u8; 4]| {
        let a = ((c[3] as f32) * 0.55).round().clamp(0.0, 255.0) as u8;
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a)
    };
    let box_c = fade(omp::cfd::scene::box_rgba(dark));
    lines3d.extend(p.cfd.edges.iter().map(|(a, b)| (*a, *b, box_c)));
    lines3d.extend(p.cfd.lines.iter().map(|(a, b, c)| (*a, *b, fade(*c))));
    surfaces.extend(p.cfd.faces.iter().map(|(v, t, c)| {
        let cols: Vec<Color32> = c.iter().map(|x| fade(*x)).collect();
        (v.clone(), t.clone(), cols, false)
    }));
}

#[allow(dead_code)]
pub(super) fn viewport_panel(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    env: &ParamEnv,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
    mat_tint: Option<Color32>,
    model_preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) -> bool {
    if asset.dim == GeomDim::D2 {
        return viewport_2d(ui, asset, st, env, eval_res, mesh_res);
    }
    viewport_3d(ui, asset, st, eval_res, mesh_res, mat_tint, model_preview, preview_rev)
}

pub(super) fn step1_gizmos_for_3d<'a>(
    st: &'a mut GeomEditorState,
    asset: &GeometryAsset,
    prev: &omp::geom::PreviewMesh,
    eval_key: u64,
    bounds: Option<([f64; 3], [f64; 3])>,
    dark: bool,
) -> &'a Step1GizmoCache {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    eval_key.hash(&mut h);
    dark.hash(&mut h);
    st.pick_mode.hash(&mut h);
    if let GeomPickMode::PickFeatureEdges(fid) = st.pick_mode {
        if let Some(f) = asset.features.iter().find(|f| f.id == fid) {
            match &f.shape {
                GeomOp::Fillet { edge_ids, .. } | GeomOp::Chamfer { edge_ids, .. } => {
                    edge_ids.hash(&mut h);
                }
                _ => {}
            }
        }
    } else if let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter().find(|i| &i.name == iname)
    {
        iface.name.hash(&mut h);
        iface.selectors.len().hash(&mut h);
        for sel in &iface.selectors {
            hash_geom_selector(sel, &mut h);
        }
    }
    let cache_key = h.finish();

    if st.gizmo_cache.as_ref().is_some_and(|c| c.key == cache_key) {
        return st.gizmo_cache.as_ref().unwrap();
    }

    let mut hl_faces = Vec::new();
    let mut hl_edges = Vec::new();
    let mut hl_verts = Vec::new();
    let mut lines3d = Vec::new();
    let mut points = Vec::new();

    let diag = bounds.map(|(lo, hi)| omp::fe::geom::dist(lo, hi)).filter(|d| d.is_finite() && *d > 1e-9).unwrap_or(1.0);

    if let GeomPickMode::PickFeatureEdges(fid) = st.pick_mode {
        if let Some(f) = asset.features.iter().find(|f| f.id == fid) {
            match &f.shape {
                GeomOp::Fillet { edge_ids, .. } | GeomOp::Chamfer { edge_ids, .. } => {
                    hl_edges.extend(edge_ids.iter().copied());
                }
                _ => {}
            }
        }
    } else if let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter().find(|i| &i.name == iname)
    {
        for s in &iface.selectors {
            match s {
                GeomSelector::CadFace { face, .. } => hl_faces.push(*face),
                GeomSelector::CadEdge { edge, .. } => hl_edges.push(*edge),
                GeomSelector::CadVertex { vertex, .. } => hl_verts.push(*vertex),
                GeomSelector::All => {
                    let mut fset: HashSet<u32> = HashSet::new();
                    for &fid in &prev.face_ids {
                        if fset.insert(fid) {
                            hl_faces.push(fid);
                        }
                    }
                    if prev.tris.is_empty() {
                        let mut eset: HashSet<u32> = HashSet::new();
                        for &eid in &prev.edge_ids {
                            if eset.insert(eid) {
                                hl_edges.push(eid);
                            }
                        }
                    }
                }
                GeomSelector::Nearest { point } => {
                    points.push((*point, theme::iface_active(dark), 6.5));
                    if let Some((vi, _)) = prev
                        .vertices
                        .iter()
                        .enumerate()
                        .map(|(vi, &v)| (vi, omp::fe::geom::dist(v, *point)))
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                    {
                        hl_verts.push(vi as u32);
                    }
                }
                GeomSelector::Tangent { seed, angle_deg } => {
                    points.push((*seed, theme::iface_active(dark), 6.0));
                    hl_faces.extend(preview_tangent_faces(prev, *seed, *angle_deg));
                }
                GeomSelector::TangentEdge { seed, angle_deg, .. } => {
                    points.push((*seed, theme::iface_active(dark), 6.0));
                    hl_edges.extend(preview_tangent_edges(prev, *seed, *angle_deg));
                }
                GeomSelector::Plane { point, normal, tol } => {
                    let col = theme::gizmo_plane(dark);
                    let n = omp::fe::geom::unit(*normal);
                    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    let u = omp::fe::geom::unit(omp::fe::geom::cross(n, up));
                    let v = omp::fe::geom::cross(n, u);
                    let hs = (diag * 0.45).max(0.02);
                    let p00 = omp::fe::geom::add(
                        *point,
                        omp::fe::geom::add(omp::fe::geom::scale(u, -hs), omp::fe::geom::scale(v, -hs)),
                    );
                    let p10 = omp::fe::geom::add(
                        *point,
                        omp::fe::geom::add(omp::fe::geom::scale(u, hs), omp::fe::geom::scale(v, -hs)),
                    );
                    let p11 = omp::fe::geom::add(
                        *point,
                        omp::fe::geom::add(omp::fe::geom::scale(u, hs), omp::fe::geom::scale(v, hs)),
                    );
                    let p01 = omp::fe::geom::add(
                        *point,
                        omp::fe::geom::add(omp::fe::geom::scale(u, -hs), omp::fe::geom::scale(v, hs)),
                    );
                    lines3d.push((p00, p10, col));
                    lines3d.push((p10, p11, col));
                    lines3d.push((p11, p01, col));
                    lines3d.push((p01, p00, col));
                    lines3d.push((p00, p11, col.gamma_multiply(0.5)));
                    lines3d.push((p10, p01, col.gamma_multiply(0.5)));
                    lines3d.push((*point, omp::fe::geom::add(*point, omp::fe::geom::scale(n, hs * 0.5)), col));
                    points.push((*point, col, 5.0));

                    let eff_tol = tol.max(1e-5 * diag);
                    hl_faces.extend(preview_plane_faces(prev, *point, n, eff_tol));
                }
                GeomSelector::Box { min, max } => {
                    let col = theme::gizmo_box(dark);
                    let c = [
                        [min[0], min[1], min[2]],
                        [max[0], min[1], min[2]],
                        [max[0], max[1], min[2]],
                        [min[0], max[1], min[2]],
                        [min[0], min[1], max[2]],
                        [max[0], min[1], max[2]],
                        [max[0], max[1], max[2]],
                        [min[0], max[1], max[2]],
                    ];
                    for (a, b) in
                        [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
                    {
                        lines3d.push((c[a], c[b], col));
                    }
                }
                GeomSelector::Sphere { center, radius } => {
                    let col = theme::gizmo_sphere(dark);
                    let r = radius.abs();
                    let n = 24usize;
                    for plane in 0..3 {
                        for k in 0..n {
                            let a0 = std::f64::consts::TAU * (k as f64) / (n as f64);
                            let a1 = std::f64::consts::TAU * ((k + 1) as f64) / (n as f64);
                            let pt = |ang: f64| -> [f64; 3] {
                                let (s, c) = ang.sin_cos();
                                match plane {
                                    0 => [center[0] + r * c, center[1] + r * s, center[2]],
                                    1 => [center[0] + r * c, center[1], center[2] + r * s],
                                    _ => [center[0], center[1] + r * c, center[2] + r * s],
                                }
                            };
                            lines3d.push((pt(a0), pt(a1), col));
                        }
                    }
                    points.push((*center, col, 4.5));
                }
                GeomSelector::Paint { pts, .. } => {
                    for &p in pts {
                        points.push((p, theme::iface_active(dark), 4.5));
                    }
                }
                GeomSelector::Region { .. } => {}
            }
        }
    }

    st.gizmo_cache = Some(Step1GizmoCache { key: cache_key, hl_faces, hl_edges, hl_verts, lines3d, points });
    st.gizmo_cache.as_ref().unwrap()
}

pub(super) fn viewport_3d(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
    mat_tint: Option<Color32>,
    model_preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;
    // Contextual viewport controls aligned right so they never sit under the floating Model Tree
    let show_ctx_bar = st.pick_mode != GeomPickMode::None || (st.stage == GeomEditorStage::MeshingInterfaces && st.step == GeomStep::Setup);
    if show_ctx_bar {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(8.0);
                if st.pick_mode != GeomPickMode::None && ui.small_button("Done picking (Esc)").clicked() {
                    st.pick_mode = GeomPickMode::None;
                }
                if st.step == GeomStep::Setup {
                    ui.checkbox(&mut st.show_vertices, "Vertices");
                    ui.checkbox(&mut st.show_edges, "Edges");
                }
            });
        });
    }

    if st.step == GeomStep::Meshing
        && let Some(Ok(mesh)) = mesh_res
    {
        return viewport_3d_mesh(ui, asset, st, mesh, mat_tint, model_preview, preview_rev);
    }

    // Keep last_good_eval rendered with error banner instead of blanking 3D view
    let eval_err = eval_res.as_ref().and_then(|r| r.as_ref().err());
    if let Some(err) = eval_err {
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, ic::ERROR, 14.0, theme::error(dark));
            ui.label(
                RichText::new(if st.last_good_eval.is_some() {
                    format!("Geometry error (showing last valid preview): {err}")
                } else {
                    format!("Geometry error: {err}")
                })
                .small()
                .color(theme::error(dark)),
            );
        });
    }

    let outcome_opt = eval_res.as_ref().and_then(|r| r.as_ref().ok()).or(st.last_good_eval.as_ref()).cloned();

    let Some(outcome) = outcome_opt else {
        ui.centered_and_justified(|ui| {
            ui.label(
                RichText::new(if eval_err.is_some() {
                    "Fix geometry errors to preview."
                } else {
                    "Evaluating geometry…"
                })
                .weak(),
            );
        });
        return false;
    };

    let prev = &outcome.preview;
    if st.eval_bounds_key != st.eval_key || st.eval_bounds.is_none() {
        st.eval_bounds = preview_bounds(prev);
        st.eval_bounds_key = st.eval_key;
    }
    let bounds = st.eval_bounds;
    let active_preview = st.show_model_preview.then_some(model_preview).flatten();
    let nav_bounds = if active_preview.is_some() { union_bounds(bounds, st.preview_bounds) } else { bounds };
    let orbit_center = if active_preview.is_some() {
        if (st.fit_requested || !st.view3d.fitted)
            && let Some((lo, hi)) = nav_bounds
        {
            st.view3d.fit_box(lo, hi);
            st.fit_requested = false;
        }
        None
    } else {
        sync_orbit_center(st, bounds)
    };

    let pick_mode = match st.pick_mode {
        GeomPickMode::PickFace | GeomPickMode::TangentChain => Some(PickEntityKind::Face),
        GeomPickMode::PickEdge | GeomPickMode::TangentEdge | GeomPickMode::PickFeatureEdges(_) => {
            Some(PickEntityKind::Edge)
        }
        GeomPickMode::PickPoint => Some(PickEntityKind::Vertex),
        GeomPickMode::None => None,
    };

    let pick_points: Vec<([f64; 3], u32)> = if st.pick_mode == GeomPickMode::PickPoint {
        prev.vertices
            .iter()
            .enumerate()
            .map(|(vi, &p)| (p, PickSubId::new(PickEntityKind::Vertex, vi as u32).pack()))
            .collect()
    } else {
        Vec::new()
    };

    let eval_k = st.eval_key;
    let (hl_faces, hl_edges, hl_verts, mut lines3d, points) = {
        let g = step1_gizmos_for_3d(st, asset, prev, eval_k, bounds, dark);
        (g.hl_faces.clone(), g.hl_edges.clone(), g.hl_verts.clone(), g.lines3d.clone(), g.points.clone())
    };
    let mut surfaces = Vec::new();
    if let Some(p) = active_preview {
        append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
    }

    let cad = CadPreview {
        mesh: prev,
        base_color: if asset.dim == GeomDim::D1 {
            theme::geom_line_preview(dark)
        } else {
            mat_tint.unwrap_or_else(|| theme::geom_solid_preview(dark))
        },
        face_colors: &[],
        highlight_faces: &hl_faces,
        highlight_edges: &hl_edges,
        highlight_vertices: &hl_verts,
        pick_mode,
        show_edges: st.show_edges
            || asset.dim == GeomDim::D1
            || matches!(st.pick_mode, GeomPickMode::PickFeatureEdges(_)),
        show_vertices: st.show_vertices || st.pick_mode == GeomPickMode::PickPoint,
    };

    let hint = match st.pick_mode {
        GeomPickMode::None => {
            "drag or middle-drag: orbit · shift+drag: pan · wheel: zoom to cursor · middle double-click: fit"
        }
        GeomPickMode::PickFace => "click a face to add CadFace selector · Esc: done · drag: orbit",
        GeomPickMode::PickEdge => "click an edge to add CadEdge selector · Esc: done · drag: orbit",
        GeomPickMode::PickPoint => "click a vertex to add CadVertex selector · Esc: done · drag: orbit",
        GeomPickMode::TangentChain => "click a surface to add Tangent Chain selector · Esc: done · drag: orbit",
        GeomPickMode::TangentEdge => "click an edge/surface to add Tangent Edge selector · Esc: done · drag: orbit",
        GeomPickMode::PickFeatureEdges(_) => {
            "click an edge to toggle it on this Fillet/Chamfer · Esc: done · drag: orbit"
        }
    };

    let empty_snap = Snapshot::default();
    let (vis_slice, snap_ref, extra_bounds) = if let Some(p) = active_preview {
        (p.visuals.as_slice(), &p.snap, p.cfd.bounds)
    } else {
        (&[][..], &empty_snap, None)
    };
    let opts = DrawOpts {
        cad_preview: Some(&cad),
        pick_points: &pick_points,
        lines3d,
        surfaces,
        points,
        bounds: extra_bounds,
        hint: Some(hint.into()),
        orbit_center,
        ..Default::default()
    };
    st.view3d.ext_nav = true;
    let nav_rect = crate::app::geom_nav::viewport_rect(ui);
    crate::app::geom_nav::begin(ui, &mut st.view3d, &mut st.solidcraft.nav, nav_rect, nav_bounds, false);
    let mut ev = st.view3d.show(ui, vis_slice, snap_ref, &opts);
    crate::app::geom_nav::finish(ui, &mut st.view3d, &mut st.solidcraft.nav, nav_rect, nav_bounds, bounds);
    if st.solidcraft.nav.claimed() {
        ev.clicked = None;
        ev.clicked_sub = None;
        ev.clicked_empty = false;
    }

    if let GeomPickMode::PickFeatureEdges(fid) = st.pick_mode
        && ev.clicked.is_some()
    {
        if let Some(sub) = ev.clicked_sub.filter(|s| s.kind == PickEntityKind::Edge)
            && let Some(feat) = asset.features.iter_mut().find(|f| f.id == fid)
        {
            let edge_ids = match &mut feat.shape {
                GeomOp::Fillet { edge_ids, .. } | GeomOp::Chamfer { edge_ids, .. } => Some(edge_ids),
                _ => None,
            };
            if let Some(ids) = edge_ids {
                if let Some(pos) = ids.iter().position(|&e| e == sub.index) {
                    ids.remove(pos);
                    st.set_status(format!("Removed edge #{} from feature #{fid}", sub.index));
                } else {
                    ids.push(sub.index);
                    ids.sort_unstable();
                    ids.dedup();
                    st.set_status(format!("Added edge #{} to feature #{fid}", sub.index));
                }
                discrete = true;
            }
        } else {
            st.set_status("No edge under cursor");
        }
    } else if st.pick_mode != GeomPickMode::None
        && ev.clicked.is_some()
        && let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter_mut().find(|i| &i.name == iname)
    {
        let added = match st.pick_mode {
            GeomPickMode::PickFace => ev
                .clicked_sub
                .filter(|s| s.kind == PickEntityKind::Face)
                .map(|s| GeomSelector::CadFace { feature: 0, face: s.index }),
            GeomPickMode::PickEdge => ev
                .clicked_sub
                .filter(|s| s.kind == PickEntityKind::Edge)
                .map(|s| GeomSelector::CadEdge { feature: 0, edge: s.index }),
            GeomPickMode::PickPoint => ev
                .clicked_sub
                .filter(|s| s.kind == PickEntityKind::Vertex)
                .map(|s| GeomSelector::CadVertex { feature: 0, vertex: s.index })
                .or_else(|| ev.hover_point.map(|point| GeomSelector::Nearest { point })),
            GeomPickMode::TangentChain => {
                ev.hover_point.map(|seed| GeomSelector::Tangent { seed, angle_deg: st.pick_angle })
            }
            GeomPickMode::TangentEdge => ev.hover_point.map(|seed| GeomSelector::TangentEdge {
                seed,
                angle_deg: st.pick_angle,
                crease: DEFAULT_CREASE_ANGLE,
            }),
            GeomPickMode::None | GeomPickMode::PickFeatureEdges(_) => None,
        };
        if let Some(sel) = added {
            let unstable = !outcome.used_occt
                && matches!(
                    sel,
                    GeomSelector::CadFace { .. } | GeomSelector::CadEdge { .. } | GeomSelector::CadVertex { .. }
                );
            if !iface.selectors.contains(&sel) {
                iface.selectors.push(sel);
                st.resolved_key = 0;
                if unstable {
                    st.set_status(format!(
                        "Added selector to '{}' (fallback mesh: IDs may shift on edit; prefer Tangent/Plane/Box)",
                        iface.name
                    ));
                } else {
                    st.set_status(format!("Added selector to '{}'", iface.name));
                }
                discrete = true;
            }
        } else {
            st.set_status("No matching entity under cursor");
        }
    }

    discrete
}

pub(super) fn ensure_mesh_render_cache<'a>(
    st: &'a mut GeomEditorState,
    asset: &GeometryAsset,
    mesh: &Arc<Mesh>,
    mat_tint: Option<Color32>,
) -> &'a MeshRenderCache {
    let color = mat_tint.map(|c| [c.r(), c.g(), c.b()]).unwrap_or([170, 178, 198]);
    let key_matches = st.mesh_render_cache.as_ref().is_some_and(|c| {
        c.mesh_key == st.last_mesh_key && c.asset_name == asset.name && c.node_edit == st.node_edit && c.color == color
    });
    if !key_matches {
        let snap = Snapshot {
            nodes: mesh.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(),
            ..Default::default()
        };
        let visuals = vec![Visual::Mesh {
            comp: ACTIVE_MESH_COMP,
            src: NodeSrc::Global,
            nodes: Arc::new((0..mesh.nodes.len() as i32).collect()),
            tris: Arc::new(mesh.tris.clone()),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(mesh.lines.clone()),
            color,
            name: asset.name.clone(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        }];
        let pick_points = if st.node_edit {
            mesh.nodes
                .iter()
                .enumerate()
                .map(|(ni, &p)| (p, PickSubId::new(PickEntityKind::Node, ni as u32).pack()))
                .collect()
        } else {
            Vec::new()
        };
        let bad_lines = compute_bad_elem_lines(mesh);
        let bounds = mesh_bounds(mesh);
        st.mesh_render_cache = Some(MeshRenderCache {
            mesh_key: st.last_mesh_key.clone(),
            asset_name: asset.name.clone(),
            node_edit: st.node_edit,
            color,
            snap,
            visuals,
            pick_points,
            bad_lines,
            bounds,
        });
    }
    st.mesh_render_cache.as_ref().unwrap()
}

fn compute_bad_elem_lines(mesh: &Mesh) -> Vec<([f64; 3], [f64; 3], bool)> {
    const MAX_SEGS: usize = 2400;
    let mut out = Vec::new();
    let Some((kind, qs)) = omp::fe::quality::mesh_elem_qualities(mesh) else {
        return out;
    };
    let edge_pairs: &[(usize, usize)] = match kind {
        omp::fe::quality::CellKind::Tri => &[(0, 1), (1, 2), (2, 0)],
        omp::fe::quality::CellKind::Quad => &[(0, 1), (1, 2), (2, 3), (3, 0)],
        omp::fe::quality::CellKind::Tet => &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
        omp::fe::quality::CellKind::Hex => &[
            (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7),
        ],
        omp::fe::quality::CellKind::Prism => {
            &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]
        }
    };
    for (ei, q) in qs.iter().enumerate() {
        let inverted = q.scaled_jacobian <= 0.0 || q.measure <= 0.0;
        let skewed = q.skew_equiangle > 0.9;
        if !inverted && !skewed {
            continue;
        }
        let Some(elem) = mesh.elems.get(ei) else { continue };
        for &(ia, ib) in edge_pairs {
            if let (Some(&na), Some(&nb)) = (elem.get(ia), elem.get(ib))
                && let (Some(&pa), Some(&pb)) = (mesh.nodes.get(na as usize), mesh.nodes.get(nb as usize))
            {
                out.push((pa, pb, inverted));
                if out.len() >= MAX_SEGS {
                    return out;
                }
            }
        }
    }
    out
}

pub(super) fn ensure_mesh_with_model_cache<'a>(
    st: &'a mut GeomEditorState,
    asset: &GeometryAsset,
    mesh: &Arc<Mesh>,
    mat_tint: Option<Color32>,
    p: &omp::run::Preview,
    preview_rev: u64,
) -> &'a MeshWithModelCache {
    let color = mat_tint.map(|c| [c.r(), c.g(), c.b()]).unwrap_or([170, 178, 198]);
    let key_matches = st.mesh_with_model_cache.as_ref().is_some_and(|c| {
        c.mesh_key == st.last_mesh_key && c.asset_name == asset.name && c.color == color && c.preview_rev == preview_rev
    });
    if !key_matches {
        let mut snap = p.snap.clone();
        let base_node = snap.nodes.len() as i32;
        snap.nodes.extend(mesh.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]));
        let mut visuals = p.visuals.clone();
        visuals.push(Visual::Mesh {
            comp: ACTIVE_MESH_COMP,
            src: NodeSrc::Global,
            nodes: Arc::new((base_node..base_node + mesh.nodes.len() as i32).collect()),
            tris: Arc::new(mesh.tris.clone()),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(mesh.lines.clone()),
            color,
            name: asset.name.clone(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
        st.mesh_with_model_cache = Some(MeshWithModelCache {
            mesh_key: st.last_mesh_key.clone(),
            asset_name: asset.name.clone(),
            color,
            preview_rev,
            snap,
            visuals,
        });
    }
    st.mesh_with_model_cache.as_ref().unwrap()
}

pub(super) fn viewport_3d_mesh(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    mesh: &Arc<Mesh>,
    mat_tint: Option<Color32>,
    model_preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;
    let mut points = Vec::new();
    let sel_iface = st.selected_iface.clone();
    for (k, r) in st.resolved_ifaces.iter().enumerate() {
        let active = sel_iface.as_deref() == Some(r.name.as_str());
        let col = if active { theme::iface_active(dark) } else { theme::iface_palette(k, dark) };
        let rad = if active { 4.2 } else { 2.5 };
        for &ni in &r.nodes {
            if let Some(&p) = mesh.nodes.get(ni as usize) {
                points.push((p, col, rad));
            }
        }
    }

    let box_sel = st.node_edit && st.node_edit_mode == NodeEditMode::BoxSelect;
    let paint_mode = st.node_edit && st.node_edit_mode == NodeEditMode::Brush;
    let hint = if st.node_edit {
        match st.node_edit_mode {
            NodeEditMode::Click => "click a node to add/remove · Esc: exit · drag: orbit · scroll: zoom",
            NodeEditMode::Brush => "left-drag: brush nodes · Esc: exit · right-drag: orbit · scroll: zoom",
            NodeEditMode::BoxSelect => "left-drag rectangle: box-select nodes · Esc: exit · right-drag: orbit",
        }
    } else {
        "drag or middle-drag: orbit · shift+drag: pan · wheel: zoom to cursor · middle double-click: fit"
    };

    let cache_bounds = ensure_mesh_render_cache(st, asset, mesh, mat_tint).bounds;
    let active_preview = st.show_model_preview.then_some(model_preview).flatten();
    let nav_bounds =
        if active_preview.is_some() { union_bounds(cache_bounds, st.preview_bounds) } else { cache_bounds };
    let orbit_center = if active_preview.is_some() {
        if (st.fit_requested || !st.view3d.fitted)
            && let Some((lo, hi)) = nav_bounds
        {
            st.view3d.fit_box(lo, hi);
            st.fit_requested = false;
        }
        None
    } else {
        sync_orbit_center(st, cache_bounds)
    };
    let mut lines3d = Vec::new();
    let mut surfaces = Vec::new();
    if let Some(p) = active_preview {
        append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
        let _ = ensure_mesh_with_model_cache(st, asset, mesh, mat_tint, p, preview_rev);
    }
    let cache = st.mesh_render_cache.as_ref().unwrap();
    if st.show_bad_elements {
        let err_c = theme::error(dark);
        let warn_c = theme::warn(dark);
        for &(a, b, inv) in &cache.bad_lines {
            lines3d.push((a, b, if inv { err_c } else { warn_c }));
        }
    }
    let (vis_slice, snap_ref, extra_bounds) = if let Some(p) = active_preview {
        let merged = st.mesh_with_model_cache.as_ref().unwrap();
        (merged.visuals.as_slice(), &merged.snap, p.cfd.bounds)
    } else {
        (cache.visuals.as_slice(), &cache.snap, None)
    };
    let opts = DrawOpts {
        points,
        lines3d,
        surfaces,
        bounds: extra_bounds,
        pick_points: &cache.pick_points,
        paint_mode,
        box_select: box_sel,
        hint: Some(hint.into()),
        orbit_center,
        ..Default::default()
    };
    st.view3d.ext_nav = true;
    let nav_rect = crate::app::geom_nav::viewport_rect(ui);
    crate::app::geom_nav::begin(
        ui,
        &mut st.view3d,
        &mut st.solidcraft.nav,
        nav_rect,
        nav_bounds,
        box_sel || paint_mode,
    );
    let mut ev = st.view3d.show(ui, vis_slice, snap_ref, &opts);
    crate::app::geom_nav::finish(ui, &mut st.view3d, &mut st.solidcraft.nav, nav_rect, nav_bounds, cache_bounds);
    if st.solidcraft.nav.claimed() {
        ev.clicked = None;
        ev.clicked_sub = None;
        ev.clicked_empty = false;
    }

    if st.node_edit
        && let Some(ref iname) = st.selected_iface
    {
        let mut nodes_hit: Vec<u32> = Vec::new();
        let mut stroke_ended = false;
        match st.node_edit_mode {
            NodeEditMode::Click => {
                if ev.clicked.is_some()
                    && let Some(sub) = ev.clicked_sub
                    && sub.kind == PickEntityKind::Node
                {
                    nodes_hit.push(sub.index);
                    discrete = true;
                }
            }
            NodeEditMode::Brush => {
                if ev.dragging_primary {
                    if let Some(w) = ev.hover_point {
                        let far = st.last_brush_pt.is_none_or(|l| omp::fe::geom::dist(l, w) > st.brush_radius * 0.35);
                        if far {
                            for (ni, &p) in mesh.nodes.iter().enumerate() {
                                if omp::fe::geom::dist(p, w) <= st.brush_radius {
                                    nodes_hit.push(ni as u32);
                                }
                            }
                            st.last_brush_pt = Some(w);
                        }
                    }
                } else {
                    if st.last_brush_pt.is_some() || st.brush_dirty {
                        stroke_ended = true;
                    }
                    st.last_brush_pt = None;
                }
            }
            NodeEditMode::BoxSelect => {
                if !ev.box_selected_ids.is_empty() {
                    for raw in ev.box_selected_ids {
                        if let Some(sub) = PickSubId::unpack(raw)
                            && sub.kind == PickEntityKind::Node
                        {
                            nodes_hit.push(sub.index);
                        }
                    }
                    discrete = true;
                }
            }
        }
        if !nodes_hit.is_empty() {
            apply_node_edits(asset, mesh, iname, &nodes_hit, st.node_polarity);
            if st.node_edit_mode == NodeEditMode::Brush {
                patch_resolved_iface(&mut st.resolved_ifaces, iname, &nodes_hit, st.node_polarity);
                st.brush_dirty = true;
            } else {
                st.resolved_key = 0;
            }
        }
        if stroke_ended && st.brush_dirty {
            st.brush_dirty = false;
            st.resolved_key = 0;
            discrete = true;
        }
    }

    discrete
}

// ============================================================================
// Embedded 2D orthographic sketch / mesh canvas (reusing geom2d_editor helpers)
// ============================================================================

pub(super) fn viewport_2d(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    env: &ParamEnv,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;

    viewport_2d_toolbar(ui, st);

    let eval_err = eval_res.as_ref().and_then(|r| r.as_ref().err());
    if let Some(err) = eval_err {
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, ic::ERROR, 14.0, theme::error(dark));
            ui.label(
                RichText::new(if st.last_good_eval.is_some() {
                    format!("Geometry error (showing last valid preview): {err}")
                } else {
                    format!("Geometry error: {err}")
                })
                .small()
                .color(theme::error(dark)),
            );
        });
    }

    let outcome_opt = eval_res.as_ref().and_then(|r| r.as_ref().ok()).or(st.last_good_eval.as_ref()).cloned();

    let avail = ui.available_size().max(vec2(200.0, 200.0));
    let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
    let rect = resp.rect;
    let vis = ui.visuals().clone();
    painter.rect_filled(rect, 0.0, vis.extreme_bg_color);
    let painter = painter.with_clip_rect(rect);

    if !st.view2d.fitted
        && let Some(ref out) = outcome_opt
    {
        if let Some(ref g2) = out.geom2d {
            let (lo, hi) = g2.bounds();
            fit_bounds(&mut st.view2d, lo, hi, rect);
        } else {
            fit_bounds(&mut st.view2d, [-0.5, -0.5], [0.5, 0.5], rect);
        }
        st.view2d.fitted = true;
    }

    // Zoom around cursor
    if let Some(hp) = resp.hover_pos() {
        let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let f = ((scroll * 0.002) as f64).exp() * zoom as f64;
        if (f - 1.0).abs() > 1e-9 {
            let cw = s2w(rect, st.view2d.vc, st.view2d.scale, hp);
            st.view2d.scale = (st.view2d.scale * f).clamp(1e-6, 1e9);
            st.view2d.vc = [
                cw[0] - (hp.x - rect.center().x) as f64 / st.view2d.scale,
                cw[1] + (hp.y - rect.center().y) as f64 / st.view2d.scale,
            ];
        }
    }
    let (vc, sc) = (st.view2d.vc, st.view2d.scale);
    draw_grid_axes(&painter, rect, vc, sc, &vis);

    let accent = vis.hyperlink_color;
    let ink = vis.strong_text_color();
    let tol = 0.5 / sc;
    let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
    let origin = asset.plane.origin;
    let to_local2 = |p3: [f64; 3]| -> P {
        let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, origin));
        [v[0], v[1]]
    };

    if st.step == GeomStep::Meshing
        && let Some(Ok(mesh)) = mesh_res
    {
        viewport_2d_mesh_overlay(&painter, rect, asset, st, mesh, vc, sc, accent, dark);
        discrete |= viewport_2d_node_edit(ui, &painter, &resp, rect, asset, st, mesh, vc, sc);
    }

    // Draw cached evaluated 2D outlines (closed in ink, open profiles in amber)
    let zb = (sc.log2() * 2.0).round() as i32;
    if let Some(ref out) = outcome_opt
        && let Some(ref g2) = out.geom2d
    {
        if st.outlines_2d_key != (st.eval_key, zb) {
            st.outlines_2d = g2.outlines_tagged(tol);
            st.outlines_2d_key = (st.eval_key, zb);
        }
        let open_col = theme::geom_open_curve(dark);
        for (pts, closed) in &st.outlines_2d {
            let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
            if *closed {
                painter.add(egui::Shape::closed_line(q, Stroke::new(1.8, ink)));
            } else {
                painter.add(egui::Shape::line(q, Stroke::new(2.0, open_col)));
            }
        }
    }

    // Step 1 selector gizmos in 2D
    if st.step == GeomStep::Setup
        && let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter().find(|i| &i.name == iname)
    {
        paint_2d_selector_gizmos(&painter, rect, vc, sc, &iface.selectors, &st.outlines_2d, &to_local2, &rot_m, dark);
    }

    // Selected feature outline & draggable handles (Step 1)
    let sel_feat_idx =
        if st.step == GeomStep::Setup { st.selected_feature.filter(|&i| i < asset.features.len()) } else { None };
    let mut handles: Vec<P> = Vec::new();
    let mut locked_handles: Vec<bool> = Vec::new();
    if let Some(fi) = sel_feat_idx
        && let Some(g2s) = geom_op_to_g2shape(&asset.features[fi].shape, env)
    {
        for (pts, closed) in g2s.sample(tol) {
            let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
            if closed {
                painter.add(egui::Shape::closed_line(q, Stroke::new(2.2, accent)));
            } else {
                painter.add(egui::Shape::line(q, Stroke::new(2.2, accent)));
            }
        }
        if let G2Shape::Sketch { start, segs, .. } = &g2s {
            draw_sketch_guides(&painter, rect, vc, sc, *start, segs, accent);
        }
        handles = g2s.handles();
        locked_handles = (0..handles.len()).map(|k| handle_is_fully_expr(&asset.features[fi].shape, k)).collect();
        for (k, &p) in handles.iter().enumerate() {
            let q = w2s(rect, vc, sc, p);
            let fully_locked = locked_handles.get(k).copied().unwrap_or(false);
            let partial_expr = !fully_locked && handle_has_any_expr(&asset.features[fi].shape, k);
            let on = st.view2d.drag == Some(k);
            if fully_locked {
                let r = Rect::from_center_size(q, vec2(7.0, 7.0));
                painter.rect_filled(r, 1.0, vis.widgets.noninteractive.bg_fill);
                painter.rect_stroke(r, 1.0, Stroke::new(1.2, vis.weak_text_color()), egui::StrokeKind::Inside);
            } else {
                let fill = if on {
                    theme::vp_select(dark)
                } else if partial_expr {
                    accent.gamma_multiply(0.55)
                } else {
                    accent
                };
                painter.circle_filled(q, if on { 6.0 } else { 4.5 }, fill);
                painter.circle_stroke(q, if on { 6.0 } else { 4.5 }, Stroke::new(1.0, vis.extreme_bg_color));
            }
        }
    }

    discrete |= viewport_2d_interaction(ui, &resp, rect, asset, st, env, sel_feat_idx, &handles, &locked_handles);

    if resp.double_clicked() {
        st.view2d.fitted = false;
    }
    let scrim = theme::scrim_fill(dark);
    let scrim_stroke = Stroke::new(1.0, theme::popover_stroke(dark));
    let pad = vec2(6.0, 3.0);
    if let Some(hp) = resp.hover_pos() {
        let alt = ui.input(|i| i.modifiers.alt);
        let snap_on = st.view2d.snap_on != alt;
        let w = snap_pt(s2w(rect, st.view2d.vc, st.view2d.scale, hp), snap_on, st.view2d.snap);
        let col = vis.weak_text_color();
        let g = painter.layout_no_wrap(
            format!("u {:.5}  v {:.5}  [m]", w[0], w[1]),
            FontId::monospace(theme::FONT_MIN),
            col,
        );
        let sz = g.size() + pad * 2.0;
        let pill = Rect::from_min_size(pos2(rect.right() - 8.0 - sz.x, rect.top() + 8.0), sz);
        painter.rect_filled(pill, CornerRadius::same(theme::R_SM), scrim);
        painter.rect_stroke(pill, CornerRadius::same(theme::R_SM), scrim_stroke, StrokeKind::Inside);
        painter.galley(pill.min + pad, g, col);
    }
    // Offset 2D hint above X-axis tick labels (`bottom - 24.0`) with a translucent scrim pill
    if rect.width() > 220.0 {
        let col = vis.weak_text_color();
        let g = painter.layout(
            "wheel: zoom · drag background: pan · drag handles: edit · alt: toggle snap · double-click: fit".into(),
            FontId::proportional(theme::FONT_MIN),
            col,
            (rect.width() - 28.0).max(120.0),
        );
        let sz = g.size() + pad * 2.0;
        let pill = Rect::from_min_size(pos2(rect.left() + 8.0, rect.bottom() - 24.0 - sz.y), sz);
        painter.rect_filled(pill, CornerRadius::same(theme::R_SM), scrim);
        painter.rect_stroke(pill, CornerRadius::same(theme::R_SM), scrim_stroke, StrokeKind::Inside);
        painter.galley(pill.min + pad, g, col);
    }

    discrete
}

pub(super) fn viewport_2d_toolbar(ui: &mut egui::Ui, st: &mut GeomEditorState) {
    // Align right in a single-row horizontal strip so toolbar controls never sit behind the floating Model Tree
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.add_space(8.0);
            if st.step == GeomStep::Setup && st.pick_mode != GeomPickMode::None && ui.small_button("Done picking (Esc)").clicked() {
                st.pick_mode = GeomPickMode::None;
            }
            if st.step == GeomStep::Setup {
                ui.checkbox(&mut st.view2d.add_points, "Click adds points")
                    .on_hover_text("With a 2D Polygon, Polyline, or Sketch selected, clicking adds a vertex");
            }
            ui.add_enabled_ui(st.view2d.snap_on, |ui| {
                crate::app::numfield::bounded_drag(ui, &mut st.view2d.snap, 1e-9, 1e6, |dv| {
                    dv.speed(0.001).suffix(" m").max_decimals(5)
                });
            });
            ui.checkbox(&mut st.view2d.snap_on, "Snap");
            if ui.add(icons::button(ic::FIT, "Fit")).on_hover_text("Fit 2D geometry in the canvas").clicked() {
                st.view2d.fitted = false;
            }
            if st.fit_requested {
                st.view2d.fitted = false;
                st.fit_requested = false;
            }
        });
    });
}

pub(super) fn viewport_2d_mesh_overlay(
    painter: &egui::Painter,
    rect: Rect,
    asset: &GeometryAsset,
    st: &mut GeomEditorState,
    mesh: &Arc<Mesh>,
    vc: P,
    sc: f64,
    accent: Color32,
    dark: bool,
) {
    let mut ph = std::collections::hash_map::DefaultHasher::new();
    for x in asset.plane.origin.iter().chain(&asset.plane.rot) {
        x.to_bits().hash(&mut ph);
    }
    let plane_hash = ph.finish();
    let cache_ok =
        st.mesh_2d_cache.as_ref().is_some_and(|c| c.mesh_key == st.last_mesh_key && c.plane_hash == plane_hash);

    if !cache_ok {
        let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
        let to_local2 = |p3: [f64; 3]| -> P {
            let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, asset.plane.origin));
            [v[0], v[1]]
        };
        let mut polys = Vec::with_capacity(mesh.elems.len());
        let mut edge_set: HashSet<(u32, u32)> = HashSet::new();
        let mut lines = Vec::new();
        for e in &mesh.elems {
            let nc = mesh.shape.n_corners().min(e.len());
            if nc >= 3 {
                let poly: Vec<P> =
                    e[..nc].iter().filter_map(|&ni| mesh.nodes.get(ni as usize).map(|&p| to_local2(p))).collect();
                if poly.len() >= 3 {
                    polys.push(poly);
                }
                for k in 0..nc {
                    let (a, b) = (e[k], e[(k + 1) % nc]);
                    if edge_set.insert((a.min(b), a.max(b)))
                        && let (Some(&pa), Some(&pb)) = (mesh.nodes.get(a as usize), mesh.nodes.get(b as usize))
                    {
                        lines.push([to_local2(pa), to_local2(pb)]);
                    }
                }
            }
        }
        st.mesh_2d_cache = Some(Mesh2DCache { mesh_key: st.last_mesh_key.clone(), plane_hash, polys, lines });
    }

    let cache = st.mesh_2d_cache.as_ref().unwrap();
    let fill = accent.gamma_multiply(0.10);
    let line = Stroke::new(0.8, accent.gamma_multiply(0.6));
    let mut scratch = Vec::with_capacity(8);
    for poly in &cache.polys {
        scratch.clear();
        for &p in poly {
            scratch.push(w2s(rect, vc, sc, p));
        }
        painter.add(egui::Shape::convex_polygon(scratch.clone(), fill, Stroke::NONE));
    }
    for [a, b] in &cache.lines {
        painter.line_segment([w2s(rect, vc, sc, *a), w2s(rect, vc, sc, *b)], line);
    }

    let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
    let to_local2 = |p3: [f64; 3]| -> P {
        let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, asset.plane.origin));
        [v[0], v[1]]
    };
    let sel_name = st.selected_iface.as_deref();
    for (k, r) in st.resolved_ifaces.iter().enumerate() {
        let active = sel_name == Some(r.name.as_str());
        let col = if active { theme::iface_active(dark) } else { theme::iface_palette(k, dark) };
        let rad = if active { 4.5 } else { 3.0 };
        for &ni in &r.nodes {
            if let Some(&p) = mesh.nodes.get(ni as usize) {
                painter.circle_filled(w2s(rect, vc, sc, to_local2(p)), rad, col);
            }
        }
    }
}

pub(super) fn viewport_2d_node_edit(
    ui: &egui::Ui,
    painter: &egui::Painter,
    resp: &egui::Response,
    rect: Rect,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    mesh: &Arc<Mesh>,
    vc: P,
    sc: f64,
) -> bool {
    let mut discrete = false;
    if !st.node_edit {
        return false;
    }
    let Some(ref iname) = st.selected_iface.clone() else {
        return false;
    };
    let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
    let to_local2 = |p3: [f64; 3]| -> P {
        let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, asset.plane.origin));
        [v[0], v[1]]
    };

    if st.node_edit_mode == NodeEditMode::BoxSelect {
        if resp.drag_started_by(egui::PointerButton::Primary) {
            st.last_brush_pt = resp.interact_pointer_pos().map(|p| [p.x as f64, p.y as f64, 0.0]);
        }
        if let Some(a_pt) = st.last_brush_pt {
            let a = pos2(a_pt[0] as f32, a_pt[1] as f32);
            let b = resp.interact_pointer_pos().or(resp.hover_pos()).unwrap_or(a);
            let r = Rect::from_two_pos(a, b);
            if resp.drag_stopped_by(egui::PointerButton::Primary) || !ui.input(|i| i.pointer.primary_down()) {
                st.last_brush_pt = None;
                if r.width() > 3.0 || r.height() > 3.0 {
                    let hits: Vec<u32> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| r.contains(w2s(rect, vc, sc, to_local2(**p))))
                        .map(|(ni, _)| ni as u32)
                        .collect();
                    if !hits.is_empty() {
                        apply_node_edits(asset, mesh, iname, &hits, st.node_polarity);
                        st.resolved_key = 0;
                        discrete = true;
                    }
                }
            } else {
                let dark = ui.visuals().dark_mode;
                painter.rect_filled(r, 0.0, theme::sel_box_fill_for(dark));
                painter.rect_stroke(
                    r,
                    0.0,
                    Stroke::new(1.5, theme::sel_box_stroke_for(dark)),
                    egui::StrokeKind::Inside,
                );
            }
        }
    } else if st.node_edit_mode == NodeEditMode::Brush {
        if resp.dragged_by(egui::PointerButton::Primary)
            && let Some(pp) = resp.interact_pointer_pos()
        {
            let w2 = s2w(rect, vc, sc, pp);
            let w3 = asset.plane.to_world(w2);
            let far = st.last_brush_pt.is_none_or(|l| omp::fe::geom::dist(l, w3) > st.brush_radius * 0.35);
            if far {
                let hits: Vec<u32> = mesh
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| omp::fe::geom::dist(**p, w3) <= st.brush_radius)
                    .map(|(ni, _)| ni as u32)
                    .collect();
                if !hits.is_empty() {
                    apply_node_edits(asset, mesh, iname, &hits, st.node_polarity);
                    patch_resolved_iface(&mut st.resolved_ifaces, iname, &hits, st.node_polarity);
                    st.brush_dirty = true;
                }
                st.last_brush_pt = Some(w3);
            }
        } else {
            if st.brush_dirty {
                st.brush_dirty = false;
                st.resolved_key = 0;
                discrete = true;
            }
            st.last_brush_pt = None;
        }
    } else if resp.clicked_by(egui::PointerButton::Primary)
        && let Some(pp) = resp.interact_pointer_pos()
    {
        let mut best: Option<(u32, f32)> = None;
        for (ni, &p) in mesh.nodes.iter().enumerate() {
            let d = w2s(rect, vc, sc, to_local2(p)).distance(pp);
            if d < 12.0 && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((ni as u32, d));
            }
        }
        if let Some((ni, _)) = best {
            apply_node_edits(asset, mesh, iname, &[ni], st.node_polarity);
            st.resolved_key = 0;
            discrete = true;
        }
    }
    discrete
}

pub(super) fn paint_2d_selector_gizmos(
    painter: &egui::Painter,
    rect: Rect,
    vc: P,
    sc: f64,
    selectors: &[GeomSelector],
    outlines: &[(Vec<P>, bool)],
    to_local2: &dyn Fn([f64; 3]) -> P,
    rot_m: &[[f64; 3]; 3],
    dark: bool,
) {
    let active_col = theme::iface_active(dark);
    for sel in selectors {
        match sel {
            GeomSelector::All => {
                for (pts, closed) in outlines {
                    let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
                    if *closed {
                        painter.add(egui::Shape::closed_line(q, Stroke::new(2.5, active_col)));
                    } else {
                        painter.add(egui::Shape::line(q, Stroke::new(2.5, active_col)));
                    }
                }
            }
            GeomSelector::Box { min, max } => {
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for sx in [min[0], max[0]] {
                    for sy in [min[1], max[1]] {
                        for sz in [min[2], max[2]] {
                            let p2 = to_local2([sx, sy, sz]);
                            lo[0] = lo[0].min(p2[0]);
                            lo[1] = lo[1].min(p2[1]);
                            hi[0] = hi[0].max(p2[0]);
                            hi[1] = hi[1].max(p2[1]);
                        }
                    }
                }
                let p0 = w2s(rect, vc, sc, lo);
                let p1 = w2s(rect, vc, sc, hi);
                let r = Rect::from_two_pos(p0, p1);
                painter.rect_stroke(r, 0.0, Stroke::new(1.6, theme::gizmo_box(dark)), egui::StrokeKind::Inside);
            }
            GeomSelector::Sphere { center, radius } => {
                let c = w2s(rect, vc, sc, to_local2(*center));
                let r_px = (radius.abs() * sc) as f32;
                painter.circle_stroke(c, r_px.max(2.0), Stroke::new(1.6, theme::gizmo_sphere(dark)));
                painter.circle_filled(c, 3.5, theme::gizmo_sphere(dark));
            }
            GeomSelector::Plane { point, normal, .. } => {
                let col = theme::gizmo_plane(dark);
                let p2 = to_local2(*point);
                let n3 = omp::fe::geom::mat_t_vec(*rot_m, *normal);
                let nlen = (n3[0] * n3[0] + n3[1] * n3[1]).sqrt();
                let c = w2s(rect, vc, sc, p2);
                painter.circle_filled(c, 4.0, col);
                if nlen > 1e-6 {
                    let nx = n3[0] / nlen;
                    let ny = n3[1] / nlen;
                    let tx = -ny;
                    let ty = nx;
                    let span = (rect.width().max(rect.height()) as f64) / sc;
                    let a = w2s(rect, vc, sc, [p2[0] - tx * span, p2[1] - ty * span]);
                    let b = w2s(rect, vc, sc, [p2[0] + tx * span, p2[1] + ty * span]);
                    painter.line_segment([a, b], Stroke::new(1.5, col));
                    let tip = w2s(rect, vc, sc, [p2[0] + nx * 24.0 / sc, p2[1] + ny * 24.0 / sc]);
                    painter.line_segment([c, tip], Stroke::new(1.5, col));
                }
            }
            GeomSelector::Nearest { point } | GeomSelector::Tangent { seed: point, .. } => {
                let c = w2s(rect, vc, sc, to_local2(*point));
                painter.circle_stroke(c, 7.0, Stroke::new(1.8, active_col));
                painter.circle_filled(c, 3.5, active_col);
            }
            GeomSelector::TangentEdge { seed, .. } => {
                let s2 = to_local2(*seed);
                let c = w2s(rect, vc, sc, s2);
                painter.circle_stroke(c, 7.0, Stroke::new(1.8, active_col));
                painter.circle_filled(c, 3.5, active_col);
                // Highlight closest segment in outlines
                let mut best: Option<(P, P, f64)> = None;
                for (pts, closed) in outlines {
                    if pts.len() < 2 {
                        continue;
                    }
                    let n = if *closed { pts.len() } else { pts.len() - 1 };
                    for k in 0..n {
                        let a = pts[k];
                        let b = pts[(k + 1) % pts.len()];
                        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                        let d = ((mid[0] - s2[0]).powi(2) + (mid[1] - s2[1]).powi(2)).sqrt();
                        if best.is_none_or(|(_, _, bd)| d < bd) {
                            best = Some((a, b, d));
                        }
                    }
                }
                if let Some((a, b, _)) = best {
                    painter.line_segment([w2s(rect, vc, sc, a), w2s(rect, vc, sc, b)], Stroke::new(3.0, active_col));
                }
            }
            GeomSelector::Paint { pts, .. } => {
                for &p in pts {
                    painter.circle_filled(w2s(rect, vc, sc, to_local2(p)), 4.0, active_col);
                }
            }
            _ => {}
        }
    }
}

pub(super) fn viewport_2d_interaction(
    ui: &egui::Ui,
    resp: &egui::Response,
    rect: Rect,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    env: &ParamEnv,
    sel_feat_idx: Option<usize>,
    handles: &[P],
    locked_handles: &[bool],
) -> bool {
    let mut discrete = false;
    let alt = ui.input(|i| i.modifiers.alt);
    let snap_on = st.view2d.snap_on != alt;
    let picking_2d = st.step == GeomStep::Setup && st.pick_mode != GeomPickMode::None;
    let (vc, sc) = (st.view2d.vc, st.view2d.scale);

    if resp.drag_started_by(egui::PointerButton::Primary) && !picking_2d && !st.node_edit {
        st.view2d.drag = None;
        if let Some(pp) = resp.interact_pointer_pos() {
            let mut best: Option<(usize, f32)> = None;
            for (k, &p) in handles.iter().enumerate() {
                if locked_handles.get(k).copied().unwrap_or(false) {
                    continue;
                }
                let d = w2s(rect, vc, sc, p).distance(pp);
                if d < 10.0 && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((k, d));
                }
            }
            st.view2d.drag = best.map(|b| b.0);
        }
    }
    if resp.dragged_by(egui::PointerButton::Primary) && !st.node_edit {
        match (st.view2d.drag, sel_feat_idx, resp.interact_pointer_pos()) {
            (Some(k), Some(fi), Some(pp)) => {
                let p = snap_pt(s2w(rect, vc, sc, pp), snap_on, st.view2d.snap);
                apply_2d_handle(&mut asset.features[fi].shape, env, k, p);
            }
            _ if !picking_2d => {
                let d = resp.drag_delta();
                st.view2d.vc = [vc[0] - d.x as f64 / sc, vc[1] + d.y as f64 / sc];
            }
            _ => {}
        }
    } else if resp.dragged_by(egui::PointerButton::Middle) || resp.dragged_by(egui::PointerButton::Secondary) {
        let d = resp.drag_delta();
        st.view2d.vc = [vc[0] - d.x as f64 / sc, vc[1] + d.y as f64 / sc];
    }
    if resp.drag_stopped() {
        st.view2d.drag = None;
    }

    // Click to pick in 2D Setup (with deduplication) or append points
    if resp.clicked_by(egui::PointerButton::Primary)
        && let Some(pp) = resp.interact_pointer_pos()
    {
        if picking_2d
            && let Some(ref iname) = st.selected_iface
            && let Some(iface) = asset.interfaces.iter_mut().find(|i| &i.name == iname)
        {
            let w2 = s2w(rect, vc, sc, pp);
            let w3 = asset.plane.to_world(w2);
            let sel = match st.pick_mode {
                GeomPickMode::PickPoint => Some(GeomSelector::Nearest { point: w3 }),
                GeomPickMode::PickEdge => {
                    Some(GeomSelector::TangentEdge { seed: w3, angle_deg: st.pick_angle, crease: DEFAULT_CREASE_ANGLE })
                }
                _ => None,
            };
            if let Some(s) = sel {
                let dup = iface.selectors.contains(&s)
                    || iface.selectors.iter().any(|existing| match (existing, &s) {
                        (GeomSelector::Nearest { point: a }, GeomSelector::Nearest { point: b }) => {
                            omp::fe::geom::dist(*a, *b) < 1e-9
                        }
                        (
                            GeomSelector::TangentEdge { seed: a, angle_deg: aa, .. },
                            GeomSelector::TangentEdge { seed: b, angle_deg: ab, .. },
                        ) => omp::fe::geom::dist(*a, *b) < 1e-9 && (aa - ab).abs() < 1e-9,
                        _ => false,
                    });
                if !dup {
                    iface.selectors.push(s);
                    st.resolved_key = 0;
                    st.set_status(format!("Added 2D selector to '{}'", iface.name));
                    discrete = true;
                }
            }
        } else if st.step == GeomStep::Setup
            && st.view2d.add_points
            && let Some(fi) = sel_feat_idx
        {
            let p = snap_pt(s2w(rect, vc, sc, pp), snap_on, st.view2d.snap);
            match &mut asset.features[fi].shape {
                GeomOp::Polygon { pts } => {
                    pts.push(v2_num(p));
                    discrete = true;
                }
                GeomOp::Polyline { pts, .. } => {
                    pts.push(v3_num([p[0], p[1], 0.0]));
                    discrete = true;
                }
                GeomOp::Sketch { segs, .. } => {
                    segs.push(Seg::Line { to: p });
                    discrete = true;
                }
                _ => {}
            }
        }
    }

    discrete
}
