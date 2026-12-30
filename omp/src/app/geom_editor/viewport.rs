//! Geometry Editor viewport: 3D/1D/2D `View3D` preview, persistent face picking, and FE mesh display.

use super::state::*;
use crate::app::viewkit::Severity;
use crate::app::icons::{self, ui as ic};
use crate::app::theme;
use crate::app::view3d::{CadPreview, DrawOpts, PickEntityKind, PickSubId};
use eframe::egui::{self, Color32, RichText};
use omp::assemble::{NodeSrc, Visual};
use omp::fe::Mesh;
use omp::fe::select::DEFAULT_CREASE_ANGLE;
use omp::geom::eval::EvalOutcome;
use omp::geom::{CadSourceTarget, GeomDim, GeomOp, GeomSelector, GeometryAsset};
use omp::run::Snapshot;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

// ============================================================================
// Viewport (Right panel): 3D/1D View3D or 2D orthographic sketch/mesh canvas
// ============================================================================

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
                GeomSelector::FaceName { name, hint_point, .. } => {
                    let mut found = false;
                    for (fi, fname) in prev.face_names.iter().enumerate() {
                        if fname == name {
                            hl_faces.push(fi as u32);
                            found = true;
                        }
                    }
                    if !found
                        && let Some(pt) = hint_point
                    {
                        points.push((*pt, theme::warn(dark), 6.5));
                    }
                }
            }
        }
    }

    st.gizmo_cache = Some(Step1GizmoCache { key: cache_key, hl_faces, hl_edges, hl_verts, lines3d, points });
    st.gizmo_cache.as_ref().unwrap()
}

/// Draws the compact floating display-toggle pill (`Edges`, optional `Vertices`, optional
/// `Done picking (Esc)` / `Done editing (Esc)`) directly inside the 3D viewport beside the
/// top-left `[Raster ▾] [🎛] | [Persp]` render controls (wrapping cleanly below on narrow views),
/// leaving zero vertical gap below the ribbon and never overlapping the orientation compass.
fn draw_viewport_overlay_pill(
    ui: &mut egui::Ui,
    nav_rect: egui::Rect,
    st: &mut GeomEditorState,
    has_visuals: bool,
    show_vertices_toggle: bool,
    show_done_picking: bool,
    show_done_node_edit: bool,
) {
    let dark = ui.visuals().dark_mode;
    let live_rect = st.view3d.live_ui_rect(nav_rect);
    let gizmo_rect = crate::app::geom_nav::gizmo_overlay_rect(nav_rect, None);
    let show_follow_pill = has_visuals && nav_rect.width() > 340.0;
    let right_guard = gizmo_rect.left() - if show_follow_pill { 204.0 } else { 8.0 };

    let mut est_w = 78.0_f32;
    if show_vertices_toggle {
        est_w += 78.0;
    }
    if show_done_picking || show_done_node_edit {
        est_w += 132.0;
    }

    let (min_pos, max_x) = match live_rect {
        Some(lr) if lr.right() + 6.0 + est_w <= right_guard => {
            (egui::pos2(lr.right() + 6.0, lr.top()), right_guard)
        }
        Some(lr) => (
            egui::pos2(nav_rect.left() + 8.0, lr.bottom() + 6.0),
            (gizmo_rect.left() - 8.0).max(nav_rect.left() + 180.0),
        ),
        None => (
            egui::pos2(nav_rect.left() + 8.0, nav_rect.top() + 8.0),
            right_guard.max(nav_rect.left() + 180.0),
        ),
    };
    let bar_rect = egui::Rect::from_min_max(
        min_pos,
        egui::pos2(max_x.min(nav_rect.right() - 8.0).max(min_pos.x + 80.0), (min_pos.y + 40.0).min(nav_rect.bottom() - 8.0)),
    );

    let resp = ui.scope_builder(
        egui::UiBuilder::new().max_rect(bar_rect).layout(egui::Layout::top_down(egui::Align::Min)),
        |ui| {
            egui::Frame::NONE
                .fill(theme::scrim_fill(dark))
                .stroke(egui::Stroke::new(1.0, theme::popover_stroke(dark)))
                .corner_radius(theme::r_md())
                .inner_margin(egui::Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        crate::app::viewkit::toggle_chip(ui, &mut st.show_edges, "Edges", "Show element and face edges");
                        if show_vertices_toggle {
                            crate::app::viewkit::toggle_chip(ui, &mut st.show_vertices, "Vertices", "Show vertices");
                        }
                        if show_done_picking {
                            ui.separator();
                            if ui.add(crate::app::viewkit::mini_button("Done picking (Esc)")).clicked() {
                                st.pick_mode = GeomPickMode::None;
                            }
                        } else if show_done_node_edit {
                            ui.separator();
                            if ui.add(crate::app::viewkit::mini_button("Done editing (Esc)")).clicked() {
                                st.node_edit = false;
                                st.last_brush_pt = None;
                            }
                        }
                    });
                });
        },
    );
    st.vp_pill_rect = Some(resp.response.rect);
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
        // the normal viewport backdrop while there is nothing to draw yet
        let rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(rect, 0.0, theme::vp_bg(dark));
        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(rect.height() * 0.45);
                if eval_err.is_some() {
                    ui.label(RichText::new("Fix geometry errors to preview.").weak());
                } else {
                    ui.spinner();
                    ui.label(RichText::new("Evaluating geometry…").weak());
                }
            });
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
        GeomPickMode::None => (!prev.face_names.is_empty()).then_some(PickEntityKind::Face),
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

    let body_name_opt = asset.cad_source.as_ref().and_then(|src| match &src.target {
        CadSourceTarget::Body { name, .. } => Some(name.clone()),
        _ => None,
    });
    let active_body_name = body_name_opt.as_deref().unwrap_or(asset.name.as_str());

    let eval_k = st.eval_key;
    let (mut hl_faces, hl_edges, hl_verts, mut lines3d, points) = {
        let g = step1_gizmos_for_3d(st, asset, prev, eval_k, bounds, dark);
        (g.hl_faces.clone(), g.hl_edges.clone(), g.hl_verts.clone(), g.lines3d.clone(), g.points.clone())
    };
    if st.pick_mode == GeomPickMode::None && !st.last_selection.faces.is_empty() && !prev.face_names.is_empty() {
        for (bname, fname) in &st.last_selection.faces {
            if bname == active_body_name {
                for (fi, pfname) in prev.face_names.iter().enumerate() {
                    if pfname == fname && !hl_faces.contains(&(fi as u32)) {
                        hl_faces.push(fi as u32);
                    }
                }
            }
        }
    }
    let mut surfaces = Vec::new();
    if let Some(p) = active_preview {
        append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
    }

    // Zoom to selection: what the gizmos highlight (the picked interface or feature).
    let picked = !hl_faces.is_empty() || !hl_edges.is_empty() || !hl_verts.is_empty();
    let picked_bounds = || {
        let mut pts: Vec<[f64; 3]> = hl_verts.iter().filter_map(|&v| prev.vertices.get(v as usize).copied()).collect();
        let edges = prev.edge_segs.iter().zip(&prev.edge_ids).filter(|(_, id)| hl_edges.contains(id));
        pts.extend(edges.flat_map(|(s, _)| s.iter().filter_map(|&i| prev.edge_pts.get(i as usize).copied())));
        if let Some((lo, hi)) = crate::app::geom_nav::face_bounds(prev, &hl_faces) {
            pts.extend([lo, hi]);
        }
        crate::app::geom_nav::verts_bounds(&pts)
    };
    let picked_bounds: &dyn Fn() -> Option<crate::app::geom_nav::Bounds> = &picked_bounds;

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
            || matches!(
                st.pick_mode,
                GeomPickMode::PickEdge | GeomPickMode::TangentEdge | GeomPickMode::PickFeatureEdges(_)
            ),
        show_vertices: st.show_vertices || st.pick_mode == GeomPickMode::PickPoint,
    };

    let hint = match st.pick_mode {
        GeomPickMode::None => crate::app::viewkit::nav_hint(crate::app::viewkit::NavMode::Geometry),
        GeomPickMode::PickFace => "Click a face to add persistent face selector · Esc: done · Drag: orbit",
        GeomPickMode::PickEdge => "Click an edge to add CadEdge selector · Esc: done · Drag: orbit",
        GeomPickMode::PickPoint => "Click a vertex to add CadVertex selector · Esc: done · Drag: orbit",
        GeomPickMode::TangentChain => "Click a surface to add Tangent Chain selector · Esc: done · Drag: orbit",
        GeomPickMode::TangentEdge => "Click an edge/surface to add Tangent Edge selector · Esc: done · Drag: orbit",
        GeomPickMode::PickFeatureEdges(_) => {
            "Click an edge to toggle it on this Fillet/Chamfer · Esc: done · Drag: orbit"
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
    let has_visuals = !vis_slice.is_empty();
    let show_pill = st.pick_mode != GeomPickMode::None
        || matches!(st.stage, GeomEditorStage::InterfacesRegions | GeomEditorStage::MeshingInterfaces);
    let over_pill = show_pill
        && ui.input(|i| i.pointer.hover_pos()).is_some_and(|p| st.vp_pill_rect.is_some_and(|r| r.contains(p)));
    st.view3d.ext_nav = true;
    st.nav.left_is_pick = st.pick_mode != GeomPickMode::None;
    let nav_rect = crate::app::geom_nav::viewport_rect(ui);
    crate::app::geom_nav::begin(ui, &mut st.view3d, &mut st.nav, nav_rect, nav_bounds, over_pill);
    let mut ev = st.view3d.show(ui, vis_slice, snap_ref, &opts);
    crate::app::geom_nav::finish(
        ui,
        &mut st.view3d,
        &mut st.nav,
        nav_rect,
        nav_bounds,
        picked.then_some(picked_bounds),
    );
    if show_pill {
        let show_done_picking = st.pick_mode != GeomPickMode::None;
        draw_viewport_overlay_pill(ui, nav_rect, st, has_visuals, true, show_done_picking, false);
    } else {
        st.vp_pill_rect = None;
    }
    if st.nav.claimed() || over_pill {
        ev.clicked = None;
        ev.clicked_sub = None;
        ev.clicked_empty = false;
    }

    if st.pick_mode == GeomPickMode::None && (ev.clicked.is_some() || ev.clicked_empty) {
        if let Some(sub) = ev.clicked_sub.filter(|s| s.kind == PickEntityKind::Face)
            && let Some(fname) = prev.face_names.get(sub.index as usize).filter(|n| !n.is_empty())
        {
            let bname = body_name_opt.clone().unwrap_or_else(|| asset.name.clone());
            if let Some(pos) = st.last_selection.faces.iter().position(|(b, f)| b == &bname && f == fname) {
                st.last_selection.faces.remove(pos);
            } else {
                st.last_selection.bodies = vec![bname.clone()];
                st.last_selection.faces = vec![(bname, fname.clone())];
            }
        } else if ev.clicked_empty {
            st.last_selection.faces.clear();
        }
    }

    // the first pick without a selected interface starts a new one
    let pick_kind = match st.pick_mode {
        GeomPickMode::PickFace | GeomPickMode::TangentChain => Some(omp::geom::GeomEntityKind::Face),
        GeomPickMode::PickEdge | GeomPickMode::TangentEdge => Some(omp::geom::GeomEntityKind::Line),
        GeomPickMode::PickPoint => Some(omp::geom::GeomEntityKind::Point),
        GeomPickMode::None | GeomPickMode::PickFeatureEdges(_) => None,
    };
    let can_auto_create = match st.pick_mode {
        GeomPickMode::PickPoint | GeomPickMode::TangentChain | GeomPickMode::TangentEdge => {
            ev.clicked_sub.is_some() || ev.hover_point.is_some()
        }
        GeomPickMode::PickFace | GeomPickMode::PickEdge => ev.clicked_sub.is_some(),
        GeomPickMode::None | GeomPickMode::PickFeatureEdges(_) => false,
    };
    if let Some(entity_kind) = pick_kind
        && ev.clicked.is_some()
        && can_auto_create
        && !asset.interfaces.iter().any(|i| st.selected_iface.as_deref() == Some(i.name.as_str()))
    {
        let name = super::new_interface_name(asset);
        asset.interfaces.push(super::new_interface(name.clone(), entity_kind));
        st.selected_iface = Some(name);
        discrete = true;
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
            st.set_status_as(Severity::Warn, "No edge under cursor");
        }
    } else if st.pick_mode != GeomPickMode::None
        && ev.clicked.is_some()
        && let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter_mut().find(|i| &i.name == iname)
    {
        // Clicking an already-selected geometric feature unselects (removes) its matching selector.
        let remove_idx: Option<usize> = match st.pick_mode {
            GeomPickMode::PickFace | GeomPickMode::TangentChain => {
                let clicked_fid = ev
                    .clicked_sub
                    .filter(|s| s.kind == PickEntityKind::Face)
                    .map(|s| s.index)
                    .or_else(|| ev.hover_point.and_then(|pt| preview_nearest_face(prev, pt)));
                clicked_fid.and_then(|fid| {
                    let fname = prev.face_names.get(fid as usize).filter(|n| !n.is_empty());
                    iface.selectors.iter().position(|existing| match existing {
                        GeomSelector::CadFace { face, .. } => *face == fid,
                        GeomSelector::FaceName { name, body, .. } => {
                            fname.is_some_and(|fnm| fnm == name)
                                && (body.is_none() || body == &body_name_opt)
                        }
                        GeomSelector::Tangent { seed, angle_deg } => {
                            preview_tangent_faces(prev, *seed, *angle_deg).contains(&fid)
                        }
                        _ => false,
                    })
                })
            }
            GeomPickMode::PickEdge | GeomPickMode::TangentEdge => {
                let clicked_eid = ev
                    .clicked_sub
                    .filter(|s| s.kind == PickEntityKind::Edge)
                    .map(|s| s.index)
                    .or_else(|| ev.hover_point.and_then(|pt| preview_nearest_edge(prev, pt)));
                clicked_eid.and_then(|eid| {
                    iface.selectors.iter().position(|existing| match existing {
                        GeomSelector::CadEdge { edge, .. } => *edge == eid,
                        GeomSelector::TangentEdge { seed, angle_deg, .. } => {
                            preview_tangent_edges(prev, *seed, *angle_deg).contains(&eid)
                        }
                        _ => false,
                    })
                })
            }
            GeomPickMode::PickPoint => {
                let clicked_vid = ev.clicked_sub.filter(|s| s.kind == PickEntityKind::Vertex).map(|s| s.index);
                iface.selectors.iter().position(|existing| match existing {
                    GeomSelector::CadVertex { vertex, .. } => clicked_vid == Some(*vertex),
                    GeomSelector::Nearest { point } => {
                        if let Some(vid) = clicked_vid {
                            prev.vertices
                                .iter()
                                .enumerate()
                                .min_by(|(_, a), (_, b)| {
                                    omp::fe::geom::dist(**a, *point)
                                        .total_cmp(&omp::fe::geom::dist(**b, *point))
                                })
                                .is_some_and(|(vi, _)| vi as u32 == vid)
                        } else {
                            ev.hover_point.is_some_and(|hp| omp::fe::geom::dist(*point, hp) < 1e-4)
                        }
                    }
                    _ => false,
                })
            }
            GeomPickMode::None | GeomPickMode::PickFeatureEdges(_) => None,
        };

        if let Some(idx) = remove_idx {
            iface.selectors.remove(idx);
            st.resolved_key = 0;
            st.set_status(format!("Removed selector from '{}'", iface.name));
            discrete = true;
        } else {
            let added = match st.pick_mode {
                GeomPickMode::PickFace => ev.clicked_sub.filter(|s| s.kind == PickEntityKind::Face).map(|s| {
                    if let Some(fname) = prev.face_names.get(s.index as usize).filter(|n| !n.is_empty()) {
                        GeomSelector::FaceName {
                            name: fname.clone(),
                            body: body_name_opt.clone(),
                            hint_point: ev.hover_point,
                        }
                    } else {
                        GeomSelector::CadFace { feature: 0, face: s.index }
                    }
                }),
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
                st.set_status_as(Severity::Warn, "No matching entity under cursor");
            }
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
        c.mesh_key == st.last_mesh_key
            && c.asset_name == asset.name
            && c.node_edit == st.node_edit
            && c.show_edges == st.show_edges
            && c.section == st.section
            && c.color == color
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
            lines: Arc::new(if st.show_edges { element_edges(mesh) } else { Vec::new() }),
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
            show_edges: st.show_edges,
            section: st.section,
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

/// Edges of the elements on the surface of the mesh (solids), of all elements otherwise.
fn element_edges(mesh: &Mesh) -> Vec<[u32; 2]> {
    let shape = mesh.shape.linear();
    let corners = match shape.dim() {
        3 => mesh.facet_corners(),
        2 => shape.n_nodes(),
        _ => return mesh.lines.clone(),
    };
    let faces: Vec<&[u32]> = if shape.dim() == 3 {
        mesh.bfaces.iter().map(|f| f.nodes.as_slice()).collect()
    } else {
        mesh.elems.iter().map(|e| e.as_slice()).collect()
    };
    let mut edges: Vec<[u32; 2]> = faces
        .into_iter()
        .filter_map(|f| f.get(..corners))
        .flat_map(|c| (0..corners).map(move |i| (c[i], c[(i + 1) % corners])))
        .map(|(a, b)| [a.min(b), a.max(b)])
        .collect();
    edges.sort_unstable();
    edges.dedup();
    edges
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
        c.mesh_key == st.last_mesh_key
            && c.asset_name == asset.name
            && c.show_edges == st.show_edges
            && c.section == st.section
            && c.color == color
            && c.preview_rev == preview_rev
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
            lines: Arc::new(if st.show_edges { element_edges(mesh) } else { Vec::new() }),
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
            show_edges: st.show_edges,
            section: st.section,
            color,
            preview_rev,
            snap,
            visuals,
        });
    }
    st.mesh_with_model_cache.as_ref().unwrap()
}

/// The mesh as the section plane leaves it: the elements behind the plane with the boundary facets of
/// that subset, so that the cut shows the elements inside. The nodes are those of the whole mesh.
fn section_view(st: &mut GeomEditorState, mesh: &Arc<Mesh>) -> Arc<Mesh> {
    if !st.section.on {
        st.section_cache = None;
        return mesh.clone();
    }
    if let Some((key, cut, m)) = &st.section_cache
        && key == &st.last_mesh_key
        && *cut == st.section
    {
        return m.clone();
    }
    let out = Arc::new(cut_mesh(mesh, st.section));
    st.section_cache = Some((st.last_mesh_key.clone(), st.section, out.clone()));
    out
}

fn cut_mesh(mesh: &Mesh, cut: SectionCut) -> Mesh {
    let Some((lo, hi)) = mesh_bounds(mesh) else { return mesh.clone() };
    let keeps = |e: &[u32]| {
        let mut c = [0.0; 3];
        for &n in e {
            for k in 0..3 {
                c[k] += mesh.nodes[n as usize][k] / e.len() as f64;
            }
        }
        cut.keeps(c, lo, hi)
    };
    let mut out = mesh.clone();
    let kept: Vec<usize> = (0..mesh.elems.len()).filter(|&i| keeps(&mesh.elems[i])).collect();
    out.elems = kept.iter().map(|&i| mesh.elems[i].clone()).collect();
    out.elem_region = kept.iter().filter_map(|&i| mesh.elem_region.get(i).copied()).collect();
    out.finalize();
    out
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
            NodeEditMode::Click => "Click a node to add or remove it · Esc: exit · Drag: orbit · Wheel: zoom",
            NodeEditMode::Brush => "Left-drag: brush nodes · Esc: exit · Middle-drag: orbit · Right-drag: pan · Wheel: zoom",
            NodeEditMode::BoxSelect => "Left-drag: box-select nodes · Esc: exit · Middle-drag: orbit · Right-drag: pan",
        }
    } else {
        crate::app::viewkit::nav_hint(crate::app::viewkit::NavMode::Geometry)
    };

    let shown = section_view(st, mesh);
    let cache_bounds = ensure_mesh_render_cache(st, asset, &shown, mat_tint).bounds;
    if st.section.on
        && let Some((lo, hi)) = cache_bounds
    {
        points.retain(|(p, _, _)| st.section.keeps(*p, lo, hi));
    }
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
        let _ = ensure_mesh_with_model_cache(st, asset, &shown, mat_tint, p, preview_rev);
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
    let has_visuals = !vis_slice.is_empty();
    let over_pill = ui.input(|i| i.pointer.hover_pos()).is_some_and(|p| st.vp_pill_rect.is_some_and(|r| r.contains(p)));
    st.view3d.ext_nav = true;
    st.nav.left_is_pick = st.node_edit;
    let nav_rect = crate::app::geom_nav::viewport_rect(ui);
    crate::app::geom_nav::begin(
        ui,
        &mut st.view3d,
        &mut st.nav,
        nav_rect,
        nav_bounds,
        box_sel || paint_mode || over_pill,
    );
    let mut ev = st.view3d.show(ui, vis_slice, snap_ref, &opts);
    // Zoom to selection: the nodes of the selected interface.
    let iface = st.resolved_ifaces.iter().find(|r| st.selected_iface.as_deref() == Some(r.name.as_str()));
    let iface_bounds = || {
        let nodes = iface?.nodes.iter().filter_map(|&n| mesh.nodes.get(n as usize).copied());
        crate::app::geom_nav::verts_bounds(&nodes.collect::<Vec<_>>())
    };
    let iface_bounds: &dyn Fn() -> Option<crate::app::geom_nav::Bounds> = &iface_bounds;
    let selection = iface.is_some_and(|r| !r.nodes.is_empty()).then_some(iface_bounds);
    crate::app::geom_nav::finish(ui, &mut st.view3d, &mut st.nav, nav_rect, nav_bounds, selection);
    let show_done_node_edit = st.node_edit;
    draw_viewport_overlay_pill(ui, nav_rect, st, has_visuals, false, false, show_done_node_edit);
    if st.nav.claimed() || over_pill {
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
