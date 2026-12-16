//! Parameter extraction, component validation, result channels, 2D/3D previews, and study builders.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::assemble::Visual;
use crate::geom::export_implicit::{Contour2D, extrude_contours_2d_to_mesh};
use crate::issue::Issue;
use crate::model::{Component, Project, Value};
use crate::params::P;
use crate::result::{ChannelMeta, Curve, CurveDomain, Snapshot};
use crate::run::CaseResult;
use crate::scene::TriSurf;
use crate::topopt::eval_fluid_cht::{FlowBoundaryBc, FluidChtProblem};
use crate::topopt::eval_wave::{AcousticBoundaryConfig, AcousticTopOptProblem, RfPort2Placement, RfTopOptProblem};
use crate::topopt::map_extract::{extract_solid_2d_from_map, find_connected_part, has_connected_target};
use crate::topopt::mma::BetaSchedule;
use crate::topopt::orchestrator::{TopOptCandidate, TopOptSearchMethod, TopOptStudyResult};
use crate::topopt::{
    ConstraintMargin, ContourPoly, SurfaceMeshPreview, TopOptAnnotation2D, TopologySnapshot, build_surface_mesh_preview,
};
use crate::wbm_link::FieldResult;

use super::{
    TOPOPT_FLUID_CHT, TOPOPT_IMPLICIT_HOUSING, TOPOPT_IPM_MOTOR, TOPOPT_SOLID_3D, TOPOPT_SOLID_ADV, TOPOPT_WAVE, defs,
    is_topopt_comp,
};

// ------------------------------------------------------------------------------------ param helpers

fn local_default(kind: &str, key: &str) -> Option<Value> {
    defs().into_iter().find(|d| d.kind == kind).and_then(|d| d.param(key).map(|p| p.default.clone()))
}

fn p_num(p: &P<'_>, key: &str) -> Result<f64, String> {
    if p.comp.params.contains_key(key) {
        return p.num(key);
    }
    match local_default(&p.comp.kind, key) {
        Some(Value::Num(v)) => Ok(v),
        Some(Value::Int(i)) => Ok(i as f64),
        _ => p.num(key),
    }
}

fn p_int(p: &P<'_>, key: &str) -> Result<i32, String> {
    Ok(p_num(p, key)?.round() as i32)
}

fn p_choice(p: &P<'_>, key: &str) -> String {
    if p.comp.params.contains_key(key) {
        return p.choice(key);
    }
    local_default(&p.comp.kind, key).map(|v| v.display()).unwrap_or_default()
}

pub(super) fn parse_search_method(s: &str) -> TopOptSearchMethod {
    if s.contains("cEHVI") || s.contains("BO +") {
        if s.contains("Hybrid") || s.contains("Polish") {
            TopOptSearchMethod::HybridBoThenAdjoint
        } else {
            TopOptSearchMethod::CascadeBoEhvi
        }
    } else if s.contains("NSGA") {
        TopOptSearchMethod::SurrogateNsga2
    } else if s.contains("CMA") {
        TopOptSearchMethod::CascadeCmaEs
    } else {
        TopOptSearchMethod::Auto
    }
}

// ------------------------------------------------------------------------------------ validation

pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&Component> = project.components.iter().filter(|c| is_topopt_comp(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, id: u32, msg: String| {
        out.push(Issue { error: true, comp: Some(id), conn: None, msg });
    };

    for c in comps {
        let p = P { comp: c, project, case: 0 };
        let check_pos = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v > 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must be positive (got {v})")),
            Err(e) => err(out, c.id, e),
        };
        let check_nonneg = |out: &mut Vec<Issue>, key: &str| match p_num(&p, key) {
            Ok(v) if v.is_finite() && v >= 0.0 => {}
            Ok(v) => err(out, c.id, format!("'{key}' must not be negative (got {v})")),
            Err(e) => err(out, c.id, e),
        };

        match c.kind.as_str() {
            TOPOPT_IPM_MOTOR => {
                if !has_connected_target(project, c.id, "machine", &["mag_domain_2d"]) {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'machine' interface to a 2D Magnetic Domain (mag_domain_2d) on the model map".into(),
                    );
                }
                for k in ["overspeed_factor", "min_bridge_mm", "sigma_allow_mpa"] {
                    check_pos(out, k);
                }
                if let Ok(ov) = p_num(&p, "overspeed_factor")
                    && !(ov >= 1.0 && ov <= 2.5)
                {
                    err(out, c.id, "'overspeed_factor' must lie in [1.0, 2.5]".into());
                }
                if let Ok(t) = p_num(&p, "pm_temp_c")
                    && !(-40.0..=260.0).contains(&t)
                {
                    err(out, c.id, "'pm_temp_c' must lie in [-40, 260] degC".into());
                }
                if p_int(&p, "max_evals").unwrap_or(0) < 4 {
                    err(out, c.id, "'max_evals' must be at least 4".into());
                }
                if p_int(&p, "init_doe").unwrap_or(0) < 2 {
                    err(out, c.id, "'init_doe' must be at least 2".into());
                }
                if let (Ok(m), Ok(d)) = (p_int(&p, "max_evals"), p_int(&p, "init_doe"))
                    && d > m
                {
                    err(out, c.id, "'init_doe' must not exceed 'max_evals'".into());
                }
            }
            TOPOPT_IMPLICIT_HOUSING => {
                if !has_connected_target(project, c.id, "part", &["fe_solid"]) {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'part' interface to an FE Solid Part (fe_solid) on the model map"
                            .into(),
                    );
                }
                for k in ["sigma_allow_mpa", "f1_min_hz", "mesh_size_mm"] {
                    check_pos(out, k);
                }
                if p_int(&p, "max_evals").unwrap_or(0) < 4 {
                    err(out, c.id, "'max_evals' must be at least 4".into());
                }
                if p_int(&p, "init_doe").unwrap_or(0) < 2 {
                    err(out, c.id, "'init_doe' must be at least 2".into());
                }
                if let (Ok(m), Ok(d)) = (p_int(&p, "max_evals"), p_int(&p, "init_doe"))
                    && d > m
                {
                    err(out, c.id, "'init_doe' must not exceed 'max_evals'".into());
                }
                if p_int(&p, "rebuild_bench_samples").unwrap_or(-1) < 0 {
                    err(out, c.id, "'rebuild_bench_samples' must be >= 0".into());
                }
            }
            TOPOPT_FLUID_CHT => {
                if !has_connected_target(project, c.id, "fluid", &["cfd_domain"]) {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'fluid' interface to a CFD Fluid Domain (cfd_domain) on the model map".into(),
                    );
                }
                check_nonneg(out, "reynolds");
                let is_3d = p_choice(&p, "dim_mode").contains("3D");
                if is_3d {
                    if p_int(&p, "nx").unwrap_or(0) < 4
                        || p_int(&p, "ny").unwrap_or(0) < 4
                        || p_int(&p, "nz").unwrap_or(0) < 3
                    {
                        err(out, c.id, "3D fluid/CHT grid requires nx >= 4, ny >= 4, and nz >= 3".into());
                    }
                } else if p_int(&p, "nx").unwrap_or(0) < 8 || p_int(&p, "ny").unwrap_or(0) < 6 {
                    err(out, c.id, "grid requires nx >= 8 and ny >= 6".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.05 && vf < 0.95)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.05, 0.95)".into());
                }
                if let Ok(wp) = p_num(&p, "weight_pressure")
                    && !(0.0..=1.0).contains(&wp)
                {
                    err(out, c.id, "'weight_pressure' must lie in [0.0, 1.0]".into());
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            TOPOPT_SOLID_ADV => {
                let connected_part = find_connected_part(project, c.id, "part", &["fe_solid", "fe_shell"]);
                if connected_part.is_none() {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'part' interface to an FE Solid Part or FE Shell Part on the model map".into(),
                    );
                } else if let Some(part) = connected_part
                    && p_choice(&p, "problem") == "Connected Part (from map)"
                {
                    let ext = extract_solid_2d_from_map(project, 0, part, 8, 4);
                    if ext.supports.is_empty() {
                        err(
                            out,
                            c.id,
                            format!(
                                "connected part '{}' has no supports: wire at least one 'fixed_support' to it",
                                part.name
                            ),
                        );
                    }
                    if ext.forces.is_empty() {
                        err(
                            out,
                            c.id,
                            format!(
                                "connected part '{}' has no loads: wire at least one 'force' or 'pressure' to it",
                                part.name
                            ),
                        );
                    }
                }
                for k in ["r_min", "sigma_allow_mpa"] {
                    check_pos(out, k);
                }
                if p_int(&p, "nx").unwrap_or(0) < 6 || p_int(&p, "ny").unwrap_or(0) < 4 {
                    err(out, c.id, "grid requires nx >= 6 and ny >= 4".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.05 && vf < 0.95)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.05, 0.95)".into());
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            TOPOPT_SOLID_3D => {
                if !has_connected_target(project, c.id, "part", &["fe_solid"]) {
                    err(
                        out,
                        c.id,
                        "is not connected: wire its 'part' interface to a 3D FE Solid Part (fe_solid) on the model map"
                            .into(),
                    );
                }
                check_pos(out, "r_min");
                check_nonneg(out, "heaviside_beta");
                check_nonneg(out, "max_member_vol_frac");
                check_nonneg(out, "void_drain_factor");
                if p_int(&p, "nx").unwrap_or(0) < 4
                    || p_int(&p, "ny").unwrap_or(0) < 2
                    || p_int(&p, "nz").unwrap_or(0) < 2
                {
                    err(out, c.id, "3D grid requires nx >= 4, ny >= 2, and nz >= 2".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.05 && vf < 0.95)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.05, 0.95)".into());
                }
                if let Ok(mvf) = p_num(&p, "max_member_vol_frac")
                    && mvf > 0.99
                {
                    err(out, c.id, "'max_member_vol_frac' must be 0 (off) or in (0, 0.99]".into());
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            TOPOPT_WAVE => {
                let has_wg =
                    has_connected_target(project, c.id, "waveguide", &[crate::pde::rf_topopt_comps::RF_WAVEGUIDE_2D]);
                let has_ac = has_connected_target(project, c.id, "acoustic", &["ac_domain"]);
                if !has_wg && !has_ac {
                    err(
                        out,
                        c.id,
                        "is not connected: wire 'waveguide' to an RF Waveguide 2D or 'acoustic' to an Acoustic Fluid Domain on the model map".into(),
                    );
                } else {
                    let mut active_problems: Vec<String> = Vec::new();
                    match c.params.get("problem") {
                        Some(Value::Param(pname)) => {
                            let pname = pname.trim();
                            if let Some(cp) = project.cases.choice_params.iter().find(|cp| cp.name == pname) {
                                if project.cases.cases.is_empty() {
                                    active_problems.extend(cp.values.iter().cloned());
                                } else {
                                    for (ci, cs) in project.cases.cases.iter().enumerate() {
                                        if cs.active
                                            && let Some(v) = cp.values.get(ci).or_else(|| cp.values.last())
                                        {
                                            active_problems.push(v.clone());
                                        }
                                    }
                                }
                            }
                        }
                        _ => {
                            active_problems.push(p_choice(&p, "problem"));
                        }
                    }
                    let needs_rf = active_problems.iter().any(|s| s.starts_with("RF "));
                    let needs_ac = active_problems.iter().any(|s| s.starts_with("Acoustic "));
                    if needs_rf && !has_wg {
                        err(
                            out,
                            c.id,
                            "RF wave problem requires wiring 'waveguide' to an RF Waveguide 2D (rf_waveguide_2d) on the model map".into(),
                        );
                    }
                    if needs_ac && !has_ac {
                        err(
                            out,
                            c.id,
                            "Acoustic wave problem requires wiring 'acoustic' to an Acoustic Fluid Domain (ac_domain) on the model map".into(),
                        );
                    }
                }
                if p_int(&p, "nx").unwrap_or(0) < 12 || p_int(&p, "ny").unwrap_or(0) < 6 {
                    err(out, c.id, "grid requires nx >= 12 and ny >= 6".into());
                }
                if let Ok(vf) = p_num(&p, "vol_frac")
                    && !(vf > 0.05 && vf < 0.98)
                {
                    err(out, c.id, "'vol_frac' must lie in (0.05, 0.98)".into());
                }
                if p_int(&p, "max_iter").unwrap_or(0) < 2 {
                    err(out, c.id, "'max_iter' must be at least 2".into());
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------------------------------ result helpers

pub(super) fn push_metric(res: &mut CaseResult, comp: &str, name: impl Into<String>, value: f64, unit: &str) {
    if value.is_finite() {
        res.metrics.push((comp.to_string(), name.into(), value, unit.to_string()));
    }
}

pub(super) fn push_scalar_channel(res: &mut CaseResult, comp: &str, name: &str, unit: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    if res.time.is_empty() {
        res.time = vec![0.0];
    }
    let n = res.time.len();
    res.channels.push(ChannelMeta { comp: comp.into(), name: name.into(), unit: unit.into() });
    res.data.push(vec![value; n]);
}

pub(super) fn push_curve(
    res: &mut CaseResult,
    comp: &str,
    name: impl Into<String>,
    x_name: &str,
    x_unit: &str,
    unit: &str,
    x: Vec<f64>,
    y: Vec<f64>,
) {
    if x.len() < 2 || x.len() != y.len() {
        return;
    }
    res.curves.push(Curve {
        comp: comp.into(),
        name: name.into(),
        x_name: x_name.into(),
        x_unit: x_unit.into(),
        unit: unit.into(),
        x,
        y,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    });
}

/// Converts a row-major (`iy * nx + ix`) 2D scalar grid into a 2D `FieldResult` for the field viewer.
pub(super) fn grid_row_major_to_field(
    comp: &str,
    name: impl Into<String>,
    unit: impl Into<String>,
    bbox: ([f64; 2], [f64; 2]),
    nx: usize,
    ny: usize,
    data: &[f64],
    extra_lines: Vec<[[f32; 3]; 2]>,
) -> Option<FieldResult> {
    if nx == 0 || ny == 0 || data.len() != nx * ny {
        return None;
    }
    let dx = (bbox.1[0] - bbox.0[0]) / nx as f64;
    let dy = (bbox.1[1] - bbox.0[1]) / ny as f64;
    let ne = nx * ny;
    let mut verts = Vec::with_capacity(4 * ne);
    let mut tris = Vec::with_capacity(2 * ne);
    let mut vals = Vec::with_capacity(4 * ne);
    for iy in 0..ny {
        let y0 = (bbox.0[1] + iy as f64 * dy) as f32;
        let y1 = (bbox.0[1] + (iy + 1) as f64 * dy) as f32;
        for ix in 0..nx {
            let x0 = (bbox.0[0] + ix as f64 * dx) as f32;
            let x1 = (bbox.0[0] + (ix + 1) as f64 * dx) as f32;
            let base = verts.len() as u32;
            verts.extend([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]);
            tris.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
            let v = data[iy * nx + ix];
            let vf = if v.is_finite() { v as f32 } else { f32::NAN };
            vals.extend([[vf, 0.0]; 4]);
        }
    }
    let (x0, y0) = (bbox.0[0] as f32, bbox.0[1] as f32);
    let (x1, y1) = (bbox.1[0] as f32, bbox.1[1] as f32);
    let mut lines = vec![
        [[x0, y0, 0.0], [x1, y0, 0.0]],
        [[x1, y0, 0.0], [x1, y1, 0.0]],
        [[x1, y1, 0.0], [x0, y1, 0.0]],
        [[x0, y1, 0.0], [x0, y0, 0.0]],
    ];
    lines.extend(extra_lines);
    Some(FieldResult {
        comp: comp.into(),
        name: name.into(),
        unit: unit.into(),
        freqs: vec![0.0],
        verts,
        tris,
        kinds: vec![0; 2 * ne],
        lines,
        points: vec![],
        values: vec![vals],
        ..Default::default()
    })
}

/// Converts a column-major (`ix * ny + iy`) 2D scalar grid into a row-major (`iy * nx + ix`) buffer.
pub(super) fn col_to_row_major(nx: usize, ny: usize, col_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for ix in 0..nx {
        for iy in 0..ny {
            out[iy * nx + ix] = col_major[ix * ny + iy];
        }
    }
    out
}

/// Converts a row-major (`iy * nx + ix`) 2D scalar grid into a column-major (`ix * ny + iy`) buffer.
pub(super) fn row_to_col_major(nx: usize, ny: usize, row_major: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; nx * ny];
    for iy in 0..ny {
        for ix in 0..nx {
            out[ix * ny + iy] = row_major[iy * nx + ix];
        }
    }
    out
}

/// Emits a static 3D triangle mesh [`Visual::Body`] and single static pose frame into `res` so the
/// built-in 3D viewer (`RTab::Animation` / `view3d`) can also inspect optimized 3D implicit parts.
pub(super) fn push_static_3d_visual(res: &mut CaseResult, comp_id: u32, mesh: &SurfaceMeshPreview) {
    if mesh.verts.is_empty() || mesh.tris.is_empty() {
        return;
    }
    let reach =
        mesh.verts.iter().map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt()).fold(0.02_f64, f64::max);
    if res.frames.is_empty() {
        res.frames.push(Snapshot { t: 0.0, ..Default::default() });
    }
    let body_id = res.frames[0].bodies.len() as i32;
    res.frames[0].bodies.push([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    res.visuals.push(Visual::Body {
        id: body_id,
        comp: comp_id,
        shape: 4,
        dims: [reach; 3],
        offset: [0.0; 3],
        color: [mesh.color[0], mesh.color[1], mesh.color[2]],
        name: mesh.label.clone(),
        surf: Some(Arc::new(TriSurf { verts: mesh.verts.clone(), tris: mesh.tris.clone() })),
    });
    let scene_extent = (2.2 * reach).max(0.05);
    if res.visuals.len() == 1 {
        res.size = scene_extent;
    } else {
        res.size = res.size.max(scene_extent);
    }
}

/// Bilinearly samples a row-major (`iy * nx + ix`) 2D scalar field at world coordinates `(x, y)`.
fn sample_grid_row_major_bilinear(
    bbox: ([f64; 2], [f64; 2]),
    nx: usize,
    ny: usize,
    grid_rm: &[f64],
    x: f64,
    y: f64,
) -> f32 {
    if nx == 0 || ny == 0 || grid_rm.len() != nx * ny {
        return 0.0;
    }
    let lx = (bbox.1[0] - bbox.0[0]).max(1e-12);
    let ly = (bbox.1[1] - bbox.0[1]).max(1e-12);
    let u = ((x - bbox.0[0]) / lx * nx as f64 - 0.5).clamp(0.0, (nx - 1) as f64);
    let v = ((y - bbox.0[1]) / ly * ny as f64 - 0.5).clamp(0.0, (ny - 1) as f64);
    let i0 = (u.floor() as usize).min(nx - 1);
    let j0 = (v.floor() as usize).min(ny - 1);
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let fu = u - i0 as f64;
    let fv = v - j0 as f64;
    let v00 = grid_rm[j0 * nx + i0];
    let v10 = grid_rm[j0 * nx + i1];
    let v01 = grid_rm[j1 * nx + i0];
    let v11 = grid_rm[j1 * nx + i1];
    let val = (1.0 - fu) * (1.0 - fv) * v00 + fu * (1.0 - fv) * v10 + (1.0 - fu) * fv * v01 + fu * fv * v11;
    if val.is_finite() { val as f32 } else { 0.0 }
}

/// Extrudes a 2D [`TopologySnapshot`]'s solid contours along `z in [0, thickness_m]`, optionally
/// maps a 2D `overlay_fields` scalar grid onto each 3D vertex `(x, y)`, attaches `snap.mesh_3d`
/// and `snap.extrusion_thickness_m`, and pushes a static 3D visual into `res` so the optimized
/// part renders in both `TopOptInspectorView` 3D and the main `View3D` viewport.
pub(super) fn attach_extruded_3d_preview(
    snap: &mut TopologySnapshot,
    thickness_m: f64,
    color: [u8; 4],
    label: &str,
    overlay_key: Option<(&str, &str)>,
    res: &mut CaseResult,
    comp_id: u32,
) {
    if !(thickness_m.is_finite() && thickness_m > 1e-12) || snap.contours.is_empty() {
        return;
    }
    let solid_polys: Vec<&ContourPoly> = snap
        .contours
        .iter()
        .filter(|c| c.closed && c.pts.len() >= 3 && !c.region.contains("air") && !c.region.contains("void"))
        .collect();
    let chosen: Vec<&ContourPoly> = if !solid_polys.is_empty() {
        solid_polys
    } else {
        snap.contours.iter().filter(|c| c.closed && c.pts.len() >= 3).collect()
    };
    if chosen.is_empty() {
        return;
    }
    let c2d: Vec<Contour2D> =
        chosen.into_iter().map(|c| Contour2D { points: c.pts.clone(), closed: c.closed }).collect();
    let mesh = extrude_contours_2d_to_mesh(&c2d, 0.0, thickness_m);
    if mesh.verts.is_empty() || mesh.tris.is_empty() {
        return;
    }
    let vertex_scalars = overlay_key.and_then(|(ov_key, ov_unit)| {
        let ov_grid = snap.overlay_fields.get(ov_key)?;
        if ov_grid.len() != snap.grid_nx * snap.grid_ny {
            return None;
        }
        let scalars: Vec<f32> = mesh
            .verts
            .iter()
            .map(|v| sample_grid_row_major_bilinear(snap.bbox_2d, snap.grid_nx, snap.grid_ny, ov_grid, v[0], v[1]))
            .collect();
        Some((scalars, ov_key, ov_unit))
    });
    let preview = build_surface_mesh_preview(&mesh, color, label, vertex_scalars);
    push_static_3d_visual(res, comp_id, &preview);
    snap.extrusion_thickness_m = Some(thickness_m);
    snap.mesh_3d = Some(preview);
}

/// Crisp Heaviside continuation schedule (`beta: 1 -> 2 -> 4 -> 8 -> 16`) scaled to `max_iter`.
pub(super) fn sharp_beta_schedule(max_iter: usize) -> BetaSchedule {
    let start = (max_iter / 5).max(3);
    let span = max_iter.saturating_sub(start).max(4);
    let step = (span / 4).max(2);
    BetaSchedule { beta_init: 1.0, beta_max: 16.0, factor: 2.0, step_iters: step, start_iter: start }
}

/// Mirrors a column-major (`ix * ny + iy`) half-domain (`y in [0, ly]`) field across `y = 0`
/// into a full symmetric (`y in [-ly, ly]`, `ny_full = 2 * ny`) column-major buffer.
pub(super) fn mirror_y_col_major(nx: usize, ny: usize, half_col: &[f64], antisymmetric: bool) -> Vec<f64> {
    let ny_full = 2 * ny;
    let mut out = vec![0.0_f64; nx * ny_full];
    for ix in 0..nx {
        for iy in 0..ny {
            let v = half_col[ix * ny + iy];
            out[ix * ny_full + (ny + iy)] = v;
            out[ix * ny_full + (ny - 1 - iy)] = if antisymmetric { -v } else { v };
        }
    }
    out
}

/// Builds 2D engineering context annotations for a fluid / CHT MAC benchmark.
pub(super) fn fluid_cht_annotations(prob: &FluidChtProblem, is_multi_die: bool) -> Vec<TopOptAnnotation2D> {
    let mut ann = Vec::new();
    let dx = prob.dx();
    let dy = prob.dy();
    let pad_x = (0.03 * prob.lx_m).max(dx);
    let pad_y = (0.03 * prob.ly_m).max(dy);

    let mut add_edge_ports = |bcs: &[FlowBoundaryBc], is_vertical: bool, fixed_coord: f64, inward_pos: bool| {
        let step = if is_vertical { dy } else { dx };
        let mut idx = 0usize;
        while idx < bcs.len() {
            let kind = match bcs[idx] {
                FlowBoundaryBc::Inlet { .. } => Some(true),
                FlowBoundaryBc::Outlet { .. } => Some(false),
                _ => None,
            };
            if let Some(is_inlet) = kind {
                let start = idx;
                while idx < bcs.len()
                    && matches!(
                        (is_inlet, bcs[idx]),
                        (true, FlowBoundaryBc::Inlet { .. }) | (false, FlowBoundaryBc::Outlet { .. })
                    )
                {
                    idx += 1;
                }
                let a = start as f64 * step;
                let b = idx as f64 * step;
                let (min, max) = if is_vertical {
                    let x0 = if inward_pos { fixed_coord } else { (fixed_coord - pad_x).max(0.0) };
                    let x1 = if inward_pos { (fixed_coord + pad_x).min(prob.lx_m) } else { fixed_coord };
                    ([x0, a], [x1, b])
                } else {
                    let y0 = if inward_pos { fixed_coord } else { (fixed_coord - pad_y).max(0.0) };
                    let y1 = if inward_pos { (fixed_coord + pad_y).min(prob.ly_m) } else { fixed_coord };
                    ([a, y0], [b, y1])
                };
                ann.push(TopOptAnnotation2D::PortZone {
                    min,
                    max,
                    label: if is_inlet { "Coolant Inlet".into() } else { "Coolant Outlet".into() },
                    color: if is_inlet { [56, 189, 248, 175] } else { [251, 146, 60, 175] },
                });
            } else {
                idx += 1;
            }
        }
    };

    add_edge_ports(&prob.west_bc, true, 0.0, true);
    add_edge_ports(&prob.east_bc, true, prob.lx_m, false);
    add_edge_ports(&prob.south_bc, false, 0.0, true);
    add_edge_ports(&prob.north_bc, false, prob.ly_m, false);

    for (k, &([x0, y0, x1, y1], q_flux)) in prob.heat_zones.iter().enumerate() {
        let label = if prob.heat_zones.len() > 1 {
            format!("SiC Die {} ({:.0} kW/m2)", k + 1, q_flux * 1e-3)
        } else {
            format!("Heat Source ({:.0} kW/m2)", q_flux * 1e-3)
        };
        ann.push(TopOptAnnotation2D::PortZone { min: [x0, y0], max: [x1, y1], label, color: [239, 68, 68, 110] });
    }

    if is_multi_die {
        for (k, center) in [[0.012, 0.012], [0.128, 0.012], [0.012, 0.068], [0.128, 0.068]].into_iter().enumerate() {
            ann.push(TopOptAnnotation2D::PinHole {
                center,
                radius: 0.0032,
                keep_in_radius: Some(0.0085),
                label: if k == 0 { "M6 Bolt Boss".into() } else { String::new() },
            });
        }
    }
    ann
}

/// Builds 2D engineering context annotations for an RF waveguide problem.
pub(super) fn rf_wave_annotations(prob: &RfTopOptProblem) -> Vec<TopOptAnnotation2D> {
    let dx = prob.length / prob.nx_phys.max(1) as f64;
    let dy = prob.width / prob.ny_phys.max(1) as f64;
    let p1_x = (prob.port1_offset_cells as f64 * dx).max(dx);
    let mut ann = vec![
        TopOptAnnotation2D::PortZone {
            min: [0.0, 0.0],
            max: [p1_x.min(0.18 * prob.length), prob.width],
            label: format!("Port 1 (TE{}0 In)", prob.mode_in),
            color: [56, 189, 248, 130],
        },
        TopOptAnnotation2D::PortZone {
            min: [prob.design_box[0], prob.design_box[2]],
            max: [prob.design_box[1], prob.design_box[3]],
            label: "Design Region".into(),
            color: [148, 163, 184, 55],
        },
    ];
    match prob.port2_placement {
        RfPort2Placement::RightWall => {
            let p2_w = (prob.port2_offset_cells as f64 * dx).max(dx).min(0.18 * prob.length);
            ann.push(TopOptAnnotation2D::PortZone {
                min: [(prob.length - p2_w).max(0.0), 0.0],
                max: [prob.length, prob.width],
                label: format!("Port 2 (TE{}0 Out)", prob.mode_out),
                color: [52, 211, 153, 130],
            });
        }
        RfPort2Placement::TopWall { port2_offset_cells } => {
            let p2_h = (port2_offset_cells as f64 * dy).max(dy).min(0.18 * prob.width);
            ann.push(TopOptAnnotation2D::PortZone {
                min: [0.0, (prob.width - p2_h).max(0.0)],
                max: [prob.length, prob.width],
                label: "Port 2 (Top Out)".into(),
                color: [52, 211, 153, 130],
            });
        }
    }
    ann
}

/// Builds 2D engineering context annotations for an acoustic muffler or sound barrier problem.
pub(super) fn acoustic_wave_annotations(prob: &AcousticTopOptProblem) -> Vec<TopOptAnnotation2D> {
    let mut ann = Vec::new();
    match &prob.boundary {
        AcousticBoundaryConfig::Duct { port1_offset_cells, port2_offset_cells, .. } => {
            let dx = prob.length / prob.nx_phys.max(1) as f64;
            let p1 = (*port1_offset_cells as f64 * dx).max(dx).min(0.18 * prob.length);
            let p2 = (*port2_offset_cells as f64 * dx).max(dx).min(0.18 * prob.length);
            ann.push(TopOptAnnotation2D::PortZone {
                min: [0.0, 0.0],
                max: [p1, prob.height],
                label: "Inlet (Plane Wave)".into(),
                color: [56, 189, 248, 130],
            });
            ann.push(TopOptAnnotation2D::PortZone {
                min: [(prob.length - p2).max(0.0), 0.0],
                max: [prob.length, prob.height],
                label: "Outlet (Port 2)".into(),
                color: [52, 211, 153, 130],
            });
            for (k, &[x0, x1, y0, y1]) in prob.passive_air_boxes.iter().enumerate() {
                ann.push(TopOptAnnotation2D::PortZone {
                    min: [x0, y0],
                    max: [x1, y1],
                    label: if k == 0 { "Open Flow Corridor".into() } else { String::new() },
                    color: [125, 211, 252, 70],
                });
            }
        }
        AcousticBoundaryConfig::HalfSpaceBarrier { source_xy, listener_box, .. } => {
            ann.push(TopOptAnnotation2D::PinHole {
                center: *source_xy,
                radius: 0.025 * prob.length.min(prob.height),
                keep_in_radius: None,
                label: "Acoustic Source".into(),
            });
            ann.push(TopOptAnnotation2D::PortZone {
                min: [listener_box[0], listener_box[2]],
                max: [listener_box[1], listener_box[3]],
                label: "Quiet Listener Zone".into(),
                color: [52, 211, 153, 110],
            });
        }
    }
    ann
}

/// Converts a `TopologySnapshot` (with optional contours) into a 2D `FieldResult`.
pub(super) fn snapshot_to_field(
    comp: &str,
    name: impl Into<String>,
    unit: impl Into<String>,
    snap: &TopologySnapshot,
    col_major: bool,
) -> Option<FieldResult> {
    let mut contour_lines = Vec::new();
    for poly in &snap.contours {
        if poly.pts.len() < 2 {
            continue;
        }
        for w in poly.pts.windows(2) {
            contour_lines.push([[w[0][0] as f32, w[0][1] as f32, 0.0], [w[1][0] as f32, w[1][1] as f32, 0.0]]);
        }
        if poly.closed && poly.pts.len() >= 3 {
            let a = poly.pts[poly.pts.len() - 1];
            let b = poly.pts[0];
            contour_lines.push([[a[0] as f32, a[1] as f32, 0.0], [b[0] as f32, b[1] as f32, 0.0]]);
        }
    }
    if col_major {
        let rm = col_to_row_major(snap.grid_nx, snap.grid_ny, &snap.primary_field);
        grid_row_major_to_field(comp, name, unit, snap.bbox_2d, snap.grid_nx, snap.grid_ny, &rm, contour_lines)
    } else {
        grid_row_major_to_field(
            comp,
            name,
            unit,
            snap.bbox_2d,
            snap.grid_nx,
            snap.grid_ny,
            &snap.primary_field,
            contour_lines,
        )
    }
}

/// Selects the winning feasible candidate (or fallback least-violating candidate) from a study.
pub(super) fn select_winner(study: &TopOptStudyResult) -> Option<&TopOptCandidate> {
    if let Some(idx) = study.best_feasible_index {
        return study.candidates.get(idx);
    }
    study
        .candidates
        .iter()
        .min_by(|a, b| {
            b.highest_stage_reached
                .cmp(&a.highest_stage_reached)
                .then_with(|| a.max_violation.total_cmp(&b.max_violation))
        })
        .or(study.baseline_candidate.as_ref())
}

/// Wraps a continuum iterative run's morph snapshots and final state into a [`TopOptStudyResult`]
/// so the Topology & Pareto Morph Inspector can scrub geometry evolution, render smooth contours
/// and physics overlays, and display convergence traces and constraint margins uniformly.
pub(super) fn build_continuum_study_result(
    problem_name: impl Into<String>,
    obj_name: &str,
    obj_unit: &str,
    minimize: bool,
    obj_history: &[f64],
    constraints: Vec<ConstraintMargin>,
    metrics: BTreeMap<String, f64>,
    morph_steps: Vec<(usize, f64, TopologySnapshot)>,
    elapsed_ms: f64,
) -> TopOptStudyResult {
    let final_obj = obj_history.last().copied().unwrap_or(0.0);
    let max_viol = constraints.iter().map(|c| c.violation).fold(f64::NEG_INFINITY, f64::max);
    let max_violation = if max_viol.is_finite() { max_viol } else { 0.0 };
    let feasible = constraints.iter().all(ConstraintMargin::is_feasible);

    let n_steps = morph_steps.len();
    let last_idx = n_steps.saturating_sub(1);
    let mut candidates = Vec::with_capacity(n_steps);
    for (idx, (iter_id, obj_val, snap)) in morph_steps.into_iter().enumerate() {
        let is_final = idx == last_idx;
        let step_ms = if n_steps > 1 { elapsed_ms * (idx as f64) / ((n_steps - 1) as f64) } else { elapsed_ms };
        if is_final {
            candidates.push(TopOptCandidate {
                id: iter_id,
                theta: Vec::new(),
                objectives: vec![final_obj],
                constraints: constraints.clone(),
                feasible,
                max_violation,
                highest_stage_reached: 0,
                metrics: metrics.clone(),
                elapsed_ms,
                snapshot: Some(snap),
            });
        } else {
            candidates.push(TopOptCandidate {
                id: iter_id,
                theta: Vec::new(),
                objectives: vec![obj_val],
                constraints: Vec::new(),
                feasible: true,
                max_violation: 0.0,
                highest_stage_reached: 0,
                metrics: snap.summary_metrics.clone(),
                elapsed_ms: step_ms,
                snapshot: Some(snap),
            });
        }
    }

    let baseline_candidate = (candidates.len() >= 2).then(|| candidates[0].clone());
    let best_feasible_index = (!candidates.is_empty() && feasible).then_some(last_idx);
    let pareto_indices = if !candidates.is_empty() && feasible { vec![last_idx] } else { Vec::new() };
    let convergence_best_obj0: Vec<(usize, f64)> = obj_history.iter().enumerate().map(|(i, &v)| (i + 1, v)).collect();
    let total_evals = obj_history.len().max(candidates.len());
    TopOptStudyResult {
        problem_name: problem_name.into(),
        objective_specs: vec![(obj_name.into(), minimize, obj_unit.into())],
        var_names: Vec::new(),
        baseline_candidate,
        candidates,
        pareto_indices,
        best_feasible_index,
        convergence_best_obj0,
        stage_eval_counts: vec![total_evals],
        stage_pass_counts: vec![if feasible { total_evals } else { 0 }],
        rebuild_success_count: total_evals,
        total_evals,
        total_elapsed_ms: elapsed_ms,
        uq_report: None,
    }
}
