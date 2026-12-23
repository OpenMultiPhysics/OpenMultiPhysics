use super::{
    CoreBinding, DomainSolver, FeDomain, FeMagnetMeta, FeMotionMeta, FeProbeMeta, FeWindingMeta, Island0D, K0,
    MagCircuitPort, MagHeatHook, MagInlineRegion, MagRuntime, MmfBinding, MotionTarget, PmBinding, Probe0dBinding,
    RegionsJsonInput, ReluctanceGapLink,
};
use crate::assemble::{Ctx, Probe};
use crate::chrono::FrameRef;
use crate::comp_types::Domain;
use crate::fe::geom::{Region, Solid};
use crate::fe::mesh2d::mesh_multiregion_2d;
use crate::fe::mesh3d::mesh_multiregion_3d;
use crate::fe::{ElemShape, Mesh, MeshParams};
use crate::mag::axi::{AxiModel, AxiSolution, BcAxi, RegionPropAxi, WindingAxi};
use crate::mag::fem2d::{Bc2D, Fem2dModel, Fem2dSolution, RegionProp2D, Winding2D};
use crate::mag::fem3d_edge::{
    EdgeDirichletBc, EdgeGauge, EdgeRegionSpec, EdgeStaticCache, EdgeTransientSolver, edge_unit_load_vector,
};
use crate::mag::fem3d_scalar::{ScalarDirichletBc, ScalarFormulation, ScalarRegionSpec, ScalarResult, ScalarStaticCache};
use crate::mag::force::EmLoad;
use crate::mag::gauge::{EdgeMesh, solve_solenoidal_coil_cut, solve_solenoidal_coil_terminals};
use crate::mag::is_magnetic;
use crate::mag::loss::{CoreLossModel, JilesAthertonParams, JilesAthertonState};
use crate::mag::materials::{BhCurve, MagMaterial, PmSpec};
use crate::mag::params::{
    MagCoreParams, MagDomain2dParams, MagDomain3dParams, MagDomainAxiParams, MagFieldProbeParams, MagFluxProbeParams,
    MagMagnetParams, MagMmfParams, MagMotionLinkParams, MagPmParams, MagReluctanceParams, MagWindingParams,
};
use crate::mag::reluctance::{
    CoreBranch, FluxProbeBranch, FringingModel, MagBranch, MmfBranch, PmBranch, ReluctanceBranch, ReluctanceNetwork,
    ReluctanceSolution,
};
use crate::mag::sliding::{MultiSlidingModel2D, SlidingGeometry, SlidingInterface, SlidingModel2D};
use crate::mag::viz::{CoreBhViz, MagRegionKind, build_mag_net_layout};
use crate::model::{FnSpec, Project};
use crate::nets::{NetSpec, Nets, number_with_reference};
use crate::params::P;
use crate::scene::NodeSet;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::sync::Arc;

// ===================================================================================================
// Utility & Parsing Helpers
// ===================================================================================================

pub(super) fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

pub(super) fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-18 { [a[0] / n, a[1] / n, a[2] / n] } else { [0.0, 0.0, 1.0] }
}

pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(super) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Whether the model has a connection on interface `iface` of component `comp`. The interface maps handed to
/// `build` hold the ground shaft for an open `shaft` interface, so a lookup alone cannot tell a wired interface.
pub(super) fn iface_wired(project: &Project, comp: u32, iface: &str) -> bool {
    project
        .connections
        .iter()
        .any(|x| (x.a.comp == comp && x.a.interface == iface) || (x.b.comp == comp && x.b.interface == iface))
}

pub(super) fn parse_bh_fn(spec: &FnSpec) -> Result<BhCurve, String> {
    let pts = match spec {
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.clone(),
        _ => {
            return Err("custom B-H curve must be a Table or File of (H, B) points".into());
        }
    };
    BhCurve::from_table(pts)
}

pub(super) fn pm_spec_from_fields(
    grade: &str,
    br: f64,
    mu_rec: f64,
    hcj: f64,
    alpha_br: f64,
    alpha_hcj: f64,
    t_ref: f64,
) -> PmSpec {
    let mut spec = if grade == "Custom" {
        PmSpec { br0: br, mu_rec, hcj0: hcj, alpha_br, alpha_hcj, t_ref }
    } else {
        let mut s = PmSpec::preset(grade);
        s.alpha_br = alpha_br;
        s.alpha_hcj = alpha_hcj;
        s.t_ref = t_ref;
        s
    };
    spec.mu_rec = spec.mu_rec.max(1e-3);
    spec
}

pub(super) fn parse_pm_spec(p: &P) -> Result<PmSpec, String> {
    let grade = p.choice("grade");
    let mut spec = if grade == "Custom" {
        PmSpec {
            br0: p.num("Br")?,
            mu_rec: p.num("mu_rec")?,
            hcj0: p.num("Hcj")?,
            alpha_br: p.num("alpha_Br")?,
            alpha_hcj: p.num("alpha_Hcj")?,
            t_ref: p.num("T_ref")?,
        }
    } else {
        let mut s = PmSpec::preset(&grade);
        if let Ok(abr) = p.num("alpha_Br") {
            s.alpha_br = abr;
        }
        if let Ok(ah) = p.num("alpha_Hcj") {
            s.alpha_hcj = ah;
        }
        if let Ok(tr) = p.num("T_ref") {
            s.t_ref = tr;
        }
        s
    };
    spec.mu_rec = spec.mu_rec.max(1e-3);
    Ok(spec)
}

pub(super) fn parse_regions_json(comp: &crate::model::Component, p: &P) -> Result<Vec<MagInlineRegion>, String> {
    let raw = if let Some(s) = comp.mag_regions.as_deref()
        && !s.trim().is_empty()
    {
        s.to_string()
    } else {
        p.text("regions")
    };
    if raw.trim().is_empty() {
        return Ok(vec![]);
    }
    let parsed: RegionsJsonInput =
        serde_json::from_str(&raw).map_err(|e| format!("{}: invalid regions JSON: {e}", comp.name))?;
    Ok(match parsed {
        RegionsJsonInput::List(v) => v,
        RegionsJsonInput::Obj { regions } => regions,
    })
}

pub(super) fn classify_region_kind(mat: &MagMaterial, name: &str, has_winding: bool) -> MagRegionKind {
    if mat.pm.is_some() {
        return MagRegionKind::Magnet;
    }
    if has_winding {
        return MagRegionKind::Winding;
    }
    let l = name.to_ascii_lowercase();
    if !mat.bh.is_linear()
        || l.contains("core")
        || l.contains("iron")
        || l.contains("steel")
        || l.contains("rotor")
        || l.contains("stator")
    {
        if mat.bh.is_linear() && mat.sigma > 1e4 {
            return MagRegionKind::Conductor;
        }
        if !mat.bh.is_linear() {
            return MagRegionKind::Core;
        }
    }
    if mat.sigma > 1e3 {
        return MagRegionKind::Conductor;
    }
    MagRegionKind::Air
}

pub(super) fn material_from_inline(r: &MagInlineRegion) -> Result<MagMaterial, String> {
    let mut mat = MagMaterial::preset(&r.material);
    if let Some(pts) = &r.bh_points {
        mat.bh = BhCurve::from_table(pts.clone())?;
        mat.name = r.name.clone();
    }
    if let Some(s) = r.sigma {
        mat.sigma = s.max(0.0);
    }
    Ok(mat)
}

pub(super) fn resolve_region_list(spec_text: &str, by_name: &HashMap<String, u32>) -> Vec<u32> {
    let mut out = Vec::new();
    for tok in spec_text.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(&rid) = by_name.get(&tok.to_ascii_lowercase()) {
            out.push(rid);
        } else if let Ok(id) = tok.parse::<u32>() {
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub(super) fn compute_pm_dir_2d(
    mode: &str,
    base: [f64; 3],
    pole_pairs: i32,
    origin: [f64; 3],
    centroid: [f64; 2],
) -> [f64; 2] {
    match mode {
        "Radial" => {
            let rx = centroid[0] - origin[0];
            let ry = centroid[1] - origin[1];
            let r = rx.hypot(ry).max(1e-12);
            let theta = ry.atan2(rx);
            let sgn = if pole_pairs > 0 {
                let sector = (theta.rem_euclid(2.0 * PI) / (PI / pole_pairs as f64)).floor() as i32;
                if sector % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                1.0
            };
            [sgn * rx / r, sgn * ry / r]
        }
        "Halbach" => {
            let rx = centroid[0] - origin[0];
            let ry = centroid[1] - origin[1];
            let theta = ry.atan2(rx);
            let p = pole_pairs.max(1) as f64;
            let ang = (p + 1.0) * theta;
            [ang.cos(), ang.sin()]
        }
        _ => {
            let l = base[0].hypot(base[1]).max(1e-12);
            [base[0] / l, base[1] / l]
        }
    }
}

pub(super) fn compute_pm_dir_3d(
    mode: &str,
    base: [f64; 3],
    pole_pairs: i32,
    origin: [f64; 3],
    centroid: [f64; 3],
) -> [f64; 3] {
    match mode {
        "Radial" => {
            let d = sub3(centroid, origin);
            let r = d[0].hypot(d[1]).max(1e-12);
            let theta = d[1].atan2(d[0]);
            let sgn = if pole_pairs > 0 {
                let sector = (theta.rem_euclid(2.0 * PI) / (PI / pole_pairs as f64)).floor() as i32;
                if sector % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                1.0
            };
            [sgn * d[0] / r, sgn * d[1] / r, 0.0]
        }
        "Halbach" => {
            let d = sub3(centroid, origin);
            let theta = d[1].atan2(d[0]);
            let p = pole_pairs.max(1) as f64;
            let ang = (p + 1.0) * theta;
            [ang.cos(), ang.sin(), 0.0]
        }
        _ => unit3(base),
    }
}

pub(super) fn outer_boundary_edges_2d(mesh: &Mesh) -> Vec<[u32; 3]> {
    let is_tri6 = mesh.shape == ElemShape::Tri6;
    mesh.bfaces
        .iter()
        .map(|bf| {
            let n0 = bf.nodes[0];
            let n1 = bf.nodes[1];
            let mid = if is_tri6 && bf.nodes.len() >= 3 { bf.nodes[2] } else { u32::MAX };
            [n0, n1, mid]
        })
        .collect()
}

pub(super) fn outer_boundary_nodes(mesh: &Mesh) -> Vec<u32> {
    mesh.boundary.iter().enumerate().filter_map(|(i, &b)| b.then_some(i as u32)).collect()
}

/// Splits a conforming multi-region 2D mesh into stator and rotor sub-meshes for sliding-band
/// mortar coupling, returning `(stator_mesh, rotor_mesh, stator_edges, rotor_edges, s_map, r_map)`.
pub(super) fn split_sliding_meshes(
    mesh: &Mesh,
    rotor_regions: &[u32],
) -> Result<(Mesh, Mesh, Vec<[u32; 3]>, Vec<[u32; 3]>, HashMap<u32, u32>, HashMap<u32, u32>), String> {
    let rotor_set: HashSet<u32> = rotor_regions.iter().copied().collect();
    let is_tri6 = mesh.shape == ElemShape::Tri6;

    // Group elements into rotor vs stator
    let mut stator_elems = Vec::new();
    let mut stator_regs = Vec::new();
    let mut rotor_elems = Vec::new();
    let mut rotor_regs = Vec::new();

    // Map sorted corner pair -> (side: 0=stator/1=rotor, edge nodes)
    let mut edge_sides: HashMap<[u32; 2], (bool, bool, [u32; 3])> = HashMap::new();
    let lin_edges = [[0usize, 1], [1, 2], [2, 0]];

    for (ei, elem) in mesh.elems.iter().enumerate() {
        let rid = mesh.elem_region_of(ei);
        let is_rot = rotor_set.contains(&rid);
        if is_rot {
            rotor_elems.push(elem.clone());
            rotor_regs.push(rid);
        } else {
            stator_elems.push(elem.clone());
            stator_regs.push(rid);
        }
        for (li, &[a, b]) in lin_edges.iter().enumerate() {
            let na = elem[a];
            let nb = elem[b];
            let mid = if is_tri6 { elem[3 + li] } else { u32::MAX };
            let key = if na < nb { [na, nb] } else { [nb, na] };
            let ent = edge_sides.entry(key).or_insert((false, false, [na, nb, mid]));
            if is_rot {
                ent.1 = true;
            } else {
                ent.0 = true;
            }
        }
    }
    if rotor_elems.is_empty() || stator_elems.is_empty() {
        return Err("sliding-band split requires both non-empty rotor and stator regions".into());
    }

    let build_sub = |elems: Vec<Vec<u32>>, regs: Vec<u32>| -> (Mesh, HashMap<u32, u32>) {
        let mut old_to_new: HashMap<u32, u32> = HashMap::new();
        let mut nodes = Vec::new();
        let mut mapped_elems = Vec::with_capacity(elems.len());
        for e in elems {
            let mut ne = Vec::with_capacity(e.len());
            for nd in e {
                let nid = *old_to_new.entry(nd).or_insert_with(|| {
                    let id = nodes.len() as u32;
                    nodes.push(mesh.nodes[nd as usize]);
                    id
                });
                ne.push(nid);
            }
            mapped_elems.push(ne);
        }
        let mut m = Mesh { nodes, elems: mapped_elems, shape: mesh.shape, elem_region: regs, ..Default::default() };
        m.finalize();
        (m, old_to_new)
    };

    let (stator_mesh, s_map) = build_sub(stator_elems, stator_regs);
    let (rotor_mesh, r_map) = build_sub(rotor_elems, rotor_regs);

    let mut stator_edges = Vec::new();
    let mut rotor_edges = Vec::new();
    for (_, (has_s, has_r, ed)) in edge_sides {
        if has_s && has_r {
            let mid_s = if ed[2] == u32::MAX { u32::MAX } else { s_map[&ed[2]] };
            let mid_r = if ed[2] == u32::MAX { u32::MAX } else { r_map[&ed[2]] };
            stator_edges.push([s_map[&ed[0]], s_map[&ed[1]], mid_s]);
            rotor_edges.push([r_map[&ed[0]], r_map[&ed[1]], mid_r]);
        }
    }
    if stator_edges.is_empty() {
        return Err("no shared air-gap interface edges found between stator and rotor regions".into());
    }
    Ok((stator_mesh, rotor_mesh, stator_edges, rotor_edges, s_map, r_map))
}

/// Splits a conforming multi-region 2D mesh into one stationary stator sub-mesh and `K` disjoint
/// moving sub-meshes for multi-band mortar coupling, returning
/// `(stator_mesh, mover_meshes, stator_edges_per_band, mover_edges_per_band, s_map, mover_maps)`.
pub(super) fn split_multi_sliding_meshes(
    mesh: &Mesh,
    band_regions: &[Vec<u32>],
) -> Result<(Mesh, Vec<Mesh>, Vec<Vec<[u32; 3]>>, Vec<Vec<[u32; 3]>>, HashMap<u32, u32>, Vec<HashMap<u32, u32>>), String>
{
    let nb = band_regions.len();
    if nb == 0 {
        return Err("multi-band sliding split requires at least one moving band".into());
    }
    let mut reg_to_band: HashMap<u32, usize> = HashMap::new();
    for (k, regs) in band_regions.iter().enumerate() {
        for &rid in regs {
            if let Some(prev) = reg_to_band.insert(rid, k)
                && prev != k
            {
                return Err(format!("region id {rid} is assigned to multiple sliding bands ({prev} and {k})"));
            }
        }
    }

    let is_tri6 = mesh.shape == ElemShape::Tri6;
    let mut stator_elems = Vec::new();
    let mut stator_regs = Vec::new();
    let mut mover_elems: Vec<Vec<Vec<u32>>> = vec![Vec::new(); nb];
    let mut mover_regs: Vec<Vec<u32>> = vec![Vec::new(); nb];

    // Map sorted corner pair -> (has_stator, mover bands incident, edge nodes)
    let mut edge_sides: HashMap<[u32; 2], (bool, Vec<usize>, [u32; 3])> = HashMap::new();
    let lin_edges = [[0usize, 1], [1, 2], [2, 0]];

    for (ei, elem) in mesh.elems.iter().enumerate() {
        let rid = mesh.elem_region_of(ei);
        let band = reg_to_band.get(&rid).copied();
        if let Some(k) = band {
            mover_elems[k].push(elem.clone());
            mover_regs[k].push(rid);
        } else {
            stator_elems.push(elem.clone());
            stator_regs.push(rid);
        }
        for (li, &[a, b]) in lin_edges.iter().enumerate() {
            let na = elem[a];
            let nb_node = elem[b];
            let mid = if is_tri6 { elem[3 + li] } else { u32::MAX };
            let key = if na < nb_node { [na, nb_node] } else { [nb_node, na] };
            let ent = edge_sides.entry(key).or_insert((false, Vec::new(), [na, nb_node, mid]));
            if let Some(k) = band {
                if !ent.1.contains(&k) {
                    ent.1.push(k);
                }
            } else {
                ent.0 = true;
            }
        }
    }
    if stator_elems.is_empty() {
        return Err("multi-band sliding split requires non-empty stator/air regions".into());
    }
    for (k, elems) in mover_elems.iter().enumerate() {
        if elems.is_empty() {
            return Err(format!("sliding band {k} has no mesh elements in its rotor/mover regions"));
        }
    }

    let build_sub = |elems: Vec<Vec<u32>>, regs: Vec<u32>| -> (Mesh, HashMap<u32, u32>) {
        let mut old_to_new: HashMap<u32, u32> = HashMap::new();
        let mut nodes = Vec::new();
        let mut mapped_elems = Vec::with_capacity(elems.len());
        for e in elems {
            let mut ne = Vec::with_capacity(e.len());
            for nd in e {
                let nid = *old_to_new.entry(nd).or_insert_with(|| {
                    let id = nodes.len() as u32;
                    nodes.push(mesh.nodes[nd as usize]);
                    id
                });
                ne.push(nid);
            }
            mapped_elems.push(ne);
        }
        let mut m = Mesh { nodes, elems: mapped_elems, shape: mesh.shape, elem_region: regs, ..Default::default() };
        m.finalize();
        (m, old_to_new)
    };

    let (stator_mesh, s_map) = build_sub(stator_elems, stator_regs);
    let mut mover_meshes = Vec::with_capacity(nb);
    let mut mover_maps = Vec::with_capacity(nb);
    for (elems, regs) in mover_elems.into_iter().zip(mover_regs.into_iter()) {
        let (m, mp) = build_sub(elems, regs);
        mover_meshes.push(m);
        mover_maps.push(mp);
    }

    let mut stator_edges: Vec<Vec<[u32; 3]>> = vec![Vec::new(); nb];
    let mut mover_edges: Vec<Vec<[u32; 3]>> = vec![Vec::new(); nb];
    for (_, (has_s, bands, ed)) in edge_sides {
        if bands.len() > 1 {
            return Err("multi-band sliding regions must be separated by stator air-gap elements".into());
        }
        if has_s && bands.len() == 1 {
            let k = bands[0];
            let m_map = &mover_maps[k];
            let mid_s = if ed[2] == u32::MAX { u32::MAX } else { s_map[&ed[2]] };
            let mid_m = if ed[2] == u32::MAX { u32::MAX } else { m_map[&ed[2]] };
            stator_edges[k].push([s_map[&ed[0]], s_map[&ed[1]], mid_s]);
            mover_edges[k].push([m_map[&ed[0]], m_map[&ed[1]], mid_m]);
        }
    }
    for (k, edges) in stator_edges.iter().enumerate() {
        if edges.is_empty() {
            return Err(format!("no shared air-gap interface edges found for sliding band {k}"));
        }
    }
    Ok((stator_mesh, mover_meshes, stator_edges, mover_edges, s_map, mover_maps))
}

/// Converts a motion link's signed displacement along `mot.axis` into the sliding-band mortar shift.
///
/// For circular interfaces (`atan2(y - cy, x - cx)` increases CCW about `+z`), a link with
/// `axis = (0, 0, -1)` rotates CW for positive `last_disp`, giving `shift = -last_disp`.
/// For linear interfaces, the sign follows `dot(mot.axis_xy, tangent)`.
pub(super) fn sliding_shift_for_motion(geom: &SlidingGeometry, mot: &FeMotionMeta) -> f64 {
    match *geom {
        SlidingGeometry::Circular { .. } => {
            let sign = if mot.axis[2] < 0.0 { -1.0 } else { 1.0 };
            sign * mot.last_disp
        }
        SlidingGeometry::Linear { tangent, .. } => {
            let t_len = tangent[0].hypot(tangent[1]).max(1e-12);
            let proj = (mot.axis[0] * tangent[0] + mot.axis[1] * tangent[1]) / t_len;
            let sign = if proj < 0.0 { -1.0 } else { 1.0 };
            sign * mot.last_disp
        }
    }
}

/// Builds a magnetic-node -> structural-FE-node weight map for `map_fe_loads`.
///
/// For 2D magnetic meshes coupled onto extruded 3D structural FE parts, all structural nodes
/// sharing the nearest `(x, y)` axial column receive equal weights (`1 / count`) instead of
/// concentrating the entire 2D force onto whichever axial layer appears first.
pub(super) fn build_fe_node_map(
    mesh: &Mesh,
    region_ids: &[u32],
    set: &NodeSet,
    is_3d: bool,
) -> Vec<(usize, Vec<(usize, f64)>)> {
    if set.nodes.is_empty() || set.pos.is_empty() {
        return Vec::new();
    }
    let reg_set: HashSet<u32> = region_ids.iter().copied().collect();
    let mut mag_nodes = HashSet::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        if reg_set.is_empty() || reg_set.contains(&mesh.elem_region_of(ei)) {
            for &nd in e {
                mag_nodes.insert(nd as usize);
            }
        }
    }
    let mut sorted_mag: Vec<usize> = mag_nodes.into_iter().collect();
    sorted_mag.sort_unstable();
    let mut map = Vec::with_capacity(sorted_mag.len());
    for m_idx in sorted_mag {
        let mp = mesh.nodes[m_idx];
        let mut best_d2 = f64::INFINITY;
        for sp in &set.pos {
            let d2 = if is_3d {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2) + (mp[2] - sp[2]).powi(2)
            } else {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2)
            };
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        let d_min = best_d2.sqrt();
        let tol = if is_3d { d_min + 1e-9 } else { 1.05 * d_min + 1e-6 };
        let tol2 = tol * tol;
        let mut cols = Vec::new();
        for (j, sp) in set.pos.iter().enumerate() {
            let d2 = if is_3d {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2) + (mp[2] - sp[2]).powi(2)
            } else {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2)
            };
            if d2 <= tol2 {
                cols.push(j);
            }
        }
        if cols.is_empty() {
            continue;
        }
        let w = 1.0 / (cols.len() as f64);
        map.push((m_idx, cols.into_iter().map(|j| (j, w)).collect()));
    }
    map
}

/// Builds a 2D/Axi/3D multi-region mesh from either `Component::geom` (`GeometryAsset`) or
/// inline `regions` JSON.
pub(super) fn build_domain_mesh(
    comp: &crate::model::Component,
    p: &P,
    dim: u8,
    shape: ElemShape,
    size: f64,
    inline_regs: &[MagInlineRegion],
) -> Result<(Mesh, Vec<String>, Vec<MagMaterial>, Vec<bool>), String> {
    if let Some(gr) = &comp.geom {
        let asset = p
            .project
            .geometry(gr.asset_id)
            .ok_or_else(|| format!("{}: referenced GeometryAsset {} not found", comp.name, gr.asset_id))?;
        let env = crate::geom::eval::case_env(&p.project.cases, p.case);
        let mut spec = asset.mesh_spec.clone().unwrap_or_default();
        spec.enabled = true;
        spec.shape = shape;
        if size > 0.0 {
            spec.size = size;
            spec.min_size = (0.25 * size).min(spec.min_size.max(1e-7));
        }
        let mesh = crate::geom::mesh::mesh_asset_with_spec(asset, &spec, &env, Some(&p.project.geometries), None)?;
        let mut names = Vec::new();
        let mut mats = Vec::new();
        let mut use_total = Vec::new();
        if asset.regions.is_empty() {
            names.push("air".into());
            mats.push(MagMaterial::air());
            use_total.push(false);
        } else {
            for (idx, tag) in asset.regions.iter().enumerate() {
                let rname = if tag.name.trim().is_empty() { format!("region_{idx}") } else { tag.name.clone() };
                if let Some(ov) =
                    inline_regs.iter().find(|ir| ir.id == Some(idx as u32) || ir.name.eq_ignore_ascii_case(&rname))
                {
                    let mat = material_from_inline(ov)?;
                    let tot = ov.use_total_potential.unwrap_or_else(|| !mat.bh.is_linear() || mat.pm.is_some());
                    names.push(rname);
                    mats.push(mat);
                    use_total.push(tot);
                } else {
                    let mat = MagMaterial::preset(&rname);
                    let tot = !mat.bh.is_linear() || mat.pm.is_some();
                    names.push(rname);
                    mats.push(mat);
                    use_total.push(tot);
                }
            }
        }
        return Ok(((*mesh).clone(), names, mats, use_total));
    }

    if inline_regs.is_empty() {
        return Err(format!("{}: bind a GeometryAsset or provide inline 'regions' JSON", comp.name));
    }

    let mp = MeshParams { shape, size: size.max(1e-5), min_size: (0.25 * size).max(1e-6), growth: 1.35 };
    let mut names = Vec::with_capacity(inline_regs.len());
    let mut mats = Vec::with_capacity(inline_regs.len());
    let mut use_total = Vec::with_capacity(inline_regs.len());

    if dim == 2 {
        let mut regs2 = Vec::with_capacity(inline_regs.len());
        for (idx, ir) in inline_regs.iter().enumerate() {
            let rid = ir.id.unwrap_or(idx as u32);
            let r = Region::new(&ir.features).map_err(|e| format!("{}: region '{}': {e}", comp.name, ir.name))?;
            let mat = material_from_inline(ir)?;
            let tot = ir.use_total_potential.unwrap_or_else(|| !mat.bh.is_linear() || mat.pm.is_some());
            regs2.push((rid, r));
            names.push(ir.name.clone());
            mats.push(mat);
            use_total.push(tot);
        }
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for (_, r) in &regs2 {
            let (rlo, rhi) = r.bbox();
            lo[0] = lo[0].min(rlo[0]);
            lo[1] = lo[1].min(rlo[1]);
            hi[0] = hi[0].max(rhi[0]);
            hi[1] = hi[1].max(rhi[1]);
        }
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-6);
        // Tie the boundary-refinement transition width `d_trans` to the domain geometry rather than
        // `size`, so the target edge length `min(0.25*h + (growth - 1)*sd, h)` scales homogeneously
        // with `h` everywhere and Tri3 magnetic energy error converges at the full O(h^2) rate.
        let d_trans = (0.04 * span).max(1e-6);
        let mp2 = MeshParams {
            shape,
            size: mp.size,
            min_size: mp.min_size,
            growth: 1.0 + (0.75 * mp.size / d_trans).max(1e-4),
        };
        let mesh = mesh_multiregion_2d(&regs2, &mp2, None)?;
        Ok((mesh, names, mats, use_total))
    } else {
        let mut regs3 = Vec::with_capacity(inline_regs.len());
        for (idx, ir) in inline_regs.iter().enumerate() {
            let rid = ir.id.unwrap_or(idx as u32);
            let s = Solid::new(&ir.features).map_err(|e| format!("{}: region '{}': {e}", comp.name, ir.name))?;
            let mat = material_from_inline(ir)?;
            let tot = ir.use_total_potential.unwrap_or_else(|| !mat.bh.is_linear() || mat.pm.is_some());
            regs3.push((rid, s));
            names.push(ir.name.clone());
            mats.push(mat);
            use_total.push(tot);
        }
        let mesh = mesh_multiregion_3d(&regs3, &mp, None)?;
        Ok((mesh, names, mats, use_total))
    }
}

/// Unit-current solenoidal current density of a Region / Mesh winding on the Tet4 edge mesh, `turns * polarity` times the
/// divergence-free flow of the cut-plane potential (or, if that solve fails, the open-terminal potential along `axis`) through
/// the coil elements. Returns an error naming why neither solve worked, so the caller can report it for the winding.
pub(super) fn build_solenoidal_coil_for_3d_region(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    region_ids: &[u32],
    axis: [f64; 3],
    center: [f64; 3],
    turns: f64,
    polarity: f64,
) -> Result<Vec<[f64; 3]>, String> {
    let reg_set: HashSet<u32> = region_ids.iter().copied().collect();
    let coil_elems: Vec<usize> =
        (0..mesh.elems.len()).filter(|&ei| reg_set.contains(&mesh.elem_region_of(ei))).collect();
    if coil_elems.is_empty() {
        return Err("no mesh element lies in the winding's region(s)".into());
    }
    let ax = unit3(axis);
    let hint = if ax[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = unit3(cross3(hint, ax));
    let v = cross3(ax, u);
    let gate = |cen: [f64; 3]| dot3(sub3(cen, center), u) > 0.0;
    let cut_err =
        match solve_solenoidal_coil_cut(mesh, edge_mesh, &coil_elems, 1.0, center, v, Some(&gate), turns * polarity) {
            Ok(res) => return Ok(res.elem_js),
            Err(e) => e,
        };

    // Fallback: open-terminal Laplace solve along `ax` between extreme coil nodes
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut active_nodes = HashSet::new();
    for &ei in &coil_elems {
        for &nd in &mesh.elems[ei] {
            active_nodes.insert(nd);
            let s = dot3(sub3(mesh.nodes[nd as usize], center), ax);
            lo = lo.min(s);
            hi = hi.max(s);
        }
    }
    let span = (hi - lo).max(1e-9);
    let inlet: Vec<u32> = active_nodes
        .iter()
        .copied()
        .filter(|&nd| dot3(sub3(mesh.nodes[nd as usize], center), ax) <= lo + 0.05 * span)
        .collect();
    let outlet: Vec<u32> = active_nodes
        .iter()
        .copied()
        .filter(|&nd| dot3(sub3(mesh.nodes[nd as usize], center), ax) >= hi - 0.05 * span)
        .collect();
    if inlet.is_empty() || outlet.is_empty() {
        return Err(format!(
            "the cut-plane solve failed ({cut_err}) and the coil has no terminal nodes along the axis"
        ));
    }
    match solve_solenoidal_coil_terminals(mesh, edge_mesh, &coil_elems, 1.0, &inlet, &outlet, turns * polarity) {
        Ok(res) => Ok(res.elem_js),
        Err(e) => Err(format!("the cut-plane solve failed ({cut_err}) and so did the terminal solve ({e})")),
    }
}

// ===================================================================================================
// Build Phase (assemble)
// ===================================================================================================

/// The magnetic interfaces of the model grouped into nets: one construction for the build, the model checks and the
/// look-up table bake. The nets are numbered by first appearance over the magnetic components.
pub(super) fn magnetic_nets(project: &Project) -> Nets {
    let in_network = |_: &Project, c: &crate::model::Component| is_magnetic(&c.kind);
    Nets::build(project, &NetSpec::new(Domain::Magnetic).components(&in_network))
}

/// Whether a component kind belongs to the 0D reluctance network (a branch or a reference of an island).
pub(super) fn is_reluctance_kind(kind: &str) -> bool {
    matches!(kind, "mag_ground" | "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe")
}

/// Islands of the 0D reluctance network: the nets joined through the two-interface branches of the reluctance
/// components, as lists of net numbers. Islands are numbered by their first reluctance net; their nets ascend.
fn reluctance_islands(nets: &Nets, tier0: &[&crate::model::Component]) -> Vec<Vec<usize>> {
    let mut branch_nets: Vec<(usize, usize)> = vec![];
    for c in tier0 {
        if c.kind == "mag_ground" {
            continue;
        }
        if let (Some(na), Some(nb)) = (nets.net(c.id, "a"), nets.net(c.id, "b")) {
            branch_nets.push((na, nb));
        }
    }
    let joined = nets.join(branch_nets);
    let mut island_of_group: HashMap<usize, usize> = HashMap::new();
    let mut island_nets: Vec<Vec<usize>> = Vec::new();
    for (nid, members) in nets.members.iter().enumerate() {
        if !members.iter().any(|(cid, _)| tier0.iter().any(|c| c.id == *cid)) {
            continue;
        }
        let ii = *island_of_group.entry(joined.of(nid)).or_insert_with(|| {
            island_nets.push(vec![]);
            island_nets.len() - 1
        });
        island_nets[ii].push(nid);
    }
    island_nets
}

/// Nodes of the nets of one island: the reference nets are node 0, the others count 1, 2, ... in ascending net
/// order. Returns the node of every net and the number of nodes.
fn island_nodes(nets_in_isl: &[usize], ground_nets: &HashSet<usize>) -> (HashMap<usize, usize>, usize) {
    let (nodes, count) = number_with_reference(nets_in_isl, |n| ground_nets.contains(&n));
    (nets_in_isl.iter().copied().zip(nodes).collect(), count)
}

pub fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    set_interfaces: &HashMap<(u32, String), Arc<NodeSet>>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
    circuit: &Option<crate::circuit::link::Runtime>,
    circuit_ports_list: &[MagCircuitPort],
) -> Result<Option<MagRuntime>, String> {
    let mag_comps: Vec<&crate::model::Component> = project.components.iter().filter(|c| is_magnetic(&c.kind)).collect();
    if mag_comps.is_empty() {
        return Ok(None);
    }

    let mut circuit_ports = HashMap::new();
    for port in circuit_ports_list {
        circuit_ports.insert(port.comp_id, port.clone());
    }

    // Group magnetic nets and component-level connected islands
    let nets = magnetic_nets(project);
    let net_of = &nets.net_of;
    let net_members = &nets.members;

    // Connected islands across 0D components (merging nodes connected by 2-pin 0D branches)
    let tier0_comps: Vec<&crate::model::Component> =
        mag_comps.iter().copied().filter(|c| is_reluctance_kind(&c.kind)).collect();
    let island_nets = reluctance_islands(&nets, &tier0_comps);

    let mut out = Vec::<f64>::new();
    let mut heat_hooks = Vec::<MagHeatHook>::new();
    let mut signal_channels = HashMap::new();
    let t0_amb_k = project.study.circuit.t_amb + K0;

    let mut attach_heat = |comp: &crate::model::Component| -> Result<Option<(usize, f64)>, String> {
        let wired = project.connections.iter().any(|con| {
            (con.a.comp == comp.id && con.a.interface == "heat") || (con.b.comp == comp.id && con.b.interface == "heat")
        });
        if !wired {
            return Ok(None);
        }
        let ext_idx = if let Some(th) = thermal.as_mut() { th.ext_attach(comp.id, "heat")? } else { None };
        let t_k = if let (Some(th), Some(ei)) = (thermal.as_ref(), ext_idx) { th.ext_temp(ei) } else { t0_amb_k };
        let idx = heat_hooks.len();
        heat_hooks.push(MagHeatHook::new(comp.id, comp.name.clone(), ext_idx, t_k));
        Ok(Some((idx, t_k - K0)))
    };

    // ----------------------------------------------------------------- Build 0D Islands
    let mut islands = Vec::new();
    for (isl_idx, nets_in_isl) in island_nets.iter().enumerate() {
        let mut ground_nets = HashSet::new();
        let mut isl_comps = Vec::new();
        let mut seen_c = HashSet::new();
        for &nid in nets_in_isl {
            for (cid, _) in &net_members[nid] {
                if let Some(c) = tier0_comps.iter().copied().find(|x| x.id == *cid) {
                    if c.kind == "mag_ground" {
                        ground_nets.insert(nid);
                    }
                    if seen_c.insert(*cid) {
                        isl_comps.push(c);
                    }
                }
            }
        }
        if ground_nets.is_empty() {
            let names: Vec<String> = isl_comps.iter().map(|c| c.name.clone()).collect();
            return Err(format!(
                "magnetic reluctance island ({}) has no Magnetic Reference (mag_ground)",
                names.join(", ")
            ));
        }

        let (node_map, next_node) = island_nodes(nets_in_isl, &ground_nets);

        let mut net = ReluctanceNetwork::new(next_node);
        let mut mmfs = Vec::new();
        let mut gaps = Vec::new();
        let mut cores = Vec::new();
        let mut pms = Vec::new();
        let mut probes = Vec::new();
        let mut core_viz = Vec::new();

        for c in isl_comps {
            if c.kind == "mag_ground" {
                continue;
            }
            let p = P { comp: c, project, case };
            let ua = node_map[&net_of[&(c.id, "a".into())]];
            let ub = node_map[&net_of[&(c.id, "b".into())]];
            let (h_idx, temp_c) = match attach_heat(c)? {
                Some((i, tc)) => (Some(i), tc),
                None => (None, project.study.circuit.t_amb),
            };

            match c.kind.as_str() {
                "mag_reluctance" => {
                    let rp = MagReluctanceParams::try_read(&p)?;
                    let direct = rp.model == "Direct reluctance";
                    let br = if direct {
                        ReluctanceBranch::new_direct(ua, ub, rp.r_mag)
                    } else {
                        let fringing = if rp.fringing {
                            match rp.fringing_model.as_str() {
                                "McLyman" => FringingModel::McLyman { window_len: rp.window_len.max(1e-6) },
                                "Carter" => FringingModel::Carter {
                                    slot_pitch: rp.slot_pitch.max(1e-6),
                                    slot_opening: rp.slot_opening.max(0.0),
                                },
                                _ => FringingModel::SquarePole,
                            }
                        } else {
                            FringingModel::None
                        };
                        let mut rb = ReluctanceBranch::new_geometry(ua, ub, rp.area, rp.gap, fringing);
                        rb.stroke_scale = rp.stroke_scale;
                        rb.gap_min = rp.gap_min.max(1e-9);
                        rb
                    };
                    let axis = unit3(rp.axis);
                    let mut target = MotionTarget::None;
                    if let Some(&sid) =
                        shaft_interfaces.get(&(c.id, "shaft".into())).filter(|_| iface_wired(project, c.id, "shaft"))
                    {
                        let gs = cx.ground_shaft()?;
                        let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?;
                        let theta0 = cx.sim.shaft_get(sid)[0];
                        target = MotionTarget::Shaft { sid, item, theta0 };
                    } else if let Some(set) =
                        set_interfaces.get(&(c.id, "mech".into())).filter(|s| !s.nodes.is_empty()).cloned()
                    {
                        target = MotionTarget::FePart { set };
                    } else if let Some(FrameRef::Body(bid)) = mech_interfaces.get(&(c.id, "mech".into())).copied() {
                        let s = cx.sim.body_get(bid);
                        let pos0 = [s[0], s[1], s[2]];
                        let mut fns = [-1i32; 6];
                        for k in 0..6 {
                            let fid = cx.sim.function(0, &[0.0])?;
                            let mut e = [0.0; 3];
                            e[k % 3] = 1.0;
                            // Gap force: world-frame direction applied at the body-fixed reference-frame origin
                            // (local_mode = 2 at [0, 0, 0]). Chrono transforms the application point from Ref to
                            // COM automatically, yielding the exact moment (p_ref - p_com) x F on mesh bodies
                            // with an offset COM, strictly work-conjugate to `body_get` ref-origin motion.
                            cx.sim.body_load_ex(bid, k >= 3, [0.0; 3], e, if k < 3 { 2 } else { 0 }, fid)?;
                            fns[k] = fid;
                        }
                        target = MotionTarget::Body { bid, pos0, fns };
                    }
                    let mut reaction = MotionTarget::None;
                    if let Some(&sid) = shaft_interfaces
                        .get(&(c.id, "stator_shaft".into()))
                        .filter(|_| iface_wired(project, c.id, "stator_shaft"))
                        && !matches!(target, MotionTarget::Shaft { sid: tsid, .. } if tsid == sid)
                    {
                        let gs = cx.ground_shaft()?;
                        let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?;
                        let theta0 = cx.sim.shaft_get(sid)[0];
                        reaction = MotionTarget::Shaft { sid, item, theta0 };
                    } else if let Some(set) = set_interfaces.get(&(c.id, "stator_body".into())).cloned() {
                        reaction = MotionTarget::FePart { set };
                    } else if let Some(FrameRef::Body(bid)) =
                        mech_interfaces.get(&(c.id, "stator_body".into())).copied()
                        && !matches!(target, MotionTarget::Body { bid: tbid, .. } if tbid == bid)
                    {
                        let s = cx.sim.body_get(bid);
                        let pos0 = [s[0], s[1], s[2]];
                        let mut fns = [-1i32; 6];
                        for k in 0..6 {
                            let fid = cx.sim.function(0, &[0.0])?;
                            let mut e = [0.0; 3];
                            e[k % 3] = 1.0;
                            cx.sim.body_load_ex(bid, k >= 3, [0.0; 3], e, if k < 3 { 2 } else { 0 }, fid)?;
                            fns[k] = fid;
                        }
                        reaction = MotionTarget::Body { bid, pos0, fns };
                    }
                    let branch_idx = net.add_branch(MagBranch::Reluctance(br));
                    let out_base = out.len();
                    for (lbl, unit) in [
                        ("flux", "Wb"),
                        ("flux density", "T"),
                        ("MMF drop", "A·turns"),
                        ("reluctance", "1/H"),
                        ("gap", "m"),
                        (
                            if matches!(target, MotionTarget::Shaft { .. }) { "torque" } else { "force" },
                            if matches!(target, MotionTarget::Shaft { .. }) { "N·m" } else { "N" },
                        ),
                        ("energy", "J"),
                    ] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    gaps.push(ReluctanceGapLink {
                        branch_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        axis,
                        target,
                        reaction,
                        last_disp: 0.0,
                        last_force: 0.0,
                        out_base,
                    });
                }
                "mag_core" => {
                    let cp = MagCoreParams::try_read(&p)?;
                    let bh = if cp.material == "Custom" {
                        parse_bh_fn(&cp.bh_curve)?
                    } else {
                        BhCurve::preset(&cp.material)
                    };
                    let mut cb = CoreBranch::new(ua, ub, cp.length, cp.area, cp.k_stack, bh.clone());
                    cb.temp_c = temp_c;
                    match cp.loss_model.as_str() {
                        "Steinmetz" => {
                            cb.loss_model = CoreLossModel::Steinmetz { ks: cp.ks, alpha: cp.alpha, beta: cp.beta };
                        }
                        "Bertotti" => {
                            cb.loss_model =
                                CoreLossModel::Bertotti { kh: cp.kh, kc: cp.kc, ke: cp.ke, alpha: cp.alpha };
                        }
                        "Jiles-Atherton" => {
                            let ja =
                                JilesAthertonParams { ms: cp.ms, a: cp.a, alpha: cp.alpha_ja, k: cp.k_ja, c: cp.c_ja };
                            cb.ja = Some((ja, JilesAthertonState::new()));
                        }
                        _ => {}
                    }
                    let branch_idx = net.add_branch(MagBranch::Core(cb));
                    let viz_idx = core_viz.len();
                    core_viz.push(CoreBhViz::from_bh_curve(&c.name, &bh, 2e4, 121));
                    let out_base = out.len();
                    for (lbl, unit) in [
                        ("flux", "Wb"),
                        ("flux density", "T"),
                        ("field", "A/m"),
                        ("rel permeability", "-"),
                        ("core loss", "W"),
                        ("temperature", "K"),
                    ] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    cores.push(CoreBinding {
                        branch_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        heat_idx: h_idx,
                        viz_idx,
                        out_base,
                        t_hist: Vec::new(),
                        b_hist: Vec::new(),
                    });
                }
                "mag_pm" => {
                    let pp = MagPmParams::try_read(&p)?;
                    let spec =
                        pm_spec_from_fields(&pp.grade, pp.br, pp.mu_rec, pp.hcj, pp.alpha_br, pp.alpha_hcj, pp.t_ref);
                    let pb =
                        PmBranch { u: ua, v: ub, length: pp.length.max(1e-6), area: pp.area.max(1e-12), spec, temp_c };
                    let branch_idx = net.add_branch(MagBranch::Pm(pb));
                    let out_base = out.len();
                    for (lbl, unit) in [("flux", "Wb"), ("flux density", "T"), ("field", "A/m"), ("demagnetized", "-")]
                    {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    pms.push(PmBinding {
                        branch_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        heat_idx: h_idx,
                        out_base,
                    });
                }
                "mag_mmf" => {
                    let mp = MagMmfParams::try_read(&p)?;
                    let imposed = mp.mode == "Imposed MMF";
                    let mmf_idx = net.mmf_branch_indices().len();
                    let mb = if imposed {
                        MmfBranch::new_imposed(ua, ub, mp.mmf.eval(0.0))
                    } else {
                        let mut m =
                            MmfBranch::new_winding(ua, ub, mp.turns.max(1e-6), mp.r.max(0.0), mp.l_end.max(0.0));
                        m.alpha_r = mp.alpha_r;
                        m.t_ref = mp.t_ref;
                        m.temp_c = temp_c;
                        m
                    };
                    let branch_idx = net.add_branch(MagBranch::Mmf(mb));
                    let elec_wired = !imposed && circuit_ports.contains_key(&c.id);
                    let out_base = out.len();
                    for (lbl, unit) in [
                        ("flux", "Wb"),
                        ("MMF", "A·turns"),
                        ("current", "A"),
                        ("voltage", "V"),
                        ("back-EMF", "V"),
                        ("copper loss", "W"),
                    ] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    mmfs.push(MmfBinding {
                        branch_idx,
                        mmf_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        imposed,
                        i_src: if imposed { mp.mmf } else { mp.i_src },
                        ac_mag: mp.ac_mag,
                        ac_phase_deg: mp.ac_phase,
                        elec_wired,
                        heat_idx: h_idx,
                        out_base,
                    });
                }
                "mag_flux_probe" => {
                    let fp = MagFluxProbeParams::try_read(&p)?;
                    let area = fp.area.max(1e-12);
                    let branch_idx = net.add_branch(MagBranch::Probe(FluxProbeBranch { u: ua, v: ub, area }));
                    let out_base = out.len();
                    for (lbl, unit) in [("flux", "Wb"), ("flux density", "T"), ("dΦ/dt", "V")] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    signal_channels.insert(c.name.clone(), out_base);
                    probes.push(Probe0dBinding { branch_idx, comp_id: c.id, comp_name: c.name.clone(), out_base });
                }
                _ => {}
            }
        }

        islands.push(Island0D {
            name: format!("reluctance_island_{isl_idx}"),
            net,
            mmfs,
            gaps,
            cores,
            pms,
            probes,
            last_sol: ReluctanceSolution::default(),
            core_viz,
            viz_frames: Vec::new(),
        });
    }

    // ----------------------------------------------------------------- Build FE Domains (2D/Axi/3D)
    let mut domains = Vec::new();
    for dom_comp in mag_comps
        .iter()
        .copied()
        .filter(|c| matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d"))
    {
        let p = P { comp: dom_comp, project, case };
        let dom_net = net_of.get(&(dom_comp.id, "domain".into())).copied().unwrap_or(usize::MAX);
        // Find all child components wired to this domain
        let mut child_ids = HashSet::new();
        if dom_net != usize::MAX {
            for (cid, _) in &net_members[dom_net] {
                if *cid != dom_comp.id {
                    child_ids.insert(*cid);
                }
            }
        }
        let children: Vec<&crate::model::Component> =
            mag_comps.iter().copied().filter(|c| child_ids.contains(&c.id)).collect();

        let inline_regs = parse_regions_json(dom_comp, &p)?;
        let is_3d = dom_comp.kind == "mag_domain_3d";
        let is_axi = dom_comp.kind == "mag_domain_axi";
        let (
            elem_choice,
            size,
            formulation,
            harmonic_freq_hz,
            dom_rt_tol,
            dom_depth,
            dom_air_bc,
            dom_solver_3d,
            dom_gauge_3d,
            dom_edge_linear_3d,
        ) = if is_3d {
            let d3 = MagDomain3dParams::try_read(&p)?;
            (
                d3.elem,
                d3.size.max(1e-5),
                d3.formulation,
                d3.freq,
                d3.rt_newton_tol,
                0.05,
                d3.air_bc,
                d3.solver,
                d3.gauge,
                d3.edge_linear,
            )
        } else if is_axi {
            let da = MagDomainAxiParams::try_read(&p)?;
            (
                da.elem,
                da.size.max(1e-5),
                da.formulation,
                da.freq,
                da.rt_newton_tol,
                0.05,
                da.air_bc,
                String::new(),
                String::new(),
                String::new(),
            )
        } else {
            let d2 = MagDomain2dParams::try_read(&p)?;
            (
                d2.elem,
                d2.size.max(1e-5),
                d2.formulation,
                d2.freq,
                d2.rt_newton_tol,
                d2.depth,
                d2.air_bc,
                String::new(),
                String::new(),
                String::new(),
            )
        };
        let rt_newton_tol = if dom_rt_tol > 0.0 && (dom_rt_tol - 1e-11).abs() > 1e-15 {
            Some(dom_rt_tol.clamp(1e-13, 1e-2))
        } else {
            None
        };
        let shape = if is_3d {
            if elem_choice == "Tet10" { ElemShape::Tet10 } else { ElemShape::Tet4 }
        } else if elem_choice == "Tri6" {
            ElemShape::Tri6
        } else {
            ElemShape::Tri3
        };

        let (mesh, region_names, mut materials, use_total_flags) =
            build_domain_mesh(dom_comp, &p, if is_3d { 3 } else { 2 }, shape, size, &inline_regs)?;
        let mut region_id_by_name: HashMap<String, u32> = HashMap::new();
        for (i, nm) in region_names.iter().enumerate() {
            region_id_by_name.insert(nm.to_ascii_lowercase(), i as u32);
        }

        // Attach domain-level heat if wired
        let dom_heat = attach_heat(dom_comp)?.map(|(hi, _)| hi);

        let mut windings = Vec::new();
        let mut magnets = Vec::new();
        let mut motions = Vec::new();
        let mut probes = Vec::new();
        let mut winding_region_ids = HashSet::new();

        // Parse child magnets first so materials know PmSpec
        for ch in children.iter().copied().filter(|c| c.kind == "mag_magnet") {
            let cp = P { comp: ch, project, case };
            let mp = MagMagnetParams::try_read(&cp)?;
            let rids = resolve_region_list(&mp.region, &region_id_by_name);
            let spec = pm_spec_from_fields(&mp.grade, mp.br, mp.mu_rec, mp.hcj, mp.alpha_br, mp.alpha_hcj, mp.t_ref);
            let dir_mode = mp.dir_mode;
            let dir = mp.dir;
            let pole_pairs = mp.pole_pairs;
            let origin = mp.origin;
            let (h_idx, temp_c) = match attach_heat(ch)? {
                Some((i, tc)) => (Some(i), tc),
                None => (None, project.study.circuit.t_amb),
            };
            for &rid in &rids {
                if let Some(m) = materials.get_mut(rid as usize) {
                    m.bh = BhCurve::linear(spec.mu_rec);
                    m.pm = Some(spec.clone());
                }
            }
            let out_base = out.len();
            for (lbl, unit) in [("mean B", "T"), ("min H_parallel", "A/m"), ("eddy loss", "W"), ("demag margin", "%")] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            magnets.push(FeMagnetMeta {
                comp_id: ch.id,
                comp_name: ch.name.clone(),
                region_ids: rids,
                spec,
                dir_mode,
                dir,
                pole_pairs: pole_pairs as i32,
                origin,
                heat_idx: h_idx,
                temp_c,
                out_base,
            });
        }

        for ch in children.iter().copied().filter(|c| c.kind == "mag_winding") {
            let cp = P { comp: ch, project, case };
            let wp = MagWindingParams::try_read(&cp)?;
            let rids = resolve_region_list(&wp.region, &region_id_by_name);
            let ret_rids = resolve_region_list(&wp.return_region, &region_id_by_name);
            for &rid in rids.iter().chain(ret_rids.iter()) {
                winding_region_ids.insert(rid);
            }
            let solid = wp.conductor_type == "Solid conductor";
            let turns = (wp.turns as f64).max(1.0);
            let polarity = if wp.polarity >= 0 { 1.0 } else { -1.0 };
            let r_dc = wp.r_dc.max(0.0);
            let r_end = wp.r_end.max(0.0);
            let l_end = wp.l_end.max(0.0);
            let sigma = wp.sigma.max(0.0);
            let alpha_r = wp.alpha_r;
            let t_ref = wp.t_ref;
            let (h_idx, temp_c) = match attach_heat(ch)? {
                Some((i, tc)) => (Some(i), tc),
                None => (None, project.study.circuit.t_amb),
            };
            let elec_wired = circuit_ports.contains_key(&ch.id);
            let out_base = out.len();
            for (lbl, unit) in [
                ("current", "A"),
                ("voltage", "V"),
                ("flux linkage Ψ", "Wb"),
                ("inductance L", "H"),
                ("back-EMF", "V"),
                ("copper loss", "W"),
                ("eddy loss", "W"),
            ] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            windings.push(FeWindingMeta {
                comp_id: ch.id,
                comp_name: ch.name.clone(),
                winding_idx: windings.len(),
                on_rotor: false,
                band_idx: None,
                turns,
                polarity,
                r_dc,
                r_end,
                l_end,
                sigma,
                alpha_r,
                t_ref,
                temp_c,
                solid,
                elec_wired,
                i_src: wp.i_src,
                ac_mag: wp.ac_mag,
                ac_phase_deg: wp.ac_phase,
                heat_idx: h_idx,
                regions: rids,
                return_regions: ret_rids,
                coil_shape: wp.coil_shape,
                center: wp.center,
                axis: wp.axis,
                radius: wp.radius,
                r_outer: wp.r_outer,
                coil_len: wp.coil_len,
                edge_js_unit: None,
                edge_f_unit: None,
                solve_i: 0.0,
                edge_psi: 0.0,
                last_i: 0.0,
                prev_i: 0.0,
                last_psi: 0.0,
                prev_psi: 0.0,
                has_prev: false,
                out_base,
            });
        }

        let region_kinds: Vec<MagRegionKind> = region_names
            .iter()
            .enumerate()
            .map(|(i, nm)| classify_region_kind(&materials[i], nm, winding_region_ids.contains(&(i as u32))))
            .collect();

        // body, shaft, and FE part each motion link of this domain drives (to tell a stator that is loaded by its own link)
        let link_targets: Vec<(u32, Option<i32>, Option<i32>, Option<Vec<i32>>)> = children
            .iter()
            .filter(|c| c.kind == "mag_motion_link")
            .map(|c| {
                let b = match mech_interfaces.get(&(c.id, "body".into())) {
                    Some(FrameRef::Body(b)) => Some(*b),
                    _ => None,
                };
                let sh = shaft_interfaces
                    .get(&(c.id, "shaft".into()))
                    .copied()
                    .filter(|_| iface_wired(project, c.id, "shaft"));
                let fe = set_interfaces
                    .get(&(c.id, "fe_part".into()))
                    .or_else(|| if b.is_none() { set_interfaces.get(&(c.id, "body".into())) } else { None })
                    .map(|s| s.nodes.clone());
                (c.id, b, sh, fe)
            })
            .collect();
        let mut motion_notes: Vec<String> = Vec::new();
        let mut motion_comp_ids: Vec<u32> = Vec::new();
        for ch in children.iter().copied().filter(|c| c.kind == "mag_motion_link") {
            let cp = P { comp: ch, project, case };
            let mp = MagMotionLinkParams::try_read(&cp)?;
            let rids = resolve_region_list(&mp.region, &region_id_by_name);
            let mut air_rids = resolve_region_list(&mp.air_regions, &region_id_by_name);
            if air_rids.is_empty() {
                for (i, k) in region_kinds.iter().enumerate() {
                    if *k == MagRegionKind::Air {
                        air_rids.push(i as u32);
                    }
                }
            }
            let rotational = mp.motion == "Rotation";
            let sliding_band = mp.sliding_band;
            let axis = unit3(mp.axis);
            let origin = mp.origin;
            let sym_mult = mp.sym_mult.max(1.0);
            let virtual_work = mp.force_method == "Virtual work";
            let map_fe_loads = mp.map_fe_loads;

            let target_shaft = if let Some(&sid) =
                shaft_interfaces.get(&(ch.id, "shaft".into())).filter(|_| iface_wired(project, ch.id, "shaft"))
            {
                let gs = cx.ground_shaft()?;
                let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?;
                // Sliding-band mortar shift is measured relative to the mesh's 0-rad reference pose so a
                // Static study or non-zero initial shaft `angle0` evaluates the field at that pose.
                let th0 = if sliding_band { 0.0 } else { cx.sim.shaft_get(sid)[0] };
                Some((sid, item, th0))
            } else {
                None
            };
            // Six world-frame loads of a wrench on `bid`: the force acts at the fixed world point `origin`, so the
            // mechanics evaluates the lever arm to the center of mass with the current pose; the torque is pure.
            let wrench_loads = |cx: &mut Ctx, bid: i32| -> Result<[i32; 6], String> {
                let mut fns = [-1i32; 6];
                for k in 0..6 {
                    let fid = cx.sim.function(0, &[0.0])?;
                    let mut e = [0.0; 3];
                    e[k % 3] = 1.0;
                    cx.sim.body_load(bid, k >= 3, if k < 3 { origin } else { [0.0; 3] }, e, false, fid)?;
                    fns[k] = fid;
                }
                Ok(fns)
            };
            let mut body_q0 = [1.0, 0.0, 0.0, 0.0];
            let target_body = if let Some(FrameRef::Body(bid)) = mech_interfaces.get(&(ch.id, "body".into())).copied() {
                let s = cx.sim.body_get(bid);
                // For a sliding-band link, reference pose is the mesh zero orientation/origin so an initial
                // rotor angle or linear offset on the wired body is honored in Static and Transient studies.
                let pos0 = if sliding_band && !rotational { origin } else { [s[0], s[1], s[2]] };
                body_q0 = if sliding_band && rotational { [1.0, 0.0, 0.0, 0.0] } else { [s[3], s[4], s[5], s[6]] };
                Some((bid, pos0, wrench_loads(cx, bid)?))
            } else {
                None
            };
            // Reaction on the stator. A part that another link of this domain already loads with its own field
            // wrench, or the moving part itself, is not loaded a second time.
            let loaded_by_other = |bid: Option<i32>, sid: Option<i32>, fe_nodes: Option<&[i32]>| {
                link_targets.iter().any(|(id, b, sh, fe)| {
                    *id != ch.id
                        && ((bid.is_some() && *b == bid)
                            || (sid.is_some() && *sh == sid)
                            || (fe_nodes.is_some() && fe.as_deref() == fe_nodes))
                })
            };
            let reaction_shaft = match shaft_interfaces
                .get(&(ch.id, "stator_shaft".into()))
                .filter(|_| iface_wired(project, ch.id, "stator_shaft"))
            {
                Some(&sid) if target_shaft.is_some_and(|t| t.0 == sid) => {
                    motion_notes.push(format!(
                        "{}: stator_shaft is the moving shaft; no reaction applied (it would cancel the torque)",
                        ch.name
                    ));
                    None
                }
                Some(&sid) if loaded_by_other(None, Some(sid), None) => {
                    motion_notes.push(format!("{}: stator_shaft is already driven by another motion link; no reaction applied (it would be counted twice)", ch.name));
                    None
                }
                Some(&sid) => {
                    let gs = cx.ground_shaft()?;
                    Some((sid, cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?))
                }
                None => None,
            };
            let target_fe = set_interfaces.get(&(ch.id, "fe_part".into())).cloned().or_else(|| {
                if target_body.is_none() {
                    set_interfaces.get(&(ch.id, "body".into())).cloned()
                } else {
                    None
                }
            });
            let reaction_fe = match set_interfaces.get(&(ch.id, "stator_body".into())).cloned() {
                Some(set) if target_fe.as_ref().is_some_and(|t| t.nodes == set.nodes) => {
                    motion_notes.push(format!(
                        "{}: stator_body is the moving FE part; no reaction applied (it would cancel the wrench)",
                        ch.name
                    ));
                    None
                }
                Some(set) if loaded_by_other(None, None, Some(set.nodes.as_slice())) => {
                    motion_notes.push(format!("{}: stator_body FE part is already driven by another motion link; no reaction applied (it would be counted twice)", ch.name));
                    None
                }
                Some(set) if !set.nodes.is_empty() => Some(set),
                _ => None,
            };
            let mut reaction_node = None;
            let reaction_body = match mech_interfaces.get(&(ch.id, "stator_body".into())).copied() {
                Some(FrameRef::Body(bid)) if target_body.is_some_and(|t| t.0 == bid) => {
                    motion_notes.push(format!(
                        "{}: stator_body is the moving body; no reaction applied (it would cancel the wrench)",
                        ch.name
                    ));
                    None
                }
                Some(FrameRef::Body(bid)) if loaded_by_other(Some(bid), None, None) => {
                    motion_notes.push(format!("{}: stator_body is already driven by another motion link; no reaction applied (it would be counted twice)", ch.name));
                    None
                }
                Some(FrameRef::Body(bid)) => Some((bid, wrench_loads(cx, bid)?)),
                Some(FrameRef::Node(nid)) => {
                    let s = cx.sim.node_get(nid);
                    reaction_node = Some((nid, [s[0], s[1], s[2]]));
                    None
                }
                _ => None,
            };
            let fe_node_map = if map_fe_loads
                && let Some(set) = &target_fe
                && !set.nodes.is_empty()
            {
                build_fe_node_map(&mesh, &rids, set, is_3d)
            } else {
                Vec::new()
            };
            let deform_node_map = if let Some(set) = &target_fe
                && !set.nodes.is_empty()
            {
                super::morph::build_deform_node_map(&mesh, &rids, set, is_3d)
            } else {
                Vec::new()
            };
            let (fe_q0, fe_last_disp, fe_last_q) = if let Some(set) = &target_fe
                && !set.nodes.is_empty()
            {
                let n_fe = set.nodes.len();
                let mut q0 = vec![[1.0, 0.0, 0.0, 0.0]; n_fe];
                if set.mp.is_none() && set.rot {
                    let st = cx.sim.nodes_state(&set.nodes);
                    for (k, row) in st.iter().enumerate() {
                        q0[k] = [row[6], row[7], row[8], row[9]];
                    }
                }
                (q0.clone(), vec![[0.0; 3]; n_fe], q0)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };

            let out_base = out.len();
            for (lbl, unit) in [
                ("force x", "N"),
                ("force y", "N"),
                ("force z", "N"),
                ("force |F|", "N"),
                ("torque x", "N·m"),
                ("torque y", "N·m"),
                ("torque z", "N·m"),
                ("displacement", if rotational { "rad" } else { "m" }),
                ("velocity", if rotational { "rad/s" } else { "m/s" }),
            ] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            motion_comp_ids.push(ch.id);
            motions.push(FeMotionMeta {
                comp_name: ch.name.clone(),
                region_ids: rids,
                air_region_ids: air_rids,
                rotational,
                sliding_band,
                on_rotor: false,
                band_idx: None,
                axis,
                origin,
                sym_mult,
                virtual_work,
                map_fe_loads,
                target_shaft,
                target_body,
                body_q0,
                reaction_shaft,
                reaction_body,
                reaction_fe,
                reaction_node,
                target_fe,
                fe_node_map,
                deform_node_map,
                fe_q0,
                fe_last_disp,
                fe_last_q,
                last_load: EmLoad::default(),
                last_disp: 0.0,
                last_vel: 0.0,
                out_base,
            });
        }

        for ch in children.iter().copied().filter(|c| c.kind == "mag_field_probe") {
            let cp = P { comp: ch, project, case };
            let fp = MagFieldProbeParams::try_read(&cp)?;
            let out_base = out.len();
            for (lbl, unit) in [
                ("Bx", "T"),
                ("By", "T"),
                ("Bz", "T"),
                ("|B|", "T"),
                ("|H|", "A/m"),
                ("Jz", "A/m²"),
                // Planar: A_z [Wb/m]. Axisymmetric: flux function r·A_phi = Psi / (2 pi) [Wb] (see `sample_domain_probe`).
                ("Az", if is_axi { "Wb" } else { "Wb/m" }),
                ("signal", "-"),
            ] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            signal_channels.insert(ch.name.clone(), out_base + 7);
            probes.push(FeProbeMeta {
                comp_name: ch.name.clone(),
                pos: fp.pos,
                component: fp.component,
                radius: fp.radius.max(0.0),
                out_base,
            });
        }

        // Domain summary output channels
        let dom_out_base = out.len();
        for (lbl, unit) in [
            ("stored energy", "J"),
            ("co-energy", "J"),
            ("max |B|", "T"),
            ("total eddy loss", "W"),
            ("total core loss", "W"),
        ] {
            let idx = out.len();
            out.push(0.0);
            cx.add_channel(&dom_comp.name, lbl, unit, Probe::Mag(idx));
        }

        // Construct tier-specific solver
        let mut build_notes: Vec<String> = std::mem::take(&mut motion_notes);
        let solver = if is_axi {
            let mut axi = AxiModel::new(mesh.clone())?;
            for (i, mat) in materials.iter().enumerate() {
                let mut rp = RegionPropAxi {
                    mat: mat.clone(),
                    sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                    temp_c: project.study.circuit.t_amb,
                    pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                    j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                    vel_z: 0.0,
                };
                for m in &magnets {
                    if m.region_ids.contains(&(i as u32)) {
                        rp.temp_c = m.temp_c;
                    }
                }
                axi.set_region(i as u32, rp);
            }
            // Per-element PM directions for non-uniform patterns
            let mut elem_pm_dirs = vec![None; axi.elems.len()];
            for (ei, elem) in axi.elems.iter().enumerate() {
                let rid = axi.mesh.elem_region_of(ei);
                if let Some(pm) = magnets.iter().find(|m| m.region_ids.contains(&rid)) {
                    let cx_p = (axi.nodes[elem[0]][0] + axi.nodes[elem[1]][0] + axi.nodes[elem[2]][0]) / 3.0;
                    let cy_p = (axi.nodes[elem[0]][1] + axi.nodes[elem[1]][1] + axi.nodes[elem[2]][1]) / 3.0;
                    elem_pm_dirs[ei] =
                        Some(compute_pm_dir_2d(&pm.dir_mode, pm.dir, pm.pole_pairs, pm.origin, [cx_p, cy_p]));
                }
            }
            axi.set_elem_pm_dirs(elem_pm_dirs)?;

            // Outer boundary condition (skip axis r = 0 which AxiModel pins automatically)
            let edges: Vec<[u32; 3]> = outer_boundary_edges_2d(&axi.mesh)
                .into_iter()
                .filter(|&ed| {
                    let r0 = axi.nodes[ed[0] as usize][0];
                    let r1 = axi.nodes[ed[1] as usize][0];
                    r0 > 1e-9 || r1 > 1e-9
                })
                .collect();
            if dom_air_bc == "Kelvin far-field" && !edges.is_empty() {
                axi.add_bc(BcAxi::KelvinRobin { edges, z_center: 0.0, radius: None });
            } else {
                let nodes: Vec<u32> =
                    outer_boundary_nodes(&axi.mesh).into_iter().filter(|&n| axi.nodes[n as usize][0] > 1e-9).collect();
                let nlen = nodes.len();
                axi.add_bc(BcAxi::Dirichlet { nodes, values: vec![0.0; nlen] });
            }

            for (wi, w) in windings.iter_mut().enumerate() {
                let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                let wa = WindingAxi {
                    name: w.comp_name.clone(),
                    arms,
                    turns: w.turns,
                    solid: w.solid,
                    sigma: w.sigma,
                    r_dc: w.r_dc,
                    r_end: w.r_end,
                    l_end: w.l_end,
                    alpha_r: w.alpha_r,
                    t_ref: w.t_ref,
                    temp_c: w.temp_c,
                };
                w.winding_idx = axi.add_winding(wa);
                let _ = wi;
            }
            axi.set_rt_newton_tol(rt_newton_tol);
            axi.prepare()?;
            DomainSolver::Axi { model: axi, last_sol: AxiSolution::default(), frames: Vec::new() }
        } else if !is_3d {
            // 2D Planar (standard Fem2dModel, single SlidingModel2D, or MultiSlidingModel2D)
            let depth = dom_depth.max(1e-6);
            let sliding_links: Vec<(usize, &crate::model::Component)> = motions
                .iter()
                .enumerate()
                .filter(|(_, m)| m.sliding_band)
                .filter_map(|(mi, _)| {
                    let cid = motion_comp_ids[mi];
                    children.iter().copied().find(|c| c.id == cid).map(|c| (mi, c))
                })
                .collect();

            if sliding_links.len() == 1 {
                let (sliding_motion_idx, sl_comp) = sliding_links[0];
                let smp = MagMotionLinkParams::try_read(&P { comp: sl_comp, project, case })?;
                let r_rids = {
                    let v = resolve_region_list(&smp.rotor_region, &region_id_by_name);
                    if v.is_empty() { resolve_region_list(&smp.region, &region_id_by_name) } else { v }
                };
                let (stator_mesh, rotor_mesh, stator_edges, rotor_edges, s_map, r_map) =
                    split_sliding_meshes(&mesh, &r_rids)?;
                // Tag each motion link with rotor/stator ownership and remap `fe_node_map` into compacted sub-mesh indices.
                let r_set_map: HashSet<u32> = r_rids.iter().copied().collect();
                for (mi, mot) in motions.iter_mut().enumerate() {
                    let on_rotor = mi == sliding_motion_idx || mot.region_ids.iter().any(|rid| r_set_map.contains(rid));
                    mot.on_rotor = on_rotor;
                    mot.band_idx = on_rotor.then_some(0);
                    let nmap = if on_rotor { &r_map } else { &s_map };
                    if !mot.fe_node_map.is_empty() {
                        mot.fe_node_map = std::mem::take(&mut mot.fe_node_map)
                            .into_iter()
                            .filter_map(|(old_idx, targets)| nmap.get(&(old_idx as u32)).map(|&ni| (ni as usize, targets)))
                            .collect();
                    }
                    if !mot.deform_node_map.is_empty() {
                        mot.deform_node_map = std::mem::take(&mut mot.deform_node_map)
                            .into_iter()
                            .filter_map(|(old_idx, targets)| nmap.get(&(old_idx as u32)).map(|&ni| (ni as usize, targets)))
                            .collect();
                    }
                }
                let mut stator = Fem2dModel::new(stator_mesh, depth)?;
                let mut rotor = Fem2dModel::new(rotor_mesh, depth)?;

                for (i, mat) in materials.iter().enumerate() {
                    let mut rp = RegionProp2D {
                        mat: mat.clone(),
                        sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                        j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                    stator.set_region(i as u32, rp.clone());
                    rotor.set_region(i as u32, rp);
                }

                // Set element PM dirs on both sub-meshes
                let fill_pm_dirs = |m: &mut Fem2dModel| -> Result<(), String> {
                    let mut dirs = vec![None; m.elems.len()];
                    for (ei, elem) in m.elems.iter().enumerate() {
                        let rid = m.mesh.elem_region_of(ei);
                        if let Some(pm) = magnets.iter().find(|pm| pm.region_ids.contains(&rid)) {
                            let cx_p = (m.nodes[elem[0]][0] + m.nodes[elem[1]][0] + m.nodes[elem[2]][0]) / 3.0;
                            let cy_p = (m.nodes[elem[0]][1] + m.nodes[elem[1]][1] + m.nodes[elem[2]][1]) / 3.0;
                            dirs[ei] =
                                Some(compute_pm_dir_2d(&pm.dir_mode, pm.dir, pm.pole_pairs, pm.origin, [cx_p, cy_p]));
                        }
                    }
                    m.set_elem_pm_dirs(dirs)
                };
                fill_pm_dirs(&mut stator)?;
                fill_pm_dirs(&mut rotor)?;

                // Outer boundary on stator only (excluding shared sliding edges, including Tri6 mid-edge nodes)
                let shared_s_nodes: HashSet<u32> =
                    stator_edges.iter().flat_map(|e| e.iter().copied().filter(|&n| n != u32::MAX)).collect();
                let outer_s_nodes: Vec<u32> =
                    outer_boundary_nodes(&stator.mesh).into_iter().filter(|n| !shared_s_nodes.contains(n)).collect();
                let nlen = outer_s_nodes.len();
                if nlen > 0 {
                    stator.add_bc(Bc2D::Dirichlet { nodes: outer_s_nodes, values: vec![0.0; nlen] });
                }

                // Assign windings to stator or rotor
                let r_set: HashSet<u32> = r_rids.iter().copied().collect();
                for w in windings.iter_mut() {
                    let on_rot = w.regions.iter().any(|r| r_set.contains(r));
                    w.on_rotor = on_rot;
                    w.band_idx = on_rot.then_some(0);
                    let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                    arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                    let w2 = Winding2D {
                        name: w.comp_name.clone(),
                        arms,
                        turns: w.turns,
                        solid: w.solid,
                        sigma: w.sigma,
                        r_dc: w.r_dc,
                        r_end: w.r_end,
                        l_end: w.l_end,
                        alpha_r: w.alpha_r,
                        t_ref: w.t_ref,
                        temp_c: w.temp_c,
                    };
                    w.winding_idx = if on_rot { rotor.add_winding(w2) } else { stator.add_winding(w2) };
                }

                let origin = smp.origin;
                let sym_mult = smp.sym_mult.max(1.0);
                let geom = if smp.motion == "Rotation" {
                    SlidingGeometry::Circular {
                        center: [origin[0], origin[1]],
                        radius: smp.gap_radius.max(1e-6),
                        period_rad: 2.0 * PI / sym_mult,
                        anti_periodic: false,
                    }
                } else {
                    let ax = unit3(smp.axis);
                    SlidingGeometry::Linear {
                        origin: [origin[0], origin[1]],
                        tangent: [ax[0], ax[1]],
                        period_len: None,
                        anti_periodic: false,
                    }
                };
                let mut sm = SlidingModel2D::new(stator, rotor, SlidingInterface { geom, stator_edges, rotor_edges });
                sm.set_rt_newton_tol(rt_newton_tol);
                sm.prepare()?;
                let s_reg_names: Vec<String> = region_names.clone();
                let s_reg_kinds: Vec<MagRegionKind> = region_kinds.clone();
                DomainSolver::PlanarSliding {
                    model: sm,
                    last_stator: Fem2dSolution::default(),
                    last_rotor: Fem2dSolution::default(),
                    stator_frames: Vec::new(),
                    rotor_frames: Vec::new(),
                    stator_region_names: s_reg_names.clone(),
                    stator_region_kinds: s_reg_kinds.clone(),
                    rotor_region_names: s_reg_names,
                    rotor_region_kinds: s_reg_kinds,
                    shift: 0.0,
                    sliding_motion_idx,
                }
            } else if sliding_links.len() >= 2 {
                let nb = sliding_links.len();
                let mut band_rids: Vec<Vec<u32>> = Vec::with_capacity(nb);
                let mut motion_indices: Vec<usize> = Vec::with_capacity(nb);
                for &(mi, sl_comp) in &sliding_links {
                    let smp = MagMotionLinkParams::try_read(&P { comp: sl_comp, project, case })?;
                    let r_rids = {
                        let v = resolve_region_list(&smp.rotor_region, &region_id_by_name);
                        if v.is_empty() { resolve_region_list(&smp.region, &region_id_by_name) } else { v }
                    };
                    band_rids.push(r_rids);
                    motion_indices.push(mi);
                }
                let (stator_mesh, mover_meshes, stator_edges_all, mover_edges_all, s_map, mover_maps) =
                    split_multi_sliding_meshes(&mesh, &band_rids)?;
                let band_sets: Vec<HashSet<u32>> = band_rids.iter().map(|v| v.iter().copied().collect()).collect();
                for (mi, mot) in motions.iter_mut().enumerate() {
                    let b_idx = motion_indices
                        .iter()
                        .position(|&m_idx| m_idx == mi)
                        .or_else(|| band_sets.iter().position(|bs| mot.region_ids.iter().any(|rid| bs.contains(rid))));
                    mot.on_rotor = b_idx.is_some();
                    mot.band_idx = b_idx;
                    let nmap = b_idx.map(|i| &mover_maps[i]).unwrap_or(&s_map);
                    if !mot.fe_node_map.is_empty() {
                        mot.fe_node_map = std::mem::take(&mut mot.fe_node_map)
                            .into_iter()
                            .filter_map(|(old_idx, targets)| nmap.get(&(old_idx as u32)).map(|&ni| (ni as usize, targets)))
                            .collect();
                    }
                    if !mot.deform_node_map.is_empty() {
                        mot.deform_node_map = std::mem::take(&mut mot.deform_node_map)
                            .into_iter()
                            .filter_map(|(old_idx, targets)| nmap.get(&(old_idx as u32)).map(|&ni| (ni as usize, targets)))
                            .collect();
                    }
                }

                let mut stator = Fem2dModel::new(stator_mesh, depth)?;
                let mut movers: Vec<Fem2dModel> = Vec::with_capacity(nb);
                for mm in mover_meshes {
                    movers.push(Fem2dModel::new(mm, depth)?);
                }

                for (i, mat) in materials.iter().enumerate() {
                    let mut rp = RegionProp2D {
                        mat: mat.clone(),
                        sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                        j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                    stator.set_region(i as u32, rp.clone());
                    for mv in &mut movers {
                        mv.set_region(i as u32, rp.clone());
                    }
                }

                let fill_pm_dirs = |m: &mut Fem2dModel| -> Result<(), String> {
                    let mut dirs = vec![None; m.elems.len()];
                    for (ei, elem) in m.elems.iter().enumerate() {
                        let rid = m.mesh.elem_region_of(ei);
                        if let Some(pm) = magnets.iter().find(|pm| pm.region_ids.contains(&rid)) {
                            let cx_p = (m.nodes[elem[0]][0] + m.nodes[elem[1]][0] + m.nodes[elem[2]][0]) / 3.0;
                            let cy_p = (m.nodes[elem[0]][1] + m.nodes[elem[1]][1] + m.nodes[elem[2]][1]) / 3.0;
                            dirs[ei] =
                                Some(compute_pm_dir_2d(&pm.dir_mode, pm.dir, pm.pole_pairs, pm.origin, [cx_p, cy_p]));
                        }
                    }
                    m.set_elem_pm_dirs(dirs)
                };
                fill_pm_dirs(&mut stator)?;
                for mv in &mut movers {
                    fill_pm_dirs(mv)?;
                }

                let shared_s_nodes: HashSet<u32> = stator_edges_all
                    .iter()
                    .flat_map(|edges| edges.iter().flat_map(|e| e.iter().copied().filter(|&n| n != u32::MAX)))
                    .collect();
                let outer_s_nodes: Vec<u32> =
                    outer_boundary_nodes(&stator.mesh).into_iter().filter(|n| !shared_s_nodes.contains(n)).collect();
                let nlen = outer_s_nodes.len();
                if nlen > 0 {
                    stator.add_bc(Bc2D::Dirichlet { nodes: outer_s_nodes, values: vec![0.0; nlen] });
                }

                for w in windings.iter_mut() {
                    let b_idx = band_sets.iter().position(|bs| w.regions.iter().any(|r| bs.contains(r)));
                    w.on_rotor = b_idx.is_some();
                    w.band_idx = b_idx;
                    let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                    arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                    let w2 = Winding2D {
                        name: w.comp_name.clone(),
                        arms,
                        turns: w.turns,
                        solid: w.solid,
                        sigma: w.sigma,
                        r_dc: w.r_dc,
                        r_end: w.r_end,
                        l_end: w.l_end,
                        alpha_r: w.alpha_r,
                        t_ref: w.t_ref,
                        temp_c: w.temp_c,
                    };
                    w.winding_idx = match b_idx {
                        Some(k) => movers[k].add_winding(w2),
                        None => stator.add_winding(w2),
                    };
                }

                let mut interfaces = Vec::with_capacity(nb);
                for (k, &(_, sl_comp)) in sliding_links.iter().enumerate() {
                    let smp = MagMotionLinkParams::try_read(&P { comp: sl_comp, project, case })?;
                    let origin = smp.origin;
                    let sym_mult = smp.sym_mult.max(1.0);
                    let geom = if smp.motion == "Rotation" {
                        SlidingGeometry::Circular {
                            center: [origin[0], origin[1]],
                            radius: smp.gap_radius.max(1e-6),
                            period_rad: 2.0 * PI / sym_mult,
                            anti_periodic: false,
                        }
                    } else {
                        let ax = unit3(smp.axis);
                        SlidingGeometry::Linear {
                            origin: [origin[0], origin[1]],
                            tangent: [ax[0], ax[1]],
                            period_len: None,
                            anti_periodic: false,
                        }
                    };
                    interfaces.push(SlidingInterface {
                        geom,
                        stator_edges: stator_edges_all[k].clone(),
                        rotor_edges: mover_edges_all[k].clone(),
                    });
                }
                let mut msm = MultiSlidingModel2D::new(stator, movers, interfaces);
                msm.set_rt_newton_tol(rt_newton_tol);
                msm.prepare()?;
                DomainSolver::PlanarMultiSliding {
                    model: msm,
                    last_stator: Fem2dSolution::default(),
                    last_movers: vec![Fem2dSolution::default(); nb],
                    stator_frames: Vec::new(),
                    mover_frames: vec![Vec::new(); nb],
                    region_names: region_names.clone(),
                    region_kinds: region_kinds.clone(),
                    shifts: vec![0.0; nb],
                    motion_indices,
                }
            } else {
                let mut fem = Fem2dModel::new(mesh.clone(), depth)?;
                for (i, mat) in materials.iter().enumerate() {
                    let mut rp = RegionProp2D {
                        mat: mat.clone(),
                        sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                        j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                    fem.set_region(i as u32, rp);
                }
                let mut elem_pm_dirs = vec![None; fem.elems.len()];
                for (ei, elem) in fem.elems.iter().enumerate() {
                    let rid = fem.mesh.elem_region_of(ei);
                    if let Some(pm) = magnets.iter().find(|m| m.region_ids.contains(&rid)) {
                        let cx_p = (fem.nodes[elem[0]][0] + fem.nodes[elem[1]][0] + fem.nodes[elem[2]][0]) / 3.0;
                        let cy_p = (fem.nodes[elem[0]][1] + fem.nodes[elem[1]][1] + fem.nodes[elem[2]][1]) / 3.0;
                        elem_pm_dirs[ei] =
                            Some(compute_pm_dir_2d(&pm.dir_mode, pm.dir, pm.pole_pairs, pm.origin, [cx_p, cy_p]));
                    }
                }
                fem.set_elem_pm_dirs(elem_pm_dirs)?;

                if dom_air_bc == "Kelvin far-field" {
                    let edges = outer_boundary_edges_2d(&fem.mesh);
                    fem.add_bc(Bc2D::KelvinRobin { edges, center: [0.0, 0.0], radius: None });
                } else {
                    let nodes = outer_boundary_nodes(&fem.mesh);
                    let nlen = nodes.len();
                    fem.add_bc(Bc2D::Dirichlet { nodes, values: vec![0.0; nlen] });
                }
                for w in windings.iter_mut() {
                    let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                    arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                    let w2 = Winding2D {
                        name: w.comp_name.clone(),
                        arms,
                        turns: w.turns,
                        solid: w.solid,
                        sigma: w.sigma,
                        r_dc: w.r_dc,
                        r_end: w.r_end,
                        l_end: w.l_end,
                        alpha_r: w.alpha_r,
                        t_ref: w.t_ref,
                        temp_c: w.temp_c,
                    };
                    w.winding_idx = fem.add_winding(w2);
                }
                fem.set_rt_newton_tol(rt_newton_tol);
                fem.prepare()?;
                DomainSolver::Planar { model: fem, last_sol: Fem2dSolution::default(), frames: Vec::new() }
            }
        } else {
            // 3D Domain: Scalar potential (Tier 2a) vs Edge elements H(curl) (Tier 2b)
            let use_edge = dom_solver_3d.starts_with("Edge");
            if !use_edge {
                let mut region_specs = Vec::with_capacity(materials.len());
                for (i, _mat) in materials.iter().enumerate() {
                    let mut spec = ScalarRegionSpec {
                        material_idx: i,
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).unwrap_or([0.0, 0.0, 1.0]),
                        use_total_potential: use_total_flags.get(i).copied().unwrap_or(false),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            spec.temp_c = m.temp_c;
                            spec.pm_dir = m.dir;
                            spec.use_total_potential = true;
                        }
                    }
                    region_specs.push(spec);
                }
                let has_iron_or_pm = region_specs.iter().any(|s| s.use_total_potential);
                let has_coils = !windings.is_empty();
                let formulation_3d = match (has_iron_or_pm, has_coils) {
                    (true, true) => ScalarFormulation::TwoPotential,
                    (false, true) => ScalarFormulation::ReducedPhiR,
                    _ => ScalarFormulation::TotalPhiM,
                };
                let dirichlet = if dom_air_bc.starts_with("Dirichlet") {
                    outer_boundary_nodes(&mesh).into_iter().map(|node| ScalarDirichletBc { node, value: 0.0 }).collect()
                } else {
                    vec![]
                };
                DomainSolver::Scalar3D {
                    mesh,
                    materials,
                    region_specs,
                    dirichlet,
                    formulation: formulation_3d,
                    static_cache: ScalarStaticCache::default(),
                    last_sol: ScalarResult {
                        phi: vec![],
                        interface_psi: vec![],
                        elem_h: vec![],
                        elem_b: vec![],
                        node_h: vec![],
                        node_b: vec![],
                        energy: 0.0,
                        coenergy: 0.0,
                        max_b: 0.0,
                        newton_iters: 0,
                        residual_norm: 0.0,
                        interface_loop_residual: 0.0,
                    },
                    frames: Vec::new(),
                }
            } else {
                if mesh.shape != ElemShape::Tet4 {
                    return Err(format!(
                        "{}: 3D H(curl) edge elements require Tet4 meshes (choose Tet4 in Element order)",
                        dom_comp.name
                    ));
                }
                let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh)?;
                let mut region_specs = Vec::with_capacity(materials.len());
                for (i, _) in materials.iter().enumerate() {
                    let mut spec = EdgeRegionSpec {
                        material_idx: i,
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).unwrap_or([0.0, 0.0, 1.0]),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            spec.temp_c = m.temp_c;
                            spec.pm_dir = m.dir;
                        }
                    }
                    region_specs.push(spec);
                }
                let gauge = match dom_gauge_3d.as_str() {
                    "Regularized" => EdgeGauge::Regularized { eps_rel: 1e-6 },
                    "Tree-cotree + reg" => EdgeGauge::TreeCotreePlusReg { eps_rel: 1e-8 },
                    _ => EdgeGauge::TreeCotree,
                };
                let ams_cg = matches!(gauge, EdgeGauge::Regularized { .. }) && dom_edge_linear_3d == "CG + AMS";
                let dirichlet_a = if dom_air_bc.starts_with("Dirichlet") {
                    edge_mesh
                        .boundary_edges
                        .iter()
                        .enumerate()
                        .filter_map(|(ei, &is_b)| is_b.then_some(EdgeDirichletBc { edge: ei, value: 0.0 }))
                        .collect()
                } else {
                    vec![]
                };
                for w in windings.iter_mut() {
                    if w.coil_shape != "Region / Mesh" && !w.coil_shape.is_empty() {
                        build_notes.push(format!(
                            "{}: winding '{}' has the analytic coil shape '{}', a Biot-Savart source of the scalar potential solver; \
                             the edge solver drives only Region / Mesh windings, so this winding carries no current",
                            dom_comp.name, w.comp_name, w.coil_shape
                        ));
                        continue;
                    }
                    let mut all_r = w.regions.clone();
                    all_r.extend_from_slice(&w.return_regions);
                    match build_solenoidal_coil_for_3d_region(
                        &mesh, &edge_mesh, &all_r, w.axis, w.center, w.turns, w.polarity,
                    ) {
                        Ok(js) => {
                            w.edge_f_unit = edge_unit_load_vector(&mesh, &edge_mesh, &js).ok();
                            w.edge_js_unit = Some(js);
                        }
                        Err(e) => build_notes.push(format!(
                            "{}: winding '{}' has no current density, its field is zero: {e}",
                            dom_comp.name, w.comp_name
                        )),
                    }
                }
                let transient = EdgeTransientSolver::new(edge_mesh.n_edges(), mesh.nodes.len());
                DomainSolver::Edge3D {
                    mesh,
                    edge_mesh,
                    materials,
                    region_specs,
                    gauge,
                    ams_cg,
                    dirichlet_a,
                    static_cache: EdgeStaticCache::default(),
                    transient,
                    last_b: vec![],
                    last_h: vec![],
                    last_je: vec![],
                    last_loss: vec![],
                    last_energy: 0.0,
                    last_coenergy: 0.0,
                    last_eddy_loss: 0.0,
                    last_max_b: 0.0,
                    frames: Vec::new(),
                }
            }
        };

        if matches!(solver, DomainSolver::Scalar3D { .. }) {
            for w in windings.iter().filter(|w| w.coil_shape == "Region / Mesh" || w.coil_shape.is_empty()) {
                build_notes.push(format!(
                    "{}: winding '{}' is a Region / Mesh winding, which needs the edge (vector potential) formulation in 3D; \
                     the scalar potential solver drives only Circular loop, Coaxial solenoid and Rect loop windings, so this winding carries no current",
                    dom_comp.name, w.comp_name
                ));
            }
        }

        let morph_caches = if motions.iter().any(|m| m.target_fe.is_some()) {
            let fe_moving_regs: HashSet<u32> = motions
                .iter()
                .filter(|m| m.target_fe.is_some())
                .flat_map(|m| m.region_ids.iter().copied())
                .collect();
            let edge_nodes = |edges: &[[u32; 3]]| -> Vec<usize> {
                let mut v = Vec::new();
                for e in edges {
                    v.push(e[0] as usize);
                    v.push(e[1] as usize);
                    if e[2] != u32::MAX {
                        v.push(e[2] as usize);
                    }
                }
                v
            };
            match &solver {
                DomainSolver::Planar { model, .. } => {
                    let extra: Vec<usize> = outer_boundary_nodes(&model.mesh).into_iter().map(|n| n as usize).collect();
                    vec![super::morph::MeshMorphCache::build_2d(
                        &model.nodes,
                        &model.mesh,
                        &model.elems,
                        model.is_tri6,
                        &region_kinds,
                        &fe_moving_regs,
                        &extra,
                    )]
                }
                DomainSolver::Axi { model, .. } => {
                    let mut extra: Vec<usize> =
                        outer_boundary_nodes(&model.mesh).into_iter().map(|n| n as usize).collect();
                    extra.extend(model.axis_nodes.iter().copied());
                    vec![super::morph::MeshMorphCache::build_2d(
                        &model.nodes,
                        &model.mesh,
                        &model.elems,
                        model.is_tri6,
                        &region_kinds,
                        &fe_moving_regs,
                        &extra,
                    )]
                }
                DomainSolver::PlanarSliding { model, .. } => {
                    let mut s_pin: Vec<usize> =
                        outer_boundary_nodes(&model.stator.mesh).into_iter().map(|n| n as usize).collect();
                    s_pin.extend(edge_nodes(&model.interface.stator_edges));
                    let mut r_pin: Vec<usize> =
                        outer_boundary_nodes(&model.rotor.mesh).into_iter().map(|n| n as usize).collect();
                    r_pin.extend(edge_nodes(&model.interface.rotor_edges));
                    vec![
                        super::morph::MeshMorphCache::build_2d(
                            &model.stator.nodes,
                            &model.stator.mesh,
                            &model.stator.elems,
                            model.stator.is_tri6,
                            &region_kinds,
                            &fe_moving_regs,
                            &s_pin,
                        ),
                        super::morph::MeshMorphCache::build_2d(
                            &model.rotor.nodes,
                            &model.rotor.mesh,
                            &model.rotor.elems,
                            model.rotor.is_tri6,
                            &region_kinds,
                            &fe_moving_regs,
                            &r_pin,
                        ),
                    ]
                }
                DomainSolver::PlanarMultiSliding { model, .. } => {
                    let mut caches = Vec::with_capacity(1 + model.movers.len());
                    let mut s_pin: Vec<usize> =
                        outer_boundary_nodes(&model.stator.mesh).into_iter().map(|n| n as usize).collect();
                    for iface in &model.interfaces {
                        s_pin.extend(edge_nodes(&iface.stator_edges));
                    }
                    caches.push(super::morph::MeshMorphCache::build_2d(
                        &model.stator.nodes,
                        &model.stator.mesh,
                        &model.stator.elems,
                        model.stator.is_tri6,
                        &region_kinds,
                        &fe_moving_regs,
                        &s_pin,
                    ));
                    for (k, mv) in model.movers.iter().enumerate() {
                        let mut m_pin: Vec<usize> =
                            outer_boundary_nodes(&mv.mesh).into_iter().map(|n| n as usize).collect();
                        if let Some(iface) = model.interfaces.get(k) {
                            m_pin.extend(edge_nodes(&iface.rotor_edges));
                        }
                        caches.push(super::morph::MeshMorphCache::build_2d(
                            &mv.nodes,
                            &mv.mesh,
                            &mv.elems,
                            mv.is_tri6,
                            &region_kinds,
                            &fe_moving_regs,
                            &m_pin,
                        ));
                    }
                    caches
                }
                DomainSolver::Scalar3D { mesh, .. } | DomainSolver::Edge3D { mesh, .. } => {
                    let extra: Vec<usize> = outer_boundary_nodes(mesh).into_iter().map(|n| n as usize).collect();
                    vec![super::morph::MeshMorphCache::build_3d(
                        mesh,
                        &region_kinds,
                        &fe_moving_regs,
                        &extra,
                    )]
                }
            }
        } else {
            Vec::new()
        };

        domains.push(FeDomain {
            comp_id: dom_comp.id,
            comp_name: dom_comp.name.clone(),
            kind: dom_comp.kind.clone(),
            formulation,
            harmonic_freq_hz,
            rt_newton_tol,
            region_names,
            region_kinds,
            region_id_by_name,
            solver,
            windings,
            magnets,
            motions,
            probes,
            heat_idx: dom_heat,
            last_core_loss_w: 0.0,
            last_inductance: vec![],
            out_base: dom_out_base,
            morph_caches,
            morph_clamped_noted: false,
            notes: build_notes,
            ams_fallback_noted: false,
        });
    }

    let pure = project.components.iter().all(|c| {
        is_magnetic(&c.kind)
            || crate::circuit::is_circuit(&c.kind)
            || crate::thermal_net::is_thermal(&c.kind)
            || crate::control::is_control(&c.kind)
    });

    cx.log.push(format!(
        "magnetics: {} 0D reluctance island(s), {} FE domain(s), {} output channel(s)",
        islands.len(),
        domains.len(),
        out.len()
    ));

    let mut rt = MagRuntime {
        islands,
        domains,
        heat_hooks,
        circuit_ports,
        out,
        pure,
        signal_channels,
        layout: build_mag_net_layout(project),
        last_t: 0.0,
    };

    // Solve initial t = 0 magnetostatic operating point using actual initial body/shaft poses
    // and circuit DC operating currents (ignoring `i_src` on electrically wired windings).
    if let Some(circ_rt) = circuit.as_ref() {
        rt.solve_static_with_circuit(&circ_rt.circuit, &mut cx.sim)?;
    } else {
        rt.sync_0d_motion(&mut cx.sim);
        rt.sync_fe_motion(&mut cx.sim)?;
        rt.solve_static(0.0)?;
        rt.push_forces_to_chrono(&mut cx.sim)?;
        rt.collect_channels();
    }

    Ok(Some(rt))
}

/// Component kinds the generated magnetic projects draw from.
#[cfg(test)]
pub(super) const TEST_KINDS: &[&str] = &[
    "mag_ground",
    "mag_mmf",
    "mag_reluctance",
    "mag_reluctance",
    "mag_core",
    "mag_pm",
    "mag_flux_probe",
    "mag_domain_2d",
    "mag_winding",
];

/// Random magnetic projects for the net tests: reluctance parts, FE domains and windings wired at random,
/// with duplicate, reversed and self connections, floating islands and several references.
#[cfg(test)]
pub(super) fn random_mag_project(seed: u64, kinds: &[&str]) -> Project {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = |n: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % n
    };
    let mut p = Project::default();
    let mut ends: Vec<(u32, String)> = vec![];
    for i in 0..2 + next(11) {
        let id = p.add(kinds[next(kinds.len())], [100.0 * i as f32, 0.0]);
        for pt in crate::library::interfaces_of(p.comp(id).unwrap()) {
            ends.push((id, pt.name.clone()));
        }
    }
    for _ in 0..next(20) {
        let a = ends[next(ends.len())].clone();
        // half of the wires join interfaces of the same name, so that nets of several components form
        let same: Vec<&(u32, String)> = ends.iter().filter(|e| e.1 == a.1).collect();
        let b = if next(2) == 0 { same[next(same.len())].clone() } else { ends[next(ends.len())].clone() };
        let con = crate::model::Connection {
            a: crate::model::InterfaceRef { comp: a.0, interface: a.1 },
            b: crate::model::InterfaceRef { comp: b.0, interface: b.1 },
            pts: vec![],
            ends: None,
            auto_sides: false,
            free_segs: vec![],
        };
        if next(4) == 0 {
            p.connections.push(con.clone());
        }
        p.connections.push(con);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    type Key = (u32, String);
    type Legacy = (HashMap<Key, usize>, Vec<Vec<Key>>, Vec<Vec<usize>>, Vec<(HashMap<usize, usize>, usize, bool)>);

    /// Former net, island and node construction of the build, verbatim apart from returning its results.
    fn legacy_build(project: &Project) -> Legacy {
        fn find_uf(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let mag_comps: Vec<&crate::model::Component> =
            project.components.iter().filter(|c| is_magnetic(&c.kind)).collect();
        let mut keys: Vec<(u32, String)> = Vec::new();
        for c in &mag_comps {
            for iface in library::interfaces_of(c) {
                if iface.domain == Domain::Magnetic {
                    keys.push((c.id, iface.name.clone()));
                }
            }
        }
        let key_idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        for con in &project.connections {
            if let (Some(&ia), Some(&ib)) = (
                key_idx.get(&(con.a.comp, con.a.interface.clone())),
                key_idx.get(&(con.b.comp, con.b.interface.clone())),
            ) {
                let ra = find_uf(&mut parent, ia);
                let rb = find_uf(&mut parent, ib);
                parent[ra] = rb;
            }
        }
        let mut net_root: HashMap<usize, usize> = HashMap::new();
        let mut net_of: HashMap<(u32, String), usize> = HashMap::new();
        let mut net_members: Vec<Vec<(u32, String)>> = Vec::new();
        for (i, k) in keys.iter().enumerate() {
            let r = find_uf(&mut parent, i);
            let nid = *net_root.entry(r).or_insert_with(|| {
                net_members.push(vec![]);
                net_members.len() - 1
            });
            net_members[nid].push(k.clone());
            net_of.insert(k.clone(), nid);
        }
        let tier0_comps: Vec<&crate::model::Component> = mag_comps
            .iter()
            .copied()
            .filter(|c| {
                matches!(
                    c.kind.as_str(),
                    "mag_ground" | "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe"
                )
            })
            .collect();
        let mut net_parent: Vec<usize> = (0..net_members.len()).collect();
        for c in &tier0_comps {
            if c.kind == "mag_ground" {
                continue;
            }
            if let (Some(&na), Some(&nb)) = (net_of.get(&(c.id, "a".into())), net_of.get(&(c.id, "b".into()))) {
                let ra = find_uf(&mut net_parent, na);
                let rb = find_uf(&mut net_parent, nb);
                net_parent[ra] = rb;
            }
        }
        let mut island_roots: HashMap<usize, usize> = HashMap::new();
        let mut island_nets: Vec<Vec<usize>> = Vec::new();
        for (nid, members) in net_members.iter().enumerate() {
            let is_tier0 = members.iter().any(|(cid, _)| tier0_comps.iter().any(|c| c.id == *cid));
            if !is_tier0 {
                continue;
            }
            let r = find_uf(&mut net_parent, nid);
            let ii = *island_roots.entry(r).or_insert_with(|| {
                island_nets.push(vec![]);
                island_nets.len() - 1
            });
            island_nets[ii].push(nid);
        }
        let mut nodes = vec![];
        for nets_in_isl in &island_nets {
            let mut ground_nets = HashSet::new();
            for &nid in nets_in_isl {
                for (cid, _) in &net_members[nid] {
                    if let Some(c) = tier0_comps.iter().copied().find(|x| x.id == *cid)
                        && c.kind == "mag_ground"
                    {
                        ground_nets.insert(nid);
                    }
                }
            }
            let mut node_map: HashMap<usize, usize> = HashMap::new();
            for &gn in &ground_nets {
                node_map.insert(gn, 0);
            }
            let mut next_node = 1usize;
            for &nid in nets_in_isl {
                node_map.entry(nid).or_insert_with(|| {
                    let id = next_node;
                    next_node += 1;
                    id
                });
            }
            nodes.push((node_map, next_node, ground_nets.is_empty()));
        }
        (net_of, net_members, island_nets, nodes)
    }

    #[test]
    fn magnetic_nets_islands_and_nodes_match_the_former_builder_on_generated_graphs() {
        let (mut floating, mut grounded, mut multi) = (0, 0, 0);
        for seed in 0..400u64 {
            let p = random_mag_project(seed, TEST_KINDS);
            let (net_of, net_members, island_nets, nodes) = legacy_build(&p);
            let nets = magnetic_nets(&p);
            assert_eq!(nets.net_of, net_of, "seed {seed}");
            assert_eq!(nets.members, net_members, "seed {seed}");
            let tier0: Vec<&crate::model::Component> =
                p.components.iter().filter(|c| is_reluctance_kind(&c.kind)).collect();
            let islands = reluctance_islands(&nets, &tier0);
            assert_eq!(islands, island_nets, "seed {seed}");
            for (nets_in_isl, (node_map, next_node, no_ground)) in islands.iter().zip(&nodes) {
                let ground: HashSet<usize> = nets_in_isl
                    .iter()
                    .copied()
                    .filter(|&n| {
                        nets.members[n].iter().any(|m| p.comp(m.0).is_some_and(|c| c.kind == "mag_ground"))
                    })
                    .collect();
                assert_eq!(ground.is_empty(), *no_ground, "seed {seed}");
                let (nm, nn) = island_nodes(nets_in_isl, &ground);
                assert_eq!(&nm, node_map, "seed {seed}");
                assert_eq!(nn, *next_node, "seed {seed}");
                if *no_ground {
                    floating += 1;
                } else {
                    grounded += 1;
                }
            }
            if islands.len() > 1 {
                multi += 1;
            }
        }
        assert!(floating > 5 && grounded > 5 && multi > 5, "{floating} {grounded} {multi}");
    }
}
