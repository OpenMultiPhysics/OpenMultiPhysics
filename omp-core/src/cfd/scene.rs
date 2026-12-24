//! Geometry of the CFD components for the 3D views, built from the model alone (no helper process): the 3D model
//! preview while editing draws it at the initial poses, the 3D animation of the results (`app/cfd3d.rs`) uses the same
//! colors and line sets for the box outline and the actuator disks, so that preview and animation look alike.

use super::defs::{
    BCS, BODY_SOURCES, FSI_MODES, INLET_MODES, LIQUID, LIQUID_SOURCES, PARTICLE_MODES, PARTICLES, ROTOR_MODELS,
};
use super::geom::{self, Tri, V3, add, cross, norm, qaxis, qmul, qrot, scale, sub, unit};
use super::link::{InletOpening, asset_to_cfd_geom, domain_bounds, inlet_spec, seed_particle_positions};
use super::viz::{ObjKind, weld};
use crate::assemble::{P, TriSurf};
use crate::model::Project;
use std::sync::Arc;

/// Meshes above this triangle count are drawn as their bounding box.
pub const MAX_DRAWN_TRIS: usize = 40_000;

type Rgba = [u8; 4];

/// Outline color of a domain box.
pub fn box_rgba(dark: bool) -> Rgba {
    if dark { [140, 200, 255, 150] } else { [30, 90, 170, 150] }
}

/// Fill color of the shape of an object kind.
pub fn obj_rgb(kind: ObjKind) -> [u8; 3] {
    match kind {
        ObjKind::Disk | ObjKind::Rotor => [205, 170, 95],
        ObjKind::Body => [150, 156, 168],
    }
}

/// Color of the rim (`blade` false) and of the blade lines of a legacy wireframe actuator disk.
pub fn disk_rgba(blade: bool) -> Rgba {
    if blade { [205, 170, 95, 255] } else { [205, 170, 95, 200] }
}

/// Subtle swept-disk rim color for an actuator-disk rotor rendered with solid 3D blades.
pub fn disk_rim_rgba(dark: bool) -> Rgba {
    if dark { [215, 180, 105, 130] } else { [165, 125, 45, 145] }
}

/// Closed cylinder about z (fallback hub of a legacy actuator-disk result without a stored blade mesh).
pub fn hub_surf(r: f64, l: f64) -> TriSurf {
    weld(&geom::cylinder_mesh(r, l, 32))
}

/// The 12 edges of the box with lower corner `lo` and size `s`.
pub fn box_edges(lo: V3, s: V3) -> [(V3, V3); 12] {
    let c = |i: usize| {
        [
            lo[0] + if i & 1 != 0 { s[0] } else { 0.0 },
            lo[1] + if i & 2 != 0 { s[1] } else { 0.0 },
            lo[2] + if i & 4 != 0 { s[2] } else { 0.0 },
        ]
    };
    [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        .map(|(i, j)| (c(i), c(j)))
}

/// Circular swept-disk rim segments of tip radius `radius` at center `c` and orientation `q` (in the local x–y plane).
pub fn disk_rim(c: V3, q: [f64; 4], radius: f64) -> Vec<(V3, V3)> {
    let rim = |th: f64| add(c, qrot(q, [radius * th.cos(), radius * th.sin(), 0.0]));
    let n = 48;
    (0..n)
        .map(|k| {
            let a0 = std::f64::consts::TAU * k as f64 / n as f64;
            let a1 = std::f64::consts::TAU * (k + 1) as f64 / n as f64;
            (rim(a0), rim(a1))
        })
        .collect()
}

/// Rim segments (`false`) and blade lines (`true`) of a legacy wireframe actuator disk of tip radius `radius`,
/// hub radius `hub` and `blades` blades at center `c` and orientation `q` (the disk lies in the local x–y plane).
pub fn disk_lines(c: V3, q: [f64; 4], radius: f64, hub: f64, blades: usize) -> Vec<(V3, V3, bool)> {
    let pt = |th: f64, r: f64| add(c, qrot(q, [r * th.cos(), r * th.sin(), 0.0]));
    let mut out: Vec<(V3, V3, bool)> = disk_rim(c, q, radius).into_iter().map(|(a, b)| (a, b, false)).collect();
    let nb = blades.max(1);
    for b in 0..nb {
        let th = std::f64::consts::TAU * b as f64 / nb as f64;
        out.push((pt(th, hub), pt(th, radius), true));
    }
    out
}

/// A body, rotor or probe of a domain at its pose.
pub struct SceneBody {
    pub comp: u32,
    pub name: String,
    pub kind: ObjKind,
    /// surface in object-local coordinates (None for a probe)
    pub surf: Option<Arc<TriSurf>>,
    /// distance of the farthest vertex from the local origin [m]
    pub reach: f64,
    /// position and orientation (w, x, y, z)
    pub pose: [f64; 7],
    pub probe: bool,
}

/// Everything the preview draws for the CFD components.
#[derive(Default)]
pub struct Scene {
    pub bodies: Vec<SceneBody>,
    /// box outlines and flow arrows, drawn in [`box_rgba`] (world coordinates)
    pub edges: Vec<(V3, V3)>,
    /// inlet openings and actuator disks with their colors
    pub lines: Vec<(V3, V3, Rgba)>,
    /// lightly shaded wall faces: vertices, triangles, per-vertex colors
    pub faces: Vec<(Vec<V3>, Vec<[u32; 3]>, Vec<Rgba>)>,
    /// extent of all boxes
    pub bounds: Option<(V3, V3)>,
}

fn connected(project: &Project, comp: u32, interface: &str) -> Vec<u32> {
    project
        .connections
        .iter()
        .filter_map(|c| {
            if c.a.comp == comp && c.a.interface == interface {
                Some(c.b.comp)
            } else if c.b.comp == comp && c.b.interface == interface {
                Some(c.a.comp)
            } else {
                None
            }
        })
        .collect()
}

/// All other component ids sharing the same `(comp, interface)` connection group as `(comp, interface)`.
fn mech_group_ids(project: &Project, comp: u32, interface: &str) -> Vec<u32> {
    use std::collections::{HashSet, VecDeque};
    let mut visited: HashSet<(u32, String)> = HashSet::new();
    let mut queue: VecDeque<(u32, String)> = VecDeque::new();
    let start = (comp, interface.to_string());
    visited.insert(start.clone());
    queue.push_back(start);
    let mut seen: HashSet<u32> = HashSet::new();
    seen.insert(comp);
    let mut out = Vec::new();
    while let Some((cur_c, cur_i)) = queue.pop_front() {
        for c in &project.connections {
            let next = if c.a.comp == cur_c && c.a.interface == cur_i {
                Some((c.b.comp, c.b.interface.clone()))
            } else if c.b.comp == cur_c && c.b.interface == cur_i {
                Some((c.a.comp, c.a.interface.clone()))
            } else {
                None
            };
            if let Some((nc, ni)) = next {
                if visited.insert((nc, ni.clone())) {
                    queue.push_back((nc, ni));
                }
                if seen.insert(nc) {
                    out.push(nc);
                }
            }
        }
    }
    out
}

/// Pose of the primary rigid body in `(comp, interface)`'s mechanical group, matching `assemble.rs`
/// (first rigid body owner in `project.components` order).
fn primary_body_pose(
    project: &Project,
    comp: u32,
    interface: &str,
    body_pose: &dyn Fn(u32) -> Option<(V3, [f64; 4])>,
) -> Option<(V3, [f64; 4])> {
    let group = mech_group_ids(project, comp, interface);
    project.components.iter().filter(|c| group.contains(&c.id)).find_map(|c| body_pose(c.id))
}

fn yaw(q: [f64; 4]) -> f64 {
    (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
}

fn reach_of(s: &TriSurf) -> f64 {
    s.verts.iter().map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) as f64).sqrt()).fold(0.0, f64::max)
}

/// Mesh drawn for `m`: the bounding box when it has too many triangles.
fn drawn(m: Vec<Tri>) -> Vec<Tri> {
    if m.len() <= MAX_DRAWN_TRIS {
        return m;
    }
    let (a, b) = geom::bounds(&m);
    let c = scale(add(a, b), 0.5);
    geom::box_mesh(sub(b, a)).into_iter().map(|t| t.map(|p| add(p, c))).collect()
}

/// Builds the scene of the CFD domains of `project` (case `case`) at their initial poses. `body_pose` gives the pose
/// (position, orientation) of the rigid Chrono body drawn for a component id, None for a component that is not one
/// (an FE part: its own surface is drawn, so a CFD body wired to it is not drawn again).
pub fn scene(project: &Project, case: usize, body_pose: &dyn Fn(u32) -> Option<(V3, [f64; 4])>) -> Scene {
    let mut out = Scene::default();
    for d in project.components.iter().filter(|c| c.kind == "cfd_domain") {
        let _ = domain(project, case, d, body_pose, &mut out);
    }
    for c in project.components.iter().filter(|c| c.kind == "gas_rocket_nozzle") {
        let _ = nozzle(project, case, c, body_pose, &mut out);
    }
    out
}

/// A 2D axisymmetric or 3D finite-volume rocket nozzle at its initial placement: the wall as a translucent surface of
/// revolution with its meridional outline, and the outline of the external region when the domain has one. The nozzle
/// axis on the mount body is −`dir`, the azimuth is measured from `side`, the throat center sits at `pos` (body frame);
/// without a mount body the model frame is used. Quasi-1D nozzles have no placement and are not drawn.
fn nozzle(
    project: &Project,
    case: usize,
    c: &crate::model::Component,
    body_pose: &dyn Fn(u32) -> Option<(V3, [f64; 4])>,
    out: &mut Scene,
) -> Result<(), String> {
    use crate::gas::nozzle::{DOMAIN_EXT, MODEL_Q1D, contour_of};
    let p = P { comp: c, project, case };
    if p.choice("model") == MODEL_Q1D {
        return Ok(());
    }
    let wall = contour_of(&p)?;
    let (dir, pos, side) = (p.vec3("dir")?, p.vec3("pos")?, p.vec3("side")?);
    let e1 = scale(unit(dir), -1.0);
    let mut e2 = sub(side, scale(e1, super::geom::dot(side, e1)));
    if norm(e2) < 1e-9 {
        e2 = if e1[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        e2 = sub(e2, scale(e1, super::geom::dot(e2, e1)));
    }
    let e2 = unit(e2);
    let e3 = cross(e1, e2);
    let (bp, bq) = primary_body_pose(project, c.id, "mount", body_pose).unwrap_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]));
    let (xt, _) = wall.throat();
    // contour point (x, r) at azimuth th → world
    let place = |x: f64, r: f64, th: f64| -> V3 {
        let b = add(pos, add(scale(e1, x - xt), add(scale(e2, r * th.cos()), scale(e3, r * th.sin()))));
        add(bp, qrot(bq, b))
    };
    // stations: at most ~120 along the contour
    let n = wall.x.len();
    let step = n.div_ceil(120).max(1);
    let mut idx: Vec<usize> = (0..n).step_by(step).collect();
    if *idx.last().unwrap() != n - 1 {
        idx.push(n - 1);
    }
    let naz = 48usize;
    let (mut v, mut t, mut col) = (vec![], vec![], vec![]);
    for &i in &idx {
        for a in 0..naz {
            v.push(place(wall.x[i], wall.r[i], std::f64::consts::TAU * a as f64 / naz as f64));
            col.push([170, 175, 185, 60]);
        }
    }
    for k in 0..idx.len() - 1 {
        for a in 0..naz {
            let (a0, a1) = (a as u32, ((a + 1) % naz) as u32);
            let (r0, r1) = ((k * naz) as u32, ((k + 1) * naz) as u32);
            t.push([r0 + a0, r1 + a0, r1 + a1]);
            t.push([r0 + a0, r1 + a1, r0 + a1]);
        }
    }
    let mut pts = v.clone();
    out.faces.push((v, t, col));
    // meridional outline (azimuth 0 and π) and rings at the inlet, throat and exit
    let line = [215, 220, 230, 255];
    for th in [0.0, std::f64::consts::PI] {
        for w in idx.windows(2) {
            out.lines.push((place(wall.x[w[0]], wall.r[w[0]], th), place(wall.x[w[1]], wall.r[w[1]], th), line));
        }
    }
    let ring = |x: f64, r: f64, out: &mut Scene| {
        for a in 0..48 {
            let (t0, t1) = (std::f64::consts::TAU * a as f64 / 48.0, std::f64::consts::TAU * (a + 1) as f64 / 48.0);
            out.lines.push((place(x, r, t0), place(x, r, t1), line));
        }
    };
    let (xe, re) = (wall.x[n - 1], wall.r[n - 1]);
    ring(wall.x[0], wall.r[0], out);
    ring(xt, wall.throat().1, out);
    ring(xe, re, out);
    if p.choice("domain") == DOMAIN_EXT {
        let (len, rad) = (p.num("ext_len")?.max(0.5) * re, p.num("ext_rad")?.max(1.1) * re);
        let ext = [120, 170, 230, 170];
        for th in [0.0, std::f64::consts::PI] {
            let corners = [(xe, rad), (xe + len, rad), (xe + len, 0.0)];
            let mut prev = (xe, re);
            for (x, r) in corners {
                out.lines.push((place(prev.0, prev.1, th), place(x, r, th), ext));
                prev = (x, r);
            }
        }
        for x in [xe, xe + len] {
            for a in 0..48 {
                let (t0, t1) = (std::f64::consts::TAU * a as f64 / 48.0, std::f64::consts::TAU * (a + 1) as f64 / 48.0);
                out.lines.push((place(x, rad, t0), place(x, rad, t1), ext));
            }
        }
        pts.push(place(xe + len, rad, 0.0));
        pts.push(place(xe + len, rad, std::f64::consts::PI));
        pts.push(place(xe + len, 0.0, 0.0));
    }
    let (blo, bhi) = out.bounds.unwrap_or(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]));
    let (mut lo, mut hi) = (blo, bhi);
    for q in &pts {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    out.bounds = Some((lo, hi));
    Ok(())
}

fn domain(
    project: &Project,
    case: usize,
    d: &crate::model::Component,
    body_pose: &dyn Fn(u32) -> Option<(V3, [f64; 4])>,
    out: &mut Scene,
) -> Result<(), String> {
    let dp = P { comp: d, project, case };
    let dim3 = super::defs::is_dim3(&dp.choice("dim"));
    let (mut center, size) = domain_bounds(project, case, d, dim3)?;
    if size[0] <= 0.0 || size[1] <= 0.0 || (dim3 && size[2] <= 0.0) {
        return Ok(());
    }
    let cells = dp.int("cells")?.max(8) as f64;
    let longest = if dim3 { size[0].max(size[1]).max(size[2]) } else { size[0].max(size[1]) };
    let dx = longest / cells;
    let n = [
        (size[0] / dx).round().max(4.0),
        (size[1] / dx).round().max(4.0),
        if dim3 { (size[2] / dx).round().max(4.0) } else { 1.0 },
    ];
    let bsize = [n[0] * dx, n[1] * dx, n[2] * dx];
    if let Some((p, _)) = primary_body_pose(project, d.id, "follow", body_pose) {
        center = add(p, center);
    }
    let lo = sub(center, scale(bsize, 0.5));
    let hi = add(lo, bsize);
    // outline and bounds
    let (blo, bhi) = out.bounds.unwrap_or(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]));
    out.bounds = Some((std::array::from_fn(|k| blo[k].min(lo[k])), std::array::from_fn(|k| bhi[k].max(hi[k]))));
    for (a, b) in box_edges(lo, bsize) {
        out.edges.push((a, b));
    }
    // wall faces, lightly shaded
    let bcs = [dp.choice("bc_x"), dp.choice("bc_y"), if dim3 { dp.choice("bc_z") } else { String::new() }];
    for k in 0..(if dim3 { 3 } else { 2 }) {
        if bcs[k] != BCS[2] && bcs[k] != BCS[4] {
            continue;
        }
        // no-slip walls are grey-blue, free-slip (symmetry) faces a lighter green-grey
        let tint = if bcs[k] == BCS[2] { [120, 130, 145, 38] } else { [120, 145, 130, 26] };
        let (b0, b1) = ((k + 1) % 3, (k + 2) % 3);
        for at in [lo[k], hi[k]] {
            let mut v = vec![];
            for (i, j) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                let mut p = [0.0; 3];
                p[k] = at;
                p[b0] = lo[b0] + i * bsize[b0];
                p[b1] = lo[b1] + j * bsize[b1];
                v.push(p);
            }
            out.faces.push((v, vec![[0, 1, 2], [0, 2, 3]], vec![tint; 4]));
        }
    }
    // flow direction: an arrow at the upstream side of the box
    let mut dir = dp.vec3("dir")?;
    if !dim3 {
        dir[2] = 0.0;
    }
    if norm(dir) > 1e-9 {
        let dir = unit(dir);
        let ext = (0..3).map(|k| dir[k].abs() * bsize[k]).sum::<f64>();
        let len = 0.18 * ext;
        let tail = sub(center, scale(dir, 0.45 * ext));
        let head = add(tail, scale(dir, len));
        let helper = if dir[2].abs() < 0.9 && dim3 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
        let side = unit(cross(dir, helper));
        out.edges.push((tail, head));
        for s in [-1.0, 1.0] {
            out.edges.push((head, add(sub(head, scale(dir, 0.3 * len)), scale(side, s * 0.15 * len))));
        }
    }
    // objects
    let members: Vec<&crate::model::Component> = project
        .components
        .iter()
        .filter(|c| {
            super::is_cfd(&c.kind) && c.kind != "cfd_domain" && connected(project, c.id, "domain").contains(&d.id)
        })
        .collect();
    for m in members {
        let mp = P { comp: m, project, case };
        match m.kind.as_str() {
            "cfd_probe" => {
                if let Ok(pos) = mp.vec3("pos") {
                    out.bodies.push(SceneBody {
                        comp: m.id,
                        name: m.name.clone(),
                        kind: ObjKind::Body,
                        surf: None,
                        reach: 0.0,
                        pose: [pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0],
                        probe: true,
                    });
                    // FW-H surface: three great circles of the sphere
                    if dim3 && mp.choice("mode") == super::defs::PROBE_MODES[1] {
                        let r = mp.num("fwh_radius").unwrap_or(0.0);
                        if r > 0.0 {
                            let col = [250, 200, 70, 200];
                            let k = 48;
                            for ax in 0..3 {
                                let pt = |i: usize| {
                                    let a = 2.0 * std::f64::consts::PI * i as f64 / k as f64;
                                    let mut q = pos;
                                    q[(ax + 1) % 3] += r * a.cos();
                                    q[(ax + 2) % 3] += r * a.sin();
                                    q
                                };
                                for i in 0..k {
                                    out.lines.push((pt(i), pt(i + 1), col));
                                }
                            }
                        }
                    }
                }
            }
            super::defs::INLET => {
                let Ok(spec) = inlet_spec(project, case, d, m, lo, bsize, dim3) else { continue };
                let a = spec.fi / 2;
                if !dim3 && a == 2 {
                    continue;
                }
                let (b0, b1) = match a {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                let face_coord = if spec.fi % 2 == 1 { hi[a] } else { lo[a] };
                let z_mid = if dim3 { 0.0 } else { center[2] };
                let col = if mp.choice("mode") == INLET_MODES[1] { [65, 195, 250, 235] } else { [235, 140, 60, 230] };
                let to_3d = |u: f64, v: f64| {
                    let mut p = [0.0; 3];
                    p[a] = face_coord;
                    p[b0] = u;
                    p[b1] = if dim3 { v } else { z_mid };
                    p
                };
                match &spec.opening {
                    InletOpening::Circle { u, v, r } => {
                        if dim3 {
                            for k in 0..32 {
                                let (t0, t1) = (
                                    std::f64::consts::TAU * k as f64 / 32.0,
                                    std::f64::consts::TAU * (k + 1) as f64 / 32.0,
                                );
                                out.lines.push((
                                    to_3d(u + r * t0.cos(), v + r * t0.sin()),
                                    to_3d(u + r * t1.cos(), v + r * t1.sin()),
                                    col,
                                ));
                            }
                        } else {
                            out.lines.push((to_3d(u - r, 0.0), to_3d(u + r, 0.0), col));
                        }
                    }
                    InletOpening::Rect { u, v, hw, hh } => {
                        if dim3 {
                            let q = [
                                to_3d(u - hw, v - hh),
                                to_3d(u + hw, v - hh),
                                to_3d(u + hw, v + hh),
                                to_3d(u - hw, v + hh),
                            ];
                            for k in 0..4 {
                                out.lines.push((q[k], q[(k + 1) % 4], col));
                            }
                        } else {
                            out.lines.push((to_3d(u - hw, 0.0), to_3d(u + hw, 0.0), col));
                        }
                    }
                    InletOpening::Polys { rings } => {
                        for ring in rings {
                            if dim3 {
                                for k in 0..ring.len() {
                                    let p0 = ring[k];
                                    let p1 = ring[(k + 1) % ring.len()];
                                    out.lines.push((to_3d(p0[0], p0[1]), to_3d(p1[0], p1[1]), col));
                                }
                            } else {
                                let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
                                for p in ring {
                                    u0 = u0.min(p[0]);
                                    u1 = u1.max(p[0]);
                                }
                                if u0.is_finite() {
                                    out.lines.push((to_3d(u0, 0.0), to_3d(u1, 0.0), col));
                                }
                            }
                        }
                    }
                    InletOpening::Box3D { lo: blo, hi: bhi } => {
                        if dim3 {
                            let q = [
                                to_3d(blo[b0], blo[b1]),
                                to_3d(bhi[b0], blo[b1]),
                                to_3d(bhi[b0], bhi[b1]),
                                to_3d(blo[b0], bhi[b1]),
                            ];
                            for k in 0..4 {
                                out.lines.push((q[k], q[(k + 1) % 4], col));
                            }
                        } else {
                            out.lines.push((to_3d(blo[b0], 0.0), to_3d(bhi[b0], 0.0), col));
                        }
                    }
                    InletOpening::AllFace | InletOpening::Selectors { .. } => {
                        if dim3 {
                            let q = [
                                to_3d(lo[b0], lo[b1]),
                                to_3d(hi[b0], lo[b1]),
                                to_3d(hi[b0], hi[b1]),
                                to_3d(lo[b0], hi[b1]),
                            ];
                            for k in 0..4 {
                                out.lines.push((q[k], q[(k + 1) % 4], col));
                            }
                        } else {
                            out.lines.push((to_3d(lo[b0], 0.0), to_3d(hi[b0], 0.0), col));
                        }
                    }
                }
            }
            "cfd_body" | "cfd_rotor" => {
                let rotor = m.kind == "cfd_rotor";
                let iface = if rotor { "mount" } else { "body" };
                let group = mech_group_ids(project, m.id, iface);
                let body = project.components.iter().filter(|c| group.contains(&c.id)).find_map(|c| body_pose(c.id));
                // an FE part wired to the body interface: its own surface is drawn
                let flex = body.is_none()
                    && group.iter().any(|id| {
                        project
                            .comp(*id)
                            .is_some_and(|c| matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid"))
                    });
                let (bp, bq) = body.unwrap_or(([0.0; 3], [1.0, 0.0, 0.0, 0.0]));
                let off = if rotor { mp.vec3("pos").unwrap_or([0.0; 3]) } else { [0.0; 3] };
                let (surf, kind, q_off, reach_r) = if rotor {
                    if !dim3 {
                        continue;
                    }
                    let (Ok(dia), Ok(hubd), Ok(blades), Ok(axis)) =
                        (mp.num("diameter"), mp.num("hub"), mp.int("blades"), mp.vec3("axis"))
                    else {
                        continue;
                    };
                    if dia <= 0.0 {
                        continue;
                    }
                    let blades = blades.clamp(1, 12) as usize;
                    let own_model = mp.choice("model");
                    let fsi_mode = dp.choice("fsi");
                    let eff_model = if fsi_mode == FSI_MODES[2] {
                        ROTOR_MODELS[2]
                    } else if fsi_mode == FSI_MODES[1] && own_model == ROTOR_MODELS[2] {
                        ROTOR_MODELS[0]
                    } else {
                        own_model.as_str()
                    };
                    let kind = if eff_model == ROTOR_MODELS[0] { ObjKind::Disk } else { ObjKind::Rotor };
                    let q_off = geom::q_from_z(axis);
                    let m3 = if let Some(gr) = &m.geom
                        && let Some(asset) = project.geometry(gr.asset_id)
                        && let Ok((m3, _, _)) = asset_to_cfd_geom(project, case, asset, true, None)
                        && !m3.is_empty()
                    {
                        m3
                    } else {
                        let (Ok(cr), Ok(ct), Ok(pitch), Ok(tc)) =
                            (mp.num("chord_root"), mp.num("chord_tip"), mp.num("pitch"), mp.num("tc"))
                        else {
                            continue;
                        };
                        let ccw = mp.choice("sense") == super::defs::SENSES[0];
                        geom::propeller(blades, dia, hubd, cr, ct, pitch, tc.clamp(0.04, 0.3), ccw, 0.0)
                    };
                    (Some(weld(&drawn(m3))), kind, q_off, 0.5 * dia)
                } else if mp.choice("source") == BODY_SOURCES[2] {
                    let (Ok(c), Ok(sz)) = (mp.vec3("porous_center"), mp.vec3("porous_size")) else { continue };
                    if sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0) {
                        continue;
                    }
                    let c = if dim3 { c } else { [c[0], c[1], lo[2] + 0.5 * dx] };
                    let sz = if dim3 { sz } else { [sz[0], sz[1], 0.08 * size[0].min(size[1])] };
                    let m3: Vec<Tri> = geom::box_mesh(sz).into_iter().map(|t| t.map(|p| add(p, c))).collect();
                    let (blo, bhi) = geom::bounds(&m3);
                    for (a, b) in box_edges(blo, sub(bhi, blo)) {
                        out.lines.push((a, b, [185, 145, 240, 210]));
                    }
                    if let Ok(dp0) = mp.num("fan_dp0")
                        && dp0.abs() > 1e-12
                        && let Ok(fdir) = mp.vec3("fan_dir")
                    {
                        let mut d3 = if dim3 { fdir } else { [fdir[0], fdir[1], 0.0] };
                        if norm(d3) > 1e-9 {
                            d3 = scale(unit(d3), if dp0 >= 0.0 { 1.0 } else { -1.0 });
                            let span_l =
                                0.35 * sz[0].min(sz[1]).min(if dim3 { sz[2] } else { sz[0] }).max(0.05 * longest);
                            out.lines.push((sub(c, scale(d3, span_l)), add(c, scale(d3, span_l)), [235, 185, 90, 240]));
                        }
                    }
                    let surf = weld(&drawn(m3));
                    let verts: Vec<V3> = surf.verts.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
                    let cols = vec![[175, 130, 235, 60]; verts.len()];
                    out.faces.push((verts, surf.tris, cols));
                    continue;
                } else {
                    let use_own_geom = mp.choice("source") == BODY_SOURCES[1]
                        || (!m.params.contains_key("source") && m.geom.is_some());
                    if !use_own_geom || flex {
                        continue;
                    }
                    let Some(gr) = &m.geom else { continue };
                    let Some(asset) = project.geometry(gr.asset_id) else { continue };
                    let Ok((m3, poly, _)) = asset_to_cfd_geom(project, case, asset, dim3, None) else { continue };
                    let m3 = if dim3 {
                        m3
                    } else if poly.len() >= 3 {
                        geom::extrude(&poly, 0.08 * size[0].min(size[1]))
                    } else {
                        vec![]
                    };
                    if m3.is_empty() {
                        continue;
                    }
                    (Some(weld(&drawn(m3))), ObjKind::Body, [1.0, 0.0, 0.0, 0.0], 0.0)
                };
                let c = add(bp, qrot(bq, off));
                let q = qmul(bq, q_off);
                // a 2D lattice sees the object in the plane, turned about z only
                let (c, q) =
                    if dim3 { (c, q) } else { ([c[0], c[1], lo[2] + 0.5 * dx], qaxis([0.0, 0.0, 1.0], yaw(q))) };
                let surf = surf.map(Arc::new);
                let reach = surf.as_ref().map(|s| reach_of(s)).unwrap_or(0.0).max(reach_r);
                out.bodies.push(SceneBody {
                    comp: m.id,
                    name: m.name.clone(),
                    kind,
                    surf,
                    reach,
                    pose: [c[0], c[1], c[2], q[0], q[1], q[2], q[3]],
                    probe: false,
                });
                if kind == ObjKind::Disk {
                    let rim_c = [195, 158, 80, 135];
                    for (a, b) in disk_rim(c, q, reach_r) {
                        out.lines.push((a, b, rim_c));
                    }
                }
            }
            k if k == LIQUID => {
                let src = mp.choice("source");
                let m3: Vec<Tri> = if src == LIQUID_SOURCES[0] {
                    let (Ok(c), Ok(sz)) = (mp.vec3("center"), mp.vec3("size")) else { continue };
                    if sz[0] <= 0.0 || sz[1] <= 0.0 || (dim3 && sz[2] <= 0.0) {
                        continue;
                    }
                    let c = if dim3 { c } else { [c[0], c[1], lo[2] + 0.5 * dx] };
                    let sz = if dim3 { sz } else { [sz[0], sz[1], 0.08 * size[0].min(size[1])] };
                    geom::box_mesh(sz).into_iter().map(|t| t.map(|p| add(p, c))).collect()
                } else if src == LIQUID_SOURCES[1] {
                    let (Ok(c), Ok(rad)) = (mp.vec3("center"), mp.num("radius")) else { continue };
                    if rad <= 0.0 {
                        continue;
                    }
                    if dim3 {
                        geom::sphere_mesh(rad, 16).into_iter().map(|t| t.map(|p| add(p, c))).collect()
                    } else {
                        let poly: Vec<[f64; 2]> =
                            geom::circle(rad, 32).into_iter().map(|p| [c[0] + p[0], c[1] + p[1]]).collect();
                        let cz = lo[2] + 0.5 * dx;
                        geom::extrude(&poly, 0.08 * size[0].min(size[1]))
                            .into_iter()
                            .map(|t| t.map(|p| [p[0], p[1], p[2] + cz]))
                            .collect()
                    }
                } else {
                    let Some(gr) = &m.geom else { continue };
                    let Some(asset) = project.geometry(gr.asset_id) else { continue };
                    let Ok((m3, poly, _)) = asset_to_cfd_geom(project, case, asset, dim3, None) else { continue };
                    if dim3 {
                        m3
                    } else if poly.len() >= 3 {
                        let cz = lo[2] + 0.5 * dx;
                        geom::extrude(&poly, 0.08 * size[0].min(size[1]))
                            .into_iter()
                            .map(|t| t.map(|p| [p[0], p[1], p[2] + cz]))
                            .collect()
                    } else {
                        vec![]
                    }
                };
                if m3.is_empty() {
                    continue;
                }
                if src == LIQUID_SOURCES[0] {
                    let (blo, bhi) = geom::bounds(&m3);
                    for (a, b) in box_edges(blo, sub(bhi, blo)) {
                        out.lines.push((a, b, [70, 165, 250, 185]));
                    }
                }
                let surf = weld(&drawn(m3));
                let verts: Vec<V3> = surf.verts.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
                let cols = vec![[55, 145, 235, 72]; verts.len()];
                out.faces.push((verts, surf.tris, cols));
            }
            k if k == PARTICLES => {
                let Ok(pts) = seed_particle_positions(project, case, m, dim3, lo[2] + 0.5 * dx, Some(400)) else {
                    continue;
                };
                let coupled = mp.choice("mode") == PARTICLE_MODES[1];
                let col = if coupled { [245, 195, 65, 225] } else { [105, 225, 175, 225] };
                let r = 0.008 * longest;
                for p in pts {
                    out.lines.push(([p[0] - r, p[1], p[2]], [p[0] + r, p[1], p[2]], col));
                    out.lines.push(([p[0], p[1] - r, p[2]], [p[0], p[1] + r, p[2]], col));
                    if dim3 {
                        out.lines.push(([p[0], p[1], p[2] - r], [p[0], p[1], p[2] + r], col));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}
