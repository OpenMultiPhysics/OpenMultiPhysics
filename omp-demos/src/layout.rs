//! Tidy model-map layout of the example models: components are placed where they are in the
//! model's initial 3D state (a front view: gravity points down the map, the main horizontal
//! spread of the model goes across), snapped to a grid without overlaps, and every connection
//! line attaches to the facing sides of its two boxes.

use omp_core::fe::Shape;
use omp_core::geom::{BoolOpOrMod, GeomOp, GeometryAsset, eval_v2, eval_v3};
use omp_core::model::{Project, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Width (canvas units) at which the model-map notes wrap their text (the map canvas uses the same value).
pub const NOTE_WRAP: f32 = 480.0;

/// Lines of a wrapped note (about 6.4 canvas units per character at the map's note font).
pub fn note_lines(text: &str) -> usize {
    text.split('\n').map(|l| ((l.chars().count() as f32 * 6.4 / NOTE_WRAP).ceil() as usize).max(1)).sum()
}

/// Height of the note column above the map.
fn notes_height(p: &Project) -> f32 {
    p.notes.iter().map(|n| note_lines(&n.text) as f32 * 16.0 + 10.0).sum()
}

/// Notes: a column above the map, each as tall as its wrapped text.
fn place_notes(p: &mut Project) {
    let mut y = 30.0;
    for n in p.notes.iter_mut() {
        n.pos = [60.0, y];
        y += note_lines(&n.text) as f32 * 16.0 + 10.0;
    }
}

/// Grid cell of the arranged map (canvas units): boxes are 76 × 60.
const CELL: [f32; 2] = [150.0, 120.0];

fn vec3(p: &omp_core::model::Component, key: &str) -> Option<[f64; 3]> {
    match p.params.get(key) {
        Some(Value::Vec3(v)) => Some(*v),
        _ => None,
    }
}

fn num(p: &omp_core::model::Component, key: &str) -> Option<f64> {
    match p.params.get(key) {
        Some(Value::Num(v)) => Some(*v),
        _ => None,
    }
}

fn mean(v: &[[f64; 3]]) -> Option<[f64; 3]> {
    if v.is_empty() {
        return None;
    }
    let n = v.len() as f64;
    Some([
        v.iter().map(|p| p[0]).sum::<f64>() / n,
        v.iter().map(|p| p[1]).sum::<f64>() / n,
        v.iter().map(|p| p[2]).sum::<f64>() / n,
    ])
}

/// Center of a `GeometryAsset`'s enabled additive features (fast lightweight layout estimate).
fn asset_center(asset: &GeometryAsset, env: &BTreeMap<String, (f64, String)>) -> Option<[f64; 3]> {
    let o = asset.plane.origin;
    let pts: Vec<[f64; 3]> = asset
        .features
        .iter()
        .filter(|f| f.enabled && matches!(f.op, BoolOpOrMod::Union | BoolOpOrMod::Partition))
        .filter_map(|f| match &f.shape {
            GeomOp::Box { center, .. }
            | GeomOp::Sphere { center, .. }
            | GeomOp::Torus { center, .. }
            | GeomOp::Ellipsoid { center, .. }
            | GeomOp::Gear { center, .. }
            | GeomOp::GearRack { center, .. }
            | GeomOp::Helix { center, .. }
            | GeomOp::Arc { center, .. } => eval_v3(center, env, "m").ok(),
            GeomOp::Cylinder { a, b, .. } | GeomOp::Cone { a, b, .. } | GeomOp::Line { a, b } => {
                let a = eval_v3(a, env, "m").ok()?;
                let b = eval_v3(b, env, "m").ok()?;
                Some([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0])
            }
            GeomOp::Polyline { pts, .. } | GeomOp::Spline { ctrl: pts, .. } => {
                let v: Vec<[f64; 3]> = pts.iter().filter_map(|q| eval_v3(q, env, "m").ok()).collect();
                mean(&v)
            }
            GeomOp::Rect { center, .. }
            | GeomOp::Circle { center, .. }
            | GeomOp::Ellipse { center, .. }
            | GeomOp::RegularPolygon { center, .. } => {
                let c = eval_v2(center, env, "m").ok()?;
                Some([o[0] + c[0], o[1] + c[1], o[2]])
            }
            GeomOp::Polygon { pts } => {
                let v: Vec<[f64; 3]> = pts
                    .iter()
                    .filter_map(|q| eval_v2(q, env, "m").ok())
                    .map(|q| [o[0] + q[0], o[1] + q[1], o[2]])
                    .collect();
                mean(&v)
            }
            GeomOp::AirfoilNaca { origin, chord, .. } => {
                let c = eval_v2(origin, env, "m").ok()?;
                let ch = chord.eval_unit(env, "m").ok()?;
                Some([o[0] + c[0] + 0.5 * ch, o[1] + c[1], o[2]])
            }
            GeomOp::SurfaceImport { src }
            | GeomOp::VolumeImport { src }
            | GeomOp::ShellMeshImport { src }
            | GeomOp::PointsCsv { src } => Some(src.offset),
            GeomOp::Sketch { .. }
            | GeomOp::Extrude2D { .. }
            | GeomOp::Revolve2D { .. }
            | GeomOp::Transform { .. }
            | GeomOp::Fillet { .. }
            | GeomOp::Chamfer { .. }
            | GeomOp::CompoundPartition { .. }
            | GeomOp::Unknown => None,
        })
        .collect();
    mean(&pts)
}

/// Center of a legacy FE part's geometry (primitive centers; 2D shapes in their plane).
fn fe_center(part: &omp_core::fe::FePart) -> Option<[f64; 3]> {
    let o = part.plane.origin;
    let pts: Vec<[f64; 3]> = part
        .features
        .iter()
        .filter(|f| f.op == omp_core::fe::BoolOp::Union)
        .filter_map(|f| match &f.shape {
            Shape::Box { center, .. }
            | Shape::Sphere { center, .. }
            | Shape::Torus { center, .. }
            | Shape::Ellipsoid { center, .. }
            | Shape::Helix { center, .. }
            | Shape::Arc { center, .. } => Some(*center),
            Shape::Cylinder { a, b, .. } | Shape::Cone { a, b, .. } | Shape::Line { a, b } => {
                Some([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0])
            }
            Shape::Polyline { pts } => mean(pts),
            Shape::Rect { center, .. } | Shape::Circle { center, .. } | Shape::Ellipse { center, .. } => {
                Some([o[0] + center[0], o[1] + center[1], o[2]])
            }
            Shape::Polygon { pts } => mean(&pts.iter().map(|q| [o[0] + q[0], o[1] + q[1], o[2]]).collect::<Vec<_>>()),
            Shape::SurfaceMesh { offset, .. }
            | Shape::VolumeMesh { offset, .. }
            | Shape::ShellMesh { offset, .. }
            | Shape::PointsFile { offset, .. } => Some(*offset),
        })
        .collect();
    mean(&pts)
}

/// Position of a component in the model's initial 3D state, if it has one of its own.
fn own_position(
    p: &Project,
    env: &BTreeMap<String, (f64, String)>,
    c: &omp_core::model::Component,
) -> Option<[f64; 3]> {
    let absolute = matches!(c.params.get("loc_mode"), Some(Value::Choice(m)) if m == "Absolute");
    let geom_ctr = || c.geom.as_ref().and_then(|gr| p.geometry(gr.asset_id)).and_then(|a| asset_center(a, env));
    match c.kind.as_str() {
        "body" | "conveyor" => vec3(c, "pos").or_else(geom_ctr).or(Some([0.0; 3])),
        "floor" => geom_ctr()
            .map(|q| [q[0], q[1], q[2] - 0.2])
            .or_else(|| Some([0.0, 0.0, num(c, "height").unwrap_or(0.0) - 0.3])),
        "vehicle_wheeled" | "vehicle_tracked" | "vehicle_json" | "vehicle_custom" => vec3(c, "init_pos"),
        "granular" | "particle_cloud" => geom_ctr().or_else(|| match (vec3(c, "lo"), vec3(c, "hi")) {
            (Some(a), Some(b)) => Some([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]),
            _ => None,
        }),
        "fe_line" | "fe_shell" | "fe_solid" => geom_ctr().or_else(|| c.legacy_fe.as_ref().and_then(fe_center)),
        "ac_obstacle" | "ac_domain" | "ac_block" => geom_ctr().or_else(|| vec3(c, "center")),
        "ac_level" => vec3(c, "center"),
        "ac_mic" | "ac_source" => vec3(c, "pos"),
        _ if absolute => vec3(c, "pos"),
        _ => None,
    }
}

/// Arranges an example model's map (see the module documentation). Models whose components
/// mostly have no 3D position (power-train shaft lines, acoustic or vehicle set-ups) keep their
/// own layout; overlapping boxes are moved apart and the lines tidied.
fn arrange_grid(mut p: Project) -> (Project, bool) {
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    let mut nbr: HashMap<u32, Vec<u32>> = HashMap::new();
    for c in &p.connections {
        nbr.entry(c.a.comp).or_default().push(c.b.comp);
        nbr.entry(c.b.comp).or_default().push(c.a.comp);
    }
    let env = omp_core::geom::eval::case_env(&p.cases, 0);
    let mut pos: HashMap<u32, [f64; 3]> =
        p.components.iter().filter_map(|c| own_position(&p, &env, c).map(|q| (c.id, q))).collect();
    let own: HashSet<u32> = pos.keys().copied().collect();
    let grounds: HashSet<u32> = p.components.iter().filter(|c| c.kind == "ground").map(|c| c.id).collect();
    // connectors and boundary conditions sit between / at the parts they act on (ground is
    // placed afterwards, beneath what it holds)
    for _ in 0..4 {
        for id in &ids {
            if own.contains(id) || grounds.contains(id) {
                continue;
            }
            let v: Vec<[f64; 3]> = nbr
                .get(id)
                .into_iter()
                .flatten()
                .filter(|n| *n != id && !grounds.contains(n))
                .filter_map(|n| pos.get(n).copied())
                .collect();
            if let Some(m) = mean(&v) {
                pos.insert(*id, m);
            }
        }
    }
    let g = p.study.gravity;
    let gl = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    let up = if gl > 0.0 { [-g[0] / gl, -g[1] / gl, -g[2] / gl] } else { [0.0, 0.0, 1.0] };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // horizontal map axis: the coordinate axis (⊥ up) along which the model spreads most
    let pts: Vec<[f64; 3]> = pos.values().copied().collect();
    let spread = |ax: [f64; 3]| {
        let v: Vec<f64> = pts.iter().map(|q| dot(*q, ax)).collect();
        v.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - v.iter().cloned().fold(f64::INFINITY, f64::min)
    };
    let mut across = [1.0, 0.0, 0.0];
    let mut second = [0.0, 1.0, 0.0];
    let mut best = -1.0;
    let mut best2 = -1.0;
    for ax in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        if dot(ax, up).abs() > 0.9 {
            continue;
        }
        let sp = spread(ax);
        if sp > best + 1e-9 {
            (best2, second) = (best, across);
            (best, across) = (sp, ax);
        } else if sp > best2 {
            (best2, second) = (sp, ax);
        }
    }
    // a model that is flat across gravity (planar mechanism lying in the horizontal plane) is
    // shown from above instead of from the front
    let up = if spread(up) < 0.25 * best && best2 > 0.25 * best { second } else { up };
    let physical =
        own.len() >= 2 && pos.len() * 10 >= p.components.len() * 6 && (spread(across) > 1e-9 || spread(up) > 1e-9);
    let mut target: HashMap<u32, [f32; 2]> = HashMap::new();
    if physical {
        let proj: HashMap<u32, [f64; 2]> = pos.iter().map(|(id, q)| (*id, [dot(*q, across), dot(*q, up)])).collect();
        // scale: distinct positions about two grid cells apart (median nearest distance)
        let uniq: Vec<[f64; 2]> = {
            let mut u: Vec<[f64; 2]> = vec![];
            for q in proj.values() {
                if !u.iter().any(|x| (x[0] - q[0]).abs() + (x[1] - q[1]).abs() < 1e-9) {
                    u.push(*q);
                }
            }
            u
        };
        let mut nn: Vec<f64> = uniq
            .iter()
            .map(|a| {
                uniq.iter()
                    .filter(|b| *b != a)
                    .map(|b| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt())
                    .fold(f64::INFINITY, f64::min)
            })
            .filter(|d| d.is_finite() && *d > 0.0)
            .collect();
        nn.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = nn.get(nn.len() / 2).copied().unwrap_or(1.0);
        let (x0, x1) = (
            uniq.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min),
            uniq.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max),
        );
        let (y0, y1) = (
            uniq.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min),
            uniq.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max),
        );
        let mut s = 1.6 * CELL[0] as f64 / med.max(1e-9);
        // keep the map within ~8 × 6 cells
        if x1 > x0 {
            s = s.min(8.0 * CELL[0] as f64 / (x1 - x0));
        }
        if y1 > y0 {
            s = s.min(6.0 * CELL[1] as f64 / (y1 - y0));
        }
        for (id, q) in &proj {
            let mut t = [(150.0 + (q[0] - x0) * s) as f32, (150.0 + (y1 - q[1]) * s) as f32];
            if !own.contains(id) {
                // connectors beside the line between their parts, so lines do not overlap
                t[0] += 0.6 * CELL[0];
                t[1] += 0.3 * CELL[1];
            }
            target.insert(*id, t);
        }
        // long empty stretches (a tall frame, a far target) are shortened to two grid cells
        for axis in 0..2 {
            let mut vals: Vec<f32> = target.values().map(|t| t[axis]).collect();
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
            vals.dedup();
            let max_gap = 2.0 * CELL[axis];
            let mut cut = 0.0f32;
            let mut map: Vec<(f32, f32)> = vec![];
            for (k, v) in vals.iter().enumerate() {
                if k > 0 && v - vals[k - 1] > max_gap {
                    cut += v - vals[k - 1] - max_gap;
                }
                map.push((*v, v - cut));
            }
            for t in target.values_mut() {
                if let Some(m) = map.iter().find(|m| m.0 == t[axis]) {
                    t[axis] = m.1;
                }
            }
        }
        // ground: beneath the parts it holds, or beside them when they form a vertical column
        let bottom = target.values().map(|t| t[1]).fold(f32::NEG_INFINITY, f32::max);
        let right = target.values().map(|t| t[0]).fold(f32::NEG_INFINITY, f32::max);
        for g in &grounds {
            let ts: Vec<[f32; 2]> = nbr.get(g).into_iter().flatten().filter_map(|n| target.get(n)).copied().collect();
            let m =
                |k: usize| if ts.is_empty() { 150.0 } else { ts.iter().map(|t| t[k]).sum::<f32>() / ts.len() as f32 };
            let xr = ts.iter().map(|t| t[0]).fold(f32::NEG_INFINITY, f32::max)
                - ts.iter().map(|t| t[0]).fold(f32::INFINITY, f32::min);
            let yr = ts.iter().map(|t| t[1]).fold(f32::NEG_INFINITY, f32::max)
                - ts.iter().map(|t| t[1]).fold(f32::INFINITY, f32::min);
            let t = if ts.len() > 1 && xr < CELL[0] && yr > CELL[1] {
                [right + CELL[0], m(1)]
            } else {
                [m(0), bottom + CELL[1]]
            };
            target.insert(*g, t);
        }
    }
    // remaining components keep their own place (relative to the arranged ones)
    for c in &p.components {
        target.entry(c.id).or_insert(c.pos);
    }
    // grid placement without overlaps: parts first (they define the picture), then connectors
    let order: Vec<u32> = {
        let mut v: Vec<u32> = ids.iter().copied().filter(|i| own.contains(i)).collect();
        v.extend(ids.iter().copied().filter(|i| !own.contains(i)));
        v
    };
    let mut used: HashSet<(i32, i32)> = HashSet::new();
    let mut placed: HashMap<u32, [f32; 2]> = HashMap::new();
    for id in order {
        let t = target[&id];
        let cell = |x: f32, y: f32| ((x / CELL[0]).round() as i32, (y / CELL[1]).round() as i32);
        let (cx, cy) = cell(t[0], t[1]);
        let mut best: Option<((i32, i32), f32)> = None;
        for r in 0i32..12 {
            for dx in -r..=r {
                for dy in -r..=r {
                    if dx.abs().max(dy.abs()) != r || used.contains(&(cx + dx, cy + dy)) {
                        continue;
                    }
                    let q = [(cx + dx) as f32 * CELL[0], (cy + dy) as f32 * CELL[1]];
                    let d = (q[0] - t[0]).powi(2) + (q[1] - t[1]).powi(2);
                    if best.is_none_or(|b| d < b.1) {
                        best = Some(((cx + dx, cy + dy), d));
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        let (k, _) = best.unwrap_or(((cx, cy + 40), 0.0));
        used.insert(k);
        placed.insert(id, [k.0 as f32 * CELL[0], k.1 as f32 * CELL[1]]);
    }
    // shift so the map starts near the origin
    let (mx, my) = placed.values().fold((f32::INFINITY, f32::INFINITY), |a, q| (a.0.min(q[0]), a.1.min(q[1])));
    let top = 120.0 + notes_height(&p);
    for c in &mut p.components {
        let q = placed[&c.id];
        c.pos = [q[0] - mx + 120.0, q[1] - my + top];
        c.interface_places.clear();
    }
    place_notes(&mut p);
    for c in &mut p.connections {
        c.auto_sides = true;
        c.ends = None;
        c.pts.clear();
    }
    (p, physical)
}

use super::layout_flow as flow;

/// Box sizes of the map: by role (devices and the central part larger, grounds and probes compact),
/// widened for long names; `growth` adds room for the lines a box carries.
fn sized(p: &Project, growth: &HashMap<u32, [f32; 2]>) -> Vec<[f32; 2]> {
    p.components
        .iter()
        .map(|c| {
            let mut s = flow::role_size(c);
            s[0] = s[0].max(((flow::name_w(&c.name) - 24.0) / 4.0).ceil() * 4.0);
            if let Some(g) = growth.get(&c.id) {
                s[0] = s[0].max(g[0]);
                s[1] = s[1].max(g[1]);
            }
            s
        })
        .collect()
}

/// Room needed on the sides of each box for the lines it carries (17 canvas units per line).
fn growth_of(p: &Project) -> HashMap<u32, [f32; 2]> {
    let mut cnt: HashMap<(u32, u8), usize> = HashMap::new();
    for (k, pa) in flow::conn_paths(p).iter().enumerate() {
        let Some((_, sa, sb)) = pa else { continue };
        let c = &p.connections[k];
        *cnt.entry((c.a.comp, *sa as u8)).or_default() += 1;
        *cnt.entry((c.b.comp, *sb as u8)).or_default() += 1;
    }
    let mut g: HashMap<u32, [f32; 2]> = HashMap::new();
    for ((id, s), n) in cnt {
        let need = 17.0 * (n as f32 + 1.0);
        let e = g.entry(id).or_insert([0.0, 0.0]);
        if matches!(flow::side_axis(s), 0) {
            e[1] = e[1].max(need.min(260.0));
        } else {
            e[0] = e[0].max(need.min(420.0));
        }
    }
    g
}

/// Shifts and rounds all component centers (and any existing bend points) so the map starts
/// cleanly below the note column, preserving explicit `ends` / `auto_sides`.
fn normalize_positions(p: &mut Project) {
    if p.components.is_empty() {
        place_notes(p);
        return;
    }
    let (mx, my) = p.components.iter().fold((f32::INFINITY, f32::INFINITY), |a, c| {
        let r = flow::rect_of(c);
        (a.0.min(c.pos[0] - r.w / 2.0), a.1.min(c.pos[1] - r.h / 2.0))
    });
    let top = 80.0 + notes_height(p);
    let dx = 80.0 - mx;
    let dy = top - my;
    for c in &mut p.components {
        c.pos = [(c.pos[0] + dx).round(), (c.pos[1] + dy).round()];
        c.interface_places.clear();
    }
    for c in &mut p.connections {
        for q in c.pts.iter_mut() {
            *q = [(q[0] + dx).round(), (q[1] + dy).round()];
        }
    }
    place_notes(p);
}

/// Flow layout (lanes by physics, left to right, sized boxes, orthogonal 90° routed lines).
fn arrange_flow(mut p: Project) -> Project {
    for c in p.components.iter_mut() {
        c.size = None;
    }
    let mut growth: HashMap<u32, [f32; 2]> = HashMap::new();
    for _ in 0..3 {
        let sizes = sized(&p, &growth);
        let f = flow::flow(&p, &sizes);
        for (i, c) in p.components.iter_mut().enumerate() {
            c.pos = f.pos[i];
            c.size = Some(sizes[i]);
        }
        for (k, c) in p.connections.iter_mut().enumerate() {
            c.auto_sides = true;
            c.ends = None;
            c.pts = f.pts[k].clone();
        }
        // straight-through dummy points are noise: drop collinear bend points
        flow::simplify(&mut p);
        let g = growth_of(&p);
        if g.iter().all(|(id, v)| growth.get(id).is_some_and(|o| o[0] >= v[0] && o[1] >= v[1])) {
            break;
        }
        for (id, v) in g {
            let e = growth.entry(id).or_insert([0.0, 0.0]);
            e[0] = e[0].max(v[0]);
            e[1] = e[1].max(v[1]);
        }
    }
    for c in p.components.iter_mut() {
        if c.size == Some(flow::BOX) {
            c.size = None;
        }
    }
    for c in p.connections.iter_mut() {
        c.auto_sides = true;
        c.ends = None;
        c.pts.clear();
    }
    normalize_positions(&mut p);
    flow::route(&mut p);
    p
}

/// The author's (physical or hand-placed) arrangement with role sizes where they fit.
fn arrange_kept(p: Project) -> (Project, bool) {
    let (mut p, physical) = arrange_grid(p);
    for i in 0..p.components.len() {
        let s = flow::role_size(&p.components[i]);
        let w = ((flow::name_w(&p.components[i].name) - 24.0) / 4.0).ceil() * 4.0;
        let s = [s[0].max(w), s[1]];
        if s == flow::BOX {
            continue;
        }
        let old = p.components[i].size;
        p.components[i].size = Some(s);
        let r = flow::rect_of(&p.components[i]);
        let clash = p.components.iter().enumerate().any(|(j, o)| j != i && flow::rect_of(o).overlaps_with(&r, 30.0));
        if clash {
            p.components[i].size = old;
        }
    }
    normalize_positions(&mut p);
    flow::route(&mut p);
    (p, physical)
}

/// Arranges an example model's map: the author's arrangement (3D positions or hand placement,
/// tidied) or the flow layout, whichever has the cleaner lines.
pub fn arrange(p: Project) -> Project {
    let (kept, physical) = arrange_kept(p.clone());
    let fl = arrange_flow(p);
    let (qk, qf) = (flow::quality(&kept), flow::quality(&fl));
    // models whose parts are mostly unconnected (balls, bricks) read better packed than spread out
    let sparse = fl.connections.len() * 2 < fl.components.len();
    // 3D models keep their physical arrangement (gravity down the map) only where its lines are cleaner
    let margin = if physical && !sparse { 0.0 } else { 4.0 };
    if qf.cost() <= qk.cost() + margin { fl } else { kept }
}

/// `arrange` plus the hand tuning of the example (see `layout_hand`).
pub fn arrange_demo(id: &str, p: Project) -> Project {
    let mut q = arrange(p);
    let mut t = q.clone();
    for c in t.connections.iter_mut() {
        c.pts.clear();
        c.ends = None;
        c.auto_sides = true;
    }
    if super::layout_hand::tune(id, &mut t) {
        normalize_positions(&mut t);
        flow::route(&mut t);
        q = t;
    }
    q
}
