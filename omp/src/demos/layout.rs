//! Tidy model-map layout of the example models: components are placed where they are in the
//! model's initial 3D state (a front view: gravity points down the map, the main horizontal
//! spread of the model goes across), snapped to a grid without overlaps, and every connection
//! line attaches to the facing sides of its two boxes.

use crate::fe::Shape;
use crate::model::{Project, Value};
use std::collections::{HashMap, HashSet};

/// Grid cell of the arranged map (canvas units): boxes are 76 × 60.
const CELL: [f32; 2] = [150.0, 120.0];

fn vec3(p: &crate::model::Component, key: &str) -> Option<[f64; 3]> {
    match p.params.get(key) {
        Some(Value::Vec3(v)) => Some(*v),
        _ => None,
    }
}

fn num(p: &crate::model::Component, key: &str) -> Option<f64> {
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
    Some([v.iter().map(|p| p[0]).sum::<f64>() / n, v.iter().map(|p| p[1]).sum::<f64>() / n, v.iter().map(|p| p[2]).sum::<f64>() / n])
}

/// Center of an FE part's geometry (primitive centers; 2D shapes in their plane).
fn fe_center(part: &crate::fe::FePart) -> Option<[f64; 3]> {
    let o = part.plane.origin;
    let pts: Vec<[f64; 3]> = part
        .features
        .iter()
        .filter(|f| f.op == crate::fe::BoolOp::Union)
        .filter_map(|f| match &f.shape {
            Shape::Box { center, .. } | Shape::Sphere { center, .. } | Shape::Torus { center, .. } | Shape::Ellipsoid { center, .. } | Shape::Helix { center, .. } | Shape::Arc { center, .. } => Some(*center),
            Shape::Cylinder { a, b, .. } | Shape::Cone { a, b, .. } | Shape::Line { a, b } => Some([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]),
            Shape::Polyline { pts } => mean(pts),
            Shape::Rect { center, .. } | Shape::Circle { center, .. } | Shape::Ellipse { center, .. } => Some([o[0] + center[0], o[1] + center[1], o[2]]),
            Shape::Polygon { pts } => mean(&pts.iter().map(|q| [o[0] + q[0], o[1] + q[1], o[2]]).collect::<Vec<_>>()),
            Shape::SurfaceMesh { offset, .. } | Shape::VolumeMesh { offset, .. } | Shape::ShellMesh { offset, .. } | Shape::PointsFile { offset, .. } => Some(*offset),
        })
        .collect();
    mean(&pts)
}

/// Position of a component in the model's initial 3D state, if it has one of its own.
fn own_position(c: &crate::model::Component) -> Option<[f64; 3]> {
    let absolute = matches!(c.params.get("loc_mode"), Some(Value::Choice(m)) if m == "Absolute");
    match c.kind.as_str() {
        "body" | "conveyor" => vec3(c, "pos").or(Some([0.0; 3])),
        "floor" => Some([0.0, 0.0, num(c, "height").unwrap_or(0.0) - 0.3]),
        "vehicle_wheeled" | "vehicle_tracked" | "vehicle_json" | "vehicle_custom" => vec3(c, "init_pos"),
        "granular" | "particle_cloud" => match (vec3(c, "lo"), vec3(c, "hi")) {
            (Some(a), Some(b)) => Some([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0]),
            _ => None,
        },
        "fe_line" | "fe_shell" | "fe_solid" => c.fe.as_ref().and_then(fe_center),
        "ac_obstacle" | "ac_domain" => vec3(c, "center"),
        "ac_mic" | "ac_source" => vec3(c, "pos"),
        _ if absolute => vec3(c, "pos"),
        _ => None,
    }
}

/// Arranges an example model's map (see the module documentation). Models whose components
/// mostly have no 3D position (power-train shaft lines, acoustic or vehicle set-ups) keep their
/// own layout; overlapping boxes are moved apart and the lines tidied.
pub fn arrange(mut p: Project) -> Project {
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    let mut nbr: HashMap<u32, Vec<u32>> = HashMap::new();
    for c in &p.connections {
        nbr.entry(c.a.comp).or_default().push(c.b.comp);
        nbr.entry(c.b.comp).or_default().push(c.a.comp);
    }
    let mut pos: HashMap<u32, [f64; 3]> = p.components.iter().filter_map(|c| own_position(c).map(|q| (c.id, q))).collect();
    let own: HashSet<u32> = pos.keys().copied().collect();
    let grounds: HashSet<u32> = p.components.iter().filter(|c| c.kind == "ground").map(|c| c.id).collect();
    // connectors and boundary conditions sit between / at the parts they act on (ground is
    // placed afterwards, beneath what it holds)
    for _ in 0..4 {
        for id in &ids {
            if own.contains(id) || grounds.contains(id) {
                continue;
            }
            let v: Vec<[f64; 3]> = nbr.get(id).into_iter().flatten().filter(|n| *n != id && !grounds.contains(n)).filter_map(|n| pos.get(n).copied()).collect();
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
    let physical = own.len() >= 2 && pos.len() * 10 >= p.components.len() * 6 && (spread(across) > 1e-9 || spread(up) > 1e-9);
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
            .map(|a| uniq.iter().filter(|b| *b != a).map(|b| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()).fold(f64::INFINITY, f64::min))
            .filter(|d| d.is_finite() && *d > 0.0)
            .collect();
        nn.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = nn.get(nn.len() / 2).copied().unwrap_or(1.0);
        let (x0, x1) = (uniq.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min), uniq.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max));
        let (y0, y1) = (uniq.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min), uniq.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max));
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
        // ground: beneath the parts it holds, or beside them when they form a vertical column
        let bottom = target.values().map(|t| t[1]).fold(f32::NEG_INFINITY, f32::max);
        let right = target.values().map(|t| t[0]).fold(f32::NEG_INFINITY, f32::max);
        for g in &grounds {
            let ts: Vec<[f32; 2]> = nbr.get(g).into_iter().flatten().filter_map(|n| target.get(n)).copied().collect();
            let m = |k: usize| if ts.is_empty() { 150.0 } else { ts.iter().map(|t| t[k]).sum::<f32>() / ts.len() as f32 };
            let xr = ts.iter().map(|t| t[0]).fold(f32::NEG_INFINITY, f32::max) - ts.iter().map(|t| t[0]).fold(f32::INFINITY, f32::min);
            let yr = ts.iter().map(|t| t[1]).fold(f32::NEG_INFINITY, f32::max) - ts.iter().map(|t| t[1]).fold(f32::INFINITY, f32::min);
            let t = if ts.len() > 1 && xr < CELL[0] && yr > CELL[1] { [right + CELL[0], m(1)] } else { [m(0), bottom + CELL[1]] };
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
    let top = if p.notes.is_empty() { 120.0 } else { 120.0 + 30.0 * p.notes.len() as f32 };
    for c in &mut p.components {
        let q = placed[&c.id];
        c.pos = [q[0] - mx + 120.0, q[1] - my + top];
        c.port_places.clear();
    }
    // notes: a column above the map
    for (k, n) in p.notes.iter_mut().enumerate() {
        n.pos = [60.0, 30.0 + 30.0 * k as f32];
    }
    for c in &mut p.connections {
        c.auto_sides = true;
        c.ends = None;
        c.pts.clear();
    }
    p
}
