//! Model validation rules. They are evaluated continuously while the model is edited
//! (issues are shown on the map; a connection that would introduce a new error is refused)
//! and again before every run (errors block the run).

use crate::dsu::Dsu;
use crate::library::{self, Cat, Domain};
use crate::model::{Connection, InterfaceRef, Project, StudyKind, Value};
use crate::nets::Nets;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub use crate::issue::Issue;
pub use crate::mpm::{named_body_links, unmatched_body_link_warnings};

impl Issue {
    pub fn text(&self, p: &Project) -> String {
        match self.comp.and_then(|c| p.comp(c)) {
            Some(c) => {
                let prefix = format!("{}: ", c.name);
                let mut body = self.msg.as_str();
                while let Some(rest) = body.strip_prefix(&prefix) {
                    body = rest;
                }
                format!("{prefix}{body}")
            }
            None => self.msg.clone(),
        }
    }
}

/// English indefinite article (`"an"` before vowel-initial domain names such as `"acoustic"`
/// or `"electrical"`, `"a"` otherwise).
fn indef_article(noun: &str) -> &'static str {
    match noun.chars().next().map(|c| c.to_ascii_lowercase()) {
        Some('a' | 'e' | 'i' | 'o' | 'u') => "an",
        _ => "a",
    }
}

/// What an interface contributes to its connection node.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Owner {
    Ground,
    Body,
    /// node set: (has displacement, thermal, scalar field, has surface facets)
    Set {
        mech: bool,
        thermal: bool,
        scalar: bool,
        surface: bool,
        electro: bool,
    },
    Shaft,
    Vehicle,
}

fn resolve_endpoint<'a>(p: &'a Project, c: &'a crate::model::Component, interface: &str) -> (&'a crate::model::Component, String) {
    crate::subassembly::resolve_port(p, c, interface).unwrap_or_else(|| (c, interface.to_string()))
}

fn owner_of_in(p: &Project, c: &crate::model::Component, interface: &str) -> Option<Owner> {
    let (rc, rif) = resolve_endpoint(p, c, interface);
    owner_of(rc, &rif)
}

fn owner_of(c: &crate::model::Component, interface: &str) -> Option<Owner> {
    let def = library::def(&c.kind)?;
    let pdef = library::interfaces_of(c).into_iter().find(|p| p.name == interface)?;
    if !pdef.owner {
        return None;
    }
    let physics = match c.params.get("physics") {
        Some(Value::Choice(s)) => s.clone(),
        _ => def.param("physics").map(|p| p.default.display()).unwrap_or_default(),
    };
    Some(match c.kind.as_str() {
        "ground" | "conveyor" => Owner::Ground,
        "body" | "floor" | "heightfield" => Owner::Body,
        "shaft" | "shaft_ground" => Owner::Shaft,
        k if crate::vehicle::is_vehicle(k) => {
            if interface == "chassis" {
                Owner::Body
            } else {
                Owner::Vehicle
            }
        }
        "fe_line" => Owner::Set { mech: true, thermal: false, scalar: false, surface: false, electro: false },
        "fe_shell" => Owner::Set { mech: true, thermal: false, scalar: false, surface: true, electro: false },
        "fe_solid" => {
            let scalar = physics.starts_with("Scalar");
            let electro = physics.contains("electro");
            Owner::Set {
                mech: !scalar && physics != "Thermal (multiphysics)",
                thermal: physics == "Thermal (multiphysics)"
                    || physics == "Thermo-elastic (multiphysics)"
                    || (scalar && !electro),
                scalar,
                surface: true,
                electro,
            }
        }
        _ => match pdef.domain {
            Domain::Shaft => Owner::Shaft,
            Domain::Vehicle
            | Domain::Acoustic
            | Domain::Electric
            | Domain::Magnetic
            | Domain::Signal
            | Domain::Heat
            | Domain::Gas
            | Domain::Fluid
            | Domain::Refrigerant
            | Domain::Valvetrain
            | Domain::Liquid
            | Domain::Duct => Owner::Vehicle,
            Domain::Mech => Owner::Body,
        },
    })
}

/// Interface groups (connection nodes) of the project.
struct Net {
    group_of: HashMap<(u32, String), usize>,
    members: Vec<Vec<(u32, String)>>,
}

fn net(p: &Project) -> Net {
    let nets = Nets::all_interfaces(p);
    Net { group_of: nets.net_of, members: nets.members }
}

impl Net {
    fn owners(&self, p: &Project, c: u32, interface: &str) -> Vec<Owner> {
        let Some(g) = self.group_of.get(&(c, interface.to_string())) else { return vec![] };
        self.members[*g].iter().filter_map(|(cid, pn)| p.comp(*cid).and_then(|cc| owner_of(cc, pn))).collect()
    }
    fn connected(&self, c: u32, interface: &str) -> bool {
        self.group_of.get(&(c, interface.to_string())).map(|g| self.members[*g].len() > 1).unwrap_or(false)
    }
    fn same_group(&self, c: u32, a: &str, b: &str) -> bool {
        match (self.group_of.get(&(c, a.to_string())), self.group_of.get(&(c, b.to_string()))) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        }
    }
}

/// Boolean attribute of a component (its value, else the library default).
fn flag(c: &crate::model::Component, k: &str) -> bool {
    match c.params.get(k) {
        Some(Value::Bool(v)) => *v,
        _ => library::def(&c.kind).and_then(|d| d.param(k)).map_or(false, |d| matches!(d.default, Value::Bool(true))),
    }
}

/// What holds the end `interface` of the connector `c` immovable: `Some(None)` the ground (an unconnected end, a ground or
/// conveyor), `Some(Some(name))` a fixed part (a floor, or a body with `fixed` on; preferred over the ground), `None`
/// when the end is on a movable part or on other connectors only.
fn immovable_end(p: &Project, n: &Net, c: &crate::model::Component, interface: &str) -> Option<Option<String>> {
    let g = *n.group_of.get(&(c.id, interface.to_string()))?;
    let others: Vec<&(u32, String)> =
        n.members[g].iter().filter(|(cid, pn)| !(*cid == c.id && pn == interface)).collect();
    if others.is_empty() {
        return Some(None);
    }
    let mut found: Option<Option<String>> = None;
    for (cid, pn) in others {
        let Some(o) = p.comp(*cid) else { continue };
        let fixed = match owner_of(o, pn) {
            Some(Owner::Ground) => Some(None),
            Some(Owner::Body)
                if o.kind == "floor" || ((o.kind == "body" || o.kind == "heightfield") && flag(o, "fixed")) =>
            {
                Some(Some(o.name.clone()))
            }
            _ => None,
        };
        match fixed {
            Some(Some(name)) => return Some(Some(name)),
            Some(None) => found = Some(None),
            None => {}
        }
    }
    found
}

/// Static study: mechanical parts (bodies, FE parts) that no support, joint, spring or tie holds to ground,
/// and parts held to ground only by Fixed Supports that together leave a translation axis free.
/// Detects free rigid-body translations of whole parts or groups of joined parts, one message per group.
/// Parts held only by contact are reported too: a static analysis does not detect contact. Parts without
/// displacements (thermal, scalar-field) and vehicles (which stand on their terrain) are left out. Not
/// detected: rotations left free by supports that lie on one line or in one plane, and motions that a
/// mechanism's joints leave free. Springs and joints count as holding in every direction.
fn static_free_parts(p: &Project, n: &Net) -> Vec<(u32, String)> {
    // bodies and FE parts: rigid / flexible components with a mechanical owner interface
    // (thermal-only and scalar-field parts have no displacements: nothing to hold)
    let is_part = |c: &crate::model::Component| {
        library::def(&c.kind).map_or(false, |d| matches!(d.cat, Cat::Rigid | Cat::Flexible))
            && library::interfaces_of(c).iter().any(|pd| {
                pd.owner
                    && pd.domain == Domain::Mech
                    && !matches!(
                        owner_of(c, &pd.name),
                        Some(Owner::Set { mech: false, .. }) | Some(Owner::Set { scalar: true, .. })
                    )
            })
    };
    // the parts, in component order; the sets of parts joined by connections live over their positions
    let part_ids: Vec<u32> = p.components.iter().filter(|c| is_part(c)).map(|c| c.id).collect();
    let slot: HashMap<u32, usize> = part_ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut parent = Dsu::new(part_ids.len());
    // (part, translations x, y, z it is held along)
    let mut seeds: Vec<(u32, [bool; 3])> = vec![];
    for c in &p.components {
        if is_part(c) {
            if flag(c, "fixed") {
                seeds.push((c.id, [true; 3]));
            }
            continue;
        }
        let Some(def) = library::def(&c.kind) else { continue };
        let mech: Vec<_> =
            library::interfaces_of(c).into_iter().filter(|pd| pd.domain == Domain::Mech && !pd.owner).collect();
        if mech.is_empty() {
            continue;
        }
        let mut parts: Vec<u32> = vec![];
        let mut to_ground = false;
        for pd in &mech {
            match n.group_of.get(&(c.id, pd.name.clone())) {
                Some(&g) if n.members[g].len() > 1 => {
                    for (cid, pn) in &n.members[g] {
                        let Some(cc) = p.comp(*cid) else { continue };
                        if cc.kind == "floor"
                            || (cc.kind == "heightfield" && flag(cc, "fixed"))
                            || matches!(owner_of(cc, pn), Some(Owner::Ground))
                        {
                            to_ground = true;
                        } else if *cid != c.id && is_part(cc) && owner_of(cc, pn).is_some() {
                            parts.push(*cid);
                        }
                    }
                }
                // an unconnected joint interface is attached to ground
                _ => to_ground = true,
            }
        }
        if parts.is_empty() {
            continue;
        }
        match c.kind.as_str() {
            "fixed_support" => {
                let mask = if flag(c, "normal_roller") {
                    let n = match c.params.get("normal") {
                        Some(crate::model::Value::Vec3(v)) => *v,
                        _ => [0.0, 0.0, 1.0],
                    };
                    [n[0].abs() > 1e-12, n[1].abs() > 1e-12, n[2].abs() > 1e-12]
                } else {
                    [flag(c, "cx"), flag(c, "cy"), flag(c, "cz")]
                };
                for &q in &parts {
                    seeds.push((q, mask));
                }
            }
            "fe_elastic_support" => {
                let mask = [
                    num(c, "kx").unwrap_or(0.0) > 0.0,
                    num(c, "ky").unwrap_or(0.0) > 0.0,
                    num(c, "kz").unwrap_or(0.0) > 0.0,
                ];
                for &q in &parts {
                    seeds.push((q, mask));
                }
            }
            "prescribed_motion" => {
                let mask = [flag(c, "cx"), flag(c, "cy"), flag(c, "cz")];
                for &q in &parts {
                    seeds.push((q, mask));
                }
            }
            _ if def.cat == Cat::Connection => {
                if to_ground {
                    for &q in &parts {
                        seeds.push((q, [true; 3]));
                    }
                }
                for w in parts.windows(2) {
                    parent.union(slot[&w[0]], slot[&w[1]]);
                }
            }
            _ => {}
        }
    }
    // parts wired directly to each other (a body on an FE connection area, FE area to FE area) or to the ground: no
    // connection component in between. Such a wire ties the parts (and holds them to ground when it ends there).
    for g in &n.members {
        if g.len() < 2 {
            continue;
        }
        let mut parts: Vec<u32> = vec![];
        let mut to_ground = false;
        for (cid, pn) in g {
            let Some(cc) = p.comp(*cid) else { continue };
            if !library::interfaces_of(cc).iter().any(|pd| pd.name == *pn && pd.domain == Domain::Mech) {
                continue;
            }
            if cc.kind == "floor"
                || (cc.kind == "heightfield" && flag(cc, "fixed"))
                || matches!(owner_of(cc, pn), Some(Owner::Ground))
            {
                to_ground = true;
            } else if is_part(cc) && owner_of(cc, pn).is_some() && !parts.contains(cid) {
                parts.push(*cid);
            }
        }
        if to_ground {
            for &q in &parts {
                seeds.push((q, [true; 3]));
            }
        }
        for w in parts.windows(2) {
            parent.union(slot[&w[0]], slot[&w[1]]);
        }
    }
    let mut held: HashMap<usize, [bool; 3]> = HashMap::new();
    for (q, m) in seeds {
        let r = parent.find(slot[&q]);
        let h = held.entry(r).or_insert([false; 3]);
        for k in 0..3 {
            h[k] |= m[k];
        }
    }
    let mut out = vec![];
    let mut ids: Vec<u32> = part_ids.clone();
    ids.sort();
    let mut reported: HashSet<usize> = HashSet::new();
    for id in ids {
        // parts without any connection already have their own rule
        let Some(c) = p.comp(id) else { continue };
        if !library::interfaces_of(c).iter().any(|pd| n.connected(id, &pd.name)) {
            continue;
        }
        let r = parent.find(slot[&id]);
        if !reported.insert(r) {
            continue; // one message per group of joined parts
        }
        let h = held.get(&r).copied().unwrap_or([false; 3]);
        let free: Vec<&str> = ["x", "y", "z"].iter().zip(h).filter(|(_, v)| !*v).map(|(a, _)| *a).collect();
        if free.len() == 3 {
            out.push((id, "no support, joint, spring or tie holds this part (or the parts joined to it) to ground: its rigid-body motion is free in a static analysis (small models are solved by the slow sparse QR, large ones stop)".to_string()));
        } else if !free.is_empty() {
            out.push((id, format!("the Fixed Supports of this part (and of the parts joined to it) leave the translation along {} free in a static analysis", free.join(" and "))));
        }
    }
    out
}

fn num(c: &crate::model::Component, key: &str) -> Option<f64> {
    match c
        .params
        .get(key)
        .cloned()
        .or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()))?
    {
        Value::Num(v) => Some(v),
        Value::Int(i) => Some(i as f64),
        _ => None,
    }
}

fn choice(c: &crate::model::Component, key: &str) -> String {
    match c
        .params
        .get(key)
        .cloned()
        .or_else(|| library::def(&c.kind).and_then(|d| d.param(key)).map(|p| p.default.clone()))
    {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s,
        Some(v) => v.display(),
        None => String::new(),
    }
}

/// Initial speed |v| [m/s] of the body, FE part or vehicle an interface belongs to (0 when it has none or cannot be evaluated).
/// None for a part that starts rotating (`angvel`): the velocity of a point of it is then not its center's.
fn initial_speed(p: &Project, c: &crate::model::Component) -> Option<f64> {
    let q = crate::assemble::P { comp: c, project: p, case: 0 };
    if crate::vehicle::is_vehicle(&c.kind) {
        return Some(q.num("init_speed").unwrap_or(0.0).abs());
    }
    if library::def(&c.kind).and_then(|d| d.param("angvel")).is_some()
        && q.vec3("angvel").map_or(false, |w| w.iter().any(|x| *x != 0.0))
    {
        return None;
    }
    if library::def(&c.kind).and_then(|d| d.param("vel")).is_some() {
        return Some(q.vec3("vel").map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()).unwrap_or(0.0));
    }
    Some(0.0)
}

/// Contact stiffness [N/m], contact mass [kg] and stability constant L of an FE part with SMC contact: k is the Hertz
/// tangent stiffness at a penetration of the sphere-swept thickness (effective radius 0.1 m, the value of flat contact
/// faces), m the mass a contact carries (a face triangle of a solid: 3 nodes of h³/8 each; one shell node; half a line
/// element), L = 2 for solids and lines and 1 for shells (measured limits of ω·h in the explicit rule).
fn fe_contact_estimate(p: &Project, c: &crate::model::Component) -> Option<(f64, f64, f64)> {
    let rho = num(c, "rho").or_else(|| num(c, "density"));
    let el = c
        .geom
        .as_ref()
        .and_then(|g| p.geometry(g.asset_id))
        .and_then(|a| a.mesh_spec.as_ref())
        .map(|m| m.size)
        .or_else(|| num(c, "size"));
    let (Some(e_c), Some(r_s), Some(el), Some(rho)) = (num(c, "contact_young"), num(c, "contact_radius"), el, rho)
    else {
        return None;
    };
    if !(e_c > 0.0 && r_s > 0.0 && el > 0.0 && rho > 0.0) {
        return None;
    }
    let k = e_c * (0.1 * r_s).sqrt();
    let (m, limit) = match c.kind.as_str() {
        "fe_solid" => (3.0 * rho * el.powi(3) / 8.0, 2.0),
        "fe_shell" => (rho * num(c, "t").unwrap_or(0.005) * el * el / 4.0, 1.0),
        _ => (rho * std::f64::consts::PI * num(c, "d").unwrap_or(0.01).powi(2) / 4.0 * el / 2.0, 2.0),
    };
    Some((k, m, limit))
}

/// Fast axis-aligned bounding-box extents ([dx, dy] for 2D, [dx, dy, dz] for 3D) from a cached mesh
/// or purely analytic primitives (skips imported meshes/CAD to avoid disk I/O during validation).
fn asset_extents_2d_3d(
    asset: &crate::geom::GeometryAsset,
    env: &crate::geom::ParamEnv,
    cached: Option<&crate::fe::Mesh>,
) -> Option<Vec<f64>> {
    use crate::fe::Shape;
    use crate::geom::GeomDim;
    if let Some(m) = cached.filter(|m| !m.nodes.is_empty()) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &m.nodes {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut exts = vec![hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        exts.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let take = if asset.dim == GeomDim::D2 { 2 } else { 3 };
        let out: Vec<f64> = exts.into_iter().take(take).collect();
        return out.iter().all(|x| x.is_finite() && *x > 0.0).then_some(out);
    }
    let fe = crate::geom::convert::to_fe_part_env(asset, env)?;
    let has_import = fe.features.iter().any(|f| {
        matches!(
            &f.shape,
            Shape::SurfaceMesh { .. } | Shape::VolumeMesh { .. } | Shape::ShellMesh { .. } | Shape::PointsFile { .. }
        )
    });
    if has_import {
        return None;
    }
    let out = match asset.dim {
        GeomDim::D2 => {
            let r = crate::fe::geom::Region::new(&fe.features).ok()?;
            let (lo, hi) = r.bbox();
            vec![hi[0] - lo[0], hi[1] - lo[1]]
        }
        GeomDim::D3 => {
            let s = crate::fe::geom::Solid::new(&fe.features).ok()?;
            let b = s.bbox();
            vec![b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]]
        }
        GeomDim::D1 => return None,
    };
    out.iter().all(|x| x.is_finite() && *x > 0.0).then_some(out)
}

/// Characteristic half-extent or radius [m] of a rigid contact body, floor, or particle group,
/// used to catch unphysical rolling/spinning friction lever arms (Chrono units: length [m]).
fn contact_characteristic_half_extent(
    p: &Project,
    c: &crate::model::Component,
    env: &crate::geom::ParamEnv,
) -> Option<f64> {
    match c.kind.as_str() {
        "particle_cloud" | "granular" => num(c, "radius").filter(|r| r.is_finite() && *r > 0.0),
        "body" | "floor" => {
            if c.kind == "body" {
                let sh = choice(c, "shape");
                if sh == "Capsule" {
                    return num(c, "radius").filter(|r| r.is_finite() && *r > 0.0);
                }
                if sh == "Cone" {
                    let r = num(c, "radius").filter(|v| v.is_finite() && *v > 0.0)?;
                    let h = num(c, "height").filter(|v| v.is_finite() && *v > 0.0)?;
                    return Some(r.min(0.5 * h));
                }
            }
            let asset = c.geom.as_ref().and_then(|g| p.geometry(g.asset_id))?;
            let half = if let Ok(Some(prim)) = asset.single_primitive(env) {
                match prim {
                    crate::geom::eval::EvaluatedPrimitive::Box { size, .. } => 0.5 * size[0].min(size[1]).min(size[2]),
                    crate::geom::eval::EvaluatedPrimitive::Sphere { radius, .. } => radius,
                    crate::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius } => {
                        radius.min(0.5 * crate::fe::geom::dist(a, b))
                    }
                    crate::geom::eval::EvaluatedPrimitive::Ellipsoid { semi, .. } => semi[0].min(semi[1]).min(semi[2]),
                    crate::geom::eval::EvaluatedPrimitive::Rect { size, .. } => 0.5 * size[0].min(size[1]),
                    crate::geom::eval::EvaluatedPrimitive::Circle { radius, .. } => radius,
                    crate::geom::eval::EvaluatedPrimitive::PointsCsv { .. } => return None,
                }
            } else {
                let exts = asset_extents_2d_3d(asset, env, None)?;
                0.5 * exts.into_iter().fold(f64::INFINITY, f64::min)
            };
            // 2D floors are extruded to a 0.2 m slab during assembly (half-thickness 0.1 m)
            let half = if c.kind == "floor" && asset.dim == crate::geom::GeomDim::D2 { half.min(0.1) } else { half };
            (half.is_finite() && half > 0.0).then_some(half)
        }
        _ => None,
    }
}

fn mesh_quad4_distortion(mesh: &crate::fe::Mesh) -> Option<(f64, f64, f64)> {
    use crate::fe::geom::{dist, dot, sub, unit};
    if mesh.shape != crate::fe::ElemShape::Quad4 || mesh.elems.len() > 50_000 {
        return None;
    }
    let mut max_ar = 1.0_f64;
    let mut min_ang = 90.0_f64;
    let mut max_ang = 90.0_f64;
    for el in &mesh.elems {
        if el.len() < 4 {
            continue;
        }
        let pts: Vec<[f64; 3]> = el[..4].iter().filter_map(|&i| mesh.nodes.get(i as usize).copied()).collect();
        if pts.len() < 4 {
            continue;
        }
        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0_f64;
        for k in 0..4 {
            let e = dist(pts[k], pts[(k + 1) % 4]);
            min_e = min_e.min(e);
            max_e = max_e.max(e);
            let prev = unit(sub(pts[(k + 3) % 4], pts[k]));
            let next = unit(sub(pts[(k + 1) % 4], pts[k]));
            let c = dot(prev, next).clamp(-1.0, 1.0);
            let ang = c.acos().to_degrees();
            if ang.is_finite() {
                min_ang = min_ang.min(ang);
                max_ang = max_ang.max(ang);
            }
        }
        if min_e > 1e-15 && max_e.is_finite() {
            max_ar = max_ar.max(max_e / min_e);
        }
    }
    Some((max_ar, min_ang, max_ang))
}

fn mesh_solid_max_aspect(mesh: &crate::fe::Mesh) -> Option<f64> {
    use crate::fe::ElemShape;
    use crate::fe::geom::dist;
    if !matches!(mesh.shape, ElemShape::Tet4 | ElemShape::Hex8) || mesh.elems.len() > 50_000 {
        return None;
    }
    let edges: &[[usize; 2]] = if mesh.shape == ElemShape::Tet4 {
        &[[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]
    } else {
        &[[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]]
    };
    let n_corners = mesh.shape.n_corners();
    let mut max_ar = 1.0_f64;
    for el in &mesh.elems {
        if el.len() < n_corners {
            continue;
        }
        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0_f64;
        for &[a, b] in edges {
            let (Some(&pa), Some(&pb)) = (mesh.nodes.get(el[a] as usize), mesh.nodes.get(el[b] as usize)) else {
                continue;
            };
            let d = dist(pa, pb);
            min_e = min_e.min(d);
            max_e = max_e.max(d);
        }
        if min_e > 1e-15 && max_e.is_finite() {
            max_ar = max_ar.max(max_e / min_e);
        }
    }
    Some(max_ar)
}

fn fe_is_deforming(c: &crate::model::Component) -> bool {
    match c.kind.as_str() {
        "fe_line" | "fe_shell" => true,
        "fe_solid" => {
            let ph = choice(c, "physics");
            ph != "Thermal (multiphysics)" && !ph.starts_with("Scalar")
        }
        _ => false,
    }
}

fn component_damping_active(c: &crate::model::Component) -> bool {
    match c.kind.as_str() {
        "tsda" | "rsda" | "torsion_spring" | "elastic_gear" => num(c, "c").is_some_and(|v| v > 0.0),
        "bushing" => num(c, "ct").is_some_and(|v| v > 0.0) || num(c, "cr").is_some_and(|v| v > 0.0),
        "bearing_rolling" | "bearing_journal" => true,
        "fe_line" | "fe_shell" | "fe_solid" => {
            num(c, "beta").is_some_and(|v| v > 0.0)
                || num(c, "alpha").is_some_and(|v| v > 0.0)
                || num(c, "ray_alpha").is_some_and(|v| v > 0.0)
                || num(c, "damping").is_some_and(|v| v > 0.0)
        }
        _ => false,
    }
}

/// Stable-step data of an FE part for explicit time integration (leapfrog, semi-implicit Euler).
struct ExplicitFe {
    /// smallest element size h [m]
    h: Option<f64>,
    /// elastic wave speed used by the estimate [m/s] (rod speed √(E/ρ); solids: dilatational speed c_p)
    wave: Option<f64>,
    /// estimated stable step of the undamped part [s] (central difference: 2/ω_max)
    dt0: Option<f64>,
    /// how dt0 was estimated, for the message
    rule: &'static str,
    /// stiffness-proportional damping coefficient (Rayleigh β or ANCF damping) [s]
    beta: f64,
    /// smallest lumped nodal mass [kg]
    node_mass: Option<f64>,
}

/// Explicit stability estimate of an FE part (SI units).
///
/// Central-difference / Leapfrog undamped stability requires $\Delta t \le \Delta t_0 = 2/\omega_{\max}$
/// (Hughes, *The Finite Element Method*, §9.2; Belytschko et al., *Nonlinear Finite Elements for Continua
/// and Structures*, §6.3), where the assembled highest frequency is bounded above by the maximum element
/// eigenvalue $\omega_{\max,\text{sys}} \le \max_e \omega_{\max,e}$:
/// - **Axial bar / truss** ($c = \sqrt{E/\rho}$ [m/s]): $\omega_{\text{ax}} = 2c/h$, $\Delta t_0 = h/c$.
/// - **2-node lumped-mass Euler / Rayleigh / Timoshenko beams** (length $h$ [m], area $A$ [m²], principal
///   bending radii of gyration $r_{b,i} = \sqrt{I_i/A}$ [m], sectional rotational inertia radius $r_{\text{rot},i}$ [m],
///   shear compliance $\Phi_i = 12 E I_i / (k_s G A h^2)$): the rank-1 antisymmetric shear-bending mode has exact
///   element frequency
///   $$\omega_{\text{bend},i} = \frac{c}{h}\sqrt{12\,\frac{r_{b,i}^2 / r_{\text{rot},i}^2 + 4 r_{b,i}^2 / h^2}{1 + \Phi_i}}$$
///   with $\Phi_i = 0$ for Euler / Rayleigh beams ($r_{\text{rot}}^2 = 1/500\text{ m}^2$ for Chrono's default
///   `ChBeamSectionEulerSimple` artificial `JzzJyy_factor`, or $r_{\text{rot},i}^2 = r_{b,i}^2$ when rotary inertia
///   is active or for Timoshenko / Cosserat beams with $k_s = 5/6$ rectangular / $0.9$ circular).
///   Taking $\omega_{\max} = \max(\omega_{\text{ax}}, \omega_{\text{bend},y}, \omega_{\text{bend},z})$ yields
///   $\Delta t_0 = 2/\omega_{\max}$.
/// - **ANCF cables** ($r_b = d/4$): $\Delta t_0 = \min(0.5\,h/c,\; h^2 / (5.5\,c\,r_b))$.
/// - **ANCF beams and shells**: 3D continuum elasticity with dilatational speed
///   $c_p = \sqrt{E(1-\nu)/(\rho(1+\nu)(1-2\nu))}$, $\ell = 0.5\min(h, t)$, $\Delta t_0 = \ell/c_p$.
/// - **Reissner / BST shells**: plane-stress wave speed $c_{\text{pl}} = \sqrt{E/(\rho(1-\nu^2))}$ and flexural mode
///   $\omega_{\text{bend}} = (c_{\text{pl}}/h)\sqrt{12(1 + t^2/(3h^2))/(1 + \Phi)}$ ($\Phi = 12(1+\nu)t^2/(5h^2)$ for
///   Reissner, $\Phi = 0$ for BST), $\Delta t_0 = \min(h/c_{\text{pl}}, 2/\omega_{\text{bend}})$.
/// - **3D solids**: corotational `Tetra 4` / `Hexa 8` $\ell = 0.8\,h$, higher-order / ANCF solids $\ell = 0.5\,h$,
///   with dilatational speed $c_p$.
///
/// With stiffness-proportional damping $\beta$ [s], $\zeta = \beta\omega_{\max}/2 = \beta/\Delta t_0$ and the
/// damped stability limit becomes $\Delta t_d = \Delta t_0 / (\sqrt{1 + \zeta^2} + \zeta)$ (see [`damped_stable_step`]).
fn explicit_fe_estimate(p: &Project, c: &crate::model::Component) -> Option<ExplicitFe> {
    let el = choice(c, "element");
    let ms = c.geom.as_ref().and_then(|g| p.geometry(g.asset_id)).and_then(|a| a.mesh_spec.as_ref());
    // a mesh preset chooses the sizes from the geometry when the part is meshed: the stored ones are then not the mesh's
    let preset = ms.is_some_and(|m| m.preset.is_some());
    let size = ms.map(|m| m.size).or_else(|| num(c, "size")).filter(|_| !preset);
    let min_size = ms.map(|m| m.min_size).or_else(|| num(c, "min_size"));
    let h = size.map(|s| min_size.filter(|m| *m > 0.0).map_or(s, |m| m.min(s))).filter(|h| *h > 0.0);
    let pos = |v: Option<f64>| v.filter(|x| x.is_finite() && *x > 0.0);
    let (wave, dt0, rule, beta, node_mass): (Option<f64>, Option<f64>, &'static str, f64, Option<f64>) =
        match c.kind.as_str() {
            "fe_line" => {
                if el == "Spring-damper" {
                    return None;
                }
                let ancf_beam = el == "ANCF beam 3243" || el == "ANCF beam 3333";
                let nu = num(c, "nu").unwrap_or(0.3).clamp(0.0, 0.499);
                let rod_c = pos(num(c, "E")).zip(pos(num(c, "rho"))).map(|(e, r)| (e / r).sqrt());
                let wave = if ancf_beam {
                    pos(num(c, "E"))
                        .zip(pos(num(c, "rho")))
                        .map(|(e, r)| (e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * r)).sqrt())
                } else {
                    rod_c
                };
                let circ = matches!(el.as_str(), "ANCF cable" | "Truss bar") || choice(c, "section") == "Circular";
                let (area, thick, r2_y, r2_z) = if matches!(el.as_str(), "ANCF cable" | "Truss bar") {
                    let d = num(c, "d").unwrap_or(0.01).max(1e-6);
                    let r2 = d * d / 16.0;
                    (std::f64::consts::PI * d * d / 4.0, d, r2, r2)
                } else if circ {
                    let d = num(c, "wy").unwrap_or(0.02).max(1e-6);
                    let r2 = d * d / 16.0;
                    (std::f64::consts::PI * d * d / 4.0, d, r2, r2)
                } else {
                    let wy = num(c, "wy").unwrap_or(0.02).max(1e-6);
                    let wz = num(c, "wz").unwrap_or(0.02).max(1e-6);
                    (wy * wz, wy.min(wz), wz * wz / 12.0, wy * wy / 12.0)
                };
                let (dt0, rule) = if ancf_beam {
                    let dt = wave.zip(h).map(|(w, h)| 0.5 * h.min(thick) / w);
                    (dt, "ANCF beam: 0.5·min(h, t)/c_p")
                } else if el == "ANCF cable" {
                    let rb = r2_y.sqrt();
                    let dt = rod_c.zip(h).map(|(c, h)| (0.5 * h / c).min((h * h) / (5.5 * c * rb)));
                    (dt, "ANCF cable: min(0.5·h/c, bending)")
                } else if el == "Truss bar" {
                    (rod_c.zip(h).map(|(c, h)| h / c), "truss bar: h/c")
                } else if el == "Euler beam" {
                    let rayleigh = flag(c, "rayleigh");
                    // Chrono's ChBeamSectionEulerSimple sets artificial rotational inertia JzzJyy_factor = 1/500 m^2.
                    const CHRONO_EULER_JFAC: f64 = 1.0 / 500.0;
                    let r2_max = r2_y.max(r2_z);
                    let dt_and_bend = rod_c.zip(h).map(|(c, h)| {
                        let om_ax = 2.0 * c / h;
                        let rot_term = if rayleigh { 1.0 } else { r2_max / CHRONO_EULER_JFAC };
                        let om_bend = (c / h) * (12.0 * (rot_term + 4.0 * r2_max / (h * h))).sqrt();
                        let om = om_ax.max(om_bend);
                        (2.0 / om, om_bend > om_ax)
                    });
                    let rule = match (rayleigh, dt_and_bend.is_some_and(|(_, b)| b)) {
                        (true, true) => "Rayleigh beam bending+axial: 2/ω_max",
                        (false, true) => "Euler beam bending+axial: 2/ω_max",
                        _ => "line element: h/c",
                    };
                    (dt_and_bend.map(|(dt, _)| dt), rule)
                } else {
                    // Timoshenko / IGA Cosserat beams: exact rotary inertia with transverse shear compliance Φ
                    let ks = if circ { 0.9 } else { 5.0 / 6.0 };
                    let dt_and_bend = rod_c.zip(h).map(|(c, h)| {
                        let om_ax = 2.0 * c / h;
                        let bend_om = |r2: f64| {
                            let phi = 24.0 * (1.0 + nu) * r2 / (ks * h * h);
                            (c / h) * (12.0 * (1.0 + 4.0 * r2 / (h * h)) / (1.0 + phi)).sqrt()
                        };
                        let om_bend = bend_om(r2_y).max(bend_om(r2_z));
                        let om = om_ax.max(om_bend);
                        (2.0 / om, om_bend > om_ax)
                    });
                    let rule = if dt_and_bend.is_some_and(|(_, b)| b) {
                        "beam bending+shear: 2/ω_max"
                    } else {
                        "line element: h/c"
                    };
                    (dt_and_bend.map(|(dt, _)| dt), rule)
                };
                let beta = num(c, if ancf_beam { "damping" } else { "beta" }).unwrap_or(0.0);
                let m = pos(num(c, "rho")).zip(h).map(|(r, h)| r * area * h / 2.0);
                (wave, dt0, rule, beta, m)
            }
            "fe_shell" => {
                let ortho = choice(c, "material") == "Orthotropic";
                let e = if ortho {
                    ["Ex", "Ey", "Gxy"].iter().filter_map(|k| num(c, k)).fold(0.0, f64::max)
                } else {
                    num(c, "E").unwrap_or(0.0)
                };
                let nu = if ortho { num(c, "nuxy") } else { num(c, "nu") }.unwrap_or(0.3).clamp(0.0, 0.499);
                let t = num(c, "t").unwrap_or(0.005).max(1e-6);
                let ancf = el.starts_with("ANCF shell");
                let wave = pos(Some(e)).zip(pos(num(c, "rho"))).map(|(e, r)| {
                    if ancf {
                        (e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * r)).sqrt()
                    } else {
                        (e / (r * (1.0 - nu * nu))).sqrt()
                    }
                });
                let (dt0, rule) = if ancf {
                    (wave.zip(h).map(|(w, h)| 0.5 * h.min(t) / w), "ANCF shell: 0.5·min(h, t)/c_p")
                } else {
                    let is_bst = el.contains("BST");
                    let dt = wave.zip(h).map(|(c_pl, h)| {
                        let dt_mem = h / c_pl;
                        let phi = if is_bst { 0.0 } else { 12.0 * (1.0 + nu) * (t * t) / (5.0 * h * h) };
                        let om_bend = (c_pl / h) * (12.0 * (1.0 + t * t / (3.0 * h * h)) / (1.0 + phi)).sqrt();
                        dt_mem.min(2.0 / om_bend)
                    });
                    (dt, "shell bending+membrane: 2/ω_max")
                };
                let beta = num(c, if ancf { "damping" } else { "beta" }).unwrap_or(0.0);
                let m = pos(num(c, "rho")).zip(h).map(|(r, h)| r * t * h * h / 4.0);
                (wave, dt0, rule, beta, m)
            }
            "fe_solid" => {
                if choice(c, "physics") != "Elastic (corotational / ANCF)" {
                    return None;
                }
                let nu = num(c, "nu").unwrap_or(0.3).clamp(0.0, 0.499);
                let wave = pos(num(c, "E"))
                    .zip(pos(num(c, "rho")))
                    .map(|(e, r)| (e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * r)).sqrt());
                let corot_linear = el == "Tetra 4 (corotational)" || el == "Hexa 8 (corotational)";
                let len = h.map(|h| if corot_linear { 0.8 * h } else { 0.5 * h });
                let rule =
                    if corot_linear { "linear solid: 0.8·h/c_p" } else { "higher-order / ANCF solid: 0.5·h/c_p" };
                let m = pos(num(c, "rho")).zip(h).map(|(r, h)| r * h * h * h / 8.0);
                (wave, wave.zip(len).map(|(w, l)| l / w), rule, num(c, "beta").unwrap_or(0.0), m)
            }
            _ => return None,
        };
    Some(ExplicitFe { h, wave, dt0, rule, beta, node_mass })
}

/// Stable step of the central-difference rule with stiffness-proportional damping β on a mode of undamped limit `dt0`
/// (ω = 2/dt0, ζ = β·ω/2): dt ≤ (2/ω)(√(1+ζ²) − ζ) = dt0/(√(1+ζ²) + ζ), which tends to dt0²/(2β) for β ≫ dt0.
fn damped_stable_step(dt0: f64, beta: f64) -> f64 {
    let z = beta / dt0;
    dt0 / ((1.0 + z * z).sqrt() + z)
}

/// Model-check notes for Transient studies with an explicit integrator (leapfrog, explicit Euler, semi-implicit Euler):
/// explicit Euler is unstable for oscillation, the step against the FE stability estimates, stiffness-proportional damping,
/// and penalty constraints of the diagonal lumping. All are warnings.
fn explicit_integration_checks(p: &Project, out: &mut Vec<Issue>) {
    let st = &p.study;
    if st.kind != StudyKind::Transient || !(4..=6).contains(&st.integrator.code()) {
        return;
    }
    let fmt = crate::model::fmt_num;
    let mut warn = |c: Option<u32>, m: String| out.push(Issue { error: false, comp: c, conn: None, msg: m });
    let is_fe = |c: &crate::model::Component| matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid");
    // joints, constraints and springs: connections between mechanical interfaces (force elements are no penalty rows)
    let is_link = |c: &crate::model::Component| {
        library::def(&c.kind).is_some_and(|d| {
            matches!(d.cat, Cat::Connection) && d.interfaces.iter().filter(|i| i.domain == Domain::Mech).count() >= 1
        })
    };
    let is_force_elem = |c: &crate::model::Component| matches!(c.kind.as_str(), "tsda" | "rsda" | "bushing");
    let names = |v: &[String]| -> String {
        let mut s = v.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
        if v.len() > 4 {
            s.push_str(&format!(" and {} more", v.len() - 4));
        }
        s
    };

    // (a) explicit Euler is unconditionally unstable for undamped oscillation
    if st.integrator == crate::model::Integrator::EulerExplicitII {
        let osc: Vec<String> = p.components.iter().filter(|c| is_fe(c) || is_link(c)).map(|c| c.name.clone()).collect();
        if !osc.is_empty() {
            warn(
                None,
                format!(
                    "Run Setup → integrator: explicit Euler is unconditionally unstable for undamped oscillation, so FE parts, springs and joints ({}) gain energy at any step. Use Leapfrog or semi-implicit Euler",
                    names(&osc)
                ),
            );
        }
    }

    // (b), (c) FE parts: step against the stable-step estimate, stiffness-proportional damping
    let eff_mech_dt =
        if st.substeps.mech_dt > 0.0 && st.substeps.mech_dt < st.dt { st.substeps.mech_dt } else { st.dt };
    if eff_mech_dt > 0.0 {
        for c in p.components.iter().filter(|c| is_fe(c)) {
            let Some(e) = explicit_fe_estimate(p, c) else {
                if eff_mech_dt > 5e-3 + 1e-9 {
                    warn(
                        Some(c.id),
                        format!(
                            "explicit integration with mechanics step dt = {} s is very coarse for FE parts and will likely diverge; use 'HHT-α' or set a smaller 'Time step' / 'Per-physics time steps → Mechanics / Contact / DEM'",
                            fmt(eff_mech_dt)
                        ),
                    );
                }
                continue;
            };
            let id = Some(c.id);
            match e.dt0 {
                Some(dt0) => {
                    let (h, w) = (e.h.unwrap_or(0.0), e.wave.unwrap_or(0.0));
                    let dt_eff = if e.beta > 0.0 { damped_stable_step(dt0, e.beta) } else { dt0 };
                    if eff_mech_dt > dt0 {
                        warn(
                            id,
                            format!(
                                "the step dt = {} s is above the estimated explicit stability limit ≈ {} s of this FE part ({}; smallest element h = {} m, wave speed {} m/s): the explicit run will probably diverge. Use dt ≲ {} s (or 'Per-physics time steps → Mechanics / Contact / DEM'), a coarser mesh or a softer / heavier material (the estimate is approximate: keep a margin)",
                                fmt(eff_mech_dt),
                                fmt(dt_eff),
                                e.rule,
                                fmt(h),
                                fmt(w),
                                fmt(0.7 * dt_eff)
                            ),
                        );
                    } else if e.beta > 0.0 && eff_mech_dt > dt_eff {
                        warn(
                            id,
                            format!(
                                "stiffness-proportional damping β = {} s (Rayleigh β / ANCF damping) limits the explicit step of this FE part to ≈ {} s (undamped limit ≈ {} s, damped limit (2/ω)(√(1+ζ²)−ζ) with ζ = β·ω/2): dt = {} s will probably diverge. Set β = 0 for explicit runs (or use a step ≲ {} s)",
                                fmt(e.beta),
                                fmt(dt_eff),
                                fmt(dt0),
                                fmt(eff_mech_dt),
                                fmt(0.7 * dt_eff)
                            ),
                        );
                    }
                }
                None if e.beta > 0.0 => {
                    warn(
                        id,
                        format!(
                            "stiffness-proportional damping β = {} s (Rayleigh β / ANCF damping) lowers the explicit stable step to ≈ 2/(β·ω_max²) once β·ω_max ≫ 1, far below the undamped limit h/c: set β = 0 for explicit runs",
                            fmt(e.beta)
                        ),
                    );
                }
                None => {
                    if eff_mech_dt > 5e-3 + 1e-9 {
                        warn(
                            id,
                            format!(
                                "explicit integration with mechanics step dt = {} s is very coarse for FE parts and will likely diverge; use 'HHT-α' or set a smaller 'Time step' / 'Per-physics time steps → Mechanics / Contact / DEM'",
                                fmt(eff_mech_dt)
                            ),
                        );
                    }
                }
            }
        }
    }

    // (d) diagonal lumping: constraints act as penalties (ck, cr), which are bound by the lightest mass they hold
    if st.explicit_lumping && st.explicit_ck.is_finite() {
        let ck = if st.explicit_ck > 0.0 { st.explicit_ck } else { 1000.0 };
        let linked = |id: u32| {
            p.connections
                .iter()
                .filter_map(|k| {
                    if k.a.comp == id {
                        p.comp(k.b.comp)
                    } else if k.b.comp == id {
                        p.comp(k.a.comp)
                    } else {
                        None
                    }
                })
                .collect::<Vec<&crate::model::Component>>()
        };
        // (what holds, the parts whose masses it acts on)
        let mut pen: Vec<(String, Vec<&crate::model::Component>)> = vec![];
        for c in &p.components {
            if is_link(c) && !is_force_elem(c) {
                pen.push((c.name.clone(), linked(c.id)));
            } else if c.kind == "fixed_support" {
                let all = !flag(c, "normal_roller")
                    && ["cx", "cy", "cz", "crx", "cry", "crz"].iter().all(|k| flag(c, k));
                let l = linked(c.id);
                if l.iter().any(|x| x.kind == "body") || (!all && l.iter().any(|x| is_fe(x))) {
                    pen.push((c.name.clone(), l));
                }
            } else if is_fe(c) {
                // node-to-body attachment: an FE part wired to a rigid body
                let l: Vec<_> = linked(c.id).into_iter().filter(|x| x.kind == "body").collect();
                if !l.is_empty() {
                    pen.push((c.name.clone(), std::iter::once(c).chain(l).collect()));
                }
            }
        }
        if !pen.is_empty() {
            let who: Vec<String> = pen.iter().map(|(n, _)| n.clone()).collect();
            // lightest estimable mass the penalties act on: given-mass bodies, lumped FE node masses
            let mut m_min: Option<(f64, String)> = None;
            for (_, parts) in &pen {
                for x in parts {
                    let m = if x.kind == "body" {
                        (choice(x, "mass_mode") != "From density").then(|| num(x, "mass")).flatten()
                    } else if is_fe(x) {
                        explicit_fe_estimate(p, x).and_then(|e| e.node_mass)
                    } else {
                        None
                    };
                    if let Some(m) = m.filter(|m| *m > 0.0)
                        && m_min.as_ref().is_none_or(|(a, _)| m < *a)
                    {
                        m_min = Some((m, x.name.clone()));
                    }
                }
            }
            match m_min {
                Some((m, part)) if eff_mech_dt > 0.0 => {
                    let bound = 4.0 * m / (eff_mech_dt * eff_mech_dt);
                    if ck > bound {
                        warn(
                            None,
                            format!(
                                "Run Setup → diagonal mass lumping: the penalty stiffness ck = {} N/m is above the explicit stability limit 4·m/dt² ≈ {} N/m of the lightest constrained mass ({} kg, {part}) at dt = {} s, so the penalty constraints ({}) will probably diverge. Rotational rows act with ck/4 N·m/rad on far smaller inertias and need a still smaller ck, while ck must stay ≫ the stiffness it holds. Lower ck or the step",
                                fmt(ck),
                                fmt(bound),
                                fmt(m),
                                fmt(eff_mech_dt),
                                names(&who)
                            ),
                        );
                    }
                }
                _ => warn(
                    None,
                    format!(
                        "Run Setup → diagonal mass lumping: with the mass lumped, the constraints ({}) act as penalties of stiffness ck = {} N/m (rotational rows ck/4 N·m/rad). ck must be ≫ the stiffness it holds (accuracy) and < 4·m/dt² for the lightest mass or inertia it acts on (stability): rotational rows need a much smaller ck than translations. Fully fixed nodes and node sets are exact and need no penalty",
                        names(&who),
                        fmt(ck)
                    ),
                ),
            }
        }
    }
}

fn numerical_artifact_checks(p: &Project, active_cases: &[usize], first_case: usize, out: &mut Vec<Issue>) {
    let warn =
        |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: false, comp: c, conn: None, msg: m });
    let flag = |c: &crate::model::Component, key: &str| match c.params.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => library::def(&c.kind)
            .and_then(|d| d.param(key))
            .map(|p| matches!(p.default, Value::Bool(true)))
            .unwrap_or(false),
    };
    let st = &p.study;

    // 1. FEA stiffness locking checks (linear Quad4 shells & linear 3D solids)
    for c in &p.components {
        if !matches!(c.kind.as_str(), "fe_shell" | "fe_solid") || analysis_map::is_wired_to_any_analysis(p, c.id) {
            continue;
        }
        let el = choice(c, "element");
        let Some(info) = crate::fe::elem_info(&el) else { continue };
        let asset = c.geom.as_ref().and_then(|g| p.geometry(g.asset_id));
        let size = asset.and_then(|a| a.mesh_spec.as_ref()).map(|m| m.size).or_else(|| num(c, "size"));

        if c.kind == "fe_shell" {
            let mat = choice(c, "material");
            let nu = if mat == "Orthotropic" { num(c, "nuxy") } else { num(c, "nu") }.unwrap_or(0.33);
            if info.code == 22 {
                // ChElementShellANCF_3443: full 3D elasticity with full quadrature (4x4x2), no EAS/ANS/SRI
                let factor_note = if nu > 0.05 && nu < 0.499 {
                    let f = (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
                    format!(
                        " (at ν = {}, bending stiffness is overestimated by up to {:.0} %)",
                        crate::model::fmt_num(nu),
                        (f - 1.0) * 100.0
                    )
                } else {
                    String::new()
                };
                warn(
                    out,
                    Some(c.id),
                    format!(
                        "'ANCF shell 3443 (4-node)' uses full 3D continuum elasticity and full quadrature without EAS/ANS/SRI, so it suffers from Poisson locking{factor_note} and shear/thickness locking on thin shells. Switch to 'ANCF shell 3423 (4-node)' (has EAS + ANS), 'Reissner shell (4-node)' (has ANS), or quadratic 'ANCF shell 3833 (8-node)' for bending-dominated shells"
                    ),
                );
            } else if info.code == 20 {
                // ChElementShellReissner4: CHUSE_ANS active (transverse shear locking mitigated), CHUSE_EAS disabled
                if nu >= 0.45 {
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "'Reissner shell (4-node)' (linear Quad4) mitigates transverse shear locking via ANS, but EAS is disabled in Chrono: near incompressibility (ν = {}), membrane strains suffer volumetric/membrane locking on coarse meshes. Refine the mesh, or use 'ANCF shell 3423 (4-node)' (EAS + ANS on rectangular geometry) or quadratic 'ANCF shell 3833 (8-node)'",
                            crate::model::fmt_num(nu)
                        ),
                    );
                }
                if let Some(asset) = asset {
                    let mut warned_coarse = false;
                    let mut warned_distort = false;
                    for &ci in active_cases {
                        let env = crate::geom::eval::case_env(&p.cases, ci);
                        let cached = crate::geom::mesh::mesh_asset_ready_with_assets(asset, &env, Some(&p.geometries));
                        if !warned_coarse
                            && let (Some(sz), Some(exts)) =
                                (size.filter(|s| *s > 0.0), asset_extents_2d_3d(asset, &env, cached.as_deref()))
                        {
                            let min_span = exts[0].min(exts[1]);
                            let n_across = min_span / sz;
                            if n_across < 4.0 {
                                warned_coarse = true;
                                warn(
                                    out,
                                    Some(c.id),
                                    format!(
                                        "'Reissner shell (4-node)' (linear Quad4) has ANS for transverse shear but no EAS for membrane strains: with only ~{:.1} elements across the smaller span ({} m / {} m), in-plane bending suffers membrane parasitic shear locking. Refine the mesh (≥ 4 elements across the span), or switch to 'ANCF shell 3423 (4-node)' (EAS + ANS) or quadratic 'ANCF shell 3833 (8-node)'",
                                        n_across,
                                        crate::model::fmt_num(min_span),
                                        crate::model::fmt_num(sz)
                                    ),
                                );
                            }
                        }
                        if !warned_distort
                            && let Some(m) = cached.as_deref()
                            && let Some((ar, min_a, max_a)) = mesh_quad4_distortion(m)
                            && (ar > 5.0 || min_a < 45.0 || max_a > 135.0)
                        {
                            warned_distort = true;
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "linear Quad4 mesh has distorted elements (max aspect ratio {:.1}, corner angles {:.0}°–{:.0}°): without EAS, skewed or stretched Quad4 shells suffer trapezoidal and membrane shear locking. Use a finer/more uniform mesh or quadratic 'ANCF shell 3833 (8-node)'",
                                    ar, min_a, max_a
                                ),
                            );
                        }
                    }
                }
            }
        } else if c.kind == "fe_solid" {
            let ph = choice(c, "physics");
            if ph == "Thermal (multiphysics)" || ph.starts_with("Scalar") {
                continue;
            }
            let is_mp = ph.contains("multiphysics");
            // Multiphysics Hexa 8 (ChFieldElementHexahedron8) uses Q1P0 mean-dilatation integration against volumetric locking.
            let is_linear_no_eas = info.code == 40 || (!is_mp && info.code == 42) || info.code == 46;
            if is_linear_no_eas
                && let Some(nu) = num(c, "nu")
                && nu >= 0.45
                && nu < 0.5
            {
                let k_over_g = 2.0 * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu));
                let fix = if is_mp {
                    "switch to 'Hexa 8 (corotational)' (uses mean-dilatation integration against volumetric locking)"
                } else {
                    "switch to quadratic 'Tetra 10 (corotational)' / 'Hexa 20 (corotational)', or 'Hexa ANCF 3813' (9-parameter EAS on box geometry)"
                };
                warn(
                    out,
                    Some(c.id),
                    format!(
                        "linear '{el}' elements use full integration without EAS or B-bar and suffer severe volumetric locking near incompressibility (ν = {}, K/G ≈ {:.1}), overestimating stiffness and causing spurious pressure oscillations; {fix}",
                        crate::model::fmt_num(nu),
                        k_over_g
                    ),
                );
            }
            if let Some(asset) = asset {
                let mut warned_bend = false;
                let mut warned_aspect = false;
                for &ci in active_cases {
                    let env = crate::geom::eval::case_env(&p.cases, ci);
                    let cached = crate::geom::mesh::mesh_asset_ready_with_assets(asset, &env, Some(&p.geometries));
                    if !warned_bend
                        && (info.code == 40 || info.code == 42)
                        && let (Some(sz), Some(mut exts)) =
                            (size.filter(|s| *s > 0.0), asset_extents_2d_3d(asset, &env, cached.as_deref()))
                    {
                        exts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        let (d_min, d_max) = (exts[0], exts[2]);
                        if d_min > 0.0 && d_max / d_min >= 2.5 {
                            let n_thru = d_min / sz;
                            let locks = (info.code == 40 && n_thru < 4.5) || (info.code == 42 && n_thru < 3.0);
                            if locks {
                                warned_bend = true;
                                let alt = if is_mp {
                                    "refine the mesh (≥ 5–6 elements through thickness)"
                                } else {
                                    "switch to quadratic 'Tetra 10 (corotational)' / 'Hexa 20 (corotational)' (or 'Hexa ANCF 3813' with EAS for boxes), or refine the mesh (≥ 5–6 elements through thickness)"
                                };
                                warn(
                                    out,
                                    Some(c.id),
                                    format!(
                                        "linear '{el}' elements suffer shear (parasitic bending) locking on slender parts with coarse thickness resolution (~{:.1} elements across {} m): bending stiffness is overestimated; {alt}",
                                        n_thru,
                                        crate::model::fmt_num(d_min)
                                    ),
                                );
                            }
                        }
                    }
                    if !warned_aspect
                        && let Some(m) = cached.as_deref()
                        && let Some(ar) = mesh_solid_max_aspect(m)
                        && ar > 10.0
                    {
                        warned_aspect = true;
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "linear solid mesh has severely stretched elements (max edge-length aspect ratio {:.1}), amplifying shear locking and stiffness ill-conditioning; refine the mesh or use quadratic elements ('Tetra 10' / 'Hexa 20')",
                                ar
                            ),
                        );
                    }
                }
            }
        }
    }

    // 2. Timestepper, solver & contact numerical artifacts
    let linearized_forced = crate::assemble::needs_linearized_euler(p).is_some();
    let has_deforming_fe =
        p.components.iter().any(|c| !analysis_map::is_wired_to_any_analysis(p, c.id) && fe_is_deforming(c));
    let has_contact = p.components.iter().any(crate::scope::has_contact);

    if st.kind == StudyKind::Transient {
        if st.integrator == crate::model::Integrator::EulerImplicitLinearized && !linearized_forced && has_deforming_fe
        {
            warn(
                out,
                None,
                "Run Setup: 'Euler implicit, linearized' is first-order and takes only one linear solve per step: on flexible (FEA) parts it introduces strong artificial numerical damping on vibrations and drops finite-rotation centripetal terms (draining energy/spin in rotating or large-deflection parts). Switch to 'HHT-α' (second-order, recommended for FEA) in Run Setup unless contact/limits require linearized Euler".into(),
            );
        }
        if st.integrator == crate::model::Integrator::Newmark && !linearized_forced && (has_deforming_fe || has_contact)
        {
            warn(
                out,
                None,
                "Run Setup: Newmark (γ = 0.6, β = 0.32) is first-order accurate (γ > 0.5) and introduces moderate low-frequency amplitude damping with limited high-frequency dissipation (ρ_∞ ≈ 0.83), so unresolved FEA mesh modes and contact impacts can still ring while resolved vibrations slowly decay. Choose 'HHT-α' (α = −0.2, second-order with stronger high-frequency damping) in Run Setup, or add small Rayleigh stiffness damping β".into(),
            );
        }
        if let Some(g) = st.newmark_gamma
            && (!g.is_finite() || !(0.5..=1.0).contains(&g))
        {
            out.push(Issue {
                error: true,
                comp: None,
                conn: None,
                msg: format!("Run Setup: Newmark gamma must be in [0.5, 1.0] (got {g}): set a value in [0.5, 1.0] or leave default"),
            });
        }
        if let Some(b) = st.newmark_beta
            && (!b.is_finite() || !(0.0..=1.0).contains(&b))
        {
            out.push(Issue {
                error: true,
                comp: None,
                conn: None,
                msg: format!("Run Setup: Newmark beta must be in [0.0, 1.0] (got {b}): set a value in [0.0, 1.0] or leave default"),
            });
        }
        if st.integrator != crate::model::Integrator::EulerImplicitLinearized && !linearized_forced {
            if st.max_iters > 0 && st.max_iters <= 2 {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup: max Newton iterations is set to {}, which stops nonlinear/implicit iterations before convergence and causes constraint drift and artificial energy error; raise 'Max Newton iterations' to at least 10 (typically 10–30)",
                        st.max_iters
                    ),
                );
            }
            if st.tol >= 1e-2 {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup: absolute Newton tolerance {} is very loose and terminates iterations early, causing artificial stiction/damping and residual errors on small motions; use 0 (default 1e-3 for HHT/Newmark, 1e-6 for Euler implicit) or 1e-4–1e-6",
                        crate::model::fmt_sci(st.tol)
                    ),
                );
            } else if st.tol > 0.0 && st.tol <= 1e-9 && has_deforming_fe {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup: absolute Newton tolerance {} is rarely reached by FEA stiffness conditioning and forces every step to run all {} Newton iterations; use 0 (default 1e-3 for HHT/Newmark, 1e-6 for Euler implicit) or 1e-6–1e-4",
                        crate::model::fmt_sci(st.tol),
                        st.max_iters
                    ),
                );
            }
        }
        let eff_euler = linearized_forced
            || matches!(
                st.integrator,
                crate::model::Integrator::EulerImplicitLinearized | crate::model::Integrator::EulerImplicit
            );
        if st.contact_method == crate::model::ContactMethod::Smc && st.stiff_contact && eff_euler {
            let elastic_impact = p.components.iter().any(|c| {
                let is_collider = (c.kind == "body" && flag(c, "collide"))
                    || matches!(c.kind.as_str(), "floor" | "heightfield" | "particle_cloud" | "granular");
                let fe_collider =
                    matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid") && choice(c, "contact") != "None";
                (is_collider && num(c, "restitution").is_some_and(|e| e >= 0.5))
                    || (fe_collider && num(c, "contact_restitution").is_some_and(|e| e >= 0.5))
            });
            if elastic_impact {
                warn(
                    out,
                    None,
                    "Run Setup: stiff (implicit) SMC contact with a first-order Euler integrator adds strong numerical damping during impacts, artificially reducing restitution (set ≥ 0.5) unless the time step resolves the contact duration. Use 'HHT-α', a smaller time step, or switch off stiff contact when explicit stability permits".into(),
                );
            }
        }
        if st.contact_method == crate::model::ContactMethod::Nsc {
            for c in p.components.iter().filter(|c| c.kind == "body" && flag(c, "collide") && !flag(c, "fixed")) {
                let Some(v0) = initial_speed(p, c) else { continue };
                let mu = num(c, "friction").unwrap_or(0.3);
                if v0 > 0.5 && mu * v0 > 0.3 {
                    let vn_est = mu * v0 / (1.0 + 3.5 * mu * mu);
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "NSC contact with fast sliding (v₀ ≈ {:.2} m/s, μ = {}): Anitescu–Tasora convexified friction-cone relaxation creates an artificial normal separation speed v_n ≈ {:.2} m/s and ballistic hopping on contact. Switch to SMC contact in Run Setup when sliding must follow Coulomb's law without lift-off",
                            v0,
                            crate::model::fmt_num(mu),
                            vn_est
                        ),
                    );
                }
            }
        }
        // Undersampled harmonic or pulse mechanical excitations
        if st.dt > 0.0 {
            let eff_mech_dt =
                if st.substeps.mech_dt > 0.0 && st.substeps.mech_dt < st.dt { st.substeps.mech_dt } else { st.dt };
            for c in &p.components {
                if crate::circuit::is_circuit(&c.kind)
                    || crate::gas::is_gas(&c.kind)
                    || crate::cfd::defs::is_cfd(&c.kind)
                    || crate::sph::is_sph(&c.kind)
                    || crate::thermal_net::is_thermal(&c.kind)
                    || crate::chem::is_chem(&c.kind)
                    || crate::acoustics1d::is_acoustics1d(&c.kind)
                {
                    continue;
                }
                for val in c.params.values() {
                    let Value::Func(spec) = val else { continue };
                    match spec {
                        crate::model::FnSpec::Sine { amp, freq, .. } if *freq > 0.0 && amp.abs() > 0.0 => {
                            let steps_per_cycle = 1.0 / (freq * st.dt);
                            if steps_per_cycle < 10.0 {
                                warn(
                                    out,
                                    Some(c.id),
                                    format!(
                                        "sine excitation at {} Hz has only {:.1} steps per cycle at dt = {} s, causing artificial amplitude attenuation, phase lag or aliasing; use dt ≤ {} s (≥ 20 steps per cycle)",
                                        crate::model::fmt_num(*freq),
                                        steps_per_cycle,
                                        crate::model::fmt_num(st.dt),
                                        crate::model::fmt_sci(1.0 / (20.0 * freq))
                                    ),
                                );
                                break;
                            }
                        }
                        crate::model::FnSpec::Pulse { t_on, t_off, value } if *t_off > *t_on && value.abs() > 0.0 => {
                            let width = t_off - t_on;
                            if st.dt > 0.5 * width {
                                warn(
                                    out,
                                    Some(c.id),
                                    format!(
                                        "pulse excitation of width {} s is under-resolved at dt = {} s (< 2 steps across the pulse, so the impulse may be distorted or missed); use dt ≤ {} s",
                                        crate::model::fmt_num(width),
                                        crate::model::fmt_num(st.dt),
                                        crate::model::fmt_sci(width / 5.0)
                                    ),
                                );
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
            // Physics-based Run Setup timestepping warnings (respecting Per-physics time steps)
            let mut warned_dem_dt = false;
            let has_dem = p.components.iter().any(|c| matches!(c.kind.as_str(), "particle_cloud" | "granular"));
            if has_dem {
                let r_min = p
                    .components
                    .iter()
                    .filter(|c| matches!(c.kind.as_str(), "particle_cloud" | "granular"))
                    .filter_map(|c| num(c, "radius").filter(|r| r.is_finite() && *r > 0.0))
                    .fold(None, |acc: Option<f64>, r| Some(acc.map_or(r, |x| x.min(r))));
                let dem_lim =
                    if st.contact_method == crate::model::ContactMethod::Nsc { 0.01 + 1e-9 } else { 5e-3 + 1e-9 };
                let gravity_tunnel = eff_mech_dt > 5e-3 + 1e-9
                    && r_min.is_some_and(|r| 0.5 * 9.81 * eff_mech_dt * eff_mech_dt > 0.25 * r);
                if eff_mech_dt > dem_lim || gravity_tunnel {
                    warned_dem_dt = true;
                    warn(
                        out,
                        None,
                        format!(
                            "Run Setup: effective mechanics time step ({} s) is large for DEM / granular particle collisions (particles can tunnel through surfaces or bounce unstably); lower 'Time step' (typically ≤ 1–2 ms) or set 'Per-physics time steps → Mechanics / Contact / DEM' (e.g. 0.001 s) to sub-step collisions without slowing down CFD or other physics",
                            crate::model::fmt_num(eff_mech_dt)
                        ),
                    );
                }
            }
            if !warned_dem_dt {
                let contact_count = p
                    .components
                    .iter()
                    .filter(|c| {
                        (c.kind == "body" && flag(c, "collide"))
                            || matches!(c.kind.as_str(), "floor" | "heightfield" | "conveyor")
                            || (matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid")
                                && choice(c, "contact") != "None")
                    })
                    .count();
                let contact_lim = match st.contact_method {
                    crate::model::ContactMethod::Nsc => 0.02 + 1e-9,
                    crate::model::ContactMethod::Smc => {
                        if st.stiff_contact {
                            0.01 + 1e-9
                        } else {
                            5e-3 + 1e-9
                        }
                    }
                };
                if contact_count >= 2 && eff_mech_dt > contact_lim {
                    warn(
                        out,
                        None,
                        format!(
                            "Run Setup: effective mechanics time step ({} s) is large for {} contact ({contact_count} contact-enabled parts), which can cause interpenetration, tunneling or unphysical bounce; lower 'Time step' or set 'Per-physics time steps → Mechanics / Contact / DEM'",
                            crate::model::fmt_num(eff_mech_dt),
                            if st.contact_method == crate::model::ContactMethod::Nsc { "NSC" } else { "SMC" }
                        ),
                    );
                }
            }
            for c in p.components.iter().filter(|c| c.kind == "motor_rot" && choice(c, "mode") == "Speed") {
                let fn_spec = match c.params.get("fn") {
                    Some(Value::Func(spec)) => Some(spec),
                    None => library::def(&c.kind).and_then(|d| d.param("fn")).and_then(|d| match &d.default {
                        Value::Func(spec) => Some(spec),
                        _ => None,
                    }),
                    _ => None,
                };
                if let Some(crate::model::FnSpec::Const { v }) = fn_spec
                    && v.is_finite()
                    && v.abs() * eff_mech_dt > 1.0
                {
                    let step_rad = v.abs() * eff_mech_dt;
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "rotational motor turns {:.0}° ({:.2} rad) per mechanics step at |ω| = {} rad/s and dt = {} s (> 57°/step); use a smaller 'Time step' (≤ 10–15°/step) or set 'Per-physics time steps → Mechanics / Contact / DEM'",
                            step_rad.to_degrees(),
                            step_rad,
                            crate::model::fmt_num(v.abs()),
                            crate::model::fmt_num(eff_mech_dt)
                        ),
                    );
                }
            }
            if st.t_end > 0.0 && st.t_end / st.dt < 5.0 {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup: fewer than 5 time steps cover the transient (t_end / dt = {:.1} with t_end = {} s, dt = {} s); reduce 'Time step' or increase 'End time'",
                        st.t_end / st.dt,
                        crate::model::fmt_num(st.t_end),
                        crate::model::fmt_num(st.dt)
                    ),
                );
            }
            if st.substeps.cfd_dt > 0.0 && st.out_dt > 0.0 && st.substeps.cfd_dt > st.out_dt * 2.0 {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup → Per-physics time steps: CFD time step ({} s) is more than 2× the output interval ({} s), so fluid fields will appear stepped between CFD exchanges",
                        crate::model::fmt_num(st.substeps.cfd_dt),
                        crate::model::fmt_num(st.out_dt)
                    ),
                );
            }
            let eff_dt = |sub: f64| if sub > 0.0 { sub } else { st.dt };
            let eff_cfd_dt = eff_dt(st.substeps.cfd_dt);
            let eff_gas_dt = eff_dt(st.substeps.gas_dt);
            let eff_hyd_dt = eff_dt(st.substeps.hyd_dt);
            let eff_mag_dt = eff_dt(st.substeps.mag_dt);
            let eff_ctl_dt = eff_dt(st.substeps.control_dt);
            // A.1 Vehicles (wheeled tire models ≤ 5 ms, tracked shoes ≤ 2 ms)
            let has_tracked = p.components.iter().any(|c| c.kind == "vehicle_tracked");
            let has_wheeled = p
                .components
                .iter()
                .any(|c| matches!(c.kind.as_str(), "vehicle_wheeled" | "vehicle_custom" | "vehicle_json"));
            if has_tracked && eff_mech_dt > 2e-3 + 1e-9 {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup: effective mechanics time step ({} s) is large for a tracked vehicle (recommended ≤ 2 ms for track-shoe contact and driveline stability); lower 'Time step' or set 'Per-physics time steps → Mechanics / Contact / DEM'",
                        crate::model::fmt_num(eff_mech_dt)
                    ),
                );
            } else if has_wheeled && eff_mech_dt > 5e-3 + 1e-9 {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup: effective mechanics time step ({} s) is large for a wheeled vehicle tire model (recommended ≤ 5 ms for tire slip and suspension stability); lower 'Time step' or set 'Per-physics time steps → Mechanics / Contact / DEM'",
                        crate::model::fmt_num(eff_mech_dt)
                    ),
                );
            }
            // A.3 Electrical circuit switching resolution, aliasing & sampled-data controller stepping
            // (fixed cs.step > 0 vs literal fsw/freq and BackwardEuler/Trapezoidal are also checked in circuit::link::validate)
            let cs = &st.circuit;
            let eval_max_pos = |c: &crate::model::Component, key: &str| -> Option<f64> {
                let mut best: Option<f64> = None;
                for &ci in active_cases {
                    let q = crate::assemble::P { comp: c, project: p, case: ci };
                    if let Ok(v) = q.num(key)
                        && v.is_finite()
                        && v > 0.0
                    {
                        best = Some(best.map_or(v, |b| b.max(v)));
                    }
                }
                best.or_else(|| num(c, key).filter(|v| v.is_finite() && *v > 0.0))
            };
            let eval_min_pos = |c: &crate::model::Component, key: &str| -> Option<f64> {
                let mut best: Option<f64> = None;
                for &ci in active_cases {
                    let q = crate::assemble::P { comp: c, project: p, case: ci };
                    if let Ok(v) = q.num(key)
                        && v.is_finite()
                        && v > 0.0
                    {
                        best = Some(best.map_or(v, |b| b.min(v)));
                    }
                }
                best.or_else(|| num(c, key).filter(|v| v.is_finite() && *v > 0.0))
            };
            let sw_info = |c: &crate::model::Component| -> Option<(f64, &'static str, bool)> {
                // Returns (max_freq_hz, label, already_checked_literal_step_in_circuit_validate)
                match c.kind.as_str() {
                    "el_half_bridge" | "el_hbridge" | "el_inverter3" if choice(c, "model").starts_with("Switching") => {
                        let fsw = eval_max_pos(c, "fsw")?;
                        let literal = matches!(c.params.get("fsw"), Some(Value::Num(_)) | None);
                        Some((fsw, "switching", literal))
                    }
                    "el_pwm" => {
                        let fsw = eval_max_pos(c, "fsw")?;
                        let literal = matches!(c.params.get("fsw"), Some(Value::Num(_)) | None);
                        Some((fsw, "PWM switching", literal))
                    }
                    "el_vsource" | "el_isource" if choice(c, "wave") == "Pulse" => {
                        let per = eval_min_pos(c, "period")?;
                        Some((1.0 / per, "pulse", false))
                    }
                    "el_clock" => {
                        let freq = eval_max_pos(c, "freq")?;
                        Some((freq, "clock", false))
                    }
                    "el_pattern" => {
                        let fbit = eval_max_pos(c, "f_bit")?;
                        Some((fbit, "digital bit-rate", false))
                    }
                    _ => None,
                }
            };
            let t_sample = if st.out_dt > 0.0 { st.out_dt } else { st.dt };
            let mut has_fast_sw = false;
            for c in &p.components {
                let Some((f_sw, label, literal_step_checked)) = sw_info(c) else { continue };
                has_fast_sw = true;
                // 1) Fixed circuit step vs switching period (covers parametric fsw + Pulse/clock/pattern not checked by circuit::link::validate)
                if !cs.adaptive && cs.step > 0.0 && !literal_step_checked {
                    let spp = 1.0 / (f_sw * cs.step);
                    if spp < 10.0 {
                        let alias_note = if spp < 2.0 {
                            " (below Nyquist — severe aliasing)"
                        } else {
                            ", risking aliasing, duty-cycle distortion and switching-ripple error"
                        };
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "fixed circuit step {} s resolves only {:.2} steps per {} Hz {label} period{alias_note}; set circuit step to 0 (automatic), ≤ {} s, or enable adaptive stepping",
                                crate::model::fmt_sci(cs.step),
                                spp,
                                crate::model::fmt_num(f_sw),
                                crate::model::fmt_sci(1.0 / (20.0 * f_sw))
                            ),
                        );
                    }
                }
                // 2) Recorded output sampling interval (or macro study dt) vs Nyquist limit of switching frequency
                if t_sample > 0.0 {
                    let samples_per_period = 1.0 / (f_sw * t_sample);
                    if samples_per_period < 2.0 - 1e-9 {
                        let step_kind = if st.out_dt > 0.0 { "output interval" } else { "time step" };
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "{label} frequency {} Hz (period {} s) exceeds the Nyquist limit ({} Hz) of the transient {step_kind} {} s ({:.2} samples/period): recorded instantaneous voltage/current/power channels may alias; reduce 'Output interval' (and 'Time step' if larger) to ≤ {} s (≥ 2 samples/period, or ≤ {} s for ≥ 10 samples/period to resolve ripple), or use micro-step integrated channels ('energy delivered', 'total loss (average)', ammeter 'energy') for power and efficiency",
                                crate::model::fmt_num(f_sw),
                                crate::model::fmt_sci(1.0 / f_sw),
                                crate::model::fmt_num(0.5 / t_sample),
                                crate::model::fmt_sci(t_sample),
                                samples_per_period,
                                crate::model::fmt_sci(0.5 / f_sw),
                                crate::model::fmt_sci(0.1 / f_sw),
                            ),
                        );
                    }
                }
            }
            if !cs.adaptive && cs.step == 0.0 && cs.sw_points < 5.0 && has_fast_sw {
                warn(
                    out,
                    None,
                    format!(
                        "Run Setup → Electrical circuits: 'Steps per switching period' ({}) is below 5 with adaptive stepping off, which aliases switching ripple and duty cycle; raise it to ≥ 20 or enable 'Adaptive circuit step'",
                        crate::model::fmt_num(cs.sw_points)
                    ),
                );
            }
            if !cs.adaptive && cs.step > 0.0 {
                for c in p.components.iter().filter(|c| {
                    matches!(c.kind.as_str(), "el_foc" | "el_vhz" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl")
                }) {
                    if let Some(ts) = num(c, "ts").filter(|t| *t > 0.0)
                        && cs.step > 0.5 * ts
                    {
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "fixed circuit step ({} s) under-resolves controller sampling period ts = {} s; enable 'Adaptive circuit step' or set a smaller 'Circuit step' in Run Setup → Circuit",
                                crate::model::fmt_sci(cs.step),
                                crate::model::fmt_sci(ts)
                            ),
                        );
                    }
                }
            }
            // A.4 1D Gas Dynamics: high-speed engine cylinder / rotary rotor angle resolution
            for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "gas_cylinder" | "gas_rotary_rotor")) {
                if let Some(rpm) = num(c, "rpm").filter(|r| r.is_finite() && *r > 0.0)
                    && eff_gas_dt * rpm / 60.0 > 0.1
                {
                    let deg = eff_gas_dt * rpm * 6.0;
                    let noun = if c.kind == "gas_rotary_rotor" { "eccentric" } else { "crank" };
                    let evt = if c.kind == "gas_rotary_rotor" { "port events" } else { "valve events" };
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "gas time step ({} s) spans {:.0}° of {noun} angle at {} rpm (> 36°/step), under-resolving {evt} and combustion; lower 'Time step' or set 'Per-physics time steps → Gas dynamics'",
                            crate::model::fmt_num(eff_gas_dt),
                            deg,
                            crate::model::fmt_num(rpm)
                        ),
                    );
                }
            }
            // A.5 Hydraulics / Water Hammer: wave pipe step resolution
            for c in p
                .components
                .iter()
                .filter(|c| c.kind == "hyd_pipe" && choice(c, "mode") == crate::hyd::defs::PIPE_MODES[1])
            {
                if eff_hyd_dt > 0.05 + 1e-9 {
                    warn(
                        out,
                        Some(c.id),
                        format!(
                            "hydraulics time step ({} s) is coarse for method-of-characteristics water-hammer wave propagation; lower 'Time step' or set 'Per-physics time steps → Hydraulics'",
                            crate::model::fmt_num(eff_hyd_dt)
                        ),
                    );
                }
            }
            // A.6 CFD strong coupling vs cfd_dt & resolved rotor angular step
            if st.substeps.cfd_dt > 0.0
                && p.components.iter().any(|c| c.kind == "cfd_domain" && num(c, "fsi_iter").is_some_and(|v| v > 1.0))
            {
                warn(
                    out,
                    None,
                    "Run Setup → Per-physics time steps: strong FSI coupling (fsi_iter > 1) always exchanges at the macro Study time step, so 'CFD exchange' is ignored".into(),
                );
            }
            for c in p
                .components
                .iter()
                .filter(|c| c.kind == "cfd_rotor" && !choice(c, "model").starts_with("Actuator disk"))
            {
                let shaft_wired = p.connections.iter().any(|x| {
                    (x.a.comp == c.id && x.a.interface == "shaft") || (x.b.comp == c.id && x.b.interface == "shaft")
                });
                if shaft_wired {
                    if let Some(rpm) = num(c, "rpm_max").filter(|r| r.is_finite() && *r > 0.0)
                        && rpm / 60.0 * eff_cfd_dt > 0.25
                    {
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "resolved rotor turns {:.0}° per CFD exchange step ({} s at {} rpm): shaft torque/speed exchange is coarse; lower 'Time step' or set 'Per-physics time steps → CFD exchange'",
                                rpm * 6.0 * eff_cfd_dt,
                                crate::model::fmt_num(eff_cfd_dt),
                                crate::model::fmt_num(rpm)
                            ),
                        );
                    }
                } else {
                    let rpm_spec = match c.params.get("rpm") {
                        Some(Value::Func(spec)) => Some(spec),
                        None => library::def(&c.kind).and_then(|d| d.param("rpm")).and_then(|d| match &d.default {
                            Value::Func(spec) => Some(spec),
                            _ => None,
                        }),
                        _ => None,
                    };
                    if let Some(crate::model::FnSpec::Const { v }) = rpm_spec
                        && v.is_finite()
                        && v.abs() / 60.0 * eff_cfd_dt > 0.5
                    {
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "resolved rotor turns {:.0}° per CFD exchange step ({} s at {} rpm): lower 'Time step' or set 'Per-physics time steps → CFD exchange'",
                                v.abs() * 6.0 * eff_cfd_dt,
                                crate::model::fmt_num(eff_cfd_dt),
                                crate::model::fmt_num(v.abs())
                            ),
                        );
                    }
                }
            }
            // A.7 Control blocks (ctl_filter, ctl_delay, ctl_pll)
            for c in &p.components {
                match c.kind.as_str() {
                    "ctl_filter" if matches!(choice(c, "filter_type").as_str(), "1st-order LP" | "1st-order HP") => {
                        if let Some(tau) = num(c, "tau").filter(|t| t.is_finite() && *t > 0.0)
                            && eff_ctl_dt > 0.5 * tau
                        {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "control sample step ({} s) exceeds 0.5·τ (τ = {} s), under-resolving the filter dynamics; lower 'Time step' or set 'Per-physics time steps → Control blocks'",
                                    crate::model::fmt_num(eff_ctl_dt),
                                    crate::model::fmt_num(tau)
                                ),
                            );
                        }
                    }
                    "ctl_delay" => {
                        if let Some(tau) = num(c, "tau").filter(|t| t.is_finite() && *t > 0.0)
                            && eff_ctl_dt > tau
                        {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "control sample step ({} s) exceeds the transport delay τ = {} s; lower 'Time step' or set 'Per-physics time steps → Control blocks'",
                                    crate::model::fmt_num(eff_ctl_dt),
                                    crate::model::fmt_num(tau)
                                ),
                            );
                        }
                    }
                    "ctl_pll" => {
                        if let Some(f_nom) = num(c, "f_nom").filter(|f| f.is_finite() && *f > 0.0)
                            && eff_ctl_dt * f_nom > 0.2
                        {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "control sample step ({} s) gives fewer than 5 samples per {} Hz AC cycle for the SRF-PLL (aliasing); lower 'Time step' or set 'Per-physics time steps → Control blocks'",
                                    crate::model::fmt_num(eff_ctl_dt),
                                    crate::model::fmt_num(f_nom)
                                ),
                            );
                        }
                    }
                    _ => {}
                }
            }
            // A.8 Magnetics (mag_domain_* AC transient sinusoidal excitation)
            let has_mag_dom = p
                .components
                .iter()
                .any(|c| matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d"));
            if has_mag_dom {
                for c in p.components.iter().filter(|c| matches!(c.kind.as_str(), "mag_mmf" | "mag_winding")) {
                    for key in ["i_src", "mmf"] {
                        if let Some(Value::Func(crate::model::FnSpec::Sine { amp, freq, .. })) = c.params.get(key)
                            && *freq > 0.0
                            && amp.abs() > 0.0
                            && freq * eff_mag_dt > 0.15
                        {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "magnetics time step ({} s) gives only {:.1} steps per {} Hz electrical cycle (< 7 steps/cycle); lower 'Time step' or set 'Per-physics time steps → Magnetics'",
                                    crate::model::fmt_num(eff_mag_dt),
                                    1.0 / (freq * eff_mag_dt),
                                    crate::model::fmt_num(*freq)
                                ),
                            );
                            break;
                        }
                    }
                }
            }
        }
    }

    if st.kind == StudyKind::Static && !st.static_nonlinear {
        for c in &p.components {
            if analysis_map::is_wired_to_any_analysis(p, c.id) {
                continue;
            }
            let reason = match c.kind.as_str() {
                "fe_solid" if choice(c, "physics") == "Hyperelastic Neo-Hookean (multiphysics)" => {
                    Some("hyperelastic Neo-Hookean material requires nonlinear iterations")
                }
                "fe_solid"
                    if matches!(
                        choice(c, "physics").as_str(),
                        "Elastoplastic J2 (multiphysics)"
                            | "Hyperelastic Mooney-Rivlin (multiphysics)"
                            | "Hyperelastic Ogden (multiphysics)"
                            | "Signorini (multiphysics)"
                    ) =>
                {
                    Some("J2 plasticity / hyperelasticity requires nonlinear iterations")
                }
                "fe_solid" if choice(c, "element") == "Hexa ANCF 3813_9" && choice(c, "plasticity") != "None" => {
                    Some("elastoplasticity requires nonlinear load-stepping")
                }
                "fe_line" if choice(c, "element") == "IGA beam (Cosserat rod)" && flag(c, "plastic") => {
                    Some("elastoplastic beam sections require nonlinear load-stepping")
                }
                "fe_line" if choice(c, "element") == "ANCF cable" => Some(
                    "ANCF cables lack transverse geometric stiffness in an undeformed linear static solve (risking a singular tangent matrix)",
                ),
                _ => None,
            };
            if let Some(why) = reason {
                warn(
                    out,
                    Some(c.id),
                    format!(
                        "linear Static study ignores nonlinear/geometric stiffness here ({why}); enable 'Nonlinear static' in Run Setup"
                    ),
                );
            }
        }
    }

    if st.kind == StudyKind::Frequency && st.loss_factor <= 0.0 {
        let has_mech_system = p.components.iter().any(|c| {
            matches!(c.kind.as_str(), "body" | "shaft" | "fe_line" | "fe_shell" | "fe_solid")
                && !analysis_map::is_wired_to_any_analysis(p, c.id)
        });
        let has_mech_loads = p.components.iter().any(|c| library::HARMONIC_LOADS.iter().any(|(k, _, _)| *k == c.kind));
        let has_mech_damping = p.components.iter().any(component_damping_active);
        if has_mech_system && has_mech_loads && !has_mech_damping {
            warn(
                out,
                None,
                "Run Setup: frequency-domain study has zero structural loss factor (η = 0) and no mechanical damping: sweep frequencies near natural resonances become singular or produce unbounded artificial spikes. Set a small loss factor (e.g. η = 0.01–0.02) in Run Setup or add Rayleigh damping".into(),
            );
        }
    }

    // 3. Peridynamics explicit CFL time-step limit
    if st.kind == StudyKind::Transient && st.dt > 0.0 {
        let eff_mech_dt =
            if st.substeps.mech_dt > 0.0 && st.substeps.mech_dt < st.dt { st.substeps.mech_dt } else { st.dt };
        let q_env = first_case;
        for c in p.components.iter().filter(|c| c.kind == "peri_solid") {
            let mat = choice(c, "material");
            let q = crate::assemble::P { comp: c, project: p, case: q_env };
            let spacing = q.num("spacing").ok().filter(|v| *v > 0.0);
            let rho = q.num("density").ok().filter(|v| *v > 0.0);
            let Some(spacing) = spacing else { continue };
            if mat == "Liquid (ChMatterPeriLiquid)" {
                if let Ok(pstiff) = q.num("pstiff")
                    && pstiff > 0.0
                {
                    let c_sound = pstiff.sqrt();
                    let h_lim = 0.4 * spacing / c_sound;
                    if eff_mech_dt > h_lim {
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "explicit peridynamic liquid step dt = {} s exceeds the acoustic CFL stability limit 0.4·spacing/√pstiff ≈ {} s (c = {:.1} m/s, spacing = {} m), risking numerical blow-up or artificial pressure oscillations; use dt ≤ {} s (or 'Per-physics time steps → Mechanics / Contact / DEM'), a larger particle spacing, or a smaller pressure stiffness",
                                crate::model::fmt_num(eff_mech_dt),
                                crate::model::fmt_sci(h_lim),
                                c_sound,
                                crate::model::fmt_num(spacing),
                                crate::model::fmt_sci(h_lim)
                            ),
                        );
                    }
                }
            } else if mat == "Bond-based (ChMatterPeriBB)" || mat.starts_with("Linear elastic state-based") {
                let nu = if mat.starts_with("Bond-based") { 0.25 } else { q.num("nu").unwrap_or(0.25) };
                if let (Some(rho), Ok(e)) = (rho, q.num("E"))
                    && e > 0.0
                    && (0.0..0.5).contains(&nu)
                {
                    let c_p = (e * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))).sqrt();
                    let h_lim = 0.8 * spacing / c_p;
                    if eff_mech_dt > h_lim {
                        let h_rec = 0.5 * spacing / c_p;
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "explicit peridynamic solid step dt = {} s exceeds the P-wave lattice CFL limit (~0.8·spacing/c_P ≈ {} s, c_P ≈ {:.0} m/s, spacing = {} m), which causes numerical instability; use dt ≤ {} s (or 'Per-physics time steps → Mechanics / Contact / DEM'), larger particle spacing, softer modulus, or 'Bond-based implicit (ChMatterPeriBBimplicit)'",
                                crate::model::fmt_num(eff_mech_dt),
                                crate::model::fmt_sci(h_lim),
                                c_p,
                                crate::model::fmt_num(spacing),
                                crate::model::fmt_sci(h_rec)
                            ),
                        );
                    }
                }
            } else if mat.starts_with("Springs") || mat.starts_with("Breakable springs") {
                if let (Some(rho), Ok(k_bond)) = (rho, q.num("k"))
                    && k_bond > 0.0
                {
                    // For a cubic lattice with 18-neighbor horizon (~1.6·spacing), C11 = 3·k/spacing
                    // gives P-wave speed c_P = sqrt(C11 / rho) = sqrt(3·k / (rho·spacing)).
                    let c_p = (3.0 * k_bond / (rho * spacing)).sqrt();
                    let h_lim = 0.8 * spacing / c_p;
                    if eff_mech_dt > h_lim {
                        let h_rec = 0.5 * spacing / c_p;
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "explicit peridynamic springs step dt = {} s exceeds the P-wave lattice CFL limit (~0.8·spacing/c_P ≈ {} s, c_P ≈ {:.0} m/s, spacing = {} m), which causes numerical instability; use dt ≤ {} s (or 'Per-physics time steps → Mechanics / Contact / DEM'), larger particle spacing, or softer bond stiffness k",
                                crate::model::fmt_num(eff_mech_dt),
                                crate::model::fmt_sci(h_lim),
                                c_p,
                                crate::model::fmt_num(spacing),
                                crate::model::fmt_sci(h_rec)
                            ),
                        );
                    }
                }
            }
        }
    }
}

/// Damping ratio ζ of a linear spring-dashpot contact (m·x'' + c·x' + k·x = 0, c = 2·ζ·√(m·k)) that gives the
/// coefficient of restitution `cr` when the contact force may not become attractive (Schwager and Pöschel 2007):
/// −ln(cr) = 2·θ·cot(θ), ζ = cos(θ) for cr ≥ e⁻², −ln(cr) = 2·τ·coth(τ), ζ = cosh(τ) below; the same relation as
/// Chrono's SMC contact (ChContactSMC, restitution limited to ≥ 0.01). Solved by Newton iteration on q = θ².
fn smc_damping_ratio(cr: f64) -> f64 {
    if cr >= 1.0 {
        return 0.0;
    }
    let target = -cr.max(0.01).ln();
    let mut q = (std::f64::consts::PI / target).atan().powi(2);
    for _ in 0..50 {
        let (g, dg) = if q > 1e-6 {
            let x = q.sqrt();
            let cot = 1.0 / x.tan();
            (2.0 * x * cot, (cot - x * (1.0 + cot * cot)) / x)
        } else if q < -1e-6 {
            let x = (-q).sqrt();
            let coth = 1.0 / x.tanh();
            (2.0 * x * coth, -(coth - x * (coth * coth - 1.0)) / x)
        } else {
            (2.0 - 2.0 * q / 3.0, -2.0 / 3.0 - 4.0 * q / 45.0)
        };
        let dq = (g - target) / dg;
        q -= dq;
        if dq.abs() < 1e-12 * (1.0 + q.abs()) {
            break;
        }
    }
    if q >= 0.0 { q.sqrt().cos() } else { (-q).sqrt().cosh() }
}

/// Unit tangents along the curve features of a 1D part (lines, polyline segments; arcs and helices sampled every few
/// degrees). Imported point files are not read (no tangents).
fn curve_tangents(features: &[crate::fe::Feature]) -> Vec<[f64; 3]> {
    use crate::fe::Shape;
    use crate::fe::geom::{add, cross, dot, scale, sub, unit};
    let mut t: Vec<[f64; 3]> = vec![];
    for f in features {
        match &f.shape {
            Shape::Line { a, b } => t.push(unit(sub(*b, *a))),
            Shape::Polyline { pts } => t.extend(pts.windows(2).map(|w| unit(sub(w[1], w[0])))),
            Shape::Arc { start, center, axis, angle } => {
                let (ax, r0) = (unit(*axis), sub(*start, *center));
                let t0 = cross(ax, r0);
                let n = ((angle.abs() / 3.0).ceil() as usize).max(1);
                for i in 0..=n {
                    // Rodrigues rotation of the tangent at the start about the axis
                    let (sn, c) = (angle.to_radians() * i as f64 / n as f64).sin_cos();
                    t.push(unit(add(add(scale(t0, c), scale(cross(ax, t0), sn)), scale(ax, dot(ax, t0) * (1.0 - c)))));
                }
            }
            Shape::Helix { axis, radius, pitch, turns, .. } => {
                let fr = crate::fe::geom::frame_z(*axis);
                let n = ((turns.abs() * 72.0).ceil() as usize).max(8);
                for i in 0..=n {
                    let th = std::f64::consts::TAU * turns * i as f64 / n as f64;
                    let local = [-radius * th.sin(), radius * th.cos(), pitch / std::f64::consts::TAU];
                    t.push(unit(crate::fe::geom::mat_t_vec(fr, local)));
                }
            }
            _ => {}
        }
    }
    t.retain(|v| v.iter().all(|x| x.is_finite()));
    t
}

fn active_case_indices(p: &Project) -> Vec<usize> {
    let mut v: Vec<usize> = p.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| i).collect();
    if v.is_empty() {
        v.push(0);
    }
    v
}

fn collect_profile_ids(p: &Project, seed: Vec<u32>) -> HashSet<u32> {
    fn walk_feats(feats: &[crate::geom::GeomFeature], stack: &mut Vec<u32>) {
        for f in feats {
            match &f.shape {
                crate::geom::GeomOp::Extrude2D { profile, .. } | crate::geom::GeomOp::Revolve2D { profile, .. } => {
                    match profile.as_ref() {
                        crate::geom::ExtrudeTarget::Profile { asset_id, .. } => stack.push(*asset_id),
                        crate::geom::ExtrudeTarget::Inline { features } => walk_feats(features, stack),
                    }
                }
                _ => {}
            }
        }
    }
    let mut reached = HashSet::new();
    let mut stack = seed;
    while let Some(aid) = stack.pop() {
        if !reached.insert(aid) {
            continue;
        }
        if let Some(a) = p.geometry(aid) {
            walk_feats(&a.features, &mut stack);
        }
    }
    reached
}

fn all_referenced_params(p: &Project) -> Vec<String> {
    let mut v = p.referenced_params();
    let top_assets =
        collect_profile_ids(p, p.components.iter().filter_map(|c| c.geom.as_ref().map(|g| g.asset_id)).collect());
    let sub_assets: Vec<(HashSet<u32>, Vec<&str>)> = p
        .subs
        .iter()
        .map(|d| {
            let seeds = d.components.iter().filter_map(|c| c.geom.as_ref().map(|g| g.asset_id)).collect();
            let ids = collect_profile_ids(p, seeds);
            let names = d.params.iter().map(|sp| sp.name.as_str()).collect();
            (ids, names)
        })
        .collect();
    for asset in &p.geometries {
        if !top_assets.contains(&asset.id) && !sub_assets.iter().any(|(ids, _)| ids.contains(&asset.id)) {
            continue;
        }
        let sub_names: Vec<&str> = sub_assets
            .iter()
            .filter(|(ids, _)| ids.contains(&asset.id))
            .flat_map(|(_, names)| names.iter().copied())
            .collect();
        for name in crate::geom::eval::referenced_params_with_assets(asset, Some(&p.geometries)) {
            if !sub_names.contains(&name.as_str()) {
                v.push(name);
            }
        }
    }
    v.sort();
    v.dedup();
    v
}

/// Beams with a section direction `ydir`: the section frame is built from `ydir` and the tangent, so it is ill-defined
/// where they are (nearly) parallel and the stiffness is silently wrong (an IGA rod with ydir ∥ tangent at the clamp:
/// 1.66 mm against 1.78 mm of Castigliano). Warns when the angle between them falls below 3° (sin < 0.05) anywhere
/// along the curve, and suggests the axis most perpendicular to the beam.
fn ydir_checks(p: &Project, out: &mut Vec<Issue>) {
    const ELEMENTS: [&str; 6] = [
        "Euler beam",
        "IGA beam (Cosserat rod)",
        "Tapered Timoshenko beam",
        "Tapered Timoshenko beam (FPM)",
        "ANCF beam 3243",
        "ANCF beam 3333",
    ];
    let first_case = active_case_indices(p)[0];
    let env = crate::geom::eval::case_env(&p.cases, first_case);
    for c in &p.components {
        let tangents = if c.kind == "fe_line" && ELEMENTS.contains(&choice(c, "element").as_str()) {
            let Some(asset) = c.geom.as_ref().and_then(|g| p.geometry(g.asset_id)) else { continue };
            if let Some(part) = crate::geom::convert::to_fe_part_env(asset, &env) {
                curve_tangents(&part.features)
            } else if let Ok(out) = crate::geom::eval::eval_asset_cached(asset, &env, Some(&p.geometries)) {
                let mut ts = Vec::new();
                for pts in &out.curves_1d {
                    ts.extend(pts.windows(2).map(|w| crate::fe::geom::unit(crate::fe::geom::sub(w[1], w[0]))));
                }
                ts.retain(|v| v.iter().all(|x| x.is_finite()));
                ts
            } else {
                continue;
            }
        } else {
            continue;
        };
        let Ok(y) = (crate::assemble::P { comp: c, project: p, case: first_case }).vec3("ydir") else { continue };
        let ny = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
        if tangents.is_empty() || !(ny > 0.0) {
            continue;
        }
        // smallest sine of the angle between direction d and the tangents
        let min_sin = |d: [f64; 3]| {
            let nd = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            tangents
                .iter()
                .map(|t| crate::fe::geom::dot(d, *t).abs() / nd)
                .map(|cs| (1.0 - cs * cs).max(0.0).sqrt())
                .fold(f64::INFINITY, f64::min)
        };
        let s = min_sin(y);
        if !(s < 0.05) {
            continue;
        }
        let best = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .into_iter()
            .map(|d| (min_sin(d), d))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let hint = match best {
            Some((bs, d)) if bs > 0.5 => format!("e.g. ({}, {}, {}), which is at least {:.0}° from the beam everywhere (the section width Y lies along 'Section Y direction': swap Width Y and Width Z to keep the section orientation)", d[0], d[1], d[2], bs.asin().to_degrees()),
            _ => "a direction perpendicular to the beam (no coordinate axis is, along this whole curve: use the normal of its plane)".to_string(),
        };
        out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: format!(
            "the section Y direction ({}, {}, {}) is parallel to the beam (within {:.1}°) at some point along it: the section frame is ill-defined there and the stiffness comes out wrong. Choose a 'Section Y direction' that is not parallel to the beam tangent anywhere, {hint}",
            crate::model::fmt_num(y[0]), crate::model::fmt_num(y[1]), crate::model::fmt_num(y[2]), s.asin().to_degrees()) });
    }
}

/// The attribute of `def` whose key is closest to the unknown `key` (a typo of at most two edits, or a
/// key that contains / is contained in it).
fn closest_key(def: &library::CompDef, key: &str) -> Option<&'static str> {
    let k = key.to_lowercase();
    let dist = |a: &str, b: &str| {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        for i in 1..=a.len() {
            let mut cur = vec![i];
            for j in 1..=b.len() {
                cur.push((prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1])));
            }
            prev = cur;
        }
        prev[b.len()]
    };
    def.params
        .iter()
        .map(|p| (dist(&k, &p.key.to_lowercase()), p.key))
        .filter(|(d, pk)| {
            *d <= 2
                || (k.len() >= 3 && (pk.to_lowercase().contains(&k) || k.contains(&pk.to_lowercase()) && pk.len() >= 3))
        })
        .min_by_key(|(d, _)| *d)
        .map(|(_, k)| k)
}

/// Highest switching or periodic excitation frequency detected across all physics components of a
/// project, used for Nyquist time-stepping checks in transient validation and Run Setup.
#[derive(Clone, Debug)]
pub struct HighestFreqInfo {
    /// Highest specified frequency [Hz] (> 0).
    pub freq_hz: f64,
    /// Component id carrying the highest frequency.
    pub comp_id: u32,
    /// Component display name.
    pub comp_name: String,
    /// Component kind string (e.g. `"el_pwm"`, `"el_vsource"`, `"force"`).
    pub comp_kind: String,
    /// Short description of the frequency source (e.g. `"PWM switching"`, `"clock"`, `"sine source"`).
    pub label: String,
}

/// Formats a frequency in Hz using `GHz`, `MHz`, `kHz`, or `Hz`.
pub fn fmt_freq_hz(f_hz: f64) -> String {
    if !f_hz.is_finite() || f_hz <= 0.0 {
        return "0 Hz".into();
    }
    if f_hz >= 1e9 {
        format!("{} GHz", crate::model::fmt_num(f_hz / 1e9))
    } else if f_hz >= 1e6 {
        format!("{} MHz", crate::model::fmt_num(f_hz / 1e6))
    } else if f_hz >= 1e3 {
        format!("{} kHz", crate::model::fmt_num(f_hz / 1e3))
    } else {
        format!("{} Hz", crate::model::fmt_num(f_hz))
    }
}

/// Scans all physics components across active cases to find the highest switching or periodic
/// excitation frequency [Hz] specified in `p`.
pub fn highest_periodic_frequency(p: &Project) -> Option<HighestFreqInfo> {
    use crate::model::{Component, FnSpec};
    let active_cases = active_case_indices(p);
    let eval_max_pos = |c: &Component, key: &str| -> Option<f64> {
        let mut best: Option<f64> = None;
        for &ci in &active_cases {
            let q = crate::assemble::P { comp: c, project: p, case: ci };
            if let Ok(v) = q.num(key)
                && v.is_finite()
                && v > 0.0
            {
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        }
        best.or_else(|| num(c, key).filter(|v| v.is_finite() && *v > 0.0))
    };
    let eval_min_pos = |c: &Component, key: &str| -> Option<f64> {
        let mut best: Option<f64> = None;
        for &ci in &active_cases {
            let q = crate::assemble::P { comp: c, project: p, case: ci };
            if let Ok(v) = q.num(key)
                && v.is_finite()
                && v > 0.0
            {
                best = Some(best.map_or(v, |b| b.min(v)));
            }
        }
        best.or_else(|| num(c, key).filter(|v| v.is_finite() && *v > 0.0))
    };
    let eval_any_nonzero = |c: &Component, key: &str| -> bool {
        for &ci in &active_cases {
            let q = crate::assemble::P { comp: c, project: p, case: ci };
            if let Ok(v) = q.num(key)
                && v.is_finite()
                && v.abs() > 0.0
            {
                return true;
            }
        }
        num(c, key).is_none_or(|v| v.is_finite() && v.abs() > 0.0)
    };

    let mut highest: Option<HighestFreqInfo> = None;
    let mut consider = |c: &Component, freq_hz: f64, label: &str| {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return;
        }
        if highest.as_ref().is_none_or(|h| freq_hz > h.freq_hz) {
            highest = Some(HighestFreqInfo {
                freq_hz,
                comp_id: c.id,
                comp_name: c.name.clone(),
                comp_kind: c.kind.clone(),
                label: label.to_string(),
            });
        }
    };

    for c in &p.components {
        match c.kind.as_str() {
            "el_half_bridge" | "el_hbridge" | "el_inverter3" => {
                if choice(c, "model").starts_with("Switching")
                    && let Some(fsw) = eval_max_pos(c, "fsw")
                {
                    consider(c, fsw, "switching");
                }
                if let Some(fout) = eval_max_pos(c, "f_out") {
                    consider(c, fout, "inverter output");
                }
            }
            "el_pwm" => {
                if let Some(fsw) = eval_max_pos(c, "fsw") {
                    consider(c, fsw, "PWM switching");
                }
            }
            "el_vsource" | "el_isource" => match choice(c, "wave").as_str() {
                "Sine" => {
                    if eval_any_nonzero(c, "amp")
                        && let Some(freq) = eval_max_pos(c, "freq")
                    {
                        consider(c, freq, "sine source");
                    }
                }
                "Pulse" => {
                    if let Some(per) = eval_min_pos(c, "period") {
                        consider(c, 1.0 / per, "pulse source");
                    }
                }
                _ => {}
            },
            "el_clock" => {
                if let Some(freq) = eval_max_pos(c, "freq") {
                    consider(c, freq, "clock");
                }
            }
            "el_pattern" => {
                if let Some(fbit) = eval_max_pos(c, "f_bit") {
                    consider(c, fbit, "digital bit-rate");
                }
            }
            "el_vhz" => {
                if let Some(fr) = eval_max_pos(c, "f_rated") {
                    consider(c, fr, "V/Hz drive");
                }
            }
            "el_afe_ctrl" => {
                if let Some(fg) = eval_max_pos(c, "f_grid") {
                    consider(c, fg, "grid frequency");
                }
            }
            k if k.starts_with("ctl_") => {
                if let Some(f) = eval_max_pos(c, "freq") {
                    consider(c, f, "periodic control");
                }
                if let Some(f) = eval_max_pos(c, "f_nom") {
                    consider(c, f, "nominal grid frequency");
                }
            }
            k if k.starts_with("am_") => {
                if let Some(f) = eval_max_pos(c, "freq_hz") {
                    consider(c, f, "induction frequency");
                }
            }
            _ => {}
        }
        // Any periodic sine function `FnSpec::Sine` on any physics component attribute
        // (mechanical forces/torques, motors, thermal/fluid/control sources, Function-mode sources).
        for (attr_key, val) in &c.params {
            if let Value::Func(FnSpec::Sine { freq, amp, .. }) = val
                && freq.is_finite()
                && *freq > 0.0
                && amp.is_finite()
                && amp.abs() > 0.0
            {
                let lbl = format!("sine ({attr_key})");
                consider(c, *freq, &lbl);
            }
        }
    }
    highest
}

/// Checks `Study` transient time-stepping and output sampling against the Nyquist criterion
/// (`f_s > 2 * f_max`, i.e., `dt < 1 / (2 * f_max)`) based on the highest switching or periodic
/// frequency specified across all physics components in `p`.
fn check_transient_nyquist(p: &Project, out: &mut Vec<Issue>) {
    let st = &p.study;
    if st.kind != StudyKind::Transient {
        return;
    }
    let Some(hf) = highest_periodic_frequency(p) else {
        return;
    };
    let f_max = hf.freq_hz;
    let f_nyq = 2.0 * f_max;
    let dt_nyq = 0.5 / f_max;
    let dt_rec = 0.1 / f_max;
    let is_circuit = crate::circuit::is_circuit(&hf.comp_kind);
    let eff_dt = |sub: f64| if sub > 0.0 && sub.is_finite() { sub } else { st.dt };

    // 1. Effective solver time step for the highest-frequency component's physics domain.
    if is_circuit {
        let cs = &st.circuit;
        if cs.adaptive {
            if cs.max_step > 0.0 && cs.max_step.is_finite() && 1.0 / (f_max * cs.max_step) < 2.0 - 1e-9 {
                out.push(Issue {
                    error: false,
                    comp: Some(hf.comp_id),
                    conn: None,
                    msg: format!(
                        "Nyquist criterion: adaptive circuit max step {} s ({}) is below the Nyquist rate {} (2× highest {} frequency {} on '{}'); reduce 'Max step' to < {} s (≥ {} for ≥ 10 steps/period) or set to 0 (automatic)",
                        crate::model::fmt_sci(cs.max_step),
                        fmt_freq_hz(1.0 / cs.max_step),
                        fmt_freq_hz(f_nyq),
                        hf.label,
                        fmt_freq_hz(f_max),
                        hf.comp_name,
                        crate::model::fmt_sci(dt_nyq),
                        fmt_freq_hz(10.0 * f_max),
                    ),
                });
            }
        } else if cs.step > 0.0 && cs.step.is_finite() {
            // Fixed circuit step for PWM/switching/clock/pattern/sine is already checked in detail
            // by circuit::link::validate and A.3; cover any remaining circuit periodic sources here.
            let already_covered = matches!(
                hf.comp_kind.as_str(),
                "el_half_bridge" | "el_hbridge" | "el_inverter3" | "el_pwm" | "el_vsource" | "el_isource" | "el_clock" | "el_pattern"
            );
            if !already_covered {
                let spp = 1.0 / (f_max * cs.step);
                if spp < 2.0 - 1e-9 {
                    out.push(Issue {
                        error: false,
                        comp: Some(hf.comp_id),
                        conn: None,
                        msg: format!(
                            "Nyquist criterion: fixed circuit step {} s ({}) violates the Nyquist limit {} (2× highest {} frequency {} on '{}', {:.2} steps/period); reduce step to < {} s (recommended ≤ {} s / ≥ {})",
                            crate::model::fmt_sci(cs.step),
                            fmt_freq_hz(1.0 / cs.step),
                            fmt_freq_hz(f_nyq),
                            hf.label,
                            fmt_freq_hz(f_max),
                            hf.comp_name,
                            spp,
                            crate::model::fmt_sci(dt_nyq),
                            crate::model::fmt_sci(dt_rec),
                            fmt_freq_hz(10.0 * f_max),
                        ),
                    });
                }
            }
        }
    } else {
        let (step_label, step_dt) = if crate::control::is_control(&hf.comp_kind) {
            ("control time step", eff_dt(st.substeps.control_dt))
        } else if crate::thermal_net::is_thermal(&hf.comp_kind) {
            ("thermal time step", eff_dt(st.substeps.thermal_dt))
        } else if crate::cfd::is_cfd(&hf.comp_kind) {
            ("CFD time step", eff_dt(st.substeps.cfd_dt))
        } else if crate::gas::is_gas(&hf.comp_kind) {
            ("gas time step", eff_dt(st.substeps.gas_dt))
        } else if crate::hyd::is_hyd(&hf.comp_kind) {
            ("hydraulics time step", eff_dt(st.substeps.hyd_dt))
        } else if crate::refrig::is_refrig(&hf.comp_kind) {
            ("refrigerant time step", eff_dt(st.substeps.refrig_dt))
        } else if library::is_kind_family(&hf.comp_kind, "mag") {
            ("magnetics time step", eff_dt(st.substeps.mag_dt))
        } else {
            ("time step", eff_dt(st.substeps.mech_dt))
        };
        if step_dt > 0.0 && step_dt.is_finite() {
            let spp = 1.0 / (f_max * step_dt);
            if spp < 2.0 - 1e-9 {
                out.push(Issue {
                    error: false,
                    comp: Some(hf.comp_id),
                    conn: None,
                    msg: format!(
                        "Nyquist criterion: transient {step_label} {} s ({}) violates the Nyquist limit {} (2× highest {} frequency {} on '{}', {:.2} steps/period) and will alias; reduce step to < {} s (recommended ≤ {} s / ≥ {} for ≥ 10 steps/period)",
                        crate::model::fmt_sci(step_dt),
                        fmt_freq_hz(1.0 / step_dt),
                        fmt_freq_hz(f_nyq),
                        hf.label,
                        fmt_freq_hz(f_max),
                        hf.comp_name,
                        spp,
                        crate::model::fmt_sci(dt_nyq),
                        crate::model::fmt_sci(dt_rec),
                        fmt_freq_hz(10.0 * f_max),
                    ),
                });
            } else if spp < 10.0 - 1e-9 {
                out.push(Issue {
                    error: false,
                    comp: Some(hf.comp_id),
                    conn: None,
                    msg: format!(
                        "Nyquist resolution: transient {step_label} {} s ({}) gives only {:.1} steps per period of highest {} frequency {} on '{}'; for accurate waveform resolution reduce step to ≤ {} s (≥ {} / 10 steps/period)",
                        crate::model::fmt_sci(step_dt),
                        fmt_freq_hz(1.0 / step_dt),
                        spp,
                        hf.label,
                        fmt_freq_hz(f_max),
                        hf.comp_name,
                        crate::model::fmt_sci(dt_rec),
                        fmt_freq_hz(10.0 * f_max),
                    ),
                });
            }
        }
    }

    // 2. Output sampling interval `out_dt` (or macro `dt` when `out_dt == 0`) vs Nyquist limit of `f_max`.
    // Skip circuit switching/pulse/clock/pattern components already reported by A.3 below 2 spp.
    let a3_covered_out = matches!(
        hf.comp_kind.as_str(),
        "el_half_bridge" | "el_hbridge" | "el_inverter3" | "el_pwm" | "el_clock" | "el_pattern"
    ) || (matches!(hf.comp_kind.as_str(), "el_vsource" | "el_isource")
        && p.comp(hf.comp_id).is_some_and(|c| choice(c, "wave") == "Pulse"));
    let t_out = if st.out_dt > 0.0 && st.out_dt.is_finite() { st.out_dt } else { st.dt };
    if !a3_covered_out && t_out > 0.0 && t_out.is_finite() {
        let spp_out = 1.0 / (f_max * t_out);
        if spp_out < 2.0 - 1e-9 {
            let step_kind = if st.out_dt > 0.0 { "output interval (out_dt)" } else { "time step" };
            out.push(Issue {
                error: false,
                comp: Some(hf.comp_id),
                conn: None,
                msg: format!(
                    "Nyquist criterion: transient {step_kind} {} s ({}) is below the Nyquist rate {} (2× highest {} frequency {} on '{}', {:.2} samples/period) so recorded waveform envelopes will alias; reduce 'Output interval' to < {} s (recommended ≤ {} s / ≥ {} for ≥ 10 samples/period)",
                    crate::model::fmt_sci(t_out),
                    fmt_freq_hz(1.0 / t_out),
                    fmt_freq_hz(f_nyq),
                    hf.label,
                    fmt_freq_hz(f_max),
                    hf.comp_name,
                    spp_out,
                    crate::model::fmt_sci(dt_nyq),
                    crate::model::fmt_sci(dt_rec),
                    fmt_freq_hz(10.0 * f_max),
                ),
            });
        }
    }
}

/// All issues of the project (fast checks; meshing is not attempted).
pub fn validate(p: &Project) -> Vec<Issue> {
    if crate::subassembly::needs_flatten(p) {
        return crate::subassembly::validate(p);
    }
    let choice_sites = p.choice_param_sites();
    if choice_sites.is_empty() {
        return validate_inner(p);
    }
    let active_cases = active_case_indices(p);
    let mut out = vec![];
    for site in &choice_sites {
        let pname = site.param_name.trim();
        if pname.is_empty() {
            out.push(Issue {
                error: true,
                comp: Some(site.comp),
                conn: None,
                msg: format!("'{}': empty case parameter name", site.key),
            });
        } else if let Some(cp) = p.cases.choice_params.iter().find(|cp| cp.name == pname) {
            for &ci in &active_cases {
                let chosen = cp.values.get(ci).or_else(|| cp.values.last()).map(|s| s.as_str()).unwrap_or("");
                if !site.options.iter().any(|o| o == chosen) {
                    let mut msg = format!("'{}': [{pname}] = '{chosen}' is not a valid option", site.key);
                    if active_cases.len() > 1 {
                        msg.push_str(&format!(" (case {})", ci + 1));
                    }
                    out.push(Issue { error: true, comp: Some(site.comp), conn: None, msg });
                }
            }
        } else if p.cases.params.iter().any(|cp| cp.name == pname) {
            out.push(Issue {
                error: true,
                comp: Some(site.comp),
                conn: None,
                msg: format!("'{}': [{pname}] is a numeric case parameter, but this attribute requires a dropdown (choice) parameter in Case Setup", site.key),
            });
        } else {
            // undefined choice parameter: report once (same format as numeric parameters)
            let msg = format!("case parameter [{pname}] is used but not defined in the Case Setup");
            if !out.iter().any(|o| o.comp.is_none() && o.msg == msg) {
                out.push(Issue { error: true, comp: None, conn: None, msg });
            }
        }
    }
    // validate the rest of the model with choices resolved for each active case
    for &ci in &active_cases {
        let resolved = p.resolve_choice_params(ci);
        for iss in validate_inner(resolved.as_ref()) {
            if !out.iter().any(|o| o.error == iss.error && o.comp == iss.comp && o.conn == iss.conn && o.msg == iss.msg)
            {
                out.push(iss);
            }
        }
    }
    out
}

fn validate_inner(p: &Project) -> Vec<Issue> {
    let mut out = vec![];
    let err =
        |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: true, comp: c, conn: None, msg: m });
    let warn =
        |out: &mut Vec<Issue>, c: Option<u32>, m: String| out.push(Issue { error: false, comp: c, conn: None, msg: m });
    let active_cases = active_case_indices(p);
    let first_case = active_cases[0];
    // names
    let mut seen = HashSet::new();
    for c in &p.components {
        if !seen.insert(c.name.clone()) {
            err(&mut out, Some(c.id), "duplicate component name (result channels are identified by name)".into());
        }
        if library::def(&c.kind).is_none() {
            err(&mut out, Some(c.id), format!("unknown component type '{}'", c.kind));
        }
    }
    // connections
    let mut pairs = HashSet::new();
    for (i, con) in p.connections.iter().enumerate() {
        let pa =
            p.comp(con.a.comp).and_then(|c| library::interfaces_of(c).into_iter().find(|x| x.name == con.a.interface));
        let pb =
            p.comp(con.b.comp).and_then(|c| library::interfaces_of(c).into_iter().find(|x| x.name == con.b.interface));
        let end =
            |r: &InterfaceRef| format!("{}.{}", p.comp(r.comp).map(|c| c.name.as_str()).unwrap_or("?"), r.interface);
        let label = format!("{} — {}", end(&con.a), end(&con.b));
        let issue =
            |m: String| Issue { error: true, comp: None, conn: Some(i), msg: format!("connection {label}: {m}") };
        match (pa, pb) {
            (Some(a), Some(b)) => {
                let (ka, kb) = (p.comp(con.a.comp).map(|c| c.kind.as_str()).unwrap_or(""), p.comp(con.b.comp).map(|c| c.kind.as_str()).unwrap_or(""));
                if a.domain != b.domain && !crate::thermal_net::heat_fe_pair(ka, &a, kb, &b) {
                    let (da, db) = (a.domain.name(), b.domain.name());
                    out.push(issue(format!("joins {} {da} interface to {} {db} interface: only interfaces of the same domain connect (delete it, and use a bridging component such as shaft_body between a shaft and a 3D body)", indef_article(da), indef_article(db))));
                }
            }
            _ => out.push(issue("an interface does not exist on its component (the component kind changed or the file was edited): delete this connection".to_string())),
        }
        let both_electric_distinct = con.a.interface != con.b.interface
            && p.comp(con.a.comp).map(|c| library::interfaces_of(c)).is_some_and(|ifaces| {
                ifaces.iter().any(|x| x.name == con.a.interface && x.domain == Domain::Electric)
                    && ifaces.iter().any(|x| x.name == con.b.interface && x.domain == Domain::Electric)
            });
        if con.a.comp == con.b.comp && !both_electric_distinct {
            out.push(issue("a component is connected to itself: delete it".into()));
        }
        let key = if con.a < con.b { (con.a.clone(), con.b.clone()) } else { (con.b.clone(), con.a.clone()) };
        if !pairs.insert(key) {
            out.push(Issue {
                error: false,
                comp: None,
                conn: Some(i),
                msg: format!("connection {label}: duplicate of an earlier connection"),
            });
        }
    }
    let n = net(p);
    for c in &p.components {
        let Some(def) = library::def(&c.kind) else { continue };
        let id = Some(c.id);
        // attributes the library does not know (typos in a hand-edited file or a stale key): they are ignored by the run
        let mut unknown: Vec<&String> = c.params.keys().filter(|k| def.param(k).is_none()).collect();
        unknown.sort();
        for k in unknown {
            let hint = closest_key(def, k).map(|n| format!(" (did you mean '{n}'?)")).unwrap_or_default();
            warn(&mut out, id, format!("unknown attribute '{k}' of {}: it is ignored{hint}", def.kind));
        }
        let interfaces = library::interfaces_of(c);
        let mech_conn: Vec<&library::InterfaceDef> =
            interfaces.iter().filter(|x| !x.owner && x.domain == Domain::Mech).collect();
        // ------------------------------------------------ connections category
        if def.cat == Cat::Connection && mech_conn.len() == 2 {
            let (a, b) = (&mech_conn[0].name, &mech_conn[1].name);
            if !n.connected(c.id, a) && !n.connected(c.id, b) {
                err(
                    &mut out,
                    id,
                    "both sides are unconnected (ground to ground): connect at least one side to a part".into(),
                );
            } else if n.connected(c.id, a) && n.connected(c.id, b) && n.same_group(c.id, a, b) {
                err(&mut out, id, "both sides are connected to the same part".into());
            }
            // RBE3 and bolt pretension couple FE nodes: an unconnected side would act on ground
            if matches!(def.kind, "fe_rbe3" | "fe_rbe2" | "bolt_pretension") {
                for interface in [a, b] {
                    if !n.connected(c.id, interface) {
                        err(
                            &mut out,
                            id,
                            format!(
                                "interface '{interface}' must be connected (to {})",
                                if matches!(def.kind, "fe_rbe3" | "fe_rbe2") {
                                    "a face of an FE part ('nodes') and a rigid body ('ref')"
                                } else {
                                    "a cut face of an FE solid part"
                                }
                            ),
                        );
                    }
                }
                if def.kind == "bolt_pretension" && p.study.kind == StudyKind::Static {
                    warn(&mut out, id, "in a Static study the bolt pretension only applies the preload at t = 0 (the lock transition needs a Transient study)".into());
                }
            }
            for interface in [a, b] {
                for o in n.owners(p, c.id, interface) {
                    if let Owner::Set { scalar: true, .. } = o {
                        err(
                            &mut out,
                            id,
                            format!(
                                "interface '{interface}' is connected to a scalar-field part, which has no displacements"
                            ),
                        );
                    }
                    if let Owner::Set { mech: false, .. } = o {
                        err(&mut out, id, format!("interface '{interface}' is connected to a thermal-only part"));
                    }
                }
            }
            // a constraint between two immovable parts has no effect: no Chrono link is created and its channels read 0
            if !["tsda", "rsda", "bushing", "hydraulic_actuator", "bearing_rolling", "bearing_journal"]
                .contains(&def.kind)
                && !n.same_group(c.id, a, b)
            {
                if let (Some(x), Some(y)) = (immovable_end(p, &n, c, a), immovable_end(p, &n, c, b)) {
                    let what = match (x, y) {
                        (Some(u), Some(v)) => Some(format!("two fixed parts ('{u}' and '{v}')")),
                        (Some(u), None) | (None, Some(u)) => Some(format!("a fixed part ('{u}') and the ground")),
                        (None, None) => None, // ground to ground: reported above
                    };
                    if let Some(what) = what {
                        warn(
                            &mut out,
                            id,
                            format!(
                                "connects {what}. It has no effect and carries no load; remove it, or unfix one of the parts."
                            ),
                        );
                    }
                }
            }
            if matches!(def.kind, "motor_rot" | "motor_lin") && !n.same_group(c.id, a, b) {
                let guide = choice(c, "guide");
                if guide != "Free" {
                    let end_key = |cid: u32, iface: &str| -> (bool, usize) {
                        match n.group_of.get(&(cid, iface.to_string())) {
                            Some(&g) => {
                                let is_gnd = n.members[g].len() <= 1
                                    || n.members[g].iter().any(|(mc, mn)| {
                                        p.comp(*mc).is_some_and(|cc| matches!(owner_of(cc, mn), Some(Owner::Ground)))
                                    });
                                if is_gnd { (true, 0) } else { (false, g) }
                            }
                            None => (true, 0),
                        }
                    };
                    let pair_key = |k1: (bool, usize), k2: (bool, usize)| if k1 <= k2 { (k1, k2) } else { (k2, k1) };
                    let m_pair = pair_key(end_key(c.id, a), end_key(c.id, b));
                    const KINEMATIC_JOINTS: &[&str] = &[
                        "revolute",
                        "universal",
                        "spherical",
                        "prismatic",
                        "cylindrical",
                        "fixed_joint",
                        "fixed",
                        "planar",
                        "parallel",
                        "distance_z",
                        "point_line",
                        "point_plane",
                        "oldham",
                        "rev_prismatic",
                        "align",
                        "rev_sph",
                        "rev_trans",
                    ];
                    if m_pair.0 != m_pair.1 {
                        for other in &p.components {
                            if other.id == c.id || !KINEMATIC_JOINTS.contains(&other.kind.as_str()) {
                                continue;
                            }
                            let o_ifaces = library::interfaces_of(other);
                            let o_mech: Vec<&library::InterfaceDef> =
                                o_ifaces.iter().filter(|x| !x.owner && x.domain == Domain::Mech).collect();
                            if o_mech.len() != 2 {
                                continue;
                            }
                            let o_pair = pair_key(end_key(other.id, &o_mech[0].name), end_key(other.id, &o_mech[1].name));
                            if o_pair == m_pair {
                                warn(
                                    &mut out,
                                    id,
                                    format!(
                                        "guided {} (guide = '{guide}') shares both connected bodies with kinematic joint '{}' ({}); its guide constraints overlap and may contradict the joint — set guide = \"Free\" or remove the redundant joint",
                                        def.kind, other.name, other.kind
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            let body_only = [
                "tsda",
                "rsda",
                "bushing",
                "bearing_rolling",
                "bearing_journal",
                "gear_3d",
                "pulley",
                "screw",
                "rack_pinion",
                "hydraulic_actuator",
                "rev_sph",
                "rev_trans",
                "universal",
                "point_line",
                "point_plane",
                "oldham",
                "rev_prismatic",
                "align",
            ];
            if body_only.contains(&def.kind) && !(def.kind == "tsda" && analysis_map::is_wired_to_any_analysis(p, c.id))
            {
                for interface in [a, b] {
                    let owners = n.owners(p, c.id, interface);
                    if owners.iter().any(|o| matches!(o, Owner::Set { .. }))
                        && !owners.iter().any(|o| matches!(o, Owner::Body | Owner::Ground))
                    {
                        warn(
                            &mut out,
                            id,
                            format!("'{interface}' acts on FEA nodes through an automatic rigid connector frame"),
                        );
                    }
                }
            }
        }
        if c.kind == "shaft_body" || c.kind == "shaft_body_trans" || c.kind == "gearbox" {
            let mp = if c.kind == "gearbox" { "housing" } else { "body" };
            if !n.connected(c.id, mp) {
                warn(&mut out, id, format!("interface '{mp}' is unconnected: it acts on ground"));
            }
        }
        // tooth counts: both gears or neither (then the radii / ratio are used as entered)
        for (ka, kb) in [("teeth_a", "teeth_b"), ("teeth_in", "teeth_out"), ("teeth_sun", "teeth_ring")] {
            if def.param(ka).is_some() && def.param(kb).is_some() {
                let q = crate::assemble::P { comp: c, project: p, case: 0 };
                let is_legacy_gear = match c.kind.as_str() {
                    "gear_3d" | "elastic_gear" => crate::mechviz::teeth::gear_uses_legacy_sizing(
                        c,
                        "Pitch radii",
                        &["ra", "rb"],
                        &["teeth_a", "teeth_b"],
                    ),
                    "gear" | "gearbox" => crate::mechviz::teeth::gear_uses_legacy_sizing(
                        c,
                        "Ratio",
                        &["ratio"],
                        &["teeth_in", "teeth_out"],
                    ),
                    "planetary" => crate::mechviz::teeth::gear_uses_legacy_sizing(
                        c,
                        "Ordinary ratio t0",
                        &["t0"],
                        &["teeth_sun", "teeth_ring"],
                    ),
                    _ => false,
                };
                if is_legacy_gear
                    && (c.params.contains_key("sizing")
                        || (!c.params.contains_key(ka) && !c.params.contains_key(kb)))
                {
                    continue;
                }
                let za_val = if is_legacy_gear && !c.params.contains_key(ka) { Ok(0.0) } else { q.num(ka) };
                let zb_val = if is_legacy_gear && !c.params.contains_key(kb) { Ok(0.0) } else { q.num(kb) };
                if let (Ok(za), Ok(zb)) = (za_val, zb_val)
                    && let Err(e) = crate::mechviz::teeth::pair_radii(1.0, 1.0, za.round() as i64, zb.round() as i64)
                {
                    err(&mut out, id, e);
                }
            }
        }
        if matches!(c.kind.as_str(), "gear" | "gearbox" | "planetary")
            && let Some(eta) = num(c, "eta")
            && !(eta > 0.0 && eta <= 1.0 && eta.is_finite())
        {
            err(&mut out, id, format!("mesh efficiency η ({eta}) must lie in (0, 1]"));
        }
        if c.kind == "elastic_gear"
            && choice(c, "stiffness_mode") == "Manual"
            && let Some(k) = num(c, "k")
            && !(k > 0.0 && k.is_finite())
        {
            err(&mut out, id, format!("mesh stiffness k ({k}) must be positive"));
        }
        if c.kind == "gear_3d"
            && choice(c, "mesh_mode") != "Kinematic (rigid)"
            && choice(c, "stiffness_mode") == "Manual"
            && let Some(k) = num(c, "k")
            && !(k > 0.0 && k.is_finite())
        {
            err(&mut out, id, format!("normal mesh stiffness k ({k}) must be positive"));
        }
        if matches!(c.kind.as_str(), "gear_3d" | "elastic_gear" | "gear" | "gearbox" | "planetary" | "rack_pinion") {
            validate_gear_feasibility(p, &n, c, &mut out);
        }
        // ------------------------------------------------ boundary conditions
        if def.cat == Cat::Boundary && !mech_conn.is_empty() {
            let interface = &mech_conn[0].name;
            let analysis_bc = analysis_map::is_wired_to_any_analysis(p, c.id);
            if !n.connected(c.id, interface) {
                if !(c.kind == crate::am::HEAT_SOURCE_MOVING && crate::am::am_only(p)) {
                    err(
                        &mut out,
                        id,
                        "is not connected: boundary conditions act on the object they are wired to".into(),
                    );
                }
            } else if !analysis_bc {
                let owners = n.owners(p, c.id, interface);
                let has = |f: &dyn Fn(&Owner) -> bool| owners.iter().any(f);
                if owners.is_empty() {
                    err(&mut out, id, "is connected only to other connectors, not to a part".into());
                }
                match c.kind.as_str() {
                    "pressure" => {
                        if !has(&|o| matches!(o, Owner::Set { surface: true, mech: true, .. })) {
                            err(
                                &mut out,
                                id,
                                "needs a surface: a shell part, the plate surface or a connection area of a solid"
                                    .into(),
                            );
                        }
                    }
                    "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source"
                    | "heat_source_moving" => {
                        if !has(&|o| matches!(o, Owner::Set { thermal: true, .. })) {
                            err(&mut out, id, "needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction)".into());
                        }
                        if matches!(c.kind.as_str(), "convection_bc" | "radiation_bc")
                            && has(&|o| matches!(o, Owner::Set { scalar: true, .. }))
                        {
                            err(
                                &mut out,
                                id,
                                "convection and radiation need a multiphysics thermal part (not Tetra 4_P)".into(),
                            );
                        }
                    }
                    "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" => {
                        if !has(&|o| matches!(o, Owner::Set { electro: true, .. })) {
                            err(&mut out, id, "needs an electrostatics part (Scalar field: electrostatics)".into());
                        }
                        if c.kind == "voltage_bc" && n.connected(c.id, "mech") {
                            let ef_enabled = p.connections.iter().any(|cn| {
                                let peer = if cn.a.comp == c.id && cn.a.interface == "surface" {
                                    Some(cn.b.comp)
                                } else if cn.b.comp == c.id && cn.b.interface == "surface" {
                                    Some(cn.a.comp)
                                } else {
                                    None
                                };
                                peer.and_then(|pid| p.comp(pid)).is_some_and(|fc| flag(fc, "electro_force"))
                            });
                            if !ef_enabled {
                                warn(
                                    &mut out,
                                    id,
                                    "electrode 'mech' interface is wired, but 'electro_force' is disabled on the electrostatics solid; enable 'electro_force' to activate Maxwell traction and mesh morphing".into(),
                                );
                            }
                        }
                    }
                    "fixed_support" | "force" | "prescribed_motion" => {
                        if has(&|o| matches!(o, Owner::Set { mech: false, .. })) {
                            err(
                                &mut out,
                                id,
                                "is connected to a part without displacements (thermal or scalar field)".into(),
                            );
                        }
                        if owners.iter().all(|o| *o == Owner::Ground) && !owners.is_empty() {
                            err(&mut out, id, "is connected to ground only".into());
                        } else if c.kind != "force"
                            && let Some(Some(part)) = immovable_end(p, &n, c, interface)
                        {
                            warn(
                                &mut out,
                                id,
                                format!(
                                    "acts on the fixed part '{part}': it has no effect and carries no load (no constraint is created); remove it, or unfix the part."
                                ),
                            );
                        }
                        if c.kind == "force"
                            && choice(c, "type") == "Moment"
                            && has(&|o| matches!(o, Owner::Set { .. }))
                            && !has(&|o| matches!(o, Owner::Body | Owner::Ground))
                        {
                            warn(
                                &mut out,
                                id,
                                "moments on FEA nodes act through an automatic rigid connector frame".into(),
                            );
                        }
                        // a force whose (absolute) application point is left at the world origin while the
                        // body is elsewhere also applies the moment (0 − x_body) × F
                        if c.kind == "force"
                            && choice(c, "type") == "Force"
                            && choice(c, "local") != "yes"
                            && choice(c, "point_local") != "yes"
                        {
                            let v3 =
                                |cc: &crate::model::Component, k: &str| match cc.params.get(k).cloned().or_else(|| {
                                    library::def(&cc.kind).and_then(|d| d.param(k)).map(|p| p.default.clone())
                                }) {
                                    Some(Value::Vec3(v)) => v,
                                    _ => [0.0; 3],
                                };
                            let pt = v3(c, "point");
                            let body = n.group_of.get(&(c.id, interface.to_string())).and_then(|g| {
                                n.members[*g].iter().filter_map(|(cid, _)| p.comp(*cid)).find(|x| x.kind == "body")
                            });
                            if let Some(bd) = body
                                && pt == [0.0; 3]
                            {
                                let bp = v3(bd, "pos");
                                let d = v3(c, "dir");
                                let cr = [
                                    bp[1] * d[2] - bp[2] * d[1],
                                    bp[2] * d[0] - bp[0] * d[2],
                                    bp[0] * d[1] - bp[1] * d[0],
                                ];
                                let comps = choice(c, "mode").starts_with("Components");
                                let off = bp.iter().any(|x| x.abs() > 1e-12);
                                if off && (comps || cr.iter().any(|x| x.abs() > 1e-12)) {
                                    warn(
                                        &mut out,
                                        id,
                                        format!(
                                            "the application point is the world origin (absolute), away from {}: the force also applies a moment about its center of mass — set the point (e.g. the body position) or Body-fixed vectors",
                                            bd.name
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // ------------------------------------------------ analyses
        match c.kind.as_str() {
            "point_probe" if !n.connected(c.id, "at") => err(
                &mut out,
                id,
                "is not connected: wire its 'at' interface to the body (or FE connection area) whose point it records"
                    .into(),
            ),
            "relative_probe" if !n.connected(c.id, "A") || !n.connected(c.id, "B") => err(
                &mut out,
                id,
                "both interfaces (A, B) must be wired to the bodies whose relative motion it records".into(),
            ),
            "wbm_acoustics" if choice(c, "mode").starts_with("Radiation") => {
                if num(c, "c").is_some_and(|v| !v.is_finite() || v <= 0.0) {
                    err(&mut out, id, "acoustic speed of sound c must be > 0".into());
                }
                if num(c, "rho").is_some_and(|v| !v.is_finite() || v <= 0.0) {
                    err(&mut out, id, "acoustic fluid density rho must be > 0".into());
                }
                let fe_solid = p.connections.iter().any(|x| {
                    let other = if x.a.comp == c.id && x.a.interface == "body" {
                        Some(x.b.comp)
                    } else if x.b.comp == c.id && x.b.interface == "body" {
                        Some(x.a.comp)
                    } else {
                        None
                    };
                    other.and_then(|o| p.comp(o)).map(|o| o.kind == "fe_solid").unwrap_or(false)
                });
                if !fe_solid && !n.owners(p, c.id, "body").contains(&Owner::Body) {
                    err(&mut out, id, "radiation needs the 'body' interface connected to a rigid body or to a connection area of an FE Solid Part".into());
                }
                if !matches!(p.study.kind, StudyKind::Transient | StudyKind::Frequency) {
                    err(&mut out, id, "radiation needs a transient study (the vibration is Fourier transformed) or a frequency-domain study".into());
                }
                if n.connected(c.id, "model") {
                    warn(
                        &mut out,
                        id,
                        "the 'model' interface is wired, but 'Analysis' is 'Radiation of the connected body (rigid or FE solid)' — 'model' is ignored (switch 'Analysis' to 'Acoustic model built on the map' to use it)".into(),
                    );
                }
            }
            "wbm_acoustics" if choice(c, "mode").contains("file") && choice(c, "file").is_empty() => {
                err(&mut out, id, "choose a WBM model file".into())
            }
            "vehicle_terrain" | "vehicle_driver" | "vehicle_metrics" => {
                if !n.connected(c.id, "vehicle") {
                    err(&mut out, id, "is not connected to a vehicle".into());
                } else if let Some(g) = n.group_of.get(&(c.id, "vehicle".to_string())) {
                    let vehs: HashSet<u32> = n.members[*g]
                        .iter()
                        .filter_map(|(cid, _)| {
                            p.comp(*cid).filter(|o| crate::vehicle::is_vehicle(&o.kind)).map(|o| o.id)
                        })
                        .collect();
                    if vehs.len() > 1 {
                        err(
                            &mut out,
                            id,
                            "is connected to more than one vehicle: use a separate component per vehicle".into(),
                        );
                    }
                }
            }
            k if crate::vehicle::is_vehicle(k) => {
                if k == "vehicle_tracked" && choice(c, "model") == "Marder" {
                    if choice(c, "driveline") != "Simple" {
                        warn(&mut out, id, "the Marder model has only the simple driveline (Chrono leaves its braked differential steering unimplemented): it is used".into());
                    }
                    if choice(c, "engine") == "Shafts" || choice(c, "transmission").contains("shafts") {
                        warn(&mut out, id, "the Marder (about 33 t) hardly moves with the Shafts engine / transmission (the torque converter stalls the engine at about 38 rad/s): use the Simple map engine with the Automatic (simple map) transmission".into());
                    }
                }
                // Chrono builds the simple CVT for the HMMWV models only; every other model would silently use
                // another transmission (the external shaft replaces the transmission, so it is not affected)
                if k == "vehicle_wheeled"
                    && choice(c, "transmission") == "Automatic (simple CVT)"
                    && !choice(c, "model").starts_with("HMMWV")
                    && !p.connections.iter().any(|cn| {
                        (cn.a.comp == c.id && cn.a.interface == "shaft") || (cn.b.comp == c.id && cn.b.interface == "shaft")
                    })
                {
                    err(&mut out, id, "the Automatic (simple CVT) transmission exists for the HMMWV models only: choose another transmission or model".into());
                }
                let mates: Vec<String> = n
                    .group_of
                    .get(&(c.id, "systems".to_string()))
                    .map(|g| n.members[*g].iter().filter_map(|(cid, _)| p.comp(*cid).map(|x| x.kind.clone())).collect())
                    .unwrap_or_default();
                if !mates.iter().any(|k| k == "vehicle_terrain") {
                    warn(&mut out, id, "no terrain connected: flat rigid ground will be used".into());
                }
                if !mates.iter().any(|k| k == "vehicle_driver") {
                    warn(&mut out, id, "no driver connected: all driver inputs are zero".into());
                }
                if mates.iter().filter(|k| *k == "vehicle_terrain").count() > 1
                    || mates.iter().filter(|k| *k == "vehicle_driver").count() > 1
                {
                    err(&mut out, id, "only one terrain and one driver can be connected".into());
                }
                let cnt = |k: &str| mates.iter().filter(|m| *m == k).count();
                if k == "vehicle_custom" {
                    for (kind, what) in [
                        ("veh_chassis", "a Chassis"),
                        ("veh_driveline", "a Driveline"),
                        ("veh_engine", "an Engine"),
                        ("veh_transmission", "a Transmission"),
                        ("veh_tire", "a Tires"),
                    ] {
                        match cnt(kind) {
                            0 => err(&mut out, id, format!("needs {what} component on its systems interface")),
                            1 => {}
                            _ => err(
                                &mut out,
                                id,
                                format!(
                                    "has more than one {} component",
                                    &what[what.find(' ').map(|i| i + 1).unwrap_or(0)..]
                                ),
                            ),
                        }
                    }
                    if cnt("veh_axle") == 0 {
                        err(&mut out, id, "needs at least one Axle component on its systems interface".into());
                    }
                } else if mates.iter().any(|m| crate::vehicle::is_subsystem(m)) {
                    err(&mut out, id, "subsystem templates can only be wired to an Assembled Wheeled Vehicle".into());
                }
            }
            k if crate::vehicle::is_subsystem(k) => {
                // a steering mechanism on an axle whose suspension template is not steerable leaves its wheels straight
                if k == "veh_axle"
                    && num(c, "steering").is_some_and(|s| s >= 0.0)
                    && crate::vehicle::suspension_steerable(&choice(c, "suspension")) == Some(false)
                {
                    warn(&mut out, id, "the suspension template of this axle is not steerable: its wheels do not turn with the steering mechanism (set the steering index to -1, or choose a steerable suspension such as a double wishbone)".into());
                }
                if !n.connected(c.id, "vehicle") {
                    err(&mut out, id, "is not connected to an assembled vehicle".into());
                } else if let Some(g) = n.group_of.get(&(c.id, "vehicle".to_string())) {
                    let vehs: HashSet<u32> = n.members[*g]
                        .iter()
                        .filter_map(|(cid, _)| {
                            p.comp(*cid).filter(|o| crate::vehicle::is_vehicle(&o.kind)).map(|o| o.id)
                        })
                        .collect();
                    if vehs.len() > 1 {
                        err(
                            &mut out,
                            id,
                            "is connected to more than one vehicle: use a separate component per vehicle".into(),
                        );
                    }
                }
            }
            "ac_domain" => {
                if num(c, "c").is_some_and(|v| !v.is_finite() || v <= 0.0) {
                    err(&mut out, id, "acoustic speed of sound c must be > 0".into());
                }
                if num(c, "rho").is_some_and(|v| !v.is_finite() || v <= 0.0) {
                    err(&mut out, id, "acoustic fluid density rho must be > 0".into());
                }
            }
            k if crate::wbm_link::is_acoustic(k) && k != "ac_domain" => {
                if !n.connected(c.id, "domain") {
                    err(&mut out, id, "is not wired to an Acoustic Fluid Domain".into());
                }
                if k == "ac_wall" {
                    let mut targets: HashSet<(u32, &str)> = HashSet::new();
                    for con in &p.connections {
                        if con.a.comp == c.id && con.a.interface == "domain" {
                            targets.insert((con.b.comp, con.b.interface.as_str()));
                        } else if con.b.comp == c.id && con.b.interface == "domain" {
                            targets.insert((con.a.comp, con.a.interface.as_str()));
                        }
                    }
                    if targets.len() > 1 {
                        err(&mut out, id, "wire each Acoustic Wall to a single boundary/face interface".into());
                    }
                }
            }
            "wbm_acoustics" if choice(c, "mode") == "Acoustic model built on the map" => {
                if !n.connected(c.id, "model") {
                    err(&mut out, id, "wire the model interface to an Acoustic Fluid Domain".into());
                }
                if n.connected(c.id, "body") {
                    warn(
                        &mut out,
                        id,
                        "the 'body' interface is wired, but 'Analysis' is 'Acoustic model built on the map' — 'body' is ignored (switch 'Analysis' to 'Radiation of the connected body (rigid or FE solid)' to use it)".into(),
                    );
                }
                let mut ac_seen: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
                let mut ac_stack: Vec<u32> = vec![];
                for con in &p.connections {
                    if con.a.comp == c.id && con.a.interface == "model" {
                        ac_stack.push(con.b.comp);
                    }
                    if con.b.comp == c.id && con.b.interface == "model" {
                        ac_stack.push(con.a.comp);
                    }
                }
                while let Some(aid) = ac_stack.pop() {
                    if aid == c.id
                        || !p.comp(aid).is_some_and(|x| crate::wbm_link::is_acoustic(&x.kind))
                        || !ac_seen.insert(aid)
                    {
                        continue;
                    }
                    for con in &p.connections {
                        if con.a.comp == aid {
                            ac_stack.push(con.b.comp);
                        }
                        if con.b.comp == aid {
                            ac_stack.push(con.a.comp);
                        }
                    }
                }
                let ac_count =
                    |kind: &str| ac_seen.iter().filter(|aid| p.comp(**aid).is_some_and(|x| x.kind == kind)).count();
                if ac_count("ac_domain") > 1 {
                    err(&mut out, id, "more than one Acoustic Fluid Domain is wired to this WBM model: use one domain per Acoustics (WBM) analysis".into());
                }
                if ac_count("ac_baffle") > 1 {
                    err(&mut out, id, "more than one Acoustic Baffle is wired to this WBM model: at most one baffle plane is supported per domain".into());
                }
                if ac_count("ac_plane_wave") > 1 {
                    err(&mut out, id, "more than one Plane Wave is wired to this WBM model: at most one incident plane wave is supported per domain".into());
                }
                // Pre-run geometry check for 3D 'Unbounded (radiation / scattering)' WBM domains:
                // sector_partition requires the domain center to lie strictly inside a single box
                // obstacle and the truncation radius to exceed obstacle reach.
                let ac_doms: Vec<&crate::model::Component> = ac_seen
                    .iter()
                    .filter_map(|aid| p.comp(*aid).filter(|x| x.kind == "ac_domain"))
                    .collect();
                if let [dom] = ac_doms.as_slice() {
                    let qd = crate::params::P { comp: dom, project: p, case: 0 };
                    if qd.choice("adim") == "3D"
                        && qd.choice("region") == crate::wbm_link::REGION_UNBOUNDED
                        && ac_count("ac_baffle") == 0
                    {
                        let env0 = analysis_map::param_env(p, 0);
                        let dom_center = if dom.params.contains_key("center") {
                            qd.vec3("center").ok()
                        } else {
                            dom.geom
                                .as_ref()
                                .and_then(|gr| p.geometry(gr.asset_id))
                                .and_then(|a| match a.single_primitive(&env0) {
                                    Ok(Some(
                                        crate::geom::eval::EvaluatedPrimitive::Sphere { center, .. }
                                        | crate::geom::eval::EvaluatedPrimitive::Box { center, .. }
                                        | crate::geom::eval::EvaluatedPrimitive::Ellipsoid { center, .. },
                                    )) => Some(center),
                                    _ => None,
                                })
                                .or_else(|| qd.vec3("center").ok())
                        };
                        let obs_list: Vec<&crate::model::Component> = ac_seen
                            .iter()
                            .filter_map(|aid| p.comp(*aid).filter(|x| x.kind == "ac_obstacle"))
                            .collect();
                        if let (Some(dc), [obs]) = (dom_center, obs_list.as_slice())
                            && let Some(gr) = &obs.geom
                            && let Some(asset) = p.geometry(gr.asset_id)
                            && let Ok(Some(crate::geom::eval::EvaluatedPrimitive::Box { center: bc, size: bs, rot_deg })) =
                                asset.single_primitive(&env0)
                            && rot_deg.iter().all(|a| a.abs() <= 1e-9)
                        {
                            let eps = 1e-6;
                            let inside = (0..3).all(|k| {
                                dc[k] > bc[k] - 0.5 * bs[k] + eps && dc[k] < bc[k] + 0.5 * bs[k] - eps
                            });
                            if !inside {
                                warn(
                                    &mut out,
                                    Some(dom.id),
                                    format!(
                                        "its center ({:.3}, {:.3}, {:.3}) lies outside box obstacle '{}' (center ({:.3}, {:.3}, {:.3}), size {:.3}×{:.3}×{:.3} m): 3D 'Unbounded (radiation / scattering)' sector partitioning will fail at runtime unless you move 'center' inside '{}' or switch 'region' to 'Unbounded with FE near field (3D, hybrid FE–WB)'",
                                        dc[0], dc[1], dc[2], obs.name, bc[0], bc[1], bc[2], bs[0], bs[1], bs[2], obs.name
                                    ),
                                );
                            }
                            let reach = ((bc[0] - dc[0]).abs() + 0.5 * bs[0]).hypot(
                                ((bc[1] - dc[1]).abs() + 0.5 * bs[1])
                                    .hypot((bc[2] - dc[2]).abs() + 0.5 * bs[2]),
                            );
                            if let Ok(rad) = qd.num("radius")
                                && rad > 0.0
                                && rad <= reach + 1e-6
                            {
                                warn(
                                    &mut out,
                                    Some(dom.id),
                                    format!(
                                        "truncation radius ({rad:.3} m) does not enclose obstacle '{}' (reach {reach:.3} m from domain center): increase 'radius' above {reach:.3} m (or set 0 for automatic)",
                                        obs.name
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            "cfd_rotor" if n.connected(c.id, "acoustic") => {
                let members: Vec<(&crate::model::Component, &str)> = n
                    .group_of
                    .get(&(c.id, "acoustic".to_string()))
                    .map(|g| {
                        n.members[*g].iter().filter_map(|(cid, pn)| p.comp(*cid).map(|cc| (cc, pn.as_str()))).collect()
                    })
                    .unwrap_or_default();
                let doms: Vec<&crate::model::Component> = members
                    .iter()
                    .filter(|(cc, pn)| cc.kind == "ac_domain" && *pn == "boundaries")
                    .map(|(cc, _)| *cc)
                    .collect();
                if doms.is_empty() {
                    err(&mut out, id, "its 'acoustic' interface is wired to something other than the 'boundaries' interface of an Acoustic Fluid Domain".into());
                } else {
                    if doms.len() > 1 {
                        err(&mut out, id, "is wired to more than one Acoustic Fluid Domain".into());
                    }
                    if doms.iter().any(|d| choice(d, "adim") != "3D") {
                        err(&mut out, id, "radiates in three dimensions: set the dimension of the Acoustic Fluid Domain it is wired to to 3D".into());
                    }
                    if !members.iter().any(|(cc, pn)| {
                        cc.kind == "wbm_acoustics"
                            && *pn == "model"
                            && choice(cc, "mode") == "Acoustic model built on the map"
                    }) {
                        warn(&mut out, id, "no Acoustics (WBM) analysis in the mode 'Acoustic model built on the map' is wired to its acoustic domain: the rotor tones are not solved".into());
                    }
                    if flag(c, "floor") && !members.iter().any(|(cc, _)| cc.kind == "ac_baffle") {
                        warn(&mut out, id, "its floor is part of the direct noise model only: the wave based model has no floor (wire an Acoustic Baffle at the floor height to the domain)".into());
                    }
                }
            }
            _ => {}
        }
        // Warn when optional spatial field storage is disabled on components with dedicated field viewers.
        {
            let qf = crate::params::P { comp: c, project: p, case: 0 };
            match c.kind.as_str() {
                "wbm_acoustics" => {
                    let legacy_zero = matches!(c.params.get("field_freqs"), Some(Value::Int(0)));
                    if !qf.boolean("store_fields") || legacy_zero {
                        warn(
                            &mut out,
                            id,
                            "spatial acoustic pressure fields are not stored ('Store pressure fields' is disabled): the Results → Fields 3D viewer will have no WBM field data".into(),
                        );
                    }
                }
                "fvm_flow_2d" => {
                    if !qf.boolean("store_fields") {
                        warn(
                            &mut out,
                            id,
                            "2D Navier–Stokes spatial field snapshots are not stored ('store_fields' is disabled): the Results → Fields viewer will not display velocity/pressure contours".into(),
                        );
                    }
                }
                "cfd_domain" => {
                    let dim_str = qf.choice("dim");
                    let is_3d = dim_str.starts_with("3D");
                    let frame_px = qf.int("frame_px").unwrap_or(320);
                    let vol_cells = qf.int("vol_cells").unwrap_or(50_000);
                    if frame_px <= 0 {
                        warn(
                            &mut out,
                            id,
                            "CFD 2D slice field storage is disabled ('frame_px' <= 0): CFD cut-plane field contours will not be available in Results".into(),
                        );
                    }
                    if is_3d && vol_cells <= 0 {
                        warn(
                            &mut out,
                            id,
                            "3D CFD volume field subsampling is disabled ('vol_cells' <= 0): 3D iso-surfaces, volume slices, streamlines, and velocity vectors will not be available in 3D Results".into(),
                        );
                    }
                    if !qf.boolean("record_stats") || !qf.boolean("record_vorticity") {
                        warn(
                            &mut out,
                            id,
                            "one or more CFD turbulent/vorticity field variables ('record_stats' or 'record_vorticity') are disabled: mean/RMS velocity, eddy viscosity, or vorticity magnitude fields will not be stored".into(),
                        );
                    }
                }
                "weld_process" => {
                    if !qf.boolean("record_frames") {
                        warn(
                            &mut out,
                            id,
                            "2D weld thermal/HAZ field snapshots are disabled ('record_frames' is off): spatial temperature and phase fields will not be stored".into(),
                        );
                    }
                }
                "mhd_blanket_duct" => {
                    if !qf.boolean("solve_2d_profile") {
                        warn(
                            &mut out,
                            id,
                            "2D cross-section MHD velocity/induced-field solver is disabled ('solve_2d_profile' is off): spatial 2D duct field profiles will not be stored".into(),
                        );
                    }
                }
                "echem_fuel_cell" => {
                    if !qf.boolean("run_1d_channel") {
                        warn(
                            &mut out,
                            id,
                            "along-the-channel 1D spatial fuel-cell profile is disabled ('run_1d_channel' is off): spatial species, current-density, and temperature profiles will not be stored".into(),
                        );
                    }
                }
                "sens_camera" | "sens_lidar" | "sens_radar" => {
                    if !qf.boolean("store_raw") {
                        warn(
                            &mut out,
                            id,
                            "raw sensor frame/point-cloud/range-Doppler field storage is disabled ('store_raw' is off): the Results → Sensors viewer will only show summary channels".into(),
                        );
                    }
                }
                "ctl_vision_measure" => {
                    // Warn when wired to a sens_camera with store_raw = false (vision metrology reads raw RGBA8 buffers).
                    let wired_cam_off = p.connections.iter().find_map(|con| {
                        let other = if Some(con.a.comp) == id {
                            Some(con.b.comp)
                        } else if Some(con.b.comp) == id {
                            Some(con.a.comp)
                        } else {
                            None
                        };
                        other
                            .and_then(|oid| p.comp(oid))
                            .filter(|oc| oc.kind == "sens_camera")
                            .filter(|oc| !crate::params::P { comp: oc, project: p, case: 0 }.boolean("store_raw"))
                    });
                    if let Some(cam) = wired_cam_off {
                        warn(
                            &mut out,
                            id,
                            format!(
                                "wired to camera '{}' with 'store_raw' disabled: vision metrology inspects raw RGBA8 buffers in CaseResult::sensor_raw and will produce no detections; enable 'Store raw frames' on '{}'",
                                cam.name, cam.name
                            ),
                        );
                    }
                }
                _ => {}
            }
        }
        // Generalized non-owner Domain::Mech multi-part wiring warnings:
        // (1) Wiring >1 rigid body directly to any non-owner Domain::Mech interface rigidly welds
        //     them into one assembly (skip cfd_body / cfd_rotor / cfd_domain, handled in cfd::link).
        // (2) Wiring >1 FE part directly to a single-target mechanical interface (skip intentional
        //     multi-FE ties/BCs and vibroacoustic_cavity, which emits an error).
        let skip_body_multi =
            matches!(c.kind.as_str(), "cfd_body" | "cfd_rotor" | "cfd_domain" | "sph_body" | "sph_domain");
        let skip_fe_multi = matches!(
            c.kind.as_str(),
            "fe_tie"
                | "node_face_tie"
                | "fe_cyclic_tie"
                | "fe_rbe2"
                | "fe_rbe3"
                | "fixed_support"
                | "fe_elastic_support"
                | "force"
                | "pressure"
                | "fe_body_load"
                | "prescribed_motion"
                | "temperature_bc"
                | "heat_flux_bc"
                | "convection_bc"
                | "radiation_bc"
                | "heat_source"
                | "heat_source_moving"
                | "voltage_bc"
                | "space_charge"
                | "surface_charge"
                | "dielectric_region"
                | "bolt_pretension"
                | "beam_sleeve"
                | "vibroacoustic_cavity"
        );
        for iface in &mech_conn {
            let mut seen_bodies: HashSet<u32> = HashSet::new();
            let mut body_names: Vec<&str> = Vec::new();
            let mut seen_fes: HashSet<u32> = HashSet::new();
            let mut fe_names: Vec<&str> = Vec::new();
            let check_fe = !skip_fe_multi
                && matches!(
                    iface.name.as_str(),
                    "mount" | "housing" | "rod" | "piston" | "body" | "fe_part" | "at" | "mech"
                );
            for con in &p.connections {
                let peer = if con.a.comp == c.id && con.a.interface == iface.name {
                    Some(con.b.comp)
                } else if con.b.comp == c.id && con.b.interface == iface.name {
                    Some(con.a.comp)
                } else {
                    None
                };
                if let Some(pid) = peer
                    && let Some(pc) = p.comp(pid)
                {
                    if !skip_body_multi && pc.kind == "body" && seen_bodies.insert(pid) {
                        body_names.push(pc.name.as_str());
                    }
                    if check_fe
                        && matches!(pc.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid")
                        && seen_fes.insert(pid)
                    {
                        fe_names.push(pc.name.as_str());
                    }
                }
            }
            if body_names.len() > 1 {
                warn(
                    &mut out,
                    id,
                    format!(
                        "multiple rigid bodies ({}) are directly wired to '{}': wiring them to the same mechanical interface rigidly welds them into one assembly; if they should move separately or only one should connect here, join them with a joint (e.g. Fixed Joint) and wire only the target body",
                        body_names.join(", "),
                        iface.name
                    ),
                );
            }
            if fe_names.len() > 1 {
                warn(
                    &mut out,
                    id,
                    format!(
                        "multiple FE parts ({}) are directly wired to single-target mechanical interface '{}': attach only one target FE part here (use a tie or rigid body if multiple FE parts should share a single connection frame)",
                        fe_names.join(", "),
                        iface.name
                    ),
                );
            }
        }
        // Generalized non-owner Domain::Shaft >1 shaft warning across all components
        // (skip el_pmsm / el_induction / el_dc_motor, already warned in circuit::link::validate).
        if !matches!(c.kind.as_str(), "el_pmsm" | "el_induction" | "el_dc_motor") {
            for iface in interfaces.iter().filter(|x| !x.owner && x.domain == Domain::Shaft) {
                let mut seen_shafts: HashSet<u32> = HashSet::new();
                let mut shaft_names: Vec<&str> = Vec::new();
                for con in &p.connections {
                    let peer = if con.a.comp == c.id && con.a.interface == iface.name {
                        Some((con.b.comp, con.b.interface.as_str()))
                    } else if con.b.comp == c.id && con.b.interface == iface.name {
                        Some((con.a.comp, con.a.interface.as_str()))
                    } else {
                        None
                    };
                    if let Some((pid, piface)) = peer
                        && let Some(pc) = p.comp(pid)
                        && owner_of(pc, piface) == Some(Owner::Shaft)
                        && seen_shafts.insert(pid)
                    {
                        shaft_names.push(pc.name.as_str());
                    }
                }
                if shaft_names.len() > 1 {
                    warn(
                        &mut out,
                        id,
                        format!(
                            "multiple shafts ({}) are wired to '{}': the connected shafts are rigidly tied together 1:1",
                            shaft_names.join(", "),
                            iface.name
                        ),
                    );
                }
            }
        }
        // ------------------------------------------------ physical values
        let pos = |k: &str| num(c, k).map(|v| v.is_finite() && v > 0.0).unwrap_or(true);
        match c.kind.as_str() {
            "body" => {
                let mm = choice(c, "mass_mode");
                let sh = choice(c, "shape");
                let has_builtin_shape = matches!(sh.as_str(), "Capsule" | "Cone");
                let unbound = c.geom.is_none() && !has_builtin_shape;
                if has_builtin_shape {
                    if !pos("radius") {
                        err(&mut out, id, format!("{sh} radius must be positive"));
                    }
                    if sh == "Capsule" {
                        if num(c, "height").is_some_and(|v| v < 0.0) {
                            err(&mut out, id, "Capsule height cannot be negative".into());
                        }
                    } else if !pos("height") {
                        err(&mut out, id, "Cone height must be positive".into());
                    }
                }
                if mm == "Point mass" && c.geom.is_some() {
                    warn(
                        &mut out,
                        id,
                        "a Geometry Asset is bound to this body, but 'Mass properties' is 'Point mass' — the bound geometry is ignored for mass, inertia, collision and visuals (switch 'Mass properties' or unbind the asset)".into(),
                    );
                }
                if mm == "From density" {
                    if unbound {
                        err(&mut out, id, "mass mode 'From density' requires a bound 3D Geometry Asset (or choose 'Point mass' / 'Given mass and inertia')".into());
                    }
                    if !pos("density") {
                        err(&mut out, id, "density must be positive".into());
                    }
                } else {
                    if mm == "Given mass (scaled inertia)" && unbound {
                        err(
                            &mut out,
                            id,
                            "mass mode 'Given mass (scaled inertia)' requires a bound 3D Geometry Asset".into(),
                        );
                    }
                    if !pos("mass") {
                        err(&mut out, id, "mass must be positive".into());
                    }
                }
                let nc = interfaces.iter().filter(|x| n.connected(c.id, &x.name)).count();
                if nc == 0 && matches!(p.study.kind, StudyKind::Static | StudyKind::Buckling) {
                    err(&mut out, id, "is unconstrained: a static analysis needs every body to be supported".into());
                }
                // collision margin: the edges of GJK shapes (hulls, cylinders) are rounded by it
                if flag(c, "collide") {
                    if unbound {
                        warn(&mut out, id, "contact is enabled on a body without a bound Geometry Asset (point mass has no collision shape)".into());
                    } else if let Some(asset) = c.geom.as_ref().and_then(|g| p.geometry(g.asset_id)) {
                        let env = crate::geom::eval::case_env(&p.cases, first_case);
                        let size = match asset.single_primitive(&env) {
                            Ok(Some(crate::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius })) => {
                                let l = crate::fe::geom::dist(a, b);
                                Some(("cylinder", radius.min(0.5 * l), l / (2.0 * radius.max(1e-12))))
                            }
                            Ok(Some(crate::geom::eval::EvaluatedPrimitive::PointsCsv { path })) if !path.is_empty() => {
                                crate::fe::io::read_points(&path).ok().filter(|v| v.len() >= 4).map(|v| {
                                    let ext: Vec<f64> = (0..3)
                                        .map(|k| {
                                            v.iter().map(|q| q[k]).fold(f64::NEG_INFINITY, f64::max)
                                                - v.iter().map(|q| q[k]).fold(f64::INFINITY, f64::min)
                                        })
                                        .collect();
                                    let (lo, hi) = (
                                        ext.iter().cloned().fold(f64::INFINITY, f64::min),
                                        ext.iter().cloned().fold(0.0, f64::max),
                                    );
                                    let mid = ext.iter().sum::<f64>() - lo - hi;
                                    ("convex hull", 0.5 * lo, hi / mid.max(1e-12))
                                })
                            }
                            _ => None,
                        };
                        if let Some((kind_lbl, half, aspect)) = size {
                            let m = p.study.collision_margin;
                            if half > 0.0 && m > 0.05 * half {
                                warn(
                                    &mut out,
                                    id,
                                    format!(
                                        "the collision margin of the Run Setup ({} m) is larger than 5 % of the smallest half dimension of this {} ({} m): its edges are rounded by the margin, which shrinks the supported footprint and the tipping stability; use a smaller margin, or 0 (automatic: 2 % of the half dimension of each body)",
                                        crate::model::fmt_num(m),
                                        kind_lbl,
                                        crate::model::fmt_num(half)
                                    ),
                                );
                            }
                            let _ = aspect;
                        }
                    }
                }
            }
            "heightfield" => {
                if !pos("lx") || !pos("ly") {
                    err(&mut out, id, "heightfield extents lx and ly must be positive".into());
                }
                let preset = choice(c, "preset");
                if preset == "CSV Grid" {
                    let csv = match c.params.get("csv_file") {
                        Some(Value::Text(s)) => s.trim(),
                        _ => "",
                    };
                    if csv.is_empty() {
                        err(&mut out, id, "heightfield preset 'CSV Grid' requires a CSV file path".into());
                    }
                } else {
                    let nx_bad = matches!(c.params.get("nx"), Some(Value::Int(v)) if *v < 2);
                    let ny_bad = matches!(c.params.get("ny"), Some(Value::Int(v)) if *v < 2);
                    if nx_bad || ny_bad {
                        err(&mut out, id, "heightfield grid samples nx and ny must be at least 2".into());
                    }
                    if matches!(preset.as_str(), "Sinusoidal" | "Ridged") && !pos("wavelength") {
                        err(&mut out, id, "wavelength must be positive".into());
                    }
                }
                if num(c, "swept_radius").is_some_and(|v| v < 0.0) {
                    err(&mut out, id, "collision swept radius cannot be negative".into());
                }
                if !flag(c, "fixed") && !pos("mass") {
                    err(&mut out, id, "movable heightfield mass must be positive".into());
                }
            }
            "fe_line" | "fe_shell" | "fe_solid" => {
                if !pos("rho") {
                    err(&mut out, id, "'rho' must be positive".into());
                }
                if let Some(nu) = num(c, "nu")
                    && !(0.0..0.5).contains(&nu)
                {
                    err(&mut out, id, "Poisson ratio must be in [0, 0.5)".into());
                }
                let el = choice(c, "element");
                let ct = choice(c, "contact");
                if !ct.is_empty() && ct != "None" {
                    let ph = choice(c, "physics");
                    if ph.starts_with("Scalar") || ph.starts_with("Thermal") {
                        err(&mut out, id, format!("contact needs a deforming part: '{ph}' has no displacements"));
                    }
                    if c.kind != "fe_line" && ct.starts_with("Segments") {
                        err(&mut out, id, "segment contact is for beams and cables (FE Line Part)".into());
                    }
                    if c.kind == "fe_line"
                        && ct.starts_with("Surface")
                        && !el.contains("Euler")
                        && !el.contains("ANCF")
                        && !el.contains("Cable")
                        && !el.contains("cable")
                    {
                        warn(&mut out, id, "surface contact of beams supports Euler, ANCF and cable elements; use 'Segments' or 'Node cloud' otherwise".into());
                    }
                    if ph.contains("multiphysics") && ct.starts_with("Segments") {
                        err(&mut out, id, "multiphysics parts support surface or node-cloud contact".into());
                    }
                    if c.params.get("reduce").map(|v| matches!(v, crate::model::Value::Bool(true))).unwrap_or(false) {
                        err(&mut out, id, "contact is not available on modally reduced parts".into());
                    }
                    if num(c, "contact_radius").map(|r| r < 0.0).unwrap_or(false) {
                        err(&mut out, id, "sphere-swept thickness must be ≥ 0".into());
                    }
                }
                match crate::fe::elem_info(&el) {
                    None => err(&mut out, id, format!("unknown element type '{el}'")),
                    Some(info) => {
                        if c.kind == "fe_solid" {
                            let ph = choice(c, "physics");
                            if ph.contains("multiphysics") && !(info.code == 40 || info.code == 42) {
                                err(
                                    &mut out,
                                    id,
                                    format!("{ph} needs 'Tetra 4 (corotational)' or 'Hexa 8 (corotational)' elements"),
                                );
                            }
                            if !ph.starts_with("Scalar") && info.code == 47 {
                                err(
                                    &mut out,
                                    id,
                                    "Tetra 4_P is a scalar element: choose a scalar-field physics".into(),
                                );
                            }
                            if (44..=46).contains(&info.code) {
                                warn(
                                    &mut out,
                                    id,
                                    "ANCF hexahedra assume brick-shaped elements: use a box geometry".into(),
                                );
                            }
                            if info.code == 45 {
                                // plasticity of the Hexa ANCF 3813_9 brick (a case attribute gives one value per case)
                                let plast: Vec<String> = match c.params.get("plasticity") {
                                    Some(Value::Param(n)) => p
                                        .cases
                                        .choice_params
                                        .iter()
                                        .find(|cp| cp.name == n.trim())
                                        .map(|cp| cp.values.clone())
                                        .unwrap_or_default(),
                                    _ => vec![choice(c, "plasticity")],
                                };
                                let dp = plast.iter().any(|s| s.starts_with("Drucker-Prager"));
                                let cap = plast.iter().any(|s| s == "Drucker-Prager cap");
                                if !plast.iter().all(|s| s == "None")
                                    && num(c, "yield").map(|y| y <= 0.0).unwrap_or(false)
                                {
                                    err(&mut out, id, "plasticity needs a positive yield stress (cohesion)".into());
                                }
                                if dp {
                                    let phi = num(c, "friction_angle").unwrap_or(0.0);
                                    let psi = num(c, "dilatancy").unwrap_or(0.0);
                                    if !(0.0..90.0).contains(&phi) {
                                        err(&mut out, id, "Drucker-Prager friction angle must be in [0°, 90°)".into());
                                    } else if choice(c, "dp_match") == "Compression" && phi.to_radians().tan() >= 3.0 {
                                        err(&mut out, id, "Drucker-Prager 'Compression' match needs tan(friction angle) < 3 (φ < 71.6°): the uniaxial compressive strength would be unbounded".into());
                                    }
                                    if !(0.0..90.0).contains(&psi) {
                                        err(&mut out, id, "Drucker-Prager dilatancy angle must be in [0°, 90°)".into());
                                    } else if psi > phi {
                                        warn(&mut out, id, "dilatancy angle larger than the friction angle: the flow rule would create more volume than the friction allows".into());
                                    }
                                }
                                if cap {
                                    if num(c, "friction_angle").map(|f| f <= 0.0).unwrap_or(false) {
                                        err(&mut out, id, "Drucker-Prager cap needs a friction angle above 0° (the cap shape scales with tan φ)".into());
                                    }
                                    if num(c, "cap_beta").map(|b| b < 0.0).unwrap_or(false) {
                                        err(&mut out, id, "cap ratio β must be ≥ 0 (0 selects 0.5·tan φ)".into());
                                    }
                                    // a case-parameter value is only known per case: checked when the case is assembled
                                    let table_is_case_param =
                                        matches!(c.params.get("cap_hardening"), Some(Value::Param(_)));
                                    if !table_is_case_param
                                        && let Err(e) =
                                            crate::assemble::parse_cap_hardening(&choice(c, "cap_hardening"))
                                    {
                                        err(&mut out, id, format!("Drucker-Prager cap hardening table: {e}"));
                                    }
                                }
                            }
                        }
                        if (21..=23).contains(&info.code) {
                            warn(
                                &mut out,
                                id,
                                "ANCF shells assume rectangular elements: best with a single rectangle geometry".into(),
                            );
                        }
                    }
                }
                match c.geom.as_ref().and_then(|g| p.geometry(g.asset_id)) {
                    None if c.geom.is_none() => err(&mut out, id, "the part has no bound Geometry Asset: bind or create one in Properties → Geometry (MCP: bind_component_geometry)".into()),
                    None => {} // missing asset id reported by the general Component::geom validator
                    Some(asset) => {
                        let mut seen_patch_warnings = HashSet::new();
                        for &ci in &active_cases {
                            let env = crate::geom::eval::case_env(&p.cases, ci);
                            if let Some(fe) = crate::geom::convert::to_fe_part_env(asset, &env) {
                                for w in crate::fe::select::check_patch_selectors(&fe) {
                                    if seen_patch_warnings.insert(w.clone()) {
                                        warn(&mut out, id, w);
                                    }
                                }
                            }
                        }
                        let mut names = HashSet::new();
                        for a in &asset.interfaces {
                            if !names.insert(a.name.clone()) {
                                err(&mut out, id, format!(
                                    "duplicate geometry interface name '{}' on Geometry Asset '{}': rename or remove the duplicate in Geometry → Mesh → Interfaces and regions (MCP: define_geometry_interface)",
                                    a.name, asset.name
                                ));
                            } else if library::def(&c.kind).is_some_and(|d| d.interface(&a.name).is_some()) {
                                err(&mut out, id, format!(
                                    "geometry interface '{}' clashes with a built-in {} interface of the same name: rename it in Geometry → Mesh → Interfaces and regions (MCP: define_geometry_interface)",
                                    a.name, def.name
                                ));
                            }
                            let has_override = asset.node_overrides.iter().any(|o| o.interface_name == a.name && !o.add_nodes.is_empty());
                            if a.selectors.is_empty() && !has_override {
                                warn(&mut out, id, format!(
                                    "geometry interface '{}' has no selection: add a selector in Geometry → Mesh → Interfaces and regions (MCP: define_geometry_interface)",
                                    a.name
                                ));
                            }
                        }
                        let reduce = matches!(c.params.get("reduce"), Some(Value::Bool(true)));
                        if num(c, "n_modes").is_some() && reduce && asset.interfaces.is_empty() {
                            err(&mut out, id, "modal reduction needs geometry interfaces (boundary nodes): define interfaces in Geometry → Mesh → Interfaces and regions (MCP: define_geometry_interface)".into());
                        }
                        // ChCmsAssembly supports 6-DOF beams/shells (Euler, IGA, Timoshenko, Reissner4)
                        // and 3-DOF corotational solids (Tet4, Tet10, Hex8, Hex20).
                        let ph = choice(c, "physics");
                        let field_part = ph.starts_with("Scalar") || ph.ends_with("(multiphysics)");
                        if reduce {
                            if field_part {
                                err(&mut out, id, "modal reduction is not supported for scalar or multiphysics field parts".into());
                            } else if crate::fe::elem_info(&el).map(|e| !matches!(e.code, 0..=3 | 20 | 40..=43)).unwrap_or(false) {
                                err(&mut out, id, format!("modal reduction supports Euler/IGA/Timoshenko beams, Reissner 4-node shells, and corotational Tet4/Tet10/Hex8/Hex20 solids: '{el}' is not supported"));
                            }
                            if choice(c, "reduction") == "Herting" && num(c, "n_modes").map(|m| m < 6.0).unwrap_or(false) {
                                err(&mut out, id, "Herting modal reduction requires at least 6 modes (to include the 6 rigid-body modes)".into());
                            }
                        }
                    }
                }
                if !interfaces.iter().any(|x| n.connected(c.id, &x.name))
                    && matches!(p.study.kind, StudyKind::Static | StudyKind::Buckling)
                {
                    warn(&mut out, id, "part is not connected to anything".into());
                }
            }
            "shaft" if !pos("inertia") => err(&mut out, id, "inertia must be positive".into()),
            "gas_volume" | "gas_combustor" | "chem_reactor" => {
                if !pos("v") {
                    err(&mut out, id, "volume must be positive".into());
                }
                if let Some(t0) = num(c, "T0") {
                    if !t0.is_finite() || t0 < 100.0 {
                        err(
                            &mut out,
                            id,
                            format!(
                                "initial temperature T0 = {} K is below the 100 K validity floor of the ideal-gas / NASA-7 equation of state",
                                crate::model::fmt_num(t0)
                            ),
                        );
                    }
                } else {
                    for &ci in &active_cases {
                        let q = crate::assemble::P { comp: c, project: p, case: ci };
                        if let Ok(t0) = q.num("T0")
                            && (!t0.is_finite() || t0 < 100.0)
                        {
                            err(
                                &mut out,
                                id,
                                format!(
                                    "case {}: initial temperature T0 = {} K is below the 100 K validity floor of the ideal-gas / NASA-7 equation of state",
                                    ci + 1,
                                    crate::model::fmt_num(t0)
                                ),
                            );
                            break;
                        }
                    }
                }
            }
            "gas_helmholtz" => {
                if !pos("v") {
                    err(&mut out, id, "cavity volume must be positive".into());
                }
                if !pos("neck_l") || !pos("neck_d") {
                    err(&mut out, id, "neck length and diameter must be positive".into());
                }
            }
            "gas_quarter_wave" | "gas_muffler" => {
                if !pos("length") || !pos("d") {
                    err(&mut out, id, "length and diameter must be positive".into());
                }
            }
            "gas_orifice" | "gas_valve" | "gas_throttle" if !pos("d") => {
                err(&mut out, id, "diameter must be positive".into());
            }
            "gas_nozzle" if !pos("a_t") || !pos("a_e") => {
                err(&mut out, id, "throat and exit areas must be positive".into());
            }
            _ => {}
        }
        // ------------------------------------------------ unified GeometryAsset binding checks
        if let Some(gr) = &c.geom {
            match p.geometry(gr.asset_id) {
                None => err(
                    &mut out,
                    id,
                    format!(
                        "references missing Geometry Asset #{}: rebind in Properties → Geometry (MCP: bind_component_geometry)",
                        gr.asset_id
                    ),
                ),
                Some(asset) => {
                    use crate::geom::{ExtrudeTarget, GeomDim, GeomFeature, GeomOp};
                    if let Some(allowed) = crate::geom::sync::allowed_geom_dims(c)
                        && !allowed.contains(&asset.dim)
                    {
                        let allowed_str: Vec<&str> = allowed.iter().map(|d| d.name()).collect();
                        err(
                            &mut out,
                            id,
                            format!(
                                "Geometry Asset '{}' is {} which does not match {} (requires {}): rebind in Properties → Geometry (MCP: bind_component_geometry)",
                                asset.name,
                                asset.dim.name(),
                                def.name,
                                allowed_str.join(" or ")
                            ),
                        );
                    }
                    if !asset.features.iter().any(|f| f.enabled) {
                        err(
                            &mut out,
                            id,
                            format!(
                                "Geometry Asset '{}' has no enabled features: add or enable a feature in Geometry → Design (MCP: add_geometry_feature)",
                                asset.name
                            ),
                        );
                    }
                    fn check_feature_ops(
                        out: &mut Vec<Issue>,
                        id: Option<u32>,
                        asset_name: &str,
                        dim: GeomDim,
                        feats: &[GeomFeature],
                    ) {
                        for feat in feats {
                            if matches!(feat.shape, GeomOp::Unknown) {
                                out.push(Issue {
                                    error: feat.enabled,
                                    comp: id,
                                    conn: None,
                                    msg: format!(
                                        "Geometry Asset '{}' feature #{} ('{}') has an unrecognized operation (saved by a newer version or unsupported op): remove or replace it in Geometry → Design (MCP: add_geometry_feature)",
                                        asset_name, feat.id, feat.name
                                    ),
                                });
                                continue;
                            }
                            if feat.enabled && !feat.shape.allowed_in(dim) {
                                out.push(Issue {
                                    error: true,
                                    comp: id,
                                    conn: None,
                                    msg: format!(
                                        "Geometry Asset '{}' feature #{} ('{}') is not allowed in a {} asset: remove or move it in Geometry → Design (MCP: add_geometry_feature)",
                                        asset_name, feat.id, feat.name, dim.name()
                                    ),
                                });
                            }
                            if feat.enabled {
                                let import_path = match &feat.shape {
                                    GeomOp::SurfaceImport { src }
                                    | GeomOp::ShellMeshImport { src }
                                    | GeomOp::VolumeImport { src } => Some(src.path.as_str()),
                                    _ => None,
                                };
                                if let Some(path) = import_path
                                    && crate::fe::io::is_cad(path)
                                    && !crate::chrono::cad_available()
                                {
                                    out.push(Issue {
                                        error: true,
                                        comp: id,
                                        conn: None,
                                        msg: "STEP / IGES / BREP import needs OpenCASCADE: install it and rebuild, or export the CAD model to STL / OBJ".into(),
                                    });
                                }
                                if let GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } =
                                    &feat.shape
                                    && let ExtrudeTarget::Inline { features } = profile.as_ref()
                                {
                                    check_feature_ops(out, id, asset_name, GeomDim::D2, features);
                                }
                            }
                        }
                    }
                    check_feature_ops(&mut out, id, &asset.name, asset.dim, &asset.features);
                    if matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid") {
                        match &asset.mesh_spec {
                            None => err(
                                &mut out,
                                id,
                                format!(
                                    "Geometry Asset '{}' has no MeshSpec (required by {}): configure meshing in Geometry → Mesh → Meshing (MCP: mesh_geometry)",
                                    asset.name, def.name
                                ),
                            ),
                            Some(ms) => {
                                if !ms.enabled {
                                    err(
                                        &mut out,
                                        id,
                                        format!(
                                            "Geometry Asset '{}' has meshing disabled: enable it in Geometry → Mesh → Meshing (MCP: mesh_geometry)",
                                            asset.name
                                        ),
                                    );
                                }
                                if !ms.size.is_finite() || ms.size <= 0.0 {
                                    err(
                                        &mut out,
                                        id,
                                        format!(
                                            "Geometry Asset '{}' mesh size must be positive: update it in Geometry → Mesh → Meshing (MCP: mesh_geometry)",
                                            asset.name
                                        ),
                                    );
                                }
                                if !ms.min_size.is_finite() || ms.min_size <= 0.0 {
                                    err(
                                        &mut out,
                                        id,
                                        format!(
                                            "Geometry Asset '{}' minimum mesh size must be positive: update it in Geometry → Mesh → Meshing (MCP: mesh_geometry)",
                                            asset.name
                                        ),
                                    );
                                }
                                if ms.growth < 1.0 {
                                    err(
                                        &mut out,
                                        id,
                                        format!(
                                            "Geometry Asset '{}' mesh growth rate must be ≥ 1: update it in Geometry → Mesh → Meshing (MCP: mesh_geometry)",
                                            asset.name
                                        ),
                                    );
                                }
                                if ms.min_size > ms.size {
                                    warn(
                                        &mut out,
                                        id,
                                        format!(
                                            "Geometry Asset '{}' minimum mesh size is larger than the element size: adjust sizes in Geometry → Mesh → Meshing (MCP: mesh_geometry)",
                                            asset.name
                                        ),
                                    );
                                }
                                let expected_dim = match asset.dim {
                                    GeomDim::D1 => 1,
                                    GeomDim::D2 => 2,
                                    GeomDim::D3 => 3,
                                };
                                if ms.shape.dim() != expected_dim {
                                    err(
                                        &mut out,
                                        id,
                                        format!(
                                            "Geometry Asset '{}' mesh element shape {:?} does not match {}: choose a {} element shape in Geometry → Mesh → Meshing (MCP: mesh_geometry)",
                                            asset.name,
                                            ms.shape,
                                            asset.dim.name(),
                                            asset.dim.name()
                                        ),
                                    );
                                } else {
                                    let el = choice(c, "element");
                                    if let Some(info) = crate::fe::elem_info(&el)
                                        && info.dim == asset.dim.to_part_dim()
                                    {
                                        let ph =
                                            if c.kind == "fe_solid" { choice(c, "physics") } else { String::new() };
                                        let target_shape = if ph.starts_with("Scalar field") {
                                            crate::fe::ElemShape::Tet4
                                        } else if ph.contains("multiphysics") {
                                            info.shape.linear()
                                        } else {
                                            info.shape
                                        };
                                        if ms.shape != target_shape {
                                            warn(
                                                &mut out,
                                                id,
                                                format!(
                                                    "Geometry Asset '{}' MeshSpec shape ({:?}) does not match component element '{}' ({:?}); the run will mesh with {:?}. Update the mesh shape in Geometry → Mesh → Meshing (MCP: mesh_geometry) or change the component's element in Properties",
                                                    asset.name, ms.shape, el, target_shape, target_shape
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(reg) = gr.region.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        let regs = asset.effective_regions();
                        if !regs.iter().any(|(_, rn)| rn == reg) {
                            err(
                                &mut out,
                                id,
                                format!(
                                    "region '{reg}' does not exist on Geometry Asset '{}': select a valid region in Properties → Geometry (MCP: bind_component_geometry) or add it in Geometry → Design (MCP: add_geometry_feature)",
                                    asset.name
                                ),
                            );
                        }
                    }
                    if let Some(prof) = gr.profile.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        let has_prof = asset.features.iter().any(|f| {
                            f.enabled
                                && f.name == prof
                                && matches!(
                                    &f.shape,
                                    GeomOp::Sketch { closed: false, .. } | GeomOp::Polyline { closed: false, .. }
                                )
                        }) || asset.interfaces.iter().any(|i| i.name == prof);
                        if !has_prof {
                            err(
                                &mut out,
                                id,
                                format!(
                                    "open profile '{prof}' not found on Geometry Asset '{}': select a valid open Sketch/Polyline in Properties → Geometry (MCP: bind_component_geometry) or add one in Geometry → Design (MCP: add_geometry_feature)",
                                    asset.name
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
    // study
    let st = &p.study;
    let min_dt = crate::scope::min_dt_for(p);
    if st.kind == StudyKind::Transient {
        if st.t_end <= 0.0 {
            err(&mut out, None, "Run Setup: end time must be positive".into());
        }
        if !st.dt.is_finite() || st.dt < min_dt {
            err(
                &mut out,
                None,
                format!(
                    "Run Setup: time step must be at least {} s (negative, zero and smaller values are not allowed)",
                    crate::model::fmt_sci(min_dt)
                ),
            );
        }
        let mut finest_dt = st.dt;
        for v in [
            st.substeps.mech_dt,
            st.substeps.cfd_dt,
            st.substeps.thermal_dt,
            st.substeps.gas_dt,
            st.substeps.hyd_dt,
            st.substeps.refrig_dt,
            st.substeps.mag_dt,
            st.substeps.control_dt,
            st.circuit.step,
        ] {
            if v.is_finite() && v > 0.0 && v < st.dt {
                finest_dt = finest_dt.min(v);
            }
        }
        if !st.out_dt.is_finite() || st.out_dt < min_dt {
            err(
                &mut out,
                None,
                format!("Run Setup: output interval must be at least {} s", crate::model::fmt_sci(min_dt)),
            );
        } else if st.out_dt < finest_dt * (1.0 - 1e-9) {
            if finest_dt < st.dt * (1.0 - 1e-9) {
                warn(
                    &mut out,
                    None,
                    format!(
                        "Run Setup: output interval is smaller than the finest active substep ({} s)",
                        crate::model::fmt_num(finest_dt)
                    ),
                );
            } else {
                warn(&mut out, None, "Run Setup: output interval is smaller than the time step".into());
            }
        } else if st.t_end > 0.0 && st.t_end / st.out_dt < 2.0 {
            warn(
                &mut out,
                None,
                format!(
                    "Run Setup: output interval ({} s) produces fewer than 3 frames across the run (t_end = {} s); reduce 'Output interval'",
                    crate::model::fmt_num(st.out_dt),
                    crate::model::fmt_num(st.t_end)
                ),
            );
        }
        let sub = &st.substeps;
        for (label, val) in [
            ("Mechanics / Contact", sub.mech_dt),
            ("CFD", sub.cfd_dt),
            ("Thermal", sub.thermal_dt),
            ("Gas", sub.gas_dt),
            ("Hydraulics", sub.hyd_dt),
            ("Refrigerant", sub.refrig_dt),
            ("Magnetics", sub.mag_dt),
            ("Control", sub.control_dt),
        ] {
            if !val.is_finite() || val < 0.0 {
                err(
                    &mut out,
                    None,
                    format!(
                        "Run Setup → Per-physics time steps: {label} time step must be >= 0 (0 = use Study time step)"
                    ),
                );
            } else if val > 0.0 && st.t_end > 0.0 && val > st.t_end {
                warn(
                    &mut out,
                    None,
                    format!(
                        "Run Setup → Per-physics time steps: {label} time step ({} s) exceeds End time ({} s)",
                        crate::model::fmt_num(val),
                        crate::model::fmt_num(st.t_end)
                    ),
                );
            }
        }
        check_transient_nyquist(p, &mut out);
    }
    // Non-timestep Run Setup checks: gravity on gravity-driven physics, solver vs FEA
    let g_norm = (st.gravity[0] * st.gravity[0] + st.gravity[1] * st.gravity[1] + st.gravity[2] * st.gravity[2]).sqrt();
    if g_norm < 1e-6 {
        let grav_comps: Vec<&str> = p
            .components
            .iter()
            .filter(|c| {
                crate::vehicle::is_vehicle(&c.kind)
                    || matches!(c.kind.as_str(), "hydro_body" | "granular")
                    || (c.kind == "cfd_domain" && flag(c, "free_surface") && flag(c, "gravity"))
                    || (c.kind == "sph_domain" && flag(c, "gravity"))
            })
            .map(|c| c.name.as_str())
            .collect();
        if !grav_comps.is_empty() {
            warn(
                &mut out,
                None,
                format!(
                    "Run Setup → Gravity is zero, but this model contains gravity-driven components ({}); verify whether gravity (e.g. [0, 0, -9.81] m/s²) should be enabled",
                    grav_comps.join(", ")
                ),
            );
        }
    }
    if p.components.iter().any(|c| {
        matches!(c.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid")
            && !analysis_map::is_wired_to_any_analysis(p, c.id)
    }) && let Some(sol @ (crate::model::LinearSolver::Psor | crate::model::LinearSolver::BarzilaiBorwein)) =
        st.solver
    {
        warn(
            &mut out,
            None,
            format!(
                "Run Setup → Solver: iterative complementarity solver ({}) converges poorly on stiff FEA meshes; use a direct solver (SparseQR, SparseLU, or PardisoMKL) for models with FE parts",
                sol.name()
            ),
        );
    }
    if st.kind == StudyKind::DcSweep {
        let dc = &st.dc_sweep;
        if dc.steps < 2 {
            err(&mut out, None, "DC Sweep: number of steps must be at least 2".into());
        }
        if !dc.start.is_finite() || !dc.stop.is_finite() {
            err(&mut out, None, "DC Sweep: start and stop values must be finite".into());
        } else {
            if dc.log && (dc.start <= 0.0 || dc.stop <= 0.0) {
                err(&mut out, None, "DC Sweep: logarithmic sweep requires positive start and stop values".into());
            }
            if (dc.start - dc.stop).abs() < 1e-15 {
                warn(&mut out, None, "DC Sweep: start and stop values are equal (zero sweep span)".into());
            }
        }
    }
    if matches!(st.kind, StudyKind::Modal | StudyKind::Buckling | StudyKind::RandomVibration) && st.n_modes == 0 {
        err(&mut out, None, "Run Setup: number of modes must be ≥ 1".into());
    }
    // arc-length continuation follows the mechanical equilibrium path only
    if st.kind == StudyKind::Static && st.static_continuation == crate::model::StaticContinuation::ArcLength {
        let coupled =
            p.components.iter().any(|c| crate::circuit::is_circuit(&c.kind) || crate::thermal_net::is_thermal(&c.kind));
        if coupled {
            warn(&mut out, None, "arc-length continuation solves the mechanical equilibrium path only: circuit and heat network components are not coupled".into());
        }
        // path parameters: the load factor runs from 0 to arc_lambda_end in steps that start at arc_dlambda
        if !st.arc_lambda_end.is_finite() || st.arc_lambda_end == 0.0 {
            err(
                &mut out,
                None,
                "Run Setup → arc length: the final load factor must be a finite, nonzero number".into(),
            );
        }
        if !st.arc_dlambda.is_finite() || st.arc_dlambda <= 0.0 {
            err(&mut out, None, "Run Setup → arc length: the first load-factor increment must be positive".into());
        }
        if st.arc_steps == 0 {
            err(&mut out, None, "Run Setup → arc length: the maximum number of steps must be at least 1".into());
        }
    }
    // state checkpoint written at the end of a successful run: the target has to be a writable file name
    // (missing folders are created, so the nearest existing ancestor is what has to accept the file)
    if !st.save_checkpoint_file.is_empty() {
        let name = st.save_checkpoint_file.trim();
        let path = std::path::Path::new(name);
        if name.is_empty() {
            warn(
                &mut out,
                None,
                "Run Setup → Save checkpoint: the file name is blank, no checkpoint is written".into(),
            );
        } else if path.file_name().is_none()
            || name.ends_with('/')
            || name.ends_with(std::path::MAIN_SEPARATOR)
            || path.is_dir()
        {
            err(
                &mut out,
                None,
                format!(
                    "Run Setup → Save checkpoint: '{name}' is not a file name (a folder, or no name after the folder)"
                ),
            );
        } else {
            if path.extension().is_none_or(|x| !x.eq_ignore_ascii_case("omps")) {
                warn(
                    &mut out,
                    None,
                    format!(
                        "Run Setup → Save checkpoint: '{name}' does not end in .omps, the extension of state checkpoints"
                    ),
                );
            }
            match path.ancestors().skip(1).find(|a| !a.as_os_str().is_empty() && a.exists()) {
                Some(dir) if !dir.is_dir() => err(
                    &mut out,
                    None,
                    format!(
                        "Run Setup → Save checkpoint: '{}' is a file, so '{name}' cannot be created in it",
                        dir.display()
                    ),
                ),
                Some(dir) if std::fs::metadata(dir).is_ok_and(|m| m.permissions().readonly()) => warn(
                    &mut out,
                    None,
                    format!(
                        "Run Setup → Save checkpoint: the folder '{}' is read-only, the checkpoint cannot be written",
                        dir.display()
                    ),
                ),
                _ => {}
            }
            if path.is_file() && std::fs::metadata(path).is_ok_and(|m| m.permissions().readonly()) {
                warn(
                    &mut out,
                    None,
                    format!("Run Setup → Save checkpoint: '{name}' is read-only, the checkpoint cannot overwrite it"),
                );
            }
        }
    }
    if p.components.is_empty() {
        err(&mut out, None, "the model is empty: add components from the library, ask the Assistant, or open an example".into());
    }
    let solver = st.effective_solver();
    if !solver.available() {
        out.push(Issue {
            error: false,
            comp: None,
            conn: None,
            msg: format!(
                "{} is not compiled into this build (Chrono without that module): ChSolverSparseLU is used instead",
                solver.name()
            ),
        });
    }
    if st.multicore == crate::model::MulticoreMode::On {
        if !crate::chrono::multicore_available() {
            out.push(Issue {
                error: false,
                comp: None,
                conn: None,
                msg: "Chrono::Multicore is not compiled into this build: the standard Chrono system is used".into(),
            });
        } else if let Err(e) = crate::assemble::multicore_compatible(p) {
            err(&mut out, None, format!("Run Setup → Multicore is On, but {e} (set it to Auto or Off)"));
        }
    }
    // diagonal mass lumping coefficients (the bridge replaces ck <= 0 by 1000 and cr < 0 by 0)
    if st.explicit_lumping && st.kind == StudyKind::Transient {
        if !st.explicit_ck.is_finite() || !st.explicit_cr.is_finite() {
            err(
                &mut out,
                None,
                "Run Setup → diagonal mass lumping: the coefficients ck and cr must be finite numbers".into(),
            );
        } else {
            if st.explicit_ck <= 0.0 {
                warn(
                    &mut out,
                    None,
                    format!(
                        "Run Setup → diagonal mass lumping: ck = {} is not positive, the default 1000 is used",
                        crate::model::fmt_num(st.explicit_ck)
                    ),
                );
            }
            if st.explicit_cr < 0.0 {
                warn(
                    &mut out,
                    None,
                    format!(
                        "Run Setup → diagonal mass lumping: cr = {} is negative, 0 is used",
                        crate::model::fmt_num(st.explicit_cr)
                    ),
                );
            }
        }
        if !(4..=6).contains(&st.integrator.code()) {
            warn(
                &mut out,
                None,
                format!(
                    "Run Setup → diagonal mass lumping only applies to the explicit integrators (Leapfrog, explicit Euler): it is ignored with {}",
                    st.integrator.name()
                ),
            );
        }
    }
    if st.explicit_lumping
        && st.kind == StudyKind::Transient
        && st.multicore == crate::model::MulticoreMode::On
        && matches!(
            st.integrator,
            crate::model::Integrator::Leapfrog
                | crate::model::Integrator::EulerExplicitII
                | crate::model::Integrator::EulerSemiImplicit
        )
    {
        warn(&mut out, None, "Run Setup → diagonal mass lumping is not available with Chrono::Multicore: the run uses the full mass matrix".into());
    }
    explicit_integration_checks(p, &mut out);
    // laminate layups of shells and user-code property laws of the project materials
    for c in &p.components {
        let id = Some(c.id);
        if c.kind == "fe_rbe2"
            && let Some(Value::Text(cm)) = c.params.get("cm")
            && (cm.trim().is_empty() || !cm.trim().chars().all(|ch| ('1'..='6').contains(&ch)))
        {
            err(
                &mut out,
                id,
                "'Constrained components (CM)' must be a non-empty set of the digits 1-6 (e.g. 123 or 123456)".into(),
            );
        }
        if c.kind == "fe_shell"
            && let Some(Value::Text(txt)) = c.params.get("layup")
            && !txt.trim().is_empty()
        {
            match crate::materials::parse_layup(txt) {
                Err(e) => err(&mut out, id, format!("layup: {e}")),
                Ok(pl) => {
                    let h = crate::materials::layup_thickness(&pl);
                    if num(c, "t").is_some_and(|t| (t - h).abs() > 1e-6 * h) {
                        warn(&mut out, id, format!("Thickness is ignored: the laminate is {h:.4e} m thick"));
                    }
                    if choice(c, "material") == "Orthotropic" {
                        warn(
                            &mut out,
                            id,
                            "the Material model attributes are ignored: the plies carry the material".into(),
                        );
                    }
                    if pl.iter().any(|l| l.material.yield_stress.is_some())
                        && !matches!(
                            choice(c, "element").as_str(),
                            "Reissner shell (4-node)" | "BST thin shell (triangle)"
                        )
                    {
                        warn(&mut out, id, "ply plasticity (yield=) acts only in Reissner and BST shells".into());
                    }
                    warn(
                        &mut out,
                        id,
                        format!(
                            "composite layup ({} plies, h = {h:.4e} m): the 3D shell von Mises contour shows homogeneous section-equivalent stress (n/t ± 6m/t²), which does not represent individual ply stresses; use Classical Lamination Theory ply stress and failure index recovery (clt_laminate)",
                            pl.len()
                        ),
                    );
                }
            }
        }
    }
    for m in &p.materials {
        for msg in m.user_code_problems() {
            err(&mut out, None, msg);
        }
    }
    if let Some(msg) = crate::model::LinearSolver::pardiso_advice(p) {
        warn(&mut out, None, format!("Run Setup → Solver: {msg}"));
    }
    // state checkpoint restart: the file must exist, parse, and belong to this model
    if !st.restart_file.trim().is_empty() {
        let path = std::path::Path::new(st.restart_file.trim());
        if !path.is_file() {
            err(
                &mut out,
                None,
                format!(
                    "Run Setup → Restart from: file '{}' does not exist (the run would fail to load it)",
                    path.display()
                ),
            );
        } else {
            match crate::run::load_checkpoint(path) {
                Err(e) => err(&mut out, None, format!("Run Setup → Restart from: {e}")),
                Ok(cp) => {
                    if !cp.project_name.is_empty() && cp.project_name != p.name {
                        warn(
                            &mut out,
                            None,
                            format!(
                                "Run Setup → Restart from: the checkpoint was written by model '{}', not '{}'",
                                cp.project_name, p.name
                            ),
                        );
                    }
                    let known = |n: &str| p.components.iter().any(|c| c.name == n);
                    let names = cp
                        .thermal_temps
                        .iter()
                        .map(|x| x.0.as_str())
                        .chain(cp.circuit_states.iter().map(|x| x.0.as_str()))
                        .chain(cp.gas_states.iter().map(|x| x.0.as_str()))
                        .chain(cp.shaft_speeds.iter().map(|x| x.0.as_str()));
                    let mut missing: Vec<&str> = names.filter(|n| !known(n)).collect();
                    missing.sort_unstable();
                    missing.dedup();
                    if !missing.is_empty() {
                        warn(
                            &mut out,
                            None,
                            format!(
                                "Run Setup → Restart from: no component named {} in this model: those states are ignored",
                                missing.join(", ")
                            ),
                        );
                    }
                    let total =
                        cp.thermal_temps.len() + cp.circuit_states.len() + cp.gas_states.len() + cp.shaft_speeds.len();
                    if total == 0 {
                        warn(&mut out, None, "Run Setup → Restart from: the checkpoint holds no thermal, circuit, gas or shaft states: nothing is restarted".into());
                    }
                    let unckpt = crate::run::uncheckpointed_mech_components(p);
                    if !unckpt.is_empty() {
                        let listed = if unckpt.len() <= 5 {
                            unckpt.join(", ")
                        } else {
                            format!("{} and {} more", unckpt[..5].join(", "), unckpt.len() - 5)
                        };
                        warn(
                            &mut out,
                            None,
                            format!(
                                "Run Setup → Restart from: checkpoint does not store rigid-body or finite-element mechanical states ({listed}); those components will restart from their initial state"
                            ),
                        );
                    }
                }
            }
        }
    }
    if st.auto_stop_periodic && st.kind != StudyKind::Transient {
        warn(
            &mut out,
            None,
            "Run Setup → periodic steady-state stop only acts in the Transient study: it is ignored".into(),
        );
    }
    if st.auto_stop_periodic && st.kind == StudyKind::Transient {
        if !st.periodic_period.is_finite() {
            err(
                &mut out,
                None,
                "Run Setup → periodic steady-state stop: the cycle period must be a finite number".into(),
            );
        } else if st.periodic_period <= 0.0 {
            warn(
                &mut out,
                None,
                "Run Setup → periodic steady-state stop is on but the cycle period is not > 0: the stop stays off"
                    .into(),
            );
        } else {
            if st.dt > 0.0 && st.periodic_period < st.dt {
                err(&mut out, None, "Run Setup → periodic steady-state stop: the cycle period is shorter than the time step, no cycle can be resolved".into());
            } else if st.dt > 0.0 && (st.periodic_period / st.dt - (st.periodic_period / st.dt).round()).abs() > 1e-6 {
                warn(&mut out, None, "Run Setup → periodic steady-state stop: the cycle period is not a whole number of time steps, so the cycle boundaries are taken at the nearest step and the cycles are compared with a small offset".into());
            }
            if st.t_end < st.periodic_period * st.periodic_min_cycles.max(2) as f64 {
                warn(
                    &mut out,
                    None,
                    "Run Setup → the end time is shorter than periodic_min_cycles cycles: the run cannot stop early"
                        .into(),
                );
            }
        }
        if !st.periodic_tol.is_finite() || st.periodic_tol <= 0.0 {
            err(&mut out, None, "Run Setup → periodic steady-state stop: the tolerance must be positive".into());
        } else if st.periodic_tol >= 1.0 {
            warn(
                &mut out,
                None,
                "Run Setup → periodic steady-state stop: a tolerance of 1 (100 %) or more accepts any run as periodic"
                    .into(),
            );
        }
        if st.periodic_min_cycles < 2 {
            warn(&mut out, None, "Run Setup → periodic steady-state stop: at least 2 cycles are always compared, the minimum number of cycles is raised to 2".into());
        }
    }
    if st.kind == StudyKind::Transient
        && st.integrator != crate::model::Integrator::EulerImplicitLinearized
        && let Some(why) = crate::assemble::needs_linearized_euler(p)
    {
        out.push(Issue {
            error: false,
            comp: None,
            conn: None,
            msg: format!(
                "{why} need(s) the linearized Euler integrator: it is used instead of {}",
                st.integrator.name()
            ),
        });
    }
    // electrostatics parts: every part needs an electrode (the potential is otherwise undetermined), and only the
    // Static and Transient studies solve the field
    for c in p.components.iter().filter(|c| c.kind == "fe_solid" && choice(c, "physics").contains("electro")) {
        let groups: Vec<usize> =
            library::interfaces_of(c).iter().filter_map(|x| n.group_of.get(&(c.id, x.name.clone())).copied()).collect();
        let has_electrode = p.components.iter().any(|v| {
            v.kind == "voltage_bc" && n.group_of.get(&(v.id, "surface".to_string())).is_some_and(|g| groups.contains(g))
        });
        if !has_electrode {
            err(&mut out, Some(c.id), "an electrostatics part needs at least one Electrode (Electric Potential) on a connection area: the potential is otherwise undetermined".into());
        }
        if matches!(st.kind, StudyKind::Modal | StudyKind::Frequency | StudyKind::RandomVibration) {
            warn(
                &mut out,
                Some(c.id),
                format!(
                    "the {} study does not solve the electrostatic field: use a Static or Transient study",
                    st.kind.name()
                ),
            );
        }
    }
    // frequency-domain study: harmonic inputs and what the linearization leaves out
    if st.kind == StudyKind::Frequency {
        let loads = p.components.iter().any(|c| library::HARMONIC_LOADS.iter().any(|(k, _, _)| *k == c.kind));
        let acoustic_model =
            p.components.iter().any(|c| c.kind == "wbm_acoustics" && !choice(c, "mode").starts_with("Radiation"))
                || (!p.components.iter().any(|c| {
                    !crate::circuit::is_circuit(&c.kind)
                        && !crate::gas::is_gas(&c.kind)
                        && !crate::mag::is_magnetic(&c.kind)
                        && library::interfaces_of(c).iter().any(|x| x.domain == Domain::Mech)
                }) && p.components.iter().any(|c| {
                    crate::circuit::is_circuit(&c.kind) || c.kind == "gas_source" || crate::mag::is_magnetic(&c.kind)
                }));
        // duct chains and analytic Rayleigh radiators are driven by their own source, not by a mechanical load
        if !loads && !acoustic_model && !crate::acoustics1d::is_standalone(p) {
            out.push(Issue { error: false, comp: None, conn: None, msg: "frequency-domain study without a harmonic load (Force / Moment, Pressure, Torque Source, Applied Torque): the response is zero".into() });
        }
        if st.f_min <= 0.0 || st.f_max < st.f_min {
            err(&mut out, None, "frequency-domain study: the frequency range must satisfy 0 < f_min ≤ f_max: set a positive start frequency f_min with f_min ≤ f_max in Run Setup".into());
        }
        if st.n_freq == 0 {
            err(&mut out, None, "frequency-domain study: number of frequency points must be ≥ 1: set 'Number of frequencies' to at least 1 in Run Setup".into());
        } else if st.f_max > st.f_min && st.n_freq < 5 && !p.components.iter().any(|c| c.kind == "mag_domain_3d") {
            warn(
                &mut out,
                None,
                format!(
                    "Run Setup: frequency sweep has only {} points across {}–{} Hz, which may miss narrow resonance peaks; increase 'Number of frequencies'",
                    st.n_freq,
                    crate::model::fmt_num(st.f_min),
                    crate::model::fmt_num(st.f_max)
                ),
            );
        } else if (st.f_max - st.f_min).abs() < 1e-15 && st.n_freq > 1 {
            warn(
                &mut out,
                None,
                format!(
                    "Run Setup: f_min equals f_max ({} Hz) with {} frequency points (all points evaluate the same frequency): set f_max > f_min for a sweep, or set 'Number of frequencies' to 1",
                    crate::model::fmt_num(st.f_min),
                    st.n_freq
                ),
            );
        }
        for c in &p.components {
            let msg = match c.kind.as_str() {
                "prescribed_motion" | "motor_rot" | "motor_lin" | "motor_speed" | "motor_angle" => Some(
                    "imposed motions are held at their initial state in the frequency-domain study (they are constraints, not harmonic inputs): use a harmonic Force / Moment or Torque Source for frequency response, or switch to a Transient study",
                ),
                "floor" | "heightfield" | "conveyor" | "particle_cloud" | "granular" => Some(
                    "contact is not part of the linearized frequency-domain model: switch to a Transient study for contact dynamics, or replace contact with linearized springs / joints",
                ),
                "peri_solid" => Some(
                    "peridynamic matter is not linearized in the frequency-domain study: switch to a Transient or Static study, or use an FE Solid Part for linear harmonic response",
                ),
                k if crate::vehicle::is_vehicle(k) => Some(
                    "vehicles (tires, terrain contact, drivers) are not linearized in the frequency-domain study: switch to a Transient study to simulate vehicle dynamics",
                ),
                _ => None,
            };
            if let Some(m) = msg {
                warn(&mut out, Some(c.id), m.into());
            }
        }
    }
    if st.kind == StudyKind::RandomVibration {
        let has_mech = !p.components.is_empty()
            && p.components
                .iter()
                .any(|c| library::interfaces_of(c).iter().any(|x| matches!(x.domain, Domain::Mech | Domain::Shaft)));
        if !has_mech {
            err(
                &mut out,
                None,
                "Random Vibration (PSD): requires a mechanical or structural model (Rigid Body, FE Part, Shell, Beam, or Shaft)".into(),
            );
        }
        if !st.psd_f_min.is_finite() || !st.psd_f_max.is_finite() || st.psd_f_min <= 0.0 || st.psd_f_max < st.psd_f_min
        {
            err(
                &mut out,
                None,
                "Random Vibration (PSD): frequency bounds must satisfy 0 < psd_f_min ≤ psd_f_max".into(),
            );
        }
        if st.psd_n_freqs < 1 {
            err(
                &mut out,
                None,
                "Random Vibration (PSD): baseline grid count psd_n_freqs must be ≥ 1".into(),
            );
        } else if st.psd_f_max > st.psd_f_min && st.psd_n_freqs < 10 {
            warn(
                &mut out,
                None,
                format!(
                    "Random Vibration (PSD): baseline frequency count psd_n_freqs = {} across {}–{} Hz is coarse (resonant peaks are refined automatically, but wider broadband coverage benefits from ≥ 50 points)",
                    st.psd_n_freqs,
                    crate::model::fmt_num(st.psd_f_min),
                    crate::model::fmt_num(st.psd_f_max)
                ),
            );
        }
        if !st.psd_damping.is_finite() {
            err(
                &mut out,
                None,
                "Random Vibration (PSD): modal damping ratio psd_damping must be finite".into(),
            );
        } else if st.psd_damping <= 0.0 && !st.damped_modal {
            err(
                &mut out,
                None,
                "Random Vibration (PSD): modal damping ratio psd_damping must be positive (> 0), or enable damped modal extraction with structural damping".into(),
            );
        } else if st.psd_damping >= 1.0 {
            warn(
                &mut out,
                None,
                format!(
                    "Random Vibration (PSD): modal damping ratio ζ = {} ≥ 1 is overdamped (typical structural damping is 0.005–0.05)",
                    crate::model::fmt_num(st.psd_damping)
                ),
            );
        }
        let axis_norm =
            (st.psd_axis[0] * st.psd_axis[0] + st.psd_axis[1] * st.psd_axis[1] + st.psd_axis[2] * st.psd_axis[2])
                .sqrt();
        if !axis_norm.is_finite() || axis_norm <= 0.0 {
            err(
                &mut out,
                None,
                "Random Vibration (PSD): excitation axis vector psd_axis must be finite and non-zero".into(),
            );
        }
        match crate::psd::PsdCurve::new(&st.psd_points) {
            Err(e) => err(&mut out, None, format!("Random Vibration (PSD): {e}")),
            Ok(curve) => {
                let pts = curve.points();
                if pts.len() > 1
                    && st.psd_f_min.is_finite()
                    && st.psd_f_max.is_finite()
                    && (st.psd_f_min < pts[0][0] || st.psd_f_max > pts[pts.len() - 1][0])
                {
                    warn(
                        &mut out,
                        None,
                        format!(
                            "Random Vibration (PSD): frequency bounds {}–{} Hz extend outside input PSD breakpoints {}–{} Hz (held flat outside the table span)",
                            crate::model::fmt_num(st.psd_f_min),
                            crate::model::fmt_num(st.psd_f_max),
                            crate::model::fmt_num(pts[0][0]),
                            crate::model::fmt_num(pts[pts.len() - 1][0])
                        ),
                    );
                }
            }
        }
        for c in &p.components {
            let msg = match c.kind.as_str() {
                "prescribed_motion" | "motor_rot" | "motor_lin" | "motor_speed" | "motor_angle" => Some(
                    "imposed motions are held at their initial state in Random Vibration (PSD): modal base excitation applies to unconstrained modes",
                ),
                "floor" | "heightfield" | "conveyor" | "particle_cloud" | "granular" => Some(
                    "contact is not included in linear modal Random Vibration (PSD): switch to a Transient study for contact dynamics",
                ),
                "peri_solid" => Some(
                    "peridynamic matter is not included in modal Random Vibration (PSD): use an FE Solid Part",
                ),
                k if crate::vehicle::is_vehicle(k) => Some(
                    "vehicles (tires, terrain contact, drivers) are not linearized in Random Vibration (PSD)",
                ),
                _ => None,
            };
            if let Some(m) = msg {
                warn(&mut out, Some(c.id), m.into());
            }
        }
    }
    // mesh quality and unmapped node overrides of geometry-backed FE parts (from cached mesh, without meshing)
    for c in p.components.iter().filter(|c| c.kind.starts_with("fe_")) {
        let Some(asset) = c.geom.as_ref().and_then(|g| p.geometry(g.asset_id)) else { continue };
        let mut seen_mesh_msgs = HashSet::new();
        for &ci in &active_cases {
            let env = crate::geom::eval::case_env(&p.cases, ci);
            let Some(mesh) = crate::geom::mesh::mesh_asset_ready_with_assets(asset, &env, Some(&p.geometries)) else {
                continue;
            };
            for w in &mesh.warnings {
                if w.starts_with("invalid hexahedra") {
                    let msg = format!("mesh: {w}");
                    if seen_mesh_msgs.insert(msg.clone()) {
                        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
                    }
                } else if w.starts_with("jagged") || w.starts_with("flat hexahedron") {
                    let msg = format!("mesh: {w}");
                    if seen_mesh_msgs.insert(msg.clone()) {
                        out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
                    }
                }
            }
            if !asset.node_overrides.is_empty()
                && let Ok(resolved) = crate::geom::mesh::resolve_interfaces(&mesh, asset, None)
            {
                for r in resolved {
                    for msg in r.unmapped_overrides {
                        let full = format!("Geometry Asset '{}' / '{}': {msg}", asset.name, r.name);
                        if seen_mesh_msgs.insert(full.clone()) {
                            warn(&mut out, Some(c.id), full);
                        }
                    }
                }
            }
        }
    }
    // parametric geometry expression checks against active cases (once per referenced asset)
    {
        let mut checked_assets = HashSet::new();
        for c in &p.components {
            let Some(gr) = &c.geom else { continue };
            if !checked_assets.insert(gr.asset_id) {
                continue;
            }
            let Some(asset) = p.geometry(gr.asset_id) else { continue };
            let mut seen_msgs = HashSet::new();
            for &ci in &active_cases {
                let env = crate::geom::eval::case_env(&p.cases, ci);
                for msg in crate::geom::eval::eval_geom_expressions(asset, &env) {
                    if seen_msgs.insert(msg.clone()) {
                        if msg.contains("returns radians in a degree field") {
                            warn(&mut out, Some(c.id), msg);
                        } else {
                            err(&mut out, Some(c.id), msg);
                        }
                    }
                }
            }
        }
    }
    // Persistent SolidCraft FaceName interface resolution checks: block runs when any named face is missing.
    {
        let env0 = crate::geom::eval::case_env(&p.cases, active_cases[0]);
        for asset in &p.geometries {
            let has_face_name = asset
                .interfaces
                .iter()
                .any(|iface| iface.selectors.iter().any(|s| matches!(s, crate::geom::GeomSelector::FaceName { .. })));
            if !has_face_name {
                continue;
            }
            let preview = crate::geom::eval::eval_preview(asset, &env0, Some(&p.geometries)).unwrap_or_else(|_| {
                crate::geom::PreviewMesh { face_names: asset.persistent_face_names.clone(), ..Default::default() }
            });
            let unresolved = crate::geom::eval::check_unresolved_interfaces(asset, &preview);
            if unresolved.is_empty() {
                continue;
            }
            let bound_comp = p
                .components
                .iter()
                .find(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset.id))
                .map(|c| c.id);
            for u in unresolved {
                let suggestion = u.rebind_hint();
                err(
                    &mut out,
                    bound_comp,
                    format!(
                        "Geometry '{}' interface '{}': persistent face '{}' no longer exists after CAD rebuild{suggestion}",
                        asset.name, u.interface_name, u.missing_face_name
                    ),
                );
            }
        }
    }
    for c in &p.components {
        let slip = matches!(c.kind.as_str(), "clutch" | "brake" | "freewheel")
            || c.kind == "vehicle_json"
            || (c.kind == "vehicle_wheeled" && choice(c, "brake") == "Shafts");
        if c.kind == "vehicle_wheeled" && slip && st.kind == StudyKind::Transient {
            // wheeled vehicles need a direct solver or ADMM (the VI solvers are refused below): a released
            // Shafts brake carries no torque, but any braking input makes its clutch a rigid lock
            warn(&mut out, Some(c.id), "Shafts brakes: with the direct solvers and ADMM that wheeled vehicles use, any braking input locks the wheels (the brake clutch cannot slip); use the Simple brake for partial braking".into());
        } else if slip && solver.is_direct() && st.kind == StudyKind::Transient {
            warn(&mut out, Some(c.id), "direct solvers treat clutch / brake friction limits as rigid (no slip): choose ChSolverBB, APGD, PSOR (rigid / shaft systems) or ChSolverADMM (also with FEA / compliant parts) in the Run Setup for slipping clutches and brakes".into());
        }
        // the clearance contact is a one-sided (unilateral) constraint: a direct solver treats it as an equality,
        // reports contradicting redundant constraints and blows up at the first contact
        if c.kind == "clearance_joint" && solver.is_direct() && st.kind == StudyKind::Transient {
            err(&mut out, Some(c.id), "the clearance joint is a one-sided contact constraint that direct solvers cannot enforce: choose ChSolverBB, APGD or PSOR in the Run Setup".into());
        }
        let rigid_vi = matches!(
            solver,
            crate::model::LinearSolver::BarzilaiBorwein
                | crate::model::LinearSolver::Apgd
                | crate::model::LinearSolver::Psor
        );
        // tracked vehicles (kinematic track-shoe joints, no tires), drivers and rigid terrains
        // run with the VI solvers, as in Chrono's btest_VEH_m113Acc (NSC + PSOR)
        let veh_rigid = matches!(c.kind.as_str(), "vehicle_tracked" | "vehicle_driver" | "vehicle_metrics")
            || (c.kind == "vehicle_terrain" && !choice(c, "type").contains("SCM"));
        let stiff = matches!(
            c.kind.as_str(),
            "elastic_gear" | "bushing" | "bearing_rolling" | "bearing_journal" | "fe_line" | "fe_shell" | "fe_solid"
        ) || (crate::vehicle::is_vehicle(&c.kind) && !veh_rigid);
        if rigid_vi && stiff {
            err(&mut out, Some(c.id), "this component has stiffness matrices (FEA, compliant loads, vehicle tires): ChSolverBB / APGD / PSOR handle rigid systems only — use a direct solver or ChSolverADMM".into());
        }
        if crate::vehicle::is_vehicle(&c.kind)
            && c.kind != "vehicle_tracked"
            && solver == crate::model::LinearSolver::SparseLU
        {
            err(&mut out, Some(c.id), "Chrono::Vehicle models contain redundant constraints: use the SparseQR solver or an iterative solver (Run Setup)".into());
        }
        // wheeled vehicles with deformable (FEA) tires: the linearized Euler rule drops the centripetal part of the
        // rotation of the tire mesh within a step and dissipates the wheel spin
        if c.kind == "vehicle_wheeled"
            && st.kind == StudyKind::Transient
            && matches!(choice(c, "tire").as_str(), "ANCF shell" | "Reissner shell")
        {
            if st.integrator == crate::model::Integrator::EulerImplicitLinearized
                || crate::assemble::needs_linearized_euler(p).is_some()
            {
                warn(&mut out, Some(c.id), "deformable (FEA) tires lose their wheel spin with the linearized Euler integrator (HMMWV with ANCF tires: 21.40 → 21.24 rad/s in 5 ms, still falling): use HHT-α (Run Setup), which keeps it for about 35 % more solver time".into());
            }
            if st.dt > 5e-4 + 1e-12 {
                warn(
                    &mut out,
                    Some(c.id),
                    format!(
                        "deformable (FEA) tires: use dt ≤ 5e-4 s (the Newton iteration on the rotating tire mesh needs extra factorizations above that): dt is {} s",
                        crate::model::fmt_num(st.dt)
                    ),
                );
            }
        }
        // tracked vehicles: the braked differential (lock clutches) and the stiff sprocket-shoe contact set the numerics
        if c.kind == "vehicle_tracked" && st.kind == StudyKind::Transient {
            if solver != crate::model::LinearSolver::BarzilaiBorwein {
                warn(&mut out, Some(c.id), "tracked vehicles: use the Barzilai-Borwein solver (Run Setup). A direct solver treats the lock clutches of the braked differential as rigid, so the vehicle cannot steer (SparseLU drifts straight ahead with saturated steering)".into());
            }
            if st.contact_method == crate::model::ContactMethod::Smc && st.dt > 5e-4 + 1e-12 {
                warn(
                    &mut out,
                    Some(c.id),
                    format!(
                        "tracked vehicle with SMC contact needs dt ≤ 5e-4 s (the stiff sprocket–shoe contact is unstable with the linearized Euler rule above that; Chrono's demo_VEH_M113 uses 5e-4): dt is {} s",
                        crate::model::fmt_num(st.dt)
                    ),
                );
            }
        }
        // a connector between a part at rest and one that starts moving is stretched (or jumps) in the first steps
        let interfaces = library::interfaces_of(c);
        if ["A", "B"].iter().all(|pn| interfaces.iter().any(|d| d.name == *pn && !d.owner && d.domain == Domain::Mech))
        {
            let speed_at = |interface: &str| -> Option<f64> {
                let g = n.group_of.get(&(c.id, interface.to_string()))?;
                let mut s: Option<f64> = None;
                for (cid, pn) in &n.members[*g] {
                    let Some(o) = p.comp(*cid) else { continue };
                    if o.kind != "floor"
                        && o.kind != "heightfield"
                        && matches!(owner_of(o, pn), Some(Owner::Body) | Some(Owner::Set { .. }))
                    {
                        s = Some(s.unwrap_or(0.0).max(initial_speed(p, o)?));
                    }
                }
                s
            };
            if let (Some(a), Some(b)) = (speed_at("A"), speed_at("B"))
                && ((a == 0.0 && b > 0.1) || (b == 0.0 && a > 0.1))
            {
                warn(
                    &mut out,
                    Some(c.id),
                    format!(
                        "connects a part at rest to one that starts at {:.1} m/s: give both the same initial velocity (vel / init_speed), otherwise the connection is stretched or jumps in the first steps",
                        a.max(b)
                    ),
                );
            }
        }
    }
    // rolling / spinning friction coefficients of contact materials are lengths ≥ 0;
    // in Chrono both have units of length [m] (maximum resisting torque τ_max = μ · F_n),
    // so a value exceeding the body's characteristic half-extent / radius creates an
    // unphysical lever arm (often from entering a dimensionless friction ratio) and can
    // inject energy or destabilize contact.
    let env_rf = crate::geom::eval::case_env(&p.cases, first_case);
    for c in &p.components {
        for key in ["rolling_friction", "spinning_friction", "contact_rolling_friction", "contact_spinning_friction"] {
            if num(c, key).is_some_and(|v| v < 0.0) {
                err(
                    &mut out,
                    Some(c.id),
                    format!("{} must be ≥ 0 (a length in m; 0 switches it off)", key.replace('_', " ")),
                );
            }
        }
        let check_lever = matches!(c.kind.as_str(), "floor" | "particle_cloud" | "granular")
            || (c.kind == "body" && flag(c, "collide"));
        if check_lever && let Some(half) = contact_characteristic_half_extent(p, c, &env_rf) {
            for key in ["rolling_friction", "spinning_friction"] {
                if let Some(v) = num(c, key).filter(|v| v.is_finite() && *v > half) {
                    warn(
                        &mut out,
                        Some(c.id),
                        format!(
                            "{} ({} m) exceeds this component's characteristic half-extent / radius ({} m): Chrono rolling/spinning friction has units of length [m] (lever arm τ_max = μ·F_n, typically 1e-4–1e-2 m, not a dimensionless coefficient); an oversized lever arm can blow up contact energy",
                            key.replace('_', " "),
                            crate::model::fmt_num(v),
                            crate::model::fmt_num(half),
                        ),
                    );
                }
            }
        }
    }
    // NSC (complementarity) contact needs a VI solver
    if st.contact_method == crate::model::ContactMethod::Nsc && st.kind == StudyKind::Transient {
        let has_contact = p.components.iter().any(crate::scope::has_contact);
        if has_contact && solver.is_direct() {
            err(&mut out, None, "NSC contact is a complementarity problem: choose ChSolverBB, APGD or PSOR (rigid systems) or ChSolverADMM (with FEA / compliant items) in the Run Setup".into());
        }
        if p.components.iter().any(|c| crate::vehicle::is_vehicle(&c.kind)) {
            warn(&mut out, None, "Chrono::Vehicle models are tuned for SMC contact in this application; NSC tires and tracks need small steps and many solver iterations".into());
        }
    }
    if st.contact_method == crate::model::ContactMethod::Smc {
        if st.stiff_contact
            && matches!(
                solver,
                crate::model::LinearSolver::BarzilaiBorwein
                    | crate::model::LinearSolver::Apgd
                    | crate::model::LinearSolver::Psor
            )
        {
            err(&mut out, None, "Run Setup: stiff (implicit) SMC contact adds contact stiffness/damping blocks (KRM) that Schur-complement VI solvers (ChSolverBB / APGD / PSOR) do not support — choose a direct solver or ChSolverADMM, or disable stiff contact".into());
        }
        for c in p.components.iter().filter(|c| c.kind == "feeder") {
            err(&mut out, Some(c.id), "ChFeeder works with NSC contact only: select NSC in the Run Setup".into());
        }
        // SMC contact of FE surfaces is integrated explicitly (the force of the start of the step acts over the whole
        // step), so the step must resolve the contact spring and dashpot against the light surface nodes. For a
        // node of mass m with a contact spring k and dashpot c the explicit (central difference) scheme is stable
        // while  h²·k + 2·h·c ≤ 4·m  (c = 0: ω·h ≤ 2). k is the Hertz tangent stiffness at a penetration of the
        // sphere-swept thickness (effective radius 0.1 m, the value of flat contact faces): E_c·√(0.1·r_s); c the
        // Hertz damping 2·√(5/6)·ζ·√(k·m) of the restitution, which Chrono caps at m/(4·h) for explicit contact.
        // m is the mass a contact carries (below). Measured limits: a solid block gains energy from ω·h ≈ 2 (stable
        // at 1.9, unstable at 3.8), a cable (fea_contacts, node cloud: the same motion at ω·h = 0.24 to 0.96, energy
        // +0.4 % at the peak at 1.9; unstable at 3.8: energy 18 → 89 J, at 7.7 it diverges) as the solid, a shell
        // from ≈ 1 (stable at 0.7, unstable at 1.7), so the right-hand side is L²·m with L = 2 for solids and lines and
        // L = 1 for shells.
        // Only the linearized Euler rule (also the one used when joint limits, NSC contact or tracked vehicles force it)
        // takes the contact force as an explicit load; the Newton integrators are checked below.
        let linearized = st.integrator == crate::model::Integrator::EulerImplicitLinearized
            || crate::assemble::needs_linearized_euler(p).is_some();
        if st.kind == StudyKind::Transient && !st.stiff_contact && st.dt > 0.0 && linearized {
            for c in p.components.iter().filter(|c| {
                matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "fe_line") && choice(c, "contact") != "None"
            }) {
                let Some((k, m, limit)) = fe_contact_estimate(p, c) else { continue };
                let h = st.dt;
                let zeta = smc_damping_ratio(num(c, "contact_restitution").unwrap_or(0.2));
                let damp = (2.0 * (5.0f64 / 6.0).sqrt() * zeta * (k * m).sqrt()).min(m / (4.0 * h));
                let lhs = h * h * k + 2.0 * h * damp;
                let rhs = limit * limit * m;
                if lhs > rhs {
                    // largest step with h²·k + 2·h·c ≤ L²·m (c at its undamped-limit value): positive root
                    let h_ok = (-damp + (damp * damp + k * rhs).sqrt()) / k;
                    warn(
                        &mut out,
                        Some(c.id),
                        format!(
                            "SMC contact of this FE part is not resolved by the time step: h²·k + 2·h·c = {lhs:.2e} kg exceeds the explicit stability limit {} ≈ {rhs:.2e} kg (step h = {} s, contact stiffness k ≈ {k:.2e} N/m, contact damping c ≈ {damp:.2e} N·s/m, node mass m ≈ {m:.2e} kg): the contact force is explicit and creates energy above it. Use a smaller step (dt ≲ {} s), a softer contact Young's modulus, a heavier mesh (larger elements or density), or stiff contact with a direct solver (Run Setup)",
                            if limit == 2.0 { "4·m" } else { "m" },
                            crate::model::fmt_num(h),
                            crate::model::fmt_num(h_ok)
                        ),
                    );
                }
            }
        }
        // Newton integrators (Euler implicit, HHT-α, Newmark) with the contact force evaluated at every Newton iterate but
        // without the contact Jacobian (stiff contact off): the iteration on the contact force is a fixed-point
        // iteration x ← x_pred + β·h²·(1 + α)·M⁻¹·F(x), which converges only when (1 + α)·β·h²·k/m < 1 (k: tangent
        // stiffness of the contact, m: mass it acts on). Euler implicit: β = 1, α = 0 → h²·k/m < 1 (ω·h < 1); HHT-α
        // with the α = −0.2 of the Run Setup, β = (1 − α)²/4 = 0.36 → h²·k/m < 1/(0.8·0.36) ≈ 3.5; Newmark with
        // DAE-safe parameters (γ = 0.6, β = 0.32) → h²·k/m < 1/0.32 ≈ 3.125. Contact damping adds to the iteration
        // factor and is not included. With stiff contact the Jacobian makes the Newton iteration converge at any step.
        let newton_limit = match st.integrator {
            _ if linearized => None,
            crate::model::Integrator::EulerImplicit => Some(1.0),
            crate::model::Integrator::Hht => Some(1.0 / (0.8 * 0.36)),
            crate::model::Integrator::Newmark => Some(1.0 / 0.32),
            crate::model::Integrator::EulerImplicitLinearized
            | crate::model::Integrator::Leapfrog
            | crate::model::Integrator::EulerExplicitII
            | crate::model::Integrator::EulerSemiImplicit => None,
        };
        if let (Some(limit), true, true) =
            (newton_limit, st.kind == StudyKind::Transient && !st.stiff_contact, st.dt > 0.0)
        {
            let h2 = st.dt * st.dt;
            let g = (st.gravity[0].powi(2) + st.gravity[1].powi(2) + st.gravity[2].powi(2)).sqrt();
            // (part, stiffness [N/m], mass [kg]) of every contacting FE part and rigid body
            let mut items: Vec<(&crate::model::Component, f64, f64, &str)> = vec![];
            for c in p.components.iter().filter(|c| {
                matches!(c.kind.as_str(), "fe_solid" | "fe_shell" | "fe_line") && choice(c, "contact") != "None"
            }) {
                if let Some((k, m, _)) = fe_contact_estimate(p, c) {
                    items.push((c, k, m, "contact mass of a surface element"));
                }
            }
            // rigid bodies: Hertz tangent stiffness 2·E_eff·√(R·δ) at the penetration δ that carries the weight m·g
            // ((4/3)·E_eff·√R·δ^1.5 = m·g; a faster impact penetrates deeper, so this is a lower bound), against a partner
            // of the same material (the floor's if there is one) and of infinite mass; R is the sphere radius, else the
            // 0.1 m of flat contact faces as for FE parts. ν = 0.3 (Chrono's default).
            let floor_e = p
                .components
                .iter()
                .filter(|c| matches!(c.kind.as_str(), "floor" | "heightfield"))
                .filter_map(|c| num(c, "young"))
                .fold(None, |a: Option<f64>, e| Some(a.map_or(e, |x| x.max(e))));
            let env0 = crate::geom::eval::case_env(&p.cases, first_case);
            for c in p.components.iter().filter(|c| c.kind == "body" && flag(c, "collide") && !flag(c, "fixed")) {
                let Some(e_b) = num(c, "young").filter(|e| *e > 0.0) else { continue };
                let (vol, sphere_r) = match c.geom.as_ref().and_then(|g| p.geometry(g.asset_id)) {
                    Some(asset) => match asset.single_primitive(&env0) {
                        Ok(Some(crate::geom::eval::EvaluatedPrimitive::Box { size, .. })) => {
                            (Some(size[0] * size[1] * size[2]), None)
                        }
                        Ok(Some(crate::geom::eval::EvaluatedPrimitive::Sphere { radius, .. })) => {
                            (Some(4.0 / 3.0 * std::f64::consts::PI * radius.powi(3)), Some(radius))
                        }
                        Ok(Some(crate::geom::eval::EvaluatedPrimitive::Cylinder { a, b, radius })) => {
                            (Some(std::f64::consts::PI * radius * radius * crate::fe::geom::dist(a, b)), None)
                        }
                        Ok(Some(crate::geom::eval::EvaluatedPrimitive::Ellipsoid { semi, .. })) => {
                            (Some(4.0 / 3.0 * std::f64::consts::PI * semi[0] * semi[1] * semi[2]), None)
                        }
                        _ => (None, None),
                    },
                    None => (None, None),
                };
                let m = if choice(c, "mass_mode") == "From density" {
                    num(c, "density").zip(vol).map(|(d, v)| d * v)
                } else {
                    num(c, "mass")
                };
                let Some(m) = m.filter(|m| *m > 0.0) else { continue };
                if g <= 0.0 {
                    continue; // no weight, no penetration scale to estimate the stiffness at
                }
                let r = sphere_r.unwrap_or(0.1);
                let e_p = floor_e.unwrap_or(e_b);
                let e_eff = 1.0 / ((1.0 - 0.09) * (1.0 / e_b + 1.0 / e_p));
                let delta = (3.0 * m * g / (4.0 * e_eff * r.sqrt())).powf(2.0 / 3.0);
                items.push((c, 2.0 * e_eff * (r * delta).sqrt(), m, "body mass"));
            }
            for (c, k, m, what) in items {
                let ratio = h2 * k / m;
                if ratio > limit {
                    warn(
                        &mut out,
                        Some(c.id),
                        format!(
                            "SMC contact without contact Jacobian under {}: the Newton iteration on the contact force converges only while h²·k/m < {limit:.1}, here h²·k/m ≈ {ratio:.1} (step h = {} s, contact stiffness k ≈ {k:.2e} N/m, {what} m ≈ {m:.2e} kg), so the iterations stall or diverge. Switch on stiff contact in the Run Setup (the contact Jacobian makes the Newton iteration converge at any step; direct solver), or use the linearized Euler integrator, or a step below h_max = {} s",
                            st.integrator.name(),
                            crate::model::fmt_num(st.dt),
                            crate::model::fmt_num((limit * m / k).sqrt())
                        ),
                    );
                }
            }
        }
    }
    // HHT-α and Newmark (trapezoidal family) are A-stable but not L-stable: for a first-order field (temperature)
    // they do not damp the modes that are fast against the step. A mesh mode of a diffusion problem decays with the
    // rate λ ≈ 4/τ, τ = ρ·c_p·h²/k (the largest eigenvalue of linear elements of size h), so the amplification
    // factor of the trapezoidal rule, (1 − λ·dt/2)/(1 + λ·dt/2), is −0.9 at dt = 10·τ (λ·dt = 40): the fastest modes
    // ring with alternating sign for tens of steps instead of decaying, and it tends to −1 for larger steps. Euler
    // implicit is L-stable (factor → 0). 10·τ is where the damping per step of those modes drops below 10 %.
    // Lumped heat networks use backward Euler whatever the integrator and are not affected.
    if st.kind == StudyKind::Transient
        && st.dt > 0.0
        && matches!(st.integrator, crate::model::Integrator::Hht | crate::model::Integrator::Newmark)
        && crate::assemble::needs_linearized_euler(p).is_none()
    {
        for c in
            p.components.iter().filter(|c| c.kind == "fe_solid" && !analysis_map::is_wired_to_any_analysis(p, c.id))
        {
            let ph = choice(c, "physics");
            if !(ph == "Thermal (multiphysics)"
                || ph == "Thermo-elastic (multiphysics)"
                || ph.starts_with("Scalar field: heat"))
            {
                continue;
            }
            let ms = c.geom.as_ref().and_then(|g| p.geometry(g.asset_id)).and_then(|a| a.mesh_spec.as_ref());
            let size = ms.map(|m| m.size).or_else(|| num(c, "size"));
            let min_size = ms.map(|m| m.min_size).or_else(|| num(c, "min_size"));
            let (Some(rho), Some(cp), Some(k), Some(size)) = (num(c, "rho"), num(c, "cp"), num(c, "k"), size) else {
                continue;
            };
            // the smallest elements (graded meshes) have the shortest time constant
            let h = min_size.filter(|m| *m > 0.0).map_or(size, |m| m.min(size));
            if !(rho > 0.0 && cp > 0.0 && k > 0.0 && h > 0.0) {
                continue;
            }
            let tau = rho * cp * h * h / k;
            if st.dt > 10.0 * tau {
                warn(
                    &mut out,
                    Some(c.id),
                    format!(
                        "{} is not L-stable for the temperature field of this thermal FE part: the step {} s is {:.0}× its smallest thermal time constant ρ·c_p·h²/k ≈ {} s (h = {} m), so the fastest temperature modes are not damped but ring with amplification factors near −1 (oscillating temperatures, overshoot at sharp heating). Choose Euler implicit (Newton) in the Run Setup (L-stable), or a step ≲ {} s (10 time constants)",
                        st.integrator.name(),
                        crate::model::fmt_num(st.dt),
                        st.dt / tau,
                        crate::model::fmt_num(tau),
                        crate::model::fmt_num(h),
                        crate::model::fmt_num(10.0 * tau)
                    ),
                );
            }
        }
    }
    numerical_artifact_checks(p, &active_cases, first_case, &mut out);
    let dedicated_standalone = analysis_map::is_dedicated_standalone_project(p);
    let has_chem_model = crate::chem::has_chem(p);
    let push_filtered = |out: &mut Vec<Issue>, dom_issues: Vec<Issue>, suppress_global: bool| {
        for iss in dom_issues {
            if let Some(cid) = iss.comp {
                if analysis_map::is_wired_to_any_analysis(p, cid)
                    || (suppress_global && p.comp(cid).is_some_and(|c| analysis_map::is_passive_map_companion(&c.kind)))
                {
                    continue;
                }
            } else if suppress_global {
                continue;
            }
            out.push(iss);
        }
    };
    {
        let mut tmp = Vec::new();
        crate::circuit::link::validate(p, &mut tmp);
        push_filtered(&mut out, tmp, dedicated_standalone);
    }
    {
        let mut tmp = Vec::new();
        crate::thermal::validate(p, &mut tmp);
        push_filtered(&mut out, tmp, dedicated_standalone);
    }
    {
        let mut tmp = Vec::new();
        crate::gas::validate(p, &mut tmp);
        push_filtered(&mut out, tmp, dedicated_standalone || has_chem_model);
    }
    {
        let mut tmp = Vec::new();
        crate::cfd::validate(p, &mut tmp);
        push_filtered(&mut out, tmp, dedicated_standalone);
    }
    housing_checks(p, &mut out);
    opt_and_mc_checks(p, &mut out);
    ydir_checks(p, &mut out);
    // ChMatterPeriLinearElastic does not use its critical stretch (its bond-breaking is marked "not ready to use" in
    // Chrono): the bonds of that material never break whatever 'max_stretch' says
    for c in p
        .components
        .iter()
        .filter(|c| c.kind == "peri_solid" && choice(c, "material").starts_with("Linear elastic state-based"))
    {
        if num(c, "max_stretch").is_some_and(|v| v > 0.0) {
            warn(&mut out, Some(c.id), "the linear elastic state-based material (ChMatterPeriLinearElastic) ignores the critical bond stretch: its bonds never break, so there is no cracking or fragmentation. Use the bond-based material (ChMatterPeriBB or the implicit one) or the breakable springs for fracture, or set the critical stretch to 0".into());
        }
    }
    {
        let mut tmp = Vec::new();
        crate::hyd::validate(p, &mut tmp);
        push_filtered(&mut out, tmp, dedicated_standalone);
    }
    crate::domain_registry::validate_all(p, &mut out);
    out.extend(crate::mpm::unmatched_body_link_warnings(p));
    {
        let mut tmp = Vec::new();
        crate::mag::link::validate(p, &mut tmp);
        push_filtered(&mut out, tmp, dedicated_standalone);
    }
    for r in all_referenced_params(p) {
        if !p.cases.has_param(&r) {
            err(&mut out, None, format!("case parameter [{r}] is used but not defined in the Case Setup"));
        }
    }
    // expressions of case parameters: syntax errors and unit mismatches (undefined parameters are reported above)
    for i in p.expr_issues() {
        if i.msg.contains("not defined") {
            continue;
        }
        out.push(Issue { error: i.error, comp: Some(i.comp), conn: None, msg: i.msg });
    }
    if !p.cases.cases.iter().any(|c| c.active) {
        err(&mut out, None, "no active case in the Case Setup".into());
    }
    if matches!(p.study.kind, StudyKind::Static | StudyKind::Buckling) {
        for (id, m) in static_free_parts(p, &n) {
            if !analysis_map::is_wired_to_any_analysis(p, id) {
                warn(&mut out, Some(id), m);
            }
        }
    }
    let disc_groups = disconnected_physics_group_details(p);
    if !disc_groups.is_empty() {
        let summaries: Vec<String> = disc_groups
            .iter()
            .map(|(doms, names)| {
                let preview = if names.len() <= 4 {
                    names.join(", ")
                } else {
                    format!("{}, … (+{})", names[..4].join(", "), names.len() - 4)
                };
                format!("[{}: {}]", doms.join("+"), preview)
            })
            .collect();
        warn(
            &mut out,
            None,
            format!(
                "disconnected physics groups ({} separate subsystems with distinct domains): {}. Wire or link them if they should couple, or ignore for side-by-side benchmarks.",
                disc_groups.len(),
                summaries.join("; ")
            ),
        );
    }
    // Standalone components with one-way parameter-donor wires or coexisting uncoupled same-domain components.
    for c in &p.components {
        if !analysis_map::is_any_analysis_comp(&c.kind) {
            continue;
        }
        if crate::am::is_live_weld_fe(p, c) || crate::electrochem::comps::is_live_echem(p, c) {
            continue;
        }
        let mut donors: Vec<String> = Vec::new();
        for con in &p.connections {
            let other = if con.a.comp == c.id {
                Some(con.b.comp)
            } else if con.b.comp == c.id {
                Some(con.a.comp)
            } else {
                None
            };
            if let Some(oc) = other.and_then(|oid| p.comp(oid))
                && analysis_map::is_map_donor_kind(&oc.kind)
                && !donors.contains(&oc.name)
            {
                donors.push(oc.name.clone());
            }
        }
        if !donors.is_empty() {
            let has_non_donor_coexisting = p.components.iter().any(|o| {
                o.id != c.id
                    && !analysis_map::is_any_analysis_comp(&o.kind)
                    && !analysis_map::is_passive_map_companion(&o.kind)
                    && !analysis_map::is_map_donor_kind(&o.kind)
            });
            if has_non_donor_coexisting {
                warn(
                    &mut out,
                    Some(c.id),
                    format!(
                        "{}: standalone analysis has one-way parameter-donor wire(s) ({}) and coexists with other active components; it runs as a companion standalone solver without two-way coupling",
                        c.name,
                        donors.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
                    ),
                );
            }
        }
    }
    // coupling and result-coverage checks (stand-in sources, aliased outputs, inert wiring, ...)
    out.extend(crate::coupling_lint::check(p));
    out
}

/// Collects all `(comp_id, interface_name)` endpoints in the union of the existing connection
/// groups containing `a` and `b`, without cloning [`Project`] or building a global [`Net`].
fn local_merged_group(p: &Project, a: &InterfaceRef, b: &InterfaceRef) -> Vec<(u32, String)> {
    let mut visited: HashSet<(u32, String)> = HashSet::new();
    let mut stack: Vec<(u32, String)> = Vec::with_capacity(8);
    for r in [a, b] {
        let key = (r.comp, r.interface.clone());
        if visited.insert(key.clone()) {
            stack.push(key);
        }
    }
    let mut out = Vec::new();
    while let Some(cur) = stack.pop() {
        for con in &p.connections {
            let next = if con.a.comp == cur.0 && con.a.interface == cur.1 {
                Some((con.b.comp, con.b.interface.clone()))
            } else if con.b.comp == cur.0 && con.b.interface == cur.1 {
                Some((con.a.comp, con.a.interface.clone()))
            } else {
                None
            };
            if let Some(n) = next
                && visited.insert(n.clone())
            {
                stack.push(n);
            }
        }
        out.push(cur);
    }
    out
}

/// Checks a connection before it is made: returns the reason it is refused, if the new
/// connection would introduce an error.
///
/// Performs local compatibility, duplicate, self-loop, signal fan-in/direction, owner-type,
/// and domain multiplicity checks directly on `p` without cloning the project or running full
/// multi-domain validation.
pub fn check_connection(p: &Project, a: &InterfaceRef, b: &InterfaceRef) -> Result<(), String> {
    let (Some(ca), Some(cb)) = (p.comp(a.comp), p.comp(b.comp)) else {
        return Err("unknown interface".into());
    };
    let ifaces_a = library::interfaces_of(ca);
    let ifaces_b = library::interfaces_of(cb);
    let pa = ifaces_a.iter().find(|x| x.name == a.interface);
    let pb = ifaces_b.iter().find(|x| x.name == b.interface);
    let (Some(pa), Some(pb)) = (pa, pb) else {
        return Err("unknown interface".into());
    };
    if p.connections.iter().any(|c| (c.a == *a && c.b == *b) || (c.a == *b && c.b == *a)) {
        return Err("these interfaces are already connected".into());
    }
    if a.comp == b.comp
        && (a.interface == b.interface || pa.domain != Domain::Electric || pb.domain != Domain::Electric)
    {
        return Err("a component cannot be connected to itself".into());
    }
    let (rca, ria) = resolve_endpoint(p, ca, &a.interface);
    let (rcb, rib) = resolve_endpoint(p, cb, &b.interface);
    if pa.domain != pb.domain && !crate::thermal_net::heat_fe_pair(&rca.kind, pa, &rcb.kind, pb) {
        if pa.domain == Domain::Heat || pb.domain == Domain::Heat {
            return Err("a heat interface connects to other heat interfaces or to a painted surface (connection area) of an FE Solid Part".into());
        }
        let (da, db) = (pa.domain.name(), pb.domain.name());
        return Err(format!(
            "cannot connect {} {da} interface to {} {db} interface",
            indef_article(da),
            indef_article(db)
        ));
    }
    if pa.owner && pb.owner {
        let (oa, ob) = (owner_of_in(p, ca, &a.interface), owner_of_in(p, cb, &b.interface));
        let scal = |o: Option<Owner>| {
            matches!(o, Some(Owner::Set { scalar: true, .. }) | Some(Owner::Set { mech: false, .. }))
        };
        if scal(oa) || scal(ob) {
            return Err("thermal-only and scalar-field parts cannot be welded to other parts".into());
        }
    }

    // Signal-block direction and single-driver fan-in rules (ctl_* blocks).
    if pa.domain == Domain::Signal && pb.domain == Domain::Signal {
        let ba = crate::control_blocks::is_block_kind(&rca.kind);
        let bb = crate::control_blocks::is_block_kind(&rcb.kind);
        if ba && bb {
            if pa.owner && pb.owner {
                return Err("cannot connect two signal outputs together".into());
            }
            if !pa.owner && !pb.owner {
                return Err("cannot connect two signal inputs together".into());
            }
        }
        for (c, iref, idef, is_blk) in [(ca, a, pa, ba), (cb, b, pb, bb)] {
            if is_blk && !idef.owner && p.connections.iter().any(|cn| cn.a == *iref || cn.b == *iref) {
                return Err(format!(
                    "{}: signal input '{}' accepts only one source (use a Signal Sum or Signal Mux to combine multiple signals)",
                    c.name, iref.interface
                ));
            }
        }
    }

    // Local net merge (O(local component) BFS; zero Project clone).
    let merged = local_merged_group(p, a, b);
    let owners: Vec<Owner> =
        merged.iter().filter_map(|(cid, pn)| p.comp(*cid).and_then(|cc| owner_of_in(p, cc, pn))).collect();

    let rifaces_a = if rca.id == ca.id && ca.sub.is_none() { None } else { Some(library::interfaces_of(rca)) };
    let rifaces_b = if rcb.id == cb.id && cb.sub.is_none() { None } else { Some(library::interfaces_of(rcb)) };
    for (c, rc, iref, riface, idef, ifaces) in [
        (ca, rca, a, ria.as_str(), pa, rifaces_a.as_deref().unwrap_or(&ifaces_a)),
        (cb, rcb, b, rib.as_str(), pb, rifaces_b.as_deref().unwrap_or(&ifaces_b)),
    ] {
        let Some(def) = library::def(&rc.kind) else { continue };
        let mech_conn: Vec<&library::InterfaceDef> =
            ifaces.iter().filter(|x| !x.owner && x.domain == Domain::Mech).collect();

        // 2-port mechanical connections (joints, springs, dampers, couplings)
        if def.cat == Cat::Connection && mech_conn.len() == 2 && idef.domain == Domain::Mech && !idef.owner {
            if c.sub.is_none() {
                let other_iface = if mech_conn[0].name == riface { &mech_conn[1].name } else { &mech_conn[0].name };
                if merged.iter().any(|(cid, pn)| *cid == c.id && pn == other_iface) {
                    return Err(format!("{}: both sides are connected to the same part", c.name));
                }
            }
            for o in &owners {
                if let Owner::Set { scalar: true, .. } = o {
                    return Err(format!(
                        "{}: interface '{}' is connected to a scalar-field part, which has no displacements",
                        c.name, iref.interface
                    ));
                }
                if let Owner::Set { mech: false, .. } = o {
                    return Err(format!(
                        "{}: interface '{}' is connected to a thermal-only part",
                        c.name, iref.interface
                    ));
                }
            }
        }

        // Mechanical boundary conditions (skip Chrono-specific owner-type checks when wired to a
        // dedicated analysis or topology optimization component on the model map).
        let analysis_edge = analysis_map::is_any_analysis_comp(&rca.kind)
            || analysis_map::is_any_analysis_comp(&rcb.kind)
            || analysis_map::is_wired_to_any_analysis(p, ca.id)
            || analysis_map::is_wired_to_any_analysis(p, cb.id);
        if !analysis_edge
            && def.cat == Cat::Boundary
            && idef.domain == Domain::Mech
            && !idef.owner
            && !owners.is_empty()
        {
            let has = |f: fn(&Owner) -> bool| owners.iter().any(f);
            match rc.kind.as_str() {
                "pressure" => {
                    if !has(|o| matches!(o, Owner::Set { surface: true, mech: true, .. })) {
                        return Err(format!(
                            "{}: needs a surface: a shell part, the plate surface or a connection area of a solid",
                            c.name
                        ));
                    }
                }
                "temperature_bc" | "heat_flux_bc" | "convection_bc" | "radiation_bc" | "heat_source"
                | "heat_source_moving" => {
                    if !has(|o| matches!(o, Owner::Set { thermal: true, .. })) {
                        return Err(format!(
                            "{}: needs a thermal part (multiphysics thermal / thermo-elastic or scalar heat conduction)",
                            c.name
                        ));
                    }
                    if matches!(rc.kind.as_str(), "convection_bc" | "radiation_bc")
                        && has(|o| matches!(o, Owner::Set { scalar: true, .. }))
                    {
                        return Err(format!(
                            "{}: convection and radiation need a multiphysics thermal part (not Tetra 4_P)",
                            c.name
                        ));
                    }
                }
                "voltage_bc" if riface == "mech" => {
                    if has(|o| matches!(o, Owner::Set { mech: false, .. })) {
                        return Err(format!(
                            "{}: interface 'mech' requires a mechanical body, node, or structural FE part",
                            c.name
                        ));
                    }
                }
                "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region" => {
                    if !has(|o| matches!(o, Owner::Set { electro: true, .. })) {
                        return Err(format!("{}: needs an electrostatics part (Scalar field: electrostatics)", c.name));
                    }
                }
                "fixed_support" | "force" | "prescribed_motion" => {
                    if has(|o| matches!(o, Owner::Set { mech: false, .. })) {
                        return Err(format!(
                            "{}: is connected to a part without displacements (thermal or scalar field)",
                            c.name
                        ));
                    }
                    if owners.iter().all(|o| *o == Owner::Ground) {
                        return Err(format!("{}: is connected to ground only", c.name));
                    }
                }
                _ => {}
            }
        }
    }

    // Domain multiplicity rules on the merged local group.
    if pa.domain == Domain::Vehicle {
        let mut comp_ids: HashSet<(u32, String)> = HashSet::new();
        let mut veh_count = 0usize;
        let mut has_custom = false;
        let mut has_non_custom = false;
        let mut has_sub = false;
        let mut terrain_count = 0usize;
        let mut driver_count = 0usize;
        let mut singletons: HashMap<&str, usize> = HashMap::new();
        for (cid, pn) in &merged {
            let Some(mc_raw) = p.comp(*cid) else { continue };
            let (mc, _) = resolve_endpoint(p, mc_raw, pn);
            let key = if mc_raw.sub.is_some() { (*cid, mc.name.clone()) } else { (*cid, String::new()) };
            if !comp_ids.insert(key) {
                continue;
            }
            if crate::vehicle::is_vehicle(&mc.kind) {
                veh_count += 1;
                if mc.kind == "vehicle_custom" {
                    has_custom = true;
                } else {
                    has_non_custom = true;
                }
            } else if crate::vehicle::is_subsystem(&mc.kind) {
                has_sub = true;
                *singletons.entry(mc.kind.as_str()).or_insert(0) += 1;
            } else if mc.kind == "vehicle_terrain" {
                terrain_count += 1;
            } else if mc.kind == "vehicle_driver" {
                driver_count += 1;
            }
        }
        if veh_count > 1 {
            return Err("is connected to more than one vehicle: use a separate component per vehicle".into());
        }
        if terrain_count > 1 || driver_count > 1 {
            return Err("only one terrain and one driver can be connected".into());
        }
        if has_non_custom && has_sub {
            return Err("subsystem templates can only be wired to an Assembled Wheeled Vehicle".into());
        }
        if has_custom {
            for (kind, label) in [
                ("veh_chassis", "Chassis"),
                ("veh_driveline", "Driveline"),
                ("veh_engine", "Engine"),
                ("veh_transmission", "Transmission"),
                ("veh_tire", "Tires"),
            ] {
                if singletons.get(kind).copied().unwrap_or(0) > 1 {
                    return Err(format!("has more than one {label} component"));
                }
            }
        }
    } else if pa.domain == Domain::Acoustic {
        let mut comp_ids: HashSet<(u32, String)> = HashSet::new();
        let mut domains = 0usize;
        let mut baffles = 0usize;
        let mut plane_waves = 0usize;
        for (cid, pn) in &merged {
            let Some(mc_raw) = p.comp(*cid) else { continue };
            let (mc, _) = resolve_endpoint(p, mc_raw, pn);
            let key = if mc_raw.sub.is_some() { (*cid, mc.name.clone()) } else { (*cid, String::new()) };
            if !comp_ids.insert(key) {
                continue;
            }
            match mc.kind.as_str() {
                "ac_domain" => domains += 1,
                "ac_baffle" => baffles += 1,
                "ac_plane_wave" => plane_waves += 1,
                _ => {}
            }
        }
        if domains > 1 {
            return Err("more than one Acoustic Fluid Domain is wired to this WBM model: use one domain per Acoustics (WBM) analysis".into());
        }
        if baffles > 1 {
            return Err("more than one Acoustic Baffle is wired to this WBM model: at most one baffle plane is supported per domain".into());
        }
        if plane_waves > 1 {
            return Err("more than one Plane Wave is wired to this WBM model: at most one incident plane wave is supported per domain".into());
        }
    }

    Ok(())
}

/// Valid interface pairs for a connection between components `a` and `b` (optionally with a fixed
/// interface on either side), best first: unconnected interfaces before used ones, a connector wired to
/// an owner before two owners, then library order.
pub fn interface_pairs(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Vec<(String, String)> {
    scored_pairs(p, a, pa, b, pb).into_iter().map(|(_, x, y)| (x, y)).collect()
}

/// (score class, interface of a, interface of b), best first.
fn scored_pairs(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Vec<(i32, String, String)> {
    // Self-connections are only valid between two distinct electric interfaces (matching check_connection).
    if a == b && !p.interfaces(a).iter().any(|x| x.domain == Domain::Electric) {
        return vec![];
    }
    let used = |c: u32, interface: &str| {
        p.connections
            .iter()
            .any(|x| (x.a.comp == c && x.a.interface == interface) || (x.b.comp == c && x.b.interface == interface))
    };
    let (interfaces_a, interfaces_b) = (p.interfaces(a), p.interfaces(b));
    let mut out: Vec<(i32, usize, String, String)> = vec![];
    for (ia, x) in interfaces_a.iter().enumerate() {
        if pa.is_some_and(|n| n != x.name) {
            continue;
        }
        for (ib, y) in interfaces_b.iter().enumerate() {
            if pb.is_some_and(|n| n != y.name) {
                continue;
            }
            if a == b {
                if x.name == y.name || x.domain != Domain::Electric || y.domain != Domain::Electric {
                    continue;
                }
                if pa.is_none() && pb.is_none() && ia >= ib {
                    continue;
                }
            }
            let (ra, rb) = (
                InterfaceRef { comp: a, interface: x.name.clone() },
                InterfaceRef { comp: b, interface: y.name.clone() },
            );
            if p.connections.iter().any(|c| (c.a == ra && c.b == rb) || (c.a == rb && c.b == ra))
                || check_connection(p, &ra, &rb).is_err()
            {
                continue;
            }
            let mut score = 0;
            // a connector interface (joint end, boundary condition) takes one owner: prefer free ones
            if !used(a, &x.name) || x.owner {
                score += 4;
            }
            if !used(b, &y.name) || y.owner {
                score += 4;
            }
            if x.owner != y.owner {
                score += 2;
            }
            out.push((score, ia + ib, x.name.clone(), y.name.clone()));
        }
    }
    out.sort_by(|u, v| v.0.cmp(&u.0).then(u.1.cmp(&v.1)));
    out.into_iter().map(|(sc, _, x, y)| (sc, x, y)).collect()
}

/// The interface pair to use without asking: the only valid pair, or the best one when it is better
/// than all others, or the first free end of a two-ended connector (its "A" end before "B").
/// None if the user should choose (or nothing fits).
pub fn obvious_pair(p: &Project, a: u32, pa: Option<&str>, b: u32, pb: Option<&str>) -> Option<(String, String)> {
    let pairs = scored_pairs(p, a, pa, b, pb);
    let best = pairs.first()?;
    let top: Vec<_> = pairs.iter().filter(|x| x.0 == best.0).collect();
    if top.len() == 1 {
        return Some((best.1.clone(), best.2.clone()));
    }
    let ab = |n: &String| n == "A" || n == "B";
    let same_a = top.iter().all(|x| x.1 == best.1);
    let same_b = top.iter().all(|x| x.2 == best.2);
    if (same_a && top.iter().all(|x| ab(&x.2))) || (same_b && top.iter().all(|x| ab(&x.1))) {
        return Some((best.1.clone(), best.2.clone()));
    }
    None
}

/// Physical involute gear mesh & planetary set feasibility checks (undercut, contact ratio,
/// tip pointing, radial clearance, internal involute/trochoidal interference, planetary
/// coaxiality/assembly/neighbor-clearance, and `gear_3d` center-distance consistency).
fn validate_gear_feasibility(p: &Project, n: &Net, c: &crate::model::Component, out: &mut Vec<Issue>) {
    use crate::gears::involute::{InvoluteGearPair, ToothForm, check_mesh_feasibility, check_planetary_set};
    use crate::math::{euler_quat, qrot, v3_dot, v3_norm, v3_scale, v3_sub};
    use crate::mechviz::teeth::{gear_effective_tooth_form, gear_uses_legacy_sizing};

    let q = crate::assemble::P { comp: c, project: p, case: 0 };
    let push_err = |out: &mut Vec<Issue>, msg: String| {
        out.push(Issue { error: true, comp: Some(c.id), conn: None, msg });
    };
    let push_warn = |out: &mut Vec<Issue>, msg: String| {
        out.push(Issue { error: false, comp: Some(c.id), conn: None, msg });
    };

    let (legacy, ka, kb_opt): (bool, &str, Option<&str>) = match c.kind.as_str() {
        "gear_3d" | "elastic_gear" => (
            gear_uses_legacy_sizing(c, "Pitch radii", &["ra", "rb"], &["teeth_a", "teeth_b"]),
            "teeth_a",
            Some("teeth_b"),
        ),
        "gear" | "gearbox" => (
            gear_uses_legacy_sizing(c, "Ratio", &["ratio"], &["teeth_in", "teeth_out"]),
            "teeth_in",
            Some("teeth_out"),
        ),
        "planetary" => (
            gear_uses_legacy_sizing(c, "Ordinary ratio t0", &["t0"], &["teeth_sun", "teeth_ring"]),
            "teeth_sun",
            Some("teeth_ring"),
        ),
        "rack_pinion" => (
            gear_uses_legacy_sizing(c, "Pitch radius", &["radius"], &["teeth_a"]),
            "teeth_a",
            None,
        ),
        _ => return,
    };

    let mn_mm = q.num("module_mm").unwrap_or(0.0);
    let za = q.int(ka).unwrap_or(0);
    let zb = kb_opt.and_then(|k| q.int(k).ok()).unwrap_or(200);

    // Skip feasibility checks on legacy / ratio / pitch-radius sizing modes where module & teeth are inactive
    if legacy {
        if c.params.contains_key("sizing") {
            return;
        }
        let explicit_phys = c.params.contains_key("module_mm")
            && mn_mm > 0.0
            && c.params.contains_key(ka)
            && za > 0
            && kb_opt.is_none_or(|k| c.params.contains_key(k) && zb > 0);
        if !explicit_phys {
            return;
        }
    }

    if !(mn_mm > 0.0 && mn_mm.is_finite()) {
        push_err(out, format!("normal module m_n ({mn_mm} mm) must be positive"));
        return;
    }
    let mn = mn_mm * 1e-3;
    let face_width_mm = q.num("face_width_mm").unwrap_or(25.0);
    if !(face_width_mm > 0.0 && face_width_mm.is_finite()) {
        push_err(out, format!("face width b ({face_width_mm} mm) must be positive"));
        return;
    }
    let face_width_m = face_width_mm * 1e-3;

    if c.kind == "planetary" {
        let n_planets = q.int("n_planets").unwrap_or(3);
        if za <= 0 || zb <= 0 {
            push_err(out, "planetary sun and ring tooth counts must be positive".into());
            return;
        }
        if n_planets <= 0 {
            push_err(out, "number of planets must be at least 1".into());
            return;
        }
        let alpha = q.num("pressure_angle_deg").unwrap_or(20.0).to_radians();
        let beta_deg = q.num("helix_angle_deg").unwrap_or(0.0);
        let tf = gear_effective_tooth_form(c, beta_deg);
        let beta = if tf == ToothForm::Spur { 0.0 } else { beta_deg.to_radians() };
        let x_sun = q.num("profile_shift_a").unwrap_or(0.0);
        let x_planet = q.num("profile_shift_b").unwrap_or(0.0);
        let x_ring = q.num("profile_shift_ring").unwrap_or(0.0);
        let diag = check_planetary_set(
            za as u32,
            zb as u32,
            n_planets as u32,
            mn,
            alpha,
            beta,
            x_sun,
            x_planet,
            x_ring,
        );
        for e in diag.errors {
            push_err(out, e);
        }
        for w in diag.warnings {
            push_warn(out, w);
        }
        return;
    }

    let is_bevel = c.kind == "gear_3d" && choice(c, "tooth_form") == "Bevel";
    if is_bevel {
        if za < 6 || zb < 6 {
            push_err(out, "bevel gear tooth counts teeth_a and teeth_b must be >= 6".into());
        }
        return;
    }

    let is_internal = match c.kind.as_str() {
        "gear_3d" => flag(c, "epicyclic"),
        "elastic_gear" | "gear" | "gearbox" => flag(c, "internal"),
        _ => false,
    };
    let alpha_deg = if matches!(c.kind.as_str(), "gear_3d" | "rack_pinion") {
        q.num("alpha").unwrap_or(20.0)
    } else {
        q.num("pressure_angle_deg").unwrap_or(20.0)
    };
    let beta_raw = if c.kind == "gear_3d" {
        q.num("beta").unwrap_or(0.0)
    } else {
        q.num("helix_angle_deg").unwrap_or(0.0)
    };
    let tf = if c.kind == "rack_pinion" {
        if beta_raw.abs() > 1e-9 { ToothForm::Helical } else { ToothForm::Spur }
    } else {
        gear_effective_tooth_form(c, beta_raw)
    };
    let beta_deg = if tf == ToothForm::Spur { 0.0 } else { beta_raw };

    if za < 6 || (kb_opt.is_some() && zb < 6) {
        push_err(out, "gear tooth counts must be >= 6".into());
        return;
    }

    let x1_in = q.num("profile_shift_a").unwrap_or(0.0);
    let x2_in = if c.kind == "rack_pinion" { 0.0 } else { q.num("profile_shift_b").unwrap_or(0.0) };
    let (z1, z2, x1, x2) = if is_internal && za > zb {
        (zb as u32, za as u32, x2_in, x1_in)
    } else {
        (za as u32, zb as u32, x1_in, x2_in)
    };

    let mut pair = if is_internal {
        let mut g = InvoluteGearPair::internal(z1, z2, mn, beta_deg, face_width_m);
        g.tooth_form = tf;
        if tf != ToothForm::Spur {
            g.helix_angle_rad = beta_deg.to_radians();
        }
        g
    } else {
        match tf {
            ToothForm::Spur => InvoluteGearPair::spur(z1, z2, mn, face_width_m),
            ToothForm::Helical => InvoluteGearPair::helical(z1, z2, mn, beta_deg, face_width_m),
            ToothForm::Herringbone => InvoluteGearPair::herringbone(z1, z2, mn, beta_deg, face_width_m),
        }
    };
    pair.pressure_angle_n_rad = alpha_deg.to_radians();
    pair.x1 = x1;
    pair.x2 = x2;
    if let Ok(ha) = q.num("ha_star")
        && ha > 0.0
    {
        pair.ha_star = ha;
    }
    if let Ok(hf) = q.num("hf_star")
        && hf > 0.0
    {
        pair.hf_star = hf;
    }
    if let Ok(rho) = q.num("rho_fp_star")
        && rho > 0.0
    {
        pair.rho_fp_star = rho;
    }
    pair.micro.backlash_m = q.num("backlash_mm").unwrap_or(0.0).max(0.0) * 1e-3;

    match check_mesh_feasibility(&pair) {
        Ok(diag) => {
            for e in diag.errors {
                push_err(out, e);
            }
            for w in diag.warnings {
                push_warn(out, w);
            }
        }
        Err(e) => {
            push_err(out, e);
            return;
        }
    }

    // Center-distance check for 3D cylindrical gear pairs when shaft positions are explicitly given
    if c.kind == "gear_3d"
        && !legacy
        && let Ok(geom) = pair.geometry()
    {
        let connected_body = |iface: &str| -> Option<&crate::model::Component> {
            let g = *n.group_of.get(&(c.id, iface.to_string()))?;
            n.members[g]
                .iter()
                .filter(|(cid, _)| *cid != c.id)
                .filter_map(|(cid, _)| p.comp(*cid))
                .find(|o| o.kind == "body")
        };
        let ba = connected_body("A");
        let bb = connected_body("B");
        let shaft_pts = if choice(c, "shafts") == "Absolute points" {
            match (q.vec3("pos_a"), q.vec3("pos_b")) {
                (Ok(pa), Ok(pb)) => Some((pa, pb)),
                _ => None,
            }
        } else if let (Some(ca), Some(cb)) = (ba, bb)
            && ca.params.contains_key("pos")
            && cb.params.contains_key("pos")
        {
            let qa = crate::assemble::P { comp: ca, project: p, case: 0 };
            let qb = crate::assemble::P { comp: cb, project: p, case: 0 };
            match (qa.vec3("pos"), qb.vec3("pos")) {
                (Ok(pa), Ok(pb)) => Some((pa, pb)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((pa, pb)) = shaft_pts {
            let axis_loc = q.vec3("axis").unwrap_or([0.0, 0.0, 1.0]);
            let rot_a = ba
                .and_then(|ca| crate::assemble::P { comp: ca, project: p, case: 0 }.vec3("rot").ok())
                .unwrap_or([0.0; 3]);
            let w_raw = qrot(euler_quat(rot_a), axis_loc);
            let wn = v3_norm(w_raw);
            let w = if wn > 1e-12 { v3_scale(w_raw, 1.0 / wn) } else { [0.0, 0.0, 1.0] };
            let d = v3_sub(pb, pa);
            let d_perp = v3_norm(v3_sub(d, v3_scale(w, v3_dot(d, w))));
            if (d_perp - geom.aw_m).abs() > 0.5 * mn {
                push_warn(
                    out,
                    format!(
                        "shaft center distance ({d_perp:.4} m) differs from working center distance a_w = {:.4} m by {:.2} mm (> 0.5·m_n); adjust body positions or profile shifts",
                        geom.aw_m,
                        (d_perp - geom.aw_m).abs() * 1e3
                    ),
                );
            }
        }
    }
}

/// Housing (stator) interfaces of shaft drives: the body that takes the reaction torque. Wired to a fixed body or the
/// ground it is accepted silently (it states that the reaction goes to ground); wired to an FE part it is an error.
fn housing_checks(p: &Project, out: &mut Vec<Issue>) {
    for x in &p.connections {
        for (me, other) in [(&x.a, &x.b), (&x.b, &x.a)] {
            if me.interface != "housing" {
                continue;
            }
            let Some(c) = p.comp(me.comp) else { continue };
            if !crate::library::interfaces_of(c)
                .iter()
                .any(|pt| pt.name == "housing" && pt.domain == crate::library::Domain::Mech)
            {
                continue;
            }
            let Some(o) = p.comp(other.comp) else { continue };
            // wiring the housing to the ground or a fixed body is the explicit way to state that the reaction acts on the
            // ground (no warning; an open housing interface is the one that may hint at a forgotten wire)
            if o.kind.starts_with("fe_") {
                out.push(Issue {
                    error: true,
                    comp: Some(c.id),
                    conn: None,
                    msg: format!("the housing interface must be wired to a rigid body, not to the FE part {}", o.name),
                });
            }
        }
    }
}

/// Extracts the component-name prefix from a channel or metric reference such as
/// `"Comp.channel"`, `"Comp | channel"`, `"Comp / channel"`, or `"Comp:channel"`.
/// Returns `None` for bare channel names without a component separator.
fn extract_spec_comp(spec: &str) -> Option<&str> {
    let q = spec.trim();
    let mut best: Option<(usize, &str)> = None;
    for sep in [" | ", " / ", ".", "/", ":"] {
        if let Some(pos) = q.find(sep)
            && best.is_none_or(|(b, _)| pos < b)
        {
            best = Some((pos, sep));
        }
    }
    if let Some((pos, _)) = best {
        let head = q[..pos].trim();
        return (!head.is_empty()).then_some(head);
    }
    if let Some((head, tail)) = q.split_once('|') {
        let h = head.trim();
        if !h.is_empty() && !tail.contains('|') {
            return Some(h);
        }
    }
    None
}

/// Collects component names referenced by channel/metric/spectrum reduction calls in a parsed
/// KPI measurement expression, plus bare parameter variable identifiers (`MeasNode::Var`).
fn collect_meas_refs(node: &crate::opt::kpi::MeasNode, comps: &mut Vec<String>, vars: &mut HashSet<String>) {
    use crate::opt::kpi::MeasNode;
    match node {
        MeasNode::Num(_) | MeasNode::Const(_) | MeasNode::Str(_) => {}
        MeasNode::Var(v) => {
            vars.insert(v.clone());
        }
        MeasNode::Neg(a) | MeasNode::Unit(a, ..) => collect_meas_refs(a, comps, vars),
        MeasNode::Bin(_, a, b) => {
            collect_meas_refs(a, comps, vars);
            collect_meas_refs(b, comps, vars);
        }
        MeasNode::Call(f, args) => match f.as_str() {
            "metric" => {
                if args.len() == 2 {
                    if let MeasNode::Str(c) = &args[0] {
                        let c = c.trim();
                        if !c.is_empty() {
                            comps.push(c.to_string());
                        }
                    }
                } else if let Some(MeasNode::Str(spec)) = args.first()
                    && let Some(c) = extract_spec_comp(spec)
                {
                    comps.push(c.to_string());
                }
            }
            "min" | "max" if args.len() == 1 => {
                if let MeasNode::Str(spec) = &args[0]
                    && let Some(c) = extract_spec_comp(spec)
                {
                    comps.push(c.to_string());
                }
            }
            "final" | "initial" | "integral" | "mean" | "rms" | "thd" | "peak_freq" | "peak_amp" | "settling_time"
            | "overshoot" | "at_time" | "spectrum_max" | "spectrum_min" | "spectrum_at" | "user_kpi" => {
                if let Some(MeasNode::Str(spec)) = args.first()
                    && let Some(c) = extract_spec_comp(spec)
                {
                    comps.push(c.to_string());
                }
                for a in args.iter().skip(1) {
                    collect_meas_refs(a, comps, vars);
                }
            }
            _ => {
                for a in args {
                    collect_meas_refs(a, comps, vars);
                }
            }
        },
    }
}

/// Validates optimization (`Project::opt`) and Monte Carlo (`Project::mc`) setups.
fn opt_and_mc_checks(p: &Project, out: &mut Vec<Issue>) {
    use crate::opt::schema::{CmpOp, Distribution, OptGoal, OptMethod, SurrogateKind, VarKind};

    let push_err = |out: &mut Vec<Issue>, msg: String| {
        out.push(Issue { error: true, comp: None, conn: None, msg });
    };
    let push_warn = |out: &mut Vec<Issue>, msg: String| {
        out.push(Issue { error: false, comp: None, conn: None, msg });
    };
    let is_known_comp = |name: &str| -> bool {
        let n = name.trim();
        if n.is_empty() {
            return true;
        }
        // Synthetic model-wide channel / metric groups produced by runtime/study post-processing
        if n.eq_ignore_ascii_case("Energy")
            || n.eq_ignore_ascii_case("System")
            || n.eq_ignore_ascii_case("study")
            || n.eq_ignore_ascii_case("Cycle")
            || n.eq_ignore_ascii_case("Circuit")
            || n.eq_ignore_ascii_case("Model")
            || n.eq_ignore_ascii_case("Efficiency")
        {
            return true;
        }
        let base = n.split_once(" (").map_or(n, |(b, _)| b.trim());
        p.components.iter().any(|c| c.name.eq_ignore_ascii_case(n) || c.name.eq_ignore_ascii_case(base))
    };
    let check_var_unit = |out: &mut Vec<Issue>, kind_label: &str, pname: &str, var_unit: &str| {
        let vu = var_unit.trim();
        if vu.is_empty() || pname.is_empty() {
            return;
        }
        let Some(cp) = p.cases.params.iter().find(|cp| cp.name == pname) else {
            return;
        };
        let cu = cp.unit.trim();
        if cu.is_empty() {
            if let Ok(u_var) = crate::units::parse_unit(vu)
                && (u_var.factor != 1.0 || u_var.offset != 0.0)
            {
                out.push(Issue {
                    error: false,
                    comp: None,
                    conn: None,
                    msg: format!(
                        "{kind_label} '{pname}': unit '{vu}' will be converted to SI because Case Setup parameter '{pname}' has no unit declared"
                    ),
                });
            }
            return;
        }
        if let (Ok(u_var), Ok(u_case)) = (crate::units::parse_unit(vu), crate::units::parse_unit(cu))
            && u_var.dim != u_case.dim
        {
            out.push(Issue {
                error: true,
                comp: None,
                conn: None,
                msg: format!(
                    "{kind_label} '{pname}': unit '{vu}' ({}) is incompatible with Case Setup parameter unit '{cu}' ({})",
                    u_var.dim.describe(),
                    u_case.dim.describe()
                ),
            });
        }
    };

    let ref_params = if p.opt.is_some() || p.mc.is_some() {
        all_referenced_params(p)
    } else {
        return;
    };

    // Collect parameter identifiers referenced directly in KPI / limit-state expressions
    // (e.g., resistance/yield parameters entering a reliability limit state only).
    let mut expr_vars: HashSet<String> = HashSet::new();
    let mut dummy_comps: Vec<String> = Vec::new();
    let mut gather_vars = |expr: &str| {
        if let Ok(node) = crate::opt::kpi::parse_measurement(expr) {
            dummy_comps.clear();
            collect_meas_refs(&node, &mut dummy_comps, &mut expr_vars);
        }
    };
    if let Some(opt) = &p.opt {
        for o in &opt.objectives {
            gather_vars(&o.expr);
        }
        for c in &opt.constraints {
            gather_vars(&c.expr);
        }
    }
    if let Some(mc) = &p.mc {
        for o in &mc.outputs {
            gather_vars(&o.expr);
        }
        for c in &mc.constraints {
            gather_vars(&c.expr);
        }
    }

    let check_expr_comps = |out: &mut Vec<Issue>, what: &str, expr: &str| {
        if let Ok(node) = crate::opt::kpi::parse_measurement(expr) {
            let mut comps = Vec::new();
            let mut vars = HashSet::new();
            collect_meas_refs(&node, &mut comps, &mut vars);
            let mut seen = HashSet::new();
            for comp in comps {
                if !is_known_comp(&comp) && seen.insert(comp.clone()) {
                    push_err(out, format!("{what}: references unknown component '{comp}' (update or remove it)"));
                }
            }
        }
    };

    if let Some(opt) = &p.opt {
        if opt.vars.is_empty() {
            push_err(out, "optimization: at least one design variable is required".into());
        }
        if opt.objectives.is_empty() {
            push_err(out, "optimization: at least one objective is required".into());
        }
        let mut seen_vars: HashSet<String> = HashSet::new();
        for (idx, v) in opt.vars.iter().enumerate() {
            let pname = v.param.trim();
            if pname.is_empty() {
                push_err(out, format!("optimization design variable #{}: parameter name is empty", idx + 1));
            } else {
                if !seen_vars.insert(pname.to_string()) {
                    push_err(out, format!("optimization: duplicate design variable '{pname}'"));
                }
                if !ref_params.iter().any(|r| r == pname) && !expr_vars.contains(pname) {
                    push_warn(
                        out,
                        format!(
                            "optimization design variable '{pname}' is not referenced in any component attribute, geometry expression, or KPI expression (varying it will have no effect)"
                        ),
                    );
                }
                check_var_unit(out, "optimization design variable", pname, &v.unit);
            }
            let label = if pname.is_empty() { format!("#{}", idx + 1) } else { format!("'{pname}'") };
            match &v.kind {
                VarKind::Continuous { lo, hi, log_scale } => {
                    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                        push_err(
                            out,
                            format!(
                                "optimization design variable {label}: continuous bounds must satisfy lo < hi (got [{lo}, {hi}])"
                            ),
                        );
                    }
                    if *log_scale && *lo <= 0.0 {
                        push_err(
                            out,
                            format!("optimization design variable {label}: log_scale requires lo > 0 (got {lo})"),
                        );
                    }
                    if let Some(init) = v.initial {
                        if !init.is_finite() {
                            push_err(
                                out,
                                format!("optimization design variable {label}: initial value must be finite"),
                            );
                        } else if lo.is_finite() && hi.is_finite() && lo < hi && (init < *lo || init > *hi) {
                            push_warn(
                                out,
                                format!(
                                    "optimization design variable {label}: initial value {init} is outside [{lo}, {hi}]"
                                ),
                            );
                        }
                    }
                }
                VarKind::Integer { lo, hi } => {
                    if lo >= hi {
                        push_err(
                            out,
                            format!(
                                "optimization design variable {label}: integer bounds must satisfy lo < hi (got [{lo}, {hi}])"
                            ),
                        );
                    }
                    if let Some(init) = v.initial
                        && (!init.is_finite() || init < *lo as f64 || init > *hi as f64)
                    {
                        push_warn(
                            out,
                            format!(
                                "optimization design variable {label}: initial value {init} is outside [{lo}, {hi}]"
                            ),
                        );
                    }
                }
                VarKind::Discrete(vals) => {
                    if vals.is_empty() {
                        push_err(
                            out,
                            format!("optimization design variable {label}: discrete value list must not be empty"),
                        );
                    } else if vals.iter().any(|x| !x.is_finite()) {
                        push_err(
                            out,
                            format!("optimization design variable {label}: discrete values must all be finite"),
                        );
                    }
                }
            }
        }

        for (idx, obj) in opt.objectives.iter().enumerate() {
            let label =
                if obj.name.trim().is_empty() { format!("#{}", idx + 1) } else { format!("'{}'", obj.name.trim()) };
            if let Err(e) = crate::opt::kpi::check_measurement_expr(&obj.expr) {
                push_err(out, format!("optimization objective {label}: {e}"));
            } else {
                check_expr_comps(out, &format!("optimization objective {label}"), &obj.expr);
            }
            if !obj.weight.is_finite() || obj.weight < 0.0 {
                push_err(
                    out,
                    format!("optimization objective {label}: weight must be finite and >= 0 (got {})", obj.weight),
                );
            }
            if let OptGoal::Target(t) = obj.goal
                && !t.is_finite()
            {
                push_err(out, format!("optimization objective {label}: target value must be finite"));
            }
        }

        for (idx, con) in opt.constraints.iter().enumerate() {
            let label =
                if con.name.trim().is_empty() { format!("#{}", idx + 1) } else { format!("'{}'", con.name.trim()) };
            if let Err(e) = crate::opt::kpi::check_measurement_expr(&con.expr) {
                push_err(out, format!("optimization constraint {label}: {e}"));
            } else {
                check_expr_comps(out, &format!("optimization constraint {label}"), &con.expr);
            }
            if !con.limit.is_finite() {
                push_err(out, format!("optimization constraint {label}: limit must be finite"));
            }
            if !con.tol.is_finite() || con.tol < 0.0 {
                push_err(out, format!("optimization constraint {label}: tolerance must be finite and >= 0"));
            } else if con.op == CmpOp::Eq && con.tol <= 0.0 {
                push_err(
                    out,
                    format!(
                        "optimization constraint {label}: equality constraint (Eq) requires tolerance > 0 (got {})",
                        con.tol
                    ),
                );
            }
        }

        if opt.settings.max_evals == 0 {
            push_err(out, "optimization: max_evals must be greater than 0".into());
        }
        if matches!(opt.settings.method, OptMethod::NelderMead | OptMethod::Bobyqa)
            && opt.settings.max_evals < opt.vars.len() + 1
        {
            push_err(
                out,
                format!(
                    "optimization: {:?} requires max_evals >= {} (vars.len() + 1, got {})",
                    opt.settings.method,
                    opt.vars.len() + 1,
                    opt.settings.max_evals
                ),
            );
        }
        if !opt.settings.max_wall_s.is_finite() || opt.settings.max_wall_s <= 0.0 {
            push_err(out, format!("optimization: max_wall_s must be finite and > 0 (got {})", opt.settings.max_wall_s));
        }
        if opt.settings.surrogate.kind == SurrogateKind::ExternalOnnx {
            push_err(
                out,
                "optimization: SurrogateKind::ExternalOnnx is not supported (no ONNX runtime); choose GpMatern52, Pce, Rbf, or MlpPinn".into(),
            );
        }
        if opt.settings.rdo_sigma_weight > 0.0 {
            match &p.mc {
                None => push_warn(
                    out,
                    "optimization: rdo_sigma_weight > 0 requires Monte Carlo uncertain variables (p.mc); RDO will be inactive without p.mc".into(),
                ),
                Some(mc) if mc.vars.is_empty() => push_warn(
                    out,
                    "optimization: rdo_sigma_weight > 0 has no Monte Carlo uncertain variables (mc.vars is empty); RDO will be inactive".into(),
                ),
                Some(mc) => {
                    for uv in &mc.vars {
                        let up = uv.param.trim();
                        if !up.is_empty() && seen_vars.contains(up) {
                            push_warn(
                                out,
                                format!(
                                    "optimization RDO: uncertain variable '{up}' shares a name with a design variable; additive perturbation design + (sample - mean) is applied"
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    if let Some(mc) = &p.mc {
        if mc.vars.is_empty() && (!mc.outputs.is_empty() || !mc.constraints.is_empty()) {
            push_err(out, "Monte Carlo: at least one uncertain variable is required".into());
        }
        let mut seen_vars: HashSet<String> = HashSet::new();
        for (idx, v) in mc.vars.iter().enumerate() {
            let pname = v.param.trim();
            if pname.is_empty() {
                push_err(out, format!("Monte Carlo uncertain variable #{}: parameter name is empty", idx + 1));
            } else {
                if !seen_vars.insert(pname.to_string()) {
                    push_err(out, format!("Monte Carlo: duplicate uncertain variable '{pname}'"));
                }
                if !ref_params.iter().any(|r| r == pname) && !expr_vars.contains(pname) {
                    push_warn(
                        out,
                        format!(
                            "Monte Carlo uncertain variable '{pname}' is not referenced in any component attribute, geometry expression, or KPI expression (varying it will have no effect)"
                        ),
                    );
                }
                check_var_unit(out, "Monte Carlo uncertain variable", pname, &v.unit);
            }
            let label = if pname.is_empty() { format!("#{}", idx + 1) } else { format!("'{pname}'") };
            match &v.dist {
                Distribution::Normal { mean, std } => {
                    if !mean.is_finite() || !std.is_finite() || *std <= 0.0 {
                        push_err(out, format!("Monte Carlo variable {label}: Normal requires finite mean and std > 0"));
                    }
                }
                Distribution::TruncatedNormal { mean, std, lo, hi } => {
                    if !mean.is_finite()
                        || !std.is_finite()
                        || *std <= 0.0
                        || !lo.is_finite()
                        || !hi.is_finite()
                        || lo >= hi
                    {
                        push_err(
                            out,
                            format!(
                                "Monte Carlo variable {label}: TruncatedNormal requires finite mean, std > 0, and lo < hi"
                            ),
                        );
                    }
                }
                Distribution::LogNormal { mu_ln, sigma_ln } => {
                    if !mu_ln.is_finite() || !sigma_ln.is_finite() || *sigma_ln <= 0.0 {
                        push_err(
                            out,
                            format!("Monte Carlo variable {label}: LogNormal requires finite mu_ln and sigma_ln > 0"),
                        );
                    }
                }
                Distribution::Uniform { lo, hi } => {
                    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                        push_err(out, format!("Monte Carlo variable {label}: Uniform requires lo < hi"));
                    }
                }
                Distribution::Triangular { lo, mode, hi } => {
                    if !lo.is_finite() || !mode.is_finite() || !hi.is_finite() || lo >= hi || mode < lo || mode > hi {
                        push_err(
                            out,
                            format!("Monte Carlo variable {label}: Triangular requires lo < hi and lo <= mode <= hi"),
                        );
                    }
                }
                Distribution::Weibull { shape, scale } => {
                    if !shape.is_finite() || !scale.is_finite() || *shape <= 0.0 || *scale <= 0.0 {
                        push_err(
                            out,
                            format!("Monte Carlo variable {label}: Weibull requires shape > 0 and scale > 0"),
                        );
                    }
                }
                Distribution::Beta { alpha, beta, lo, hi } => {
                    if !alpha.is_finite()
                        || !beta.is_finite()
                        || *alpha <= 0.0
                        || *beta <= 0.0
                        || !lo.is_finite()
                        || !hi.is_finite()
                        || lo >= hi
                    {
                        push_err(
                            out,
                            format!("Monte Carlo variable {label}: Beta requires alpha > 0, beta > 0, and lo < hi"),
                        );
                    }
                }
                Distribution::Empirical { values, weights } => {
                    if values.is_empty() {
                        push_err(
                            out,
                            format!("Monte Carlo variable {label}: Empirical distribution values must not be empty"),
                        );
                    } else if values.iter().any(|x| !x.is_finite()) {
                        push_err(out, format!("Monte Carlo variable {label}: Empirical values must all be finite"));
                    }
                    if !weights.is_empty() {
                        if weights.len() != values.len() {
                            push_err(
                                out,
                                format!(
                                    "Monte Carlo variable {label}: Empirical weights length must match values length"
                                ),
                            );
                        } else if weights.iter().any(|w| !w.is_finite() || *w < 0.0)
                            || weights.iter().sum::<f64>() <= 0.0
                        {
                            push_err(
                                out,
                                format!(
                                    "Monte Carlo variable {label}: Empirical weights must be finite, non-negative, and sum > 0"
                                ),
                            );
                        }
                    }
                }
            }
        }

        for (a, b, r) in &mc.correlations.pairs {
            let ta = a.trim();
            let tb = b.trim();
            if !seen_vars.contains(ta) {
                push_err(out, format!("Monte Carlo correlation: '{ta}' is not a declared uncertain variable"));
            }
            if !seen_vars.contains(tb) {
                push_err(out, format!("Monte Carlo correlation: '{tb}' is not a declared uncertain variable"));
            }
            if !ta.is_empty() && ta == tb {
                push_err(out, format!("Monte Carlo correlation: variable '{ta}' cannot be correlated with itself"));
            }
            if !r.is_finite() || r.abs() > 1.0 {
                push_err(out, format!("Monte Carlo correlation ({ta}, {tb}): coefficient {r} must satisfy |r| <= 1"));
            }
        }

        for (idx, o) in mc.outputs.iter().enumerate() {
            let label = if o.name.trim().is_empty() { format!("#{}", idx + 1) } else { format!("'{}'", o.name.trim()) };
            if let Err(e) = crate::opt::kpi::check_measurement_expr(&o.expr) {
                push_err(out, format!("Monte Carlo output {label}: {e}"));
            } else {
                check_expr_comps(out, &format!("Monte Carlo output {label}"), &o.expr);
            }
            if o.lsl.is_some_and(|x| !x.is_finite()) || o.usl.is_some_and(|x| !x.is_finite()) {
                push_err(out, format!("Monte Carlo output {label}: specification limits must be finite"));
            } else if let (Some(lsl), Some(usl)) = (o.lsl, o.usl)
                && lsl >= usl
            {
                push_err(out, format!("Monte Carlo output {label}: lsl ({lsl}) must be less than usl ({usl})"));
            }
        }

        for (idx, con) in mc.constraints.iter().enumerate() {
            let label =
                if con.name.trim().is_empty() { format!("#{}", idx + 1) } else { format!("'{}'", con.name.trim()) };
            if let Err(e) = crate::opt::kpi::check_measurement_expr(&con.expr) {
                push_err(out, format!("Monte Carlo constraint {label}: {e}"));
            } else {
                check_expr_comps(out, &format!("Monte Carlo constraint {label}"), &con.expr);
            }
            if !con.limit.is_finite() {
                push_err(out, format!("Monte Carlo constraint {label}: limit must be finite"));
            }
            if !con.tol.is_finite() || con.tol < 0.0 {
                push_err(out, format!("Monte Carlo constraint {label}: tolerance must be finite and >= 0"));
            } else if con.op == CmpOp::Eq && con.tol <= 0.0 {
                push_err(
                    out,
                    format!(
                        "Monte Carlo constraint {label}: equality constraint (Eq) requires tolerance > 0 (got {})",
                        con.tol
                    ),
                );
            }
        }

        for ch in &mc.settings.tracked_channels {
            if let Some(comp) = extract_spec_comp(ch)
                && !is_known_comp(comp)
            {
                push_warn(
                    out,
                    format!(
                        "Monte Carlo tracked channel '{ch}': references unknown component '{comp}' (update or remove it from tracked_channels)"
                    ),
                );
            }
        }

        if mc.outputs.is_empty()
            && mc.constraints.is_empty()
            && !p.opt.as_ref().is_some_and(|o| o.settings.rdo_sigma_weight > 0.0)
        {
            push_err(
                out,
                "Monte Carlo: at least one output KPI or constraint is required (unless used only for RDO)".into(),
            );
        }
        if mc.settings.n_samples == 0 {
            push_err(out, "Monte Carlo: n_samples must be greater than 0".into());
        }
        if !mc.settings.max_wall_s.is_finite() || mc.settings.max_wall_s <= 0.0 {
            push_err(out, format!("Monte Carlo: max_wall_s must be finite and > 0 (got {})", mc.settings.max_wall_s));
        }
        if mc.settings.surrogate_kind == SurrogateKind::ExternalOnnx {
            push_err(
                out,
                "Monte Carlo: SurrogateKind::ExternalOnnx is not supported (no ONNX runtime); choose Pce, GpMatern52, Rbf, or MlpPinn".into(),
            );
        }
    }
}

/// Shared model-map graph and parameter extraction helpers for all dedicated analysis components.
///
/// Mirrors [`crate::topopt::map_extract`] so that every dedicated analysis component
/// (`soft_*`, `mhd_*`, `th_point_kinetics`, `weld_process`, `am_lpbf`, `am_quench`, `echem_*`,
/// `rf_waveguide_2d`, `pde_field_2d`, `fvm_flow_2d`, `fvm_twofluid_2d`, `solid_*`, `chem_*`)
/// can be wired to physical parts, domains, boundary conditions, and sources on the model map
/// while remaining 100% backward compatible when run standalone without connections.
pub mod analysis_map {
    use crate::assemble::P;
    use crate::geom::{BoolOpOrMod, GeomOp, ParamEnv, eval_v3};
    use crate::library;
    use crate::materials::{MaterialState, find_material};
    use crate::model::{Component, Project, Value};
    use crate::topopt::map_extract::{
        connected_components_on_iface, eval_choice, eval_func_const, eval_num, geom_asset_bounds_3d,
        has_any_topopt_comp, is_any_topopt_comp, is_wired_to_topopt,
    };
    use std::collections::{HashSet, VecDeque};

    /// Whether `kind` is a dedicated analysis component (excluding TopOpt).
    pub fn is_dedicated_analysis_comp(kind: &str) -> bool {
        crate::soft::cavity_link::is_soft(kind)
            || crate::mhd::comps::is_mhd(kind)
            || is_am_analysis_comp(kind)
            || crate::electrochem::comps::is_echem(kind)
            || kind == crate::pde::rf_topopt_comps::RF_WAVEGUIDE_2D
            || crate::rf::is_rf(kind)
            || crate::pde::field2d::is_pde(kind)
            || crate::pde::fvm::model::is_fvm(kind)
            || crate::pde::fvm::twofluid_model::is_twofluid(kind)
            || crate::pde::solid::model::is_solid(kind)
            || crate::chem::is_chem(kind)
    }

    /// Whether `kind` is a self-contained AM / welding process analysis component
    /// (`weld_process`, `am_lpbf`, `am_quench`).
    pub fn is_am_analysis_comp(kind: &str) -> bool {
        matches!(kind, crate::am::WELD_PROCESS | crate::am::AM_LPBF | crate::am::AM_QUENCH)
    }

    /// Whether `kind` is either a dedicated analysis component or a topology optimization component.
    pub fn is_any_analysis_comp(kind: &str) -> bool {
        is_dedicated_analysis_comp(kind) || is_any_topopt_comp(kind)
    }

    /// Passive setup/optimization/data companion components that have no active physics of their
    /// own and legitimately accompany a dedicated analysis on the model map.
    pub fn is_passive_map_companion(kind: &str) -> bool {
        matches!(kind, "gas_setup" | "hyd_settings" | "el_setup" | "daq_import" | "design_var" | "objective" | "constraint")
    }

    /// Passive geometry/part/BC/source donor kinds that may be wired directly to a dedicated
    /// analysis component (or through a single passive FE/CFD part) as model-map inputs without
    /// constituting an independent active physics network.
    pub fn is_map_donor_kind(kind: &str) -> bool {
        matches!(
            kind,
            "fe_solid"
                | "fe_shell"
                | "fe_line"
                | "fixed_support"
                | "fe_elastic_support"
                | "prescribed_motion"
                | "force"
                | "pressure"
                | "fe_body_load"
                | "fe_cyclic_tie"
                | "temperature_bc"
                | "heat_flux_bc"
                | "convection_bc"
                | "radiation_bc"
                | "heat_source"
                | "heat_source_moving"
                | "voltage_bc"
                | "space_charge"
                | "surface_charge"
                | "dielectric_region"
                | "cfd_domain"
                | "cfd_inlet"
                | "cfd_outlet"
                | "cfd_wall"
                | "cfd_probe"
                | "th_temperature"
                | "th_heat_flux"
                | "th_convection"
                | "th_heat_source"
                | "el_vsource"
                | "el_isource"
                | "el_ground"
                | "mag_domain_2d"
                | "mag_magnet"
                | "mag_excitation"
                | "ac_domain"
                | "ac_source"
                | "ac_mic"
        )
    }

    /// Intermediate passive host part/reference kinds through which a boundary condition or source
    /// donor may be attached (1-hop indirection) to a dedicated analysis component.
    fn is_donor_carrier_kind(kind: &str) -> bool {
        matches!(kind, "fe_solid" | "fe_shell" | "fe_line" | "cfd_domain" | "el_ground" | "mag_domain_2d" | "ac_domain")
    }

    /// True if `comp_id` is directly wired (hop 1) to a component matching `family_pred`, OR
    /// directly wired to a passive carrier (`fe_*`, `cfd_domain`, `el_ground`, `mag_domain_2d`,
    /// `ac_domain`) that is itself directly wired to a component matching `family_pred`.
    /// Never performs unbounded BFS across active circuit, thermal, hydraulic, gas, rigid-body,
    /// shaft, magnetic, or WBM subgraphs.
    fn is_donor_for_family(p: &Project, comp_id: u32, family_pred: fn(&str) -> bool) -> bool {
        let Some(comp) = p.comp(comp_id) else {
            return false;
        };
        if !is_map_donor_kind(&comp.kind) {
            return false;
        }
        let mut neighbors: Vec<u32> = Vec::new();
        for con in &p.connections {
            let next = if con.a.comp == comp_id {
                Some(con.b.comp)
            } else if con.b.comp == comp_id {
                Some(con.a.comp)
            } else {
                None
            };
            if let Some(nid) = next {
                if p.comp(nid).is_some_and(|c| family_pred(&c.kind)) {
                    return true;
                }
                neighbors.push(nid);
            }
        }
        for nid in neighbors {
            if let Some(nc) = p.comp(nid)
                && is_donor_carrier_kind(&nc.kind)
                && p.connections.iter().any(|con| {
                    let other = if con.a.comp == nid {
                        Some(con.b.comp)
                    } else if con.b.comp == nid {
                        Some(con.a.comp)
                    } else {
                        None
                    };
                    other.is_some_and(|oid| oid != comp_id && p.comp(oid).is_some_and(|c| family_pred(&c.kind)))
                })
            {
                return true;
            }
        }
        false
    }

    /// Whether `comp_id` is connected (directly or transitively through parts/BCs/buses) to any
    /// component `c` (`c.id != comp_id`) satisfying `pred(p, c)`.
    pub fn is_wired_to_analysis_matching_ctx(
        p: &Project,
        comp_id: u32,
        pred: impl Fn(&Project, &crate::model::Component) -> bool,
    ) -> bool {
        if !p.components.iter().any(|c| pred(p, c)) {
            return false;
        }
        let mut visited: HashSet<u32> = HashSet::new();
        let mut queue: VecDeque<u32> = VecDeque::new();
        visited.insert(comp_id);
        queue.push_back(comp_id);
        while let Some(cur) = queue.pop_front() {
            if cur != comp_id && p.comp(cur).is_some_and(|c| pred(p, c)) {
                return true;
            }
            for con in &p.connections {
                let next = if con.a.comp == cur {
                    Some(con.b.comp)
                } else if con.b.comp == cur {
                    Some(con.a.comp)
                } else {
                    None
                };
                if let Some(nid) = next
                    && visited.insert(nid)
                {
                    queue.push_back(nid);
                }
            }
        }
        false
    }

    /// Whether `comp_id` is connected (directly or transitively through parts/BCs/buses) to any
    /// component `c` (`c.id != comp_id`) matching `pred`.
    pub fn is_wired_to_analysis_matching(p: &Project, comp_id: u32, pred: fn(&str) -> bool) -> bool {
        is_wired_to_analysis_matching_ctx(p, comp_id, |_, c| pred(&c.kind))
    }

    /// Whether `comp_id` is wired to any standalone (non-live) dedicated analysis component in `p`.
    pub fn is_wired_to_dedicated_analysis(p: &Project, comp_id: u32) -> bool {
        is_wired_to_analysis_matching_ctx(p, comp_id, |proj, c| {
            is_dedicated_analysis_comp(&c.kind)
                && !crate::electrochem::comps::is_live_echem(proj, c)
                && !crate::am::is_live_weld_fe(proj, c)
        })
    }

    /// Whether `comp_id` is wired to a standalone AM/welding analysis component (`am_lpbf`, `am_quench`,
    /// or non-live `weld_process`).
    pub fn is_wired_to_am_analysis(p: &Project, comp_id: u32) -> bool {
        is_wired_to_analysis_matching_ctx(p, comp_id, |proj, c| {
            is_am_analysis_comp(&c.kind) && !crate::am::is_live_weld_fe(proj, c)
        })
    }

    /// Whether `comp_id` is wired to either a dedicated analysis component or a TopOpt component.
    pub fn is_wired_to_any_analysis(p: &Project, comp_id: u32) -> bool {
        is_wired_to_topopt(p, comp_id) || is_wired_to_dedicated_analysis(p, comp_id)
    }

    /// Returns `true` when `p` contains at least one component matching `family_pred`, contains no
    /// TopOpt analysis component (TopOpt dispatch takes priority), and every other component in `p`
    /// is either in the same family, a passive setup/optimization companion, or a direct passive
    /// map-donor wired to a `family_pred` component (without swallowing coexisting active circuits,
    /// thermal networks, hydraulic/gas loops, rigid bodies, shafts, magnetic solvers, or WBM).
    pub fn is_dedicated_family_only(p: &Project, family_pred: fn(&str) -> bool) -> bool {
        if !p.components.iter().any(|c| family_pred(&c.kind)) {
            return false;
        }
        if has_any_topopt_comp(p) {
            return false;
        }
        p.components.iter().all(|c| {
            family_pred(&c.kind)
                || is_passive_map_companion(&c.kind)
                || is_donor_for_family(p, c.id, family_pred)
        })
    }

    /// Passive geometry/part/BC/source/domain helper kinds that may be wired into a topology
    /// optimization component (`topopt_*`) on the model map (fluid/CHT cold plates, compliant
    /// mechanisms with port springs, IPM motor rotor with windings/airgap/shaft).
    fn is_topopt_map_kind(kind: &str) -> bool {
        is_map_donor_kind(kind)
            || matches!(kind, "cfd_body" | "th_mass" | "mag_winding" | "mag_motion_link" | "shaft" | "tsda" | "ground")
    }

    /// Returns `true` when `p` contains at least one topology optimization component and every
    /// other component is a TopOpt component, `rf_waveguide_2d` (used by `topopt_wave`), a passive
    /// setup/optimization companion, or a model-map helper block wired to a TopOpt component.
    pub fn is_topopt_only(p: &Project) -> bool {
        if !has_any_topopt_comp(p) {
            return false;
        }
        fn topopt_or_rf(kind: &str) -> bool {
            is_any_topopt_comp(kind) || kind == crate::pde::rf_topopt_comps::RF_WAVEGUIDE_2D
        }
        p.components.iter().all(|c| {
            topopt_or_rf(&c.kind)
                || is_passive_map_companion(&c.kind)
                || (is_topopt_map_kind(&c.kind) && is_wired_to_analysis_matching(p, c.id, topopt_or_rf))
        })
    }

    /// Whether `p` is dispatched purely to a non-chemistry standalone dedicated analysis solver
    /// (so companion parts/circuits/gas/thermal/CFD/hydraulic/magnetic items serve solely as
    /// model-map inputs to that analysis and should not trigger Chrono/network validation errors).
    ///
    /// Note: chemistry models (`chem_*`) are intentionally excluded here because `chem_reactor`
    /// actively couples to the live lumped thermal network (`th_*`) when wired via `heat`.
    pub fn is_dedicated_standalone_project(p: &Project) -> bool {
        crate::pde::field2d::pde_only(p)
            || crate::pde::fvm::model::fvm_only(p)
            || crate::pde::fvm::twofluid_model::only(p)
            || crate::pde::solid::model::solid_only(p)
            || crate::electrochem::comps::echem_only(p)
            || crate::mhd::comps::mhd_only(p)
            || crate::pde::rf_topopt_comps::rf_topopt_only(p)
            || crate::rf::rf_only(p)
            || crate::soft::cavity_link::soft_only(p)
            || crate::am::am_only(p)
    }

    /// Whether `comp`'s attribute `key` is driven by a Case Setup parameter (`Value::Param`).
    pub fn is_param_driven(comp: &Component, key: &str) -> bool {
        matches!(comp.params.get(key), Some(Value::Param(_)))
    }

    /// Builds a [`ParamEnv`] for geometry expression evaluation at `case`.
    pub fn param_env(project: &Project, case: usize) -> ParamEnv {
        let mut env = ParamEnv::new();
        for cp in &project.cases.params {
            if let Some(&v) = cp.values.get(case).or_else(|| cp.values.first()) {
                env.insert(cp.name.clone(), (v, cp.unit.clone()));
            }
        }
        env
    }

    /// Returns all unique components directly on the same interface net as `(comp_id, iface)`.
    pub fn connected_on_iface<'a>(project: &'a Project, comp_id: u32, iface: &str) -> Vec<&'a Component> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (c, _) in connected_components_on_iface(project, comp_id, iface) {
            if c.id != comp_id && seen.insert(c.id) {
                out.push(c);
            }
        }
        out
    }

    /// Returns all non-analysis components reachable by traversing the component graph starting
    /// from `(comp_id, iface)` without crossing back through `comp_id` or through any other
    /// dedicated/TopOpt analysis component.
    pub fn connected_subgraph<'a>(project: &'a Project, comp_id: u32, iface: &str) -> Vec<&'a Component> {
        let mut visited: HashSet<u32> = HashSet::new();
        let mut queue: VecDeque<u32> = VecDeque::new();
        visited.insert(comp_id);
        let mut out = Vec::new();
        for c in connected_on_iface(project, comp_id, iface) {
            if !is_any_analysis_comp(&c.kind) && visited.insert(c.id) {
                out.push(c);
                queue.push_back(c.id);
            }
        }
        while let Some(cur) = queue.pop_front() {
            for con in &project.connections {
                let next = if con.a.comp == cur {
                    Some(con.b.comp)
                } else if con.b.comp == cur {
                    Some(con.a.comp)
                } else {
                    None
                };
                if let Some(nid) = next
                    && !visited.contains(&nid)
                    && let Some(comp) = project.comp(nid)
                    && !is_any_analysis_comp(&comp.kind)
                    && visited.insert(nid)
                {
                    out.push(comp);
                    queue.push_back(nid);
                }
            }
        }
        out
    }

    /// Collects all unique components matching `kinds` reachable from any of `ifaces` on `comp_id`.
    pub fn connected_by_kinds<'a>(
        project: &'a Project,
        comp_id: u32,
        ifaces: &[&str],
        kinds: &[&str],
    ) -> Vec<&'a Component> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for &iface in ifaces {
            for c in connected_subgraph(project, comp_id, iface) {
                if kinds.contains(&c.kind.as_str()) && seen.insert(c.id) {
                    out.push(c);
                }
            }
        }
        out
    }

    /// Evaluates a numeric attribute ONLY when explicitly present in `comp.params`.
    pub fn eval_explicit_num(project: &Project, case: usize, comp: &Component, key: &str) -> Option<f64> {
        if !comp.params.contains_key(key) {
            return None;
        }
        let p = P { comp, project, case };
        match comp.params.get(key) {
            Some(Value::Func(_)) => {
                let v = p.func(key).eval(0.0);
                v.is_finite().then_some(v)
            }
            _ => p.num(key).ok().filter(|v| v.is_finite()),
        }
    }

    /// Evaluates a function-or-number attribute at `t = 0` (using library default if omitted).
    pub fn eval_fn0(project: &Project, case: usize, comp: &Component, key: &str) -> Option<f64> {
        eval_func_const(project, case, comp, key).or_else(|| eval_num(project, case, comp, key))
    }

    /// Evaluates a temperature [K] from a connected thermal, gas, or hydraulic boundary/source
    /// component (`temperature_bc`, `th_temperature`, `convection_bc`, `th_convection`,
    /// `gas_ambient`, `gas_volume`, `gas_combustor`, `gas_setup`, `hyd_ambient`, `hyd_tank`).
    pub fn eval_comp_temp(project: &Project, case: usize, comp: &Component) -> Option<f64> {
        let t = match comp.kind.as_str() {
            "temperature_bc" | "th_temperature" => eval_fn0(project, case, comp, "T"),
            "convection_bc" => eval_fn0(project, case, comp, "Tinf"),
            "th_convection" => eval_fn0(project, case, comp, "Tf"),
            "gas_ambient" => eval_fn0(project, case, comp, "T"),
            "gas_volume" | "gas_combustor" => eval_num(project, case, comp, "T0"),
            "gas_setup" => eval_num(project, case, comp, "T_amb"),
            "hyd_ambient" => eval_fn0(project, case, comp, "T"),
            "hyd_tank" => eval_num(project, case, comp, "T0"),
            _ => None,
        };
        t.filter(|&v| v.is_finite() && v > 0.0)
    }

    /// Evaluates an explicitly assigned material property on `comp` (either explicitly present in
    /// `comp.params` or resolved from `comp.material` via [`find_material`]).
    ///
    /// Supported keys: `"E"`, `"nu"`, `"rho"`, `"k"`, `"cp"`, `"alpha"`, `"eps_r"`, `"mu_r"`,
    /// `"sigma_el"`, `"emissivity"`.
    pub fn eval_part_material(project: &Project, case: usize, comp: &Component, key: &str) -> Option<f64> {
        let aliases: &[&str] = match key {
            "E" | "e" => &["E", "e"],
            "nu" => &["nu"],
            "rho" => &["rho", "density"],
            "k" | "k_th" => &["k", "k_th"],
            "cp" => &["cp"],
            "alpha" | "alpha_cte" => &["alpha", "alpha_cte"],
            "eps_r" => &["eps_r"],
            "mu_r" => &["mu_r"],
            "sigma_el" | "sigma" => &["sigma_el", "sigma"],
            "emissivity" => &["emissivity"],
            _ => &[key],
        };
        for &a in aliases {
            if has_non_default_param(comp, a)
                && let Some(v) = eval_explicit_num(project, case, comp, a)
            {
                return Some(v);
            }
        }
        if let Some(mat_id) = comp.material.as_deref()
            && let Some(mat) = find_material(&project.materials, mat_id)
        {
            let r = mat.resolve(&MaterialState::default(), &project.tables);
            let v = match key {
                "E" | "e" => r.youngs,
                "nu" => r.poisson,
                "rho" => r.rho,
                "k" | "k_th" => r.k_th,
                "cp" => r.cp,
                "alpha" | "alpha_cte" => r.alpha_cte,
                "eps_r" => r.eps_r,
                "mu_r" => r.mu_r,
                "sigma_el" | "sigma" => r.sigma_el,
                "emissivity" => r.emissivity,
                _ => f64::NAN,
            };
            if v.is_finite() {
                return Some(v);
            }
        }
        for &a in aliases {
            if let Some(v) = eval_explicit_num(project, case, comp, a) {
                return Some(v);
            }
        }
        None
    }

    /// Extracts 3D axis-aligned bounding-box dimensions `[lx, ly, lz]` [m] from a connected part or
    /// domain (`fe_solid`, `fe_shell`, `body`, `cfd_domain`) when it carries a bound
    /// `GeometryAsset` or explicit `body` size parameters.
    pub fn part_bbox_dims(project: &Project, case: usize, comp: &Component) -> Option<[f64; 3]> {
        if let Some(gr) = comp.geom.as_ref()
            && let Some(asset) = project.geometry(gr.asset_id)
        {
            let env = param_env(project, case);
            if let Some((lo, hi)) = geom_asset_bounds_3d(asset, &env) {
                let d = [(hi[0] - lo[0]).abs(), (hi[1] - lo[1]).abs(), (hi[2] - lo[2]).abs()];
                if d[0] > 1e-9 || d[1] > 1e-9 || d[2] > 1e-9 {
                    return Some(d);
                }
            }
        }
        if comp.kind == "body" {
            let p = P { comp, project, case };
            if comp.params.contains_key("size")
                && let Ok(s) = p.vec3("size")
                && s.iter().all(|v| v.is_finite() && *v > 0.0)
            {
                return Some(s);
            }
            if let (Some(r), Some(l)) =
                (eval_explicit_num(project, case, comp, "radius"), eval_explicit_num(project, case, comp, "length"))
                && r > 0.0
                && l > 0.0
            {
                return Some([2.0 * r, 2.0 * r, l]);
            }
        }
        None
    }

    /// Extracts `(radius_m, length_m)` from a cylindrical part (`fe_solid` / `body`) via its bound
    /// `GeometryAsset` [`GeomOp::Cylinder`] feature, falling back to `body` params or bbox dims.
    pub fn part_cylinder_dims(project: &Project, case: usize, comp: &Component) -> Option<(f64, f64)> {
        if let Some(gr) = comp.geom.as_ref()
            && let Some(asset) = project.geometry(gr.asset_id)
        {
            let env = param_env(project, case);
            let pos_feats: Vec<_> = asset
                .features
                .iter()
                .filter(|f| f.enabled && !matches!(f.op, BoolOpOrMod::Subtract | BoolOpOrMod::Modify))
                .collect();
            if pos_feats.len() == 1
                && let GeomOp::Cylinder { a, b, radius } = &pos_feats[0].shape
                && let (Ok(pa), Ok(pb), Ok(r)) =
                    (eval_v3(a, &env, "m"), eval_v3(b, &env, "m"), radius.eval_unit(&env, "m"))
            {
                let len = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2)).sqrt();
                if r.abs() > 1e-9 && len > 1e-9 {
                    return Some((r.abs(), len));
                }
            }
        }
        if comp.kind == "body"
            && let (Some(r), Some(l)) =
                (eval_explicit_num(project, case, comp, "radius"), eval_explicit_num(project, case, comp, "length"))
            && r > 0.0
            && l > 0.0
        {
            return Some((r, l));
        }
        if let Some([lx, ly, lz]) = part_bbox_dims(project, case, comp) {
            let mut s = [lx, ly, lz];
            s.sort_by(|a, b| a.total_cmp(b));
            if s[0] > 1e-9 && s[2] > 1e-9 {
                return Some((0.5 * s[0], s[2]));
            }
        }
        None
    }

    /// Evaluates thermal conductance `UA` [W/K] from a connected `th_conduction`, `th_convection`,
    /// or `convection_bc` component.
    pub fn eval_thermal_ua(project: &Project, case: usize, comp: &Component) -> Option<f64> {
        match comp.kind.as_str() {
            "th_conduction" => {
                let mode = eval_choice(project, case, comp, "mode");
                let ua = if mode == "Thermal conductance" {
                    eval_num(project, case, comp, "g")
                } else if mode.starts_with("Geometry") {
                    let k = eval_num(project, case, comp, "k")?;
                    let a = eval_num(project, case, comp, "area")?;
                    let l = eval_num(project, case, comp, "length")?;
                    (l > 0.0).then_some(k * a / l)
                } else {
                    let r = eval_num(project, case, comp, "r")?;
                    (r > 0.0).then_some(1.0 / r)
                };
                ua.filter(|&v| v.is_finite() && v > 0.0)
            }
            "th_convection" => {
                let h = eval_num(project, case, comp, "h")?;
                let a = eval_num(project, case, comp, "area")?;
                let ua = h * a;
                (ua.is_finite() && ua > 0.0).then_some(ua)
            }
            "convection_bc" => {
                // Only h [W/(m^2*K)] is stored on convection_bc without area; return None unless
                // combined with an area by the caller.
                None
            }
            _ => None,
        }
    }

    /// Evaluates a `Component`'s choice attribute using `P`.
    pub fn eval_comp_choice(project: &Project, case: usize, comp: &Component, key: &str) -> String {
        eval_choice(project, case, comp, key)
    }

    /// Whether `comp` has `key` explicitly set in `comp.params` (ignoring library defaults).
    pub fn has_explicit_param(comp: &Component, key: &str) -> bool {
        comp.params.contains_key(key)
    }

    /// Whether `comp` has `key` set to a value differing from its library default (including
    /// `Value::Param`), distinguishing user overrides from defaults stored by `Project::add`.
    pub fn has_non_default_param(comp: &Component, key: &str) -> bool {
        let Some(val) = comp.params.get(key) else {
            return false;
        };
        match library::def(&comp.kind).and_then(|d| d.param(key)) {
            Some(pd) => match (val, &pd.default) {
                (Value::Num(a), Value::Num(b)) => (a - b).abs() > 1e-12 * b.abs().max(1.0),
                (Value::Int(a), Value::Num(b)) => (*a as f64 - b).abs() > 1e-12 * b.abs().max(1.0),
                (Value::Num(a), Value::Int(b)) => (a - *b as f64).abs() > 1e-12 * (*b as f64).abs().max(1.0),
                (Value::Text(a), Value::Text(b)) => a.trim() != b.trim(),
                _ => val != &pd.default,
            },
            None => true,
        }
    }

    /// Checks whether `comp` has any interface wired in `project`.
    pub fn has_any_connection(project: &Project, comp_id: u32) -> bool {
        project.connections.iter().any(|c| c.a.comp == comp_id || c.b.comp == comp_id)
    }

    /// Returns all interfaces of `comp` as `(name, domain)` pairs (convenience wrapper).
    pub fn iface_domains(comp: &Component) -> Vec<(String, library::Domain)> {
        library::interfaces_of(comp).into_iter().map(|i| (i.name, i.domain)).collect()
    }
}

// =========================================================================
// Import-only standalone component & wire classification
// =========================================================================

/// Canonical standalone family tag for components that read parameters, geometry, materials,
/// or boundary values from wired model-map companions once before executing standalone
/// (no live step-by-step co-simulation exchange across those wires).
///
/// Explicitly excludes `chem_*` (for example `chem_reactor`, whose `heat` interface performs
/// live thermal exchange with the lumped thermal network) and `heat_source_moving` (which is a
/// live thermal FE boundary load when wired to a Chrono FE part).
fn import_only_family(kind: &str) -> Option<&'static str> {
    if kind == crate::electrochem::comps::DAC_SORBENT {
        Some("echem")
    } else if matches!(kind, crate::am::AM_LPBF | crate::am::AM_QUENCH) {
        Some("am")
    } else if crate::mhd::comps::is_mhd(kind) {
        Some("mhd")
    } else if crate::soft::cavity_link::is_soft(kind) {
        Some("soft")
    } else if crate::pde::solid::model::is_solid(kind) {
        Some("solid")
    } else if crate::pde::field2d::is_pde(kind) {
        Some("pde")
    } else if crate::pde::fvm::model::is_fvm(kind) {
        Some("fvm")
    } else if crate::pde::fvm::twofluid_model::is_twofluid(kind) {
        Some("twofluid")
    } else if kind == crate::pde::rf_topopt_comps::RF_WAVEGUIDE_2D {
        Some("rf_waveguide")
    } else if crate::rf::is_rf(kind) {
        Some("rf")
    } else if crate::topopt::map_extract::is_any_topopt_comp(kind) {
        Some("topopt")
    } else {
        None
    }
}

fn import_only_family_in_project(p: &Project, c: &crate::model::Component) -> Option<&'static str> {
    if let Some(f) = import_only_family(&c.kind) {
        return Some(f);
    }
    if crate::electrochem::comps::is_echem(&c.kind) && !crate::electrochem::comps::is_live_echem(p, c) {
        return Some("echem");
    }
    if c.kind == crate::am::WELD_PROCESS && !crate::am::is_live_weld_fe(p, c) {
        return Some("am");
    }
    None
}

/// Returns `true` when `kind` is a standalone study component that imports geometry, material,
/// or boundary parameter values from wired model-map companions once before running standalone
/// (`echem_dac_sorbent`, `am_lpbf`, `am_quench`, `mhd_blanket_duct`, `th_point_kinetics`,
/// `soft_*`, `solid_*`, `pde_field_2d`, `fvm_*`, `rf_waveguide_2d`, `topopt_*`).
///
/// Explicitly returns `false` for live-coupled components (`chem_*`, `echem_p2d_cell`,
/// `echem_fuel_cell`, `echem_catalyst_brick`, `weld_process`, `heat_source_moving`).
pub fn is_import_only_component(kind: &str) -> bool {
    import_only_family(kind).is_some()
}

/// Returns `true` when `con` links an import-only standalone component to an external domain or
/// parameter source rather than an internal sibling of the same standalone family.
pub fn is_import_only_connection(p: &Project, con: &Connection) -> bool {
    let (Some(ca), Some(cb)) = (p.comp(con.a.comp), p.comp(con.b.comp)) else {
        return false;
    };
    let (rca, _) = resolve_endpoint(p, ca, &con.a.interface);
    let (rcb, _) = resolve_endpoint(p, cb, &con.b.interface);
    match (import_only_family_in_project(p, rca), import_only_family_in_project(p, rcb)) {
        (Some(fa), Some(fb)) => fa != fb,
        (Some(_), None) | (None, Some(_)) => true,
        (None, None) => false,
    }
}

// =========================================================================
// Disconnected physics-group detection
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum GroupDomain {
    Mechanics,
    Electric,
    Magnetic,
    Thermal,
    Gas,
    Hydraulics,
    Refrigeration,
    Cfd,
    Acoustics,
    Chemistry,
    Standalone,
}

impl GroupDomain {
    fn label(self) -> &'static str {
        match self {
            GroupDomain::Mechanics => "Mechanics",
            GroupDomain::Electric => "Electric",
            GroupDomain::Magnetic => "Magnetic",
            GroupDomain::Thermal => "Thermal",
            GroupDomain::Gas => "Gas",
            GroupDomain::Hydraulics => "Hydraulics",
            GroupDomain::Refrigeration => "Refrigeration",
            GroupDomain::Cfd => "CFD",
            GroupDomain::Acoustics => "Acoustics",
            GroupDomain::Chemistry => "Chemistry",
            GroupDomain::Standalone => "Standalone",
        }
    }
}

fn is_ground_ref_kind(kind: &str) -> bool {
    matches!(kind, "ground" | "shaft_ground" | "el_ground" | "th_ground")
}

fn is_chrono_contact_participant(c: &crate::model::Component) -> bool {
    match c.kind.as_str() {
        "body" => flag(c, "collide"),
        "fe_solid" | "fe_shell" | "fe_line" => {
            if flag(c, "collide") {
                return true;
            }
            let ct_raw = choice(c, "contact");
            let ct = ct_raw.trim();
            !ct.is_empty() && !ct.eq_ignore_ascii_case("none") && !ct.eq_ignore_ascii_case("off")
        }
        "particle_cloud" | "granular" | "peri_solid" => true,
        k if crate::vehicle::is_vehicle(k) && !matches!(k, "vehicle_terrain" | "vehicle_driver" | "vehicle_metrics") => {
            true
        }
        _ => false,
    }
}

fn is_ignored_physics_group_comp(
    p: &Project,
    c: &crate::model::Component,
    referenced_by_other: &HashSet<u32>,
) -> bool {
    let k = c.kind.as_str();
    if is_ground_ref_kind(k) {
        return true;
    }
    // Non-physics setup blocks, fixtures, environments, probes, recorders, control/signal blocks, and perception sensors.
    if matches!(
        k,
        "floor"
            | "heightfield"
            | "conveyor"
            | "vehicle_terrain"
            | "vehicle_driver"
            | "vehicle_metrics"
            | "gas_setup"
            | "hyd_setup"
            | "hyd_settings"
            | "el_setup"
            | "energy_probe"
            | "point_probe"
            | "relative_probe"
            | "beam_stress"
            | "trajectory"
            | "cfd_probe"
            | "sph_probe"
            | "gas_mic"
            | "ac_mic"
            | "el_voltmeter"
            | "el_ammeter"
            | "el_wattmeter"
            | "el_probe"
    ) {
        return true;
    }
    if k.starts_with("ctl_") || k.starts_with("sens_") || k.starts_with("sensor_") {
        return true;
    }
    // Purely visual / stationary reference body: non-colliding rigid body that is either fixed
    // with no active connections or welded directly to ground with no other couplings.
    if k == "body" && !flag(c, "collide") && !referenced_by_other.contains(&c.id) {
        let mut any_wire = false;
        let mut only_ground = true;
        for con in &p.connections {
            let oid = if con.a.comp == c.id {
                con.b.comp
            } else if con.b.comp == c.id {
                con.a.comp
            } else {
                continue;
            };
            any_wire = true;
            if let Some(o) = p.comp(oid)
                && !is_ground_ref_kind(&o.kind)
            {
                only_ground = false;
                break;
            }
        }
        if (flag(c, "fixed") && !any_wire) || (any_wire && only_ground) {
            return true;
        }
    }
    false
}

fn component_group_domains(c: &crate::model::Component) -> Vec<GroupDomain> {
    let k = c.kind.as_str();
    if is_import_only_component(k) {
        return vec![GroupDomain::Standalone];
    }
    match k {
        crate::electrochem::comps::P2D_CELL => {
            return vec![GroupDomain::Chemistry, GroupDomain::Electric, GroupDomain::Thermal];
        }
        crate::electrochem::comps::FUEL_CELL => {
            return vec![GroupDomain::Chemistry, GroupDomain::Electric, GroupDomain::Gas, GroupDomain::Thermal];
        }
        crate::electrochem::comps::CATALYST_BRICK => {
            return vec![GroupDomain::Chemistry, GroupDomain::Gas, GroupDomain::Thermal];
        }
        crate::am::WELD_PROCESS => {
            return vec![GroupDomain::Mechanics, GroupDomain::Thermal];
        }
        _ => {}
    }
    if k.starts_with("chem_") {
        return vec![GroupDomain::Chemistry];
    }
    if k.starts_with("ac_")
        || k.starts_with("wbm_")
        || k.starts_with("duct_")
        || matches!(k, "rayl_radiator" | "vibroacoustic_cavity")
    {
        return vec![GroupDomain::Acoustics];
    }
    if k.starts_with("cfd_") || k.starts_with("sph_") || k.starts_with("mpm_") {
        return vec![GroupDomain::Cfd];
    }
    if k.starts_with("gas_") {
        return vec![GroupDomain::Gas];
    }
    if k.starts_with("hyd_") {
        return vec![GroupDomain::Hydraulics];
    }
    if k.starts_with("ref_") {
        return vec![GroupDomain::Refrigeration];
    }
    if k.starts_with("mag_") {
        return vec![GroupDomain::Magnetic];
    }
    if k.starts_with("th_")
        || matches!(
            k,
            "temperature_bc"
                | "heat_flux_bc"
                | "convection_bc"
                | "radiation_bc"
                | "heat_source"
                | "heat_source_moving"
                | "rom_thermal"
        )
    {
        return vec![GroupDomain::Thermal];
    }
    if k.starts_with("el_")
        || matches!(k, "voltage_bc" | "space_charge" | "surface_charge" | "dielectric_region")
    {
        return vec![GroupDomain::Electric];
    }
    if k == "fe_solid" {
        let ph = choice(c, "physics");
        if ph == "Thermo-elastic (multiphysics)" {
            return vec![GroupDomain::Mechanics, GroupDomain::Thermal];
        }
        if ph == "Thermal (multiphysics)" || (ph.starts_with("Scalar") && !ph.contains("electro")) {
            return vec![GroupDomain::Thermal];
        }
        if ph.starts_with("Scalar") && ph.contains("electro") {
            return vec![GroupDomain::Electric];
        }
        return vec![GroupDomain::Mechanics];
    }
    vec![GroupDomain::Mechanics]
}

fn is_named_ref_key(key: &str) -> bool {
    matches!(
        key,
        "follow"
            | "body"
            | "bodies"
            | "part"
            | "fe_part"
            | "same_as"
            | "target"
            | "meas"
            | "coupled_bodies"
            | "body_a"
            | "body_b"
            | "master"
            | "slave"
            | "counterpart"
            | "ref_probe"
            | "lut_comp"
            | "source_channel"
    ) || key.ends_with("_ch")
        || key.ends_with("_meas")
        || key.ends_with("_target")
        || key.ends_with("_comp")
        || key.ends_with("_body")
        || key.ends_with("_bodies")
        || key.ends_with("_part")
}

fn resolve_ref_tokens(raw: &str, self_id: u32, name_to_id: &HashMap<&str, u32>, out: &mut Vec<u32>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(&tid) = name_to_id.get(trimmed)
        && tid != self_id
    {
        out.push(tid);
        return;
    }
    for item in trimmed.split([';', ',']) {
        let piece = item.trim();
        if piece.is_empty() {
            continue;
        }
        let head = piece
            .split_once('|')
            .or_else(|| piece.split_once(" / "))
            .map(|(lhs, _)| lhs.trim())
            .unwrap_or(piece);
        if let Some(&tid) = name_to_id.get(head)
            && tid != self_id
        {
            out.push(tid);
        }
    }
}

fn extract_json_field_refs(
    raw: &str,
    field: &str,
    self_id: u32,
    name_to_id: &HashMap<&str, u32>,
    out: &mut Vec<u32>,
) {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return;
    };
    fn walk(
        v: &serde_json::Value,
        field: &str,
        self_id: u32,
        name_to_id: &HashMap<&str, u32>,
        out: &mut Vec<u32>,
    ) {
        match v {
            serde_json::Value::Array(arr) => {
                for item in arr {
                    walk(item, field, self_id, name_to_id, out);
                }
            }
            serde_json::Value::Object(map) => {
                if let Some(serde_json::Value::String(s)) = map.get(field) {
                    resolve_ref_tokens(s, self_id, name_to_id, out);
                }
                for val in map.values() {
                    walk(val, field, self_id, name_to_id, out);
                }
            }
            _ => {}
        }
    }
    walk(&val, field, self_id, name_to_id, out);
}

fn extract_named_refs(c: &crate::model::Component, name_to_id: &HashMap<&str, u32>, out: &mut Vec<u32>) {
    for (k, v) in &c.params {
        let Value::Text(raw) = v else { continue };
        if raw.trim().is_empty() {
            continue;
        }
        if is_named_ref_key(k) {
            resolve_ref_tokens(raw, c.id, name_to_id, out);
        } else if c.kind == "ctl_plc" && k == "io_map" {
            extract_json_field_refs(raw, "target_component", c.id, name_to_id, out);
        } else if c.kind == "spatial_tendon" && k == "path_json" {
            extract_json_field_refs(raw, "body", c.id, name_to_id, out);
        }
    }
}

fn disconnected_physics_group_details(p: &Project) -> Vec<(Vec<&'static str>, Vec<String>)> {
    if p.components.len() < 2 {
        return Vec::new();
    }
    let idx_by_id: HashMap<u32, usize> = p.components.iter().enumerate().map(|(i, c)| (c.id, i)).collect();
    let name_to_id: HashMap<&str, u32> = p
        .components
        .iter()
        .filter(|c| !c.name.trim().is_empty())
        .map(|c| (c.name.trim(), c.id))
        .collect();

    let mut parent = Dsu::new(p.components.len());
    let mut uf_union = |a_id: u32, b_id: u32| {
        let (Some(&ia), Some(&ib)) = (idx_by_id.get(&a_id), idx_by_id.get(&b_id)) else {
            return;
        };
        if is_ground_ref_kind(&p.components[ia].kind) || is_ground_ref_kind(&p.components[ib].kind) {
            return;
        }
        parent.union(ia, ib);
    };

    // (a) Explicit wires (skipping pure ground references so unrelated subsystems cannot merge through ground)
    for con in &p.connections {
        uf_union(con.a.comp, con.b.comp);
    }

    // (b) & (c) Named component/body references and control/channel signal paths
    let mut referenced_by_other: HashSet<u32> = HashSet::new();
    let mut refs: Vec<u32> = Vec::new();
    let mut bus_tags: HashMap<String, Vec<u32>> = HashMap::new();
    for c in &p.components {
        refs.clear();
        extract_named_refs(c, &name_to_id, &mut refs);
        for &target_id in &refs {
            referenced_by_other.insert(target_id);
            uf_union(c.id, target_id);
        }
        if matches!(c.kind.as_str(), "ctl_goto" | "ctl_from")
            && let Some(Value::Text(tag)) = c.params.get("tag")
        {
            let t = tag.trim();
            if !t.is_empty() {
                bus_tags.entry(t.to_string()).or_default().push(c.id);
            }
        }
    }
    for ids in bus_tags.values() {
        for w in ids.windows(2) {
            uf_union(w[0], w[1]);
        }
    }

    // (d) Shared Chrono 3D contact world (contact-enabled bodies, FE parts, particles, and vehicles)
    let contact_ids: Vec<u32> =
        p.components.iter().filter(|c| is_chrono_contact_participant(c)).map(|c| c.id).collect();
    for w in contact_ids.windows(2) {
        uf_union(w[0], w[1]);
    }

    // Partition non-ignored physics components by connected component root
    // Track whether a group is purely static ground-mounted visual scenery (only non-colliding `body` + `fixed` joints,
    // with no component referenced by another subsystem).
    let mut by_root: BTreeMap<usize, (BTreeSet<GroupDomain>, Vec<String>, bool)> = BTreeMap::new();
    for (i, c) in p.components.iter().enumerate() {
        if is_ignored_physics_group_comp(p, c, &referenced_by_other) {
            continue;
        }
        let r = parent.find(i);
        let entry = by_root.entry(r).or_insert_with(|| (BTreeSet::new(), Vec::new(), true));
        for d in component_group_domains(c) {
            entry.0.insert(d);
        }
        entry.1.push(c.name.clone());
        let is_static_mount_piece =
            matches!(c.kind.as_str(), "body" | "fixed" | "fixed_joint" | "weld" | "fixed_support")
                && !flag(c, "collide")
                && !referenced_by_other.contains(&c.id);
        if !is_static_mount_piece {
            entry.2 = false;
        }
    }

    by_root.retain(|_, (_, _, static_scenery)| !*static_scenery);

    if by_root.len() < 2 {
        return Vec::new();
    }

    let mut groups: Vec<(BTreeSet<GroupDomain>, Vec<String>)> =
        by_root.into_values().map(|(d, n, _)| (d, n)).collect();
    let first_doms = &groups[0].0;
    let has_distinct_domains = groups.iter().skip(1).any(|(d, _)| d != first_doms);
    if !has_distinct_domains {
        return Vec::new();
    }

    for (_, names) in &mut groups {
        names.sort();
    }
    groups.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    groups
        .into_iter()
        .map(|(doms, names)| (doms.into_iter().map(GroupDomain::label).collect(), names))
        .collect()
}

/// Partitions active physics components in `p` into connected components via explicit wires,
/// named body/component references, control signal paths, and Chrono 3D contact.
///
/// Returns `Vec::new()` when all physics components belong to a single connected group or when
/// multiple disconnected groups share identical physics-domain sets (such as side-by-side
/// benchmarks). Otherwise returns one sorted component-name list per disconnected physics group.
pub fn disconnected_physics_groups(p: &Project) -> Vec<Vec<String>> {
    if let Ok(Some(flat)) = crate::subassembly::flatten_for_run(p) {
        return disconnected_physics_group_details(&flat).into_iter().map(|(_, names)| names).collect();
    }
    disconnected_physics_group_details(p).into_iter().map(|(_, names)| names).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_connection_fast_local_rules() {
        let mut p = Project::default();
        let b1 = p.add("body", [0.0, 0.0]);
        let b2 = p.add("body", [100.0, 0.0]);
        let rev = p.add("revolute", [50.0, 0.0]);
        let sh = p.add("shaft", [0.0, 100.0]);
        let r1 = p.add("el_resistor", [200.0, 0.0]);
        let gnd = p.add("ground", [0.0, -100.0]);
        let supp = p.add("fixed_support", [100.0, -100.0]);

        let iref = |comp: u32, iface: &str| InterfaceRef { comp, interface: iface.into() };

        // Valid mechanical connection
        assert!(check_connection(&p, &iref(b1, "frame"), &iref(rev, "A")).is_ok());

        // Unknown interface rejected
        assert!(check_connection(&p, &iref(b1, "nope"), &iref(rev, "A")).is_err());

        // Self-loop rejected for mechanical, allowed between distinct electrical pins
        assert!(check_connection(&p, &iref(b1, "frame"), &iref(b1, "frame")).is_err());
        assert!(check_connection(&p, &iref(rev, "A"), &iref(rev, "B")).is_err());
        assert!(check_connection(&p, &iref(r1, "p"), &iref(r1, "p")).is_err());
        assert!(check_connection(&p, &iref(r1, "p"), &iref(r1, "n")).is_ok());

        // Incompatible domains rejected (Mech vs Shaft, Mech vs Electric)
        assert!(check_connection(&p, &iref(b1, "frame"), &iref(sh, "shaft")).is_err());
        assert!(check_connection(&p, &iref(b1, "frame"), &iref(r1, "p")).is_err());

        // Connect b1 -> rev.A, then duplicate wire and same-part joint loop rejected, b2 -> rev.B accepted
        p.connect((b1, "frame"), (rev, "A"));
        assert!(check_connection(&p, &iref(b1, "frame"), &iref(rev, "A")).is_err());
        assert!(check_connection(&p, &iref(rev, "A"), &iref(b1, "frame")).is_err());
        assert!(check_connection(&p, &iref(b1, "frame"), &iref(rev, "B")).is_err());
        assert!(check_connection(&p, &iref(b2, "frame"), &iref(rev, "B")).is_ok());

        // Boundary condition on ground-only rejected, on body accepted
        assert!(check_connection(&p, &iref(supp, "to"), &iref(gnd, "frame")).is_err());
        assert!(check_connection(&p, &iref(supp, "to"), &iref(b2, "frame")).is_ok());
    }

    #[test]
    fn laminated_shell_emits_homogeneous_stress_warning() {
        let mut p = Project::default();
        let sh = p.add("fe_shell", [0.0, 0.0]);
        if let Some(c) = p.comp_mut(sh) {
            c.params.insert("layup".into(), Value::Text("[0/90]s carbon_epoxy 0.25 mm".into()));
        }
        let issues = validate(&p);
        assert!(
            issues.iter().any(|i| {
                !i.error
                    && i.comp == Some(sh)
                    && i.msg.contains("homogeneous section-equivalent stress")
                    && i.msg.contains("clt_laminate")
            }),
            "expected homogeneous shell stress warning for laminated shell; issues = {issues:?}"
        );
    }

    #[test]
    fn random_vibration_validation_rules() {
        let mut p = Project::default();
        p.add("body", [0.0, 0.0]);
        p.study.kind = StudyKind::RandomVibration;
        // Missing PSD breakpoints and zero damping should produce validation errors.
        p.study.psd_points.clear();
        p.study.psd_damping = 0.0;
        let bad = validate(&p);
        assert!(bad.iter().any(|i| i.error && i.msg.contains("psd_damping")), "issues = {bad:?}");
        assert!(bad.iter().any(|i| i.error && i.msg.contains("PSD")), "issues = {bad:?}");

        // Valid PSD configuration clears PSD-specific errors.
        p.study.psd_damping = 0.02;
        p.study.psd_points = vec![[20.0, 0.04], [2000.0, 0.04]];
        p.study.psd_f_min = 20.0;
        p.study.psd_f_max = 2000.0;
        let ok = validate(&p);
        assert!(
            !ok.iter().any(|i| i.error && i.msg.contains("Random Vibration")),
            "unexpected RV errors: {ok:?}"
        );
    }

    #[test]
    fn import_only_component_and_connection_classification() {
        for kind in [
            "echem_dac_sorbent",
            "am_lpbf",
            "am_quench",
            "mhd_blanket_duct",
            "th_point_kinetics",
            "soft_pneumatic_actuator",
            "soft_nitinol_stent",
            "solid_elastic_2d",
            "pde_field_2d",
            "fvm_flow_2d",
            "fvm_twofluid_2d",
            "rf_waveguide_2d",
            "topopt_simp_2d",
            "topopt_solid_adv",
        ] {
            assert!(is_import_only_component(kind), "{kind} should be import-only");
        }
        for kind in [
            "echem_p2d_cell",
            "echem_fuel_cell",
            "echem_catalyst_brick",
            "weld_process",
            "chem_reactor",
            "heat_source_moving",
            "el_resistor",
            "th_mass",
            "body",
            "cfd_domain",
        ] {
            assert!(!is_import_only_component(kind), "{kind} must NOT be import-only");
        }

        let mut p = Project::default();
        let fc = p.add("echem_fuel_cell", [0.0, 0.0]);
        let p2d = p.add("echem_p2d_cell", [100.0, 0.0]);
        let vdc = p.add("el_vsource", [200.0, 0.0]);
        let chem = p.add("chem_reactor", [0.0, 100.0]);
        let th = p.add("th_mass", [100.0, 100.0]);

        let mk_con = |a: u32, ai: &str, b: u32, bi: &str| Connection {
            a: InterfaceRef { comp: a, interface: ai.into() },
            b: InterfaceRef { comp: b, interface: bi.into() },
            pts: vec![],
            ends: None,
            auto_sides: false,
            free_segs: vec![],
        };
        let c_ext = mk_con(fc, "elec", vdc, "p");
        let c_sib = mk_con(fc, "elec", p2d, "elec");
        let c_chem = mk_con(chem, "heat", th, "node");
        assert!(is_import_only_connection(&p, &c_ext));
        assert!(!is_import_only_connection(&p, &c_sib));
        assert!(!is_import_only_connection(&p, &c_chem));
    }

    #[test]
    fn disconnected_physics_groups_detects_open_coupling_and_allows_side_by_side() {
        // 1. Disconnected electric circuit + thermal mass -> detected and emits 1 warning.
        let mut p = Project::default();
        let v = p.add("el_vsource", [0.0, 0.0]);
        let r = p.add("el_resistor", [100.0, 0.0]);
        let g = p.add("el_ground", [0.0, 100.0]);
        let m = p.add("th_mass", [300.0, 0.0]);
        p.connect((v, "p"), (r, "p"));
        p.connect((v, "n"), (g, "p"));
        p.connect((r, "n"), (g, "p"));
        let groups = disconnected_physics_groups(&p);
        assert_eq!(groups.len(), 2, "expected 2 disconnected groups, got {groups:?}");
        let issues = validate(&p);
        let warn_count = issues.iter().filter(|i| !i.error && i.msg.contains("disconnected physics groups")).count();
        assert_eq!(warn_count, 1, "expected 1 disconnected-groups warning, issues = {issues:?}");

        // 2. Wiring thermal interface closes the coupling -> 0 disconnected groups.
        p.connect((r, "heat"), (m, "node"));
        assert!(disconnected_physics_groups(&p).is_empty());

        // 3. Side-by-side identical-domain benchmark (two separate mechanical bodies) -> allowed.
        let mut p2 = Project::default();
        p2.add("body", [0.0, 0.0]);
        p2.add("body", [200.0, 0.0]);
        assert!(disconnected_physics_groups(&p2).is_empty());

        // 4. Control signal path links distinct physics domains (thermal mass -> ctl_sensor -> ctl_actuator -> electric source).
        let mut p3 = Project::default();
        let v3 = p3.add("el_vsource", [0.0, 0.0]);
        let m3 = p3.add("th_mass", [300.0, 0.0]);
        let s3 = p3.add("ctl_sensor", [100.0, 100.0]);
        let a3 = p3.add("ctl_actuator", [200.0, 100.0]);
        let m3_name = p3.comp(m3).unwrap().name.clone();
        let v3_name = p3.comp(v3).unwrap().name.clone();
        p3.comp_mut(s3).unwrap().params.insert("meas".into(), Value::Text(format!("{m3_name} | temperature")));
        p3.comp_mut(a3).unwrap().params.insert("target".into(), Value::Text(format!("{v3_name} | dc")));
        p3.connect((s3, "out"), (a3, "in"));
        assert!(disconnected_physics_groups(&p3).is_empty());
    }
}

#[cfg(test)]
mod net_tests {
    use super::*;
    use crate::nets::random_wired_project;

    const MECH: &[&str] = &["body", "body", "body", "floor", "fixed_support", "revolute", "fixed_joint", "prescribed_motion"];
    const MIXED: &[&str] = &["body", "revolute", "fixed_joint", "el_resistor", "el_ground", "th_mass", "th_conduction", "gas_volume"];

    /// Former construction of the interface groups of the model, verbatim.
    #[allow(clippy::type_complexity)]
    fn legacy_net(p: &Project) -> Net {
        let mut keys: Vec<(u32, String)> = vec![];
        for c in &p.components {
            for interface in library::interfaces_of(c) {
                keys.push((c.id, interface.name.clone()));
            }
        }
        let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
        let mut parent: Vec<usize> = (0..keys.len()).collect();
        fn find(p: &mut [usize], i: usize) -> usize {
            let mut r = i;
            while p[r] != r {
                r = p[r];
            }
            p[i] = r;
            r
        }
        for con in &p.connections {
            if let (Some(&a), Some(&b)) =
                (idx.get(&(con.a.comp, con.a.interface.clone())), idx.get(&(con.b.comp, con.b.interface.clone())))
            {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra] = rb;
            }
        }
        let mut map: HashMap<usize, usize> = HashMap::new();
        let mut members: Vec<Vec<(u32, String)>> = vec![];
        let mut group_of = HashMap::new();
        for (i, k) in keys.iter().enumerate() {
            let r = find(&mut parent, i);
            let g = *map.entry(r).or_insert_with(|| {
                members.push(vec![]);
                members.len() - 1
            });
            members[g].push(k.clone());
            group_of.insert(k.clone(), g);
        }
        Net { group_of, members }
    }

    /// Former chain of joined parts with its own union-find, verbatim.
    fn legacy_static_free_parts(p: &Project, n: &Net) -> Vec<(u32, String)> {
        // bodies and FE parts: rigid / flexible components with a mechanical owner interface
        // (thermal-only and scalar-field parts have no displacements: nothing to hold)
        let is_part = |c: &crate::model::Component| {
            library::def(&c.kind).map_or(false, |d| matches!(d.cat, Cat::Rigid | Cat::Flexible))
                && library::interfaces_of(c).iter().any(|pd| {
                    pd.owner
                        && pd.domain == Domain::Mech
                        && !matches!(
                            owner_of(c, &pd.name),
                            Some(Owner::Set { mech: false, .. }) | Some(Owner::Set { scalar: true, .. })
                        )
                })
        };
        let mut parent: HashMap<u32, u32> = p.components.iter().filter(|c| is_part(c)).map(|c| (c.id, c.id)).collect();
        fn root(parent: &mut HashMap<u32, u32>, mut i: u32) -> u32 {
            while parent[&i] != i {
                let next = parent[&i];
                let grand = parent[&next];
                parent.insert(i, grand);
                i = next;
            }
            i
        }
        // (part, translations x, y, z it is held along)
        let mut seeds: Vec<(u32, [bool; 3])> = vec![];
        for c in &p.components {
            if is_part(c) {
                if flag(c, "fixed") {
                    seeds.push((c.id, [true; 3]));
                }
                continue;
            }
            let Some(def) = library::def(&c.kind) else { continue };
            let mech: Vec<_> =
                library::interfaces_of(c).into_iter().filter(|pd| pd.domain == Domain::Mech && !pd.owner).collect();
            if mech.is_empty() {
                continue;
            }
            let mut parts: Vec<u32> = vec![];
            let mut to_ground = false;
            for pd in &mech {
                match n.group_of.get(&(c.id, pd.name.clone())) {
                    Some(&g) if n.members[g].len() > 1 => {
                        for (cid, pn) in &n.members[g] {
                            let Some(cc) = p.comp(*cid) else { continue };
                            if cc.kind == "floor"
                                || (cc.kind == "heightfield" && flag(cc, "fixed"))
                                || matches!(owner_of(cc, pn), Some(Owner::Ground))
                            {
                                to_ground = true;
                            } else if *cid != c.id && is_part(cc) && owner_of(cc, pn).is_some() {
                                parts.push(*cid);
                            }
                        }
                    }
                    // an unconnected joint interface is attached to ground
                    _ => to_ground = true,
                }
            }
            if parts.is_empty() {
                continue;
            }
            match c.kind.as_str() {
                "fixed_support" => {
                    let mask = [flag(c, "cx"), flag(c, "cy"), flag(c, "cz")];
                    for &q in &parts {
                        seeds.push((q, mask));
                    }
                }
                "prescribed_motion" => {
                    for &q in &parts {
                        seeds.push((q, [true; 3]));
                    }
                }
                _ if def.cat == Cat::Connection => {
                    if to_ground {
                        for &q in &parts {
                            seeds.push((q, [true; 3]));
                        }
                    }
                    for w in parts.windows(2) {
                        let (a, b) = (root(&mut parent, w[0]), root(&mut parent, w[1]));
                        if a != b {
                            parent.insert(a, b);
                        }
                    }
                }
                _ => {}
            }
        }
        // parts wired directly to each other (a body on an FE connection area, FE area to FE area) or to the ground: no
        // connection component in between. Such a wire ties the parts (and holds them to ground when it ends there).
        for g in &n.members {
            if g.len() < 2 {
                continue;
            }
            let mut parts: Vec<u32> = vec![];
            let mut to_ground = false;
            for (cid, pn) in g {
                let Some(cc) = p.comp(*cid) else { continue };
                if !library::interfaces_of(cc).iter().any(|pd| pd.name == *pn && pd.domain == Domain::Mech) {
                    continue;
                }
                if cc.kind == "floor"
                    || (cc.kind == "heightfield" && flag(cc, "fixed"))
                    || matches!(owner_of(cc, pn), Some(Owner::Ground))
                {
                    to_ground = true;
                } else if is_part(cc) && owner_of(cc, pn).is_some() && !parts.contains(cid) {
                    parts.push(*cid);
                }
            }
            if to_ground {
                for &q in &parts {
                    seeds.push((q, [true; 3]));
                }
            }
            for w in parts.windows(2) {
                let (a, b) = (root(&mut parent, w[0]), root(&mut parent, w[1]));
                if a != b {
                    parent.insert(a, b);
                }
            }
        }
        let mut held: HashMap<u32, [bool; 3]> = HashMap::new();
        for (q, m) in seeds {
            let r = root(&mut parent, q);
            let h = held.entry(r).or_insert([false; 3]);
            for k in 0..3 {
                h[k] |= m[k];
            }
        }
        let mut out = vec![];
        let mut ids: Vec<u32> = parent.keys().copied().collect();
        ids.sort();
        let mut reported: HashSet<u32> = HashSet::new();
        for id in ids {
            // parts without any connection already have their own rule
            let Some(c) = p.comp(id) else { continue };
            if !library::interfaces_of(c).iter().any(|pd| n.connected(id, &pd.name)) {
                continue;
            }
            let r = root(&mut parent, id);
            if !reported.insert(r) {
                continue; // one message per group of joined parts
            }
            let h = held.get(&r).copied().unwrap_or([false; 3]);
            let free: Vec<&str> = ["x", "y", "z"].iter().zip(h).filter(|(_, v)| !*v).map(|(a, _)| *a).collect();
            if free.len() == 3 {
                out.push((id, "no support, joint, spring or tie holds this part (or the parts joined to it) to ground: its rigid-body motion is free in a static analysis (small models are solved by the slow sparse QR, large ones stop)".to_string()));
            } else if !free.is_empty() {
                out.push((id, format!("the Fixed Supports of this part (and of the parts joined to it) leave the translation along {} free in a static analysis", free.join(" and "))));
            }
        }
        out
    }

    /// Former grouping of the components by connection, verbatim.
    fn legacy_disconnected_physics_group_details(p: &Project) -> Vec<(Vec<&'static str>, Vec<String>)> {
        if p.components.len() < 2 {
            return Vec::new();
        }
        let idx_by_id: HashMap<u32, usize> = p.components.iter().enumerate().map(|(i, c)| (c.id, i)).collect();
        let name_to_id: HashMap<&str, u32> = p
            .components
            .iter()
            .filter(|c| !c.name.trim().is_empty())
            .map(|c| (c.name.trim(), c.id))
            .collect();

        let mut parent: Vec<usize> = (0..p.components.len()).collect();
        fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                let next = parent[x];
                parent[x] = parent[next];
                x = next;
            }
            x
        }
        let mut uf_union = |a_id: u32, b_id: u32| {
            let (Some(&ia), Some(&ib)) = (idx_by_id.get(&a_id), idx_by_id.get(&b_id)) else {
                return;
            };
            if is_ground_ref_kind(&p.components[ia].kind) || is_ground_ref_kind(&p.components[ib].kind) {
                return;
            }
            let ra = uf_find(&mut parent, ia);
            let rb = uf_find(&mut parent, ib);
            if ra != rb {
                parent[ra] = rb;
            }
        };

        // (a) Explicit wires (skipping pure ground references so unrelated subsystems cannot merge through ground)
        for con in &p.connections {
            uf_union(con.a.comp, con.b.comp);
        }

        // (b) & (c) Named component/body references and control/channel signal paths
        let mut referenced_by_other: HashSet<u32> = HashSet::new();
        let mut refs: Vec<u32> = Vec::new();
        let mut bus_tags: HashMap<String, Vec<u32>> = HashMap::new();
        for c in &p.components {
            refs.clear();
            extract_named_refs(c, &name_to_id, &mut refs);
            for &target_id in &refs {
                referenced_by_other.insert(target_id);
                uf_union(c.id, target_id);
            }
            if matches!(c.kind.as_str(), "ctl_goto" | "ctl_from")
                && let Some(Value::Text(tag)) = c.params.get("tag")
            {
                let t = tag.trim();
                if !t.is_empty() {
                    bus_tags.entry(t.to_string()).or_default().push(c.id);
                }
            }
        }
        for ids in bus_tags.values() {
            for w in ids.windows(2) {
                uf_union(w[0], w[1]);
            }
        }

        // (d) Shared Chrono 3D contact world (contact-enabled bodies, FE parts, particles, and vehicles)
        let contact_ids: Vec<u32> =
            p.components.iter().filter(|c| is_chrono_contact_participant(c)).map(|c| c.id).collect();
        for w in contact_ids.windows(2) {
            uf_union(w[0], w[1]);
        }

        // Partition non-ignored physics components by connected component root
        // Track whether a group is purely static ground-mounted visual scenery (only non-colliding `body` + `fixed` joints,
        // with no component referenced by another subsystem).
        let mut by_root: BTreeMap<usize, (BTreeSet<GroupDomain>, Vec<String>, bool)> = BTreeMap::new();
        for (i, c) in p.components.iter().enumerate() {
            if is_ignored_physics_group_comp(p, c, &referenced_by_other) {
                continue;
            }
            let r = uf_find(&mut parent, i);
            let entry = by_root.entry(r).or_insert_with(|| (BTreeSet::new(), Vec::new(), true));
            for d in component_group_domains(c) {
                entry.0.insert(d);
            }
            entry.1.push(c.name.clone());
            let is_static_mount_piece =
                matches!(c.kind.as_str(), "body" | "fixed" | "fixed_joint" | "weld" | "fixed_support")
                    && !flag(c, "collide")
                    && !referenced_by_other.contains(&c.id);
            if !is_static_mount_piece {
                entry.2 = false;
            }
        }

        by_root.retain(|_, (_, _, static_scenery)| !*static_scenery);

        if by_root.len() < 2 {
            return Vec::new();
        }

        let mut groups: Vec<(BTreeSet<GroupDomain>, Vec<String>)> =
            by_root.into_values().map(|(d, n, _)| (d, n)).collect();
        let first_doms = &groups[0].0;
        let has_distinct_domains = groups.iter().skip(1).any(|(d, _)| d != first_doms);
        if !has_distinct_domains {
            return Vec::new();
        }

        for (_, names) in &mut groups {
            names.sort();
        }
        groups.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        groups
            .into_iter()
            .map(|(doms, names)| (doms.into_iter().map(GroupDomain::label).collect(), names))
            .collect()
    }

    #[test]
    fn interface_groups_match_the_former_construction_on_generated_graphs() {
        for seed in 0..300u64 {
            let p = random_wired_project(seed, MIXED);
            let (now, before) = (net(&p), legacy_net(&p));
            assert_eq!(now.group_of, before.group_of, "seed {seed}");
            assert_eq!(now.members, before.members, "seed {seed}");
        }
    }

    #[test]
    fn static_free_parts_match_the_former_chain_on_generated_graphs() {
        let mut reported = 0;
        for seed in 0..400u64 {
            let p = random_wired_project(seed, MECH);
            let n = net(&p);
            let now = static_free_parts(&p, &n);
            assert_eq!(now, legacy_static_free_parts(&p, &n), "seed {seed}");
            reported += now.len();
        }
        assert!(reported > 5, "{reported}");
    }

    #[test]
    fn disconnected_physics_groups_match_the_former_grouping_on_generated_graphs() {
        let mut reported = 0;
        for seed in 0..400u64 {
            let p = random_wired_project(seed, MIXED);
            let now = disconnected_physics_group_details(&p);
            assert_eq!(now, legacy_disconnected_physics_group_details(&p), "seed {seed}");
            if !now.is_empty() {
                reported += 1;
            }
        }
        assert!(reported > 0);
    }
}
